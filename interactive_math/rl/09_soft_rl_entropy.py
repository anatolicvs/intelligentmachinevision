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
def grasp_names():
    """Names of the three grasps, in the order a = 1, 2, 3. The same gripper as in rl/06_policy_gradient.py."""
    return ("top", "side", "pinch")


@app.function
def grasp_values():
    """Values Q(a) of the three grasps: the mean returns of the task in rl/06_policy_gradient.py."""
    return np.array([1.0, 1.5, 2.0])


@app.function
def exercise_settings():
    """Numbers of the SAC exercise that this notebook uses.

    gamma and init_alpha: reinforcement_learning/exercises/ex4_sac_config.py.
    act_dim: the SO-100 action has 6 joints (reinforcement_learning/README.md, exercises 3 and 4).
    """
    return {"gamma": 0.99, "init_alpha": 0.2, "act_dim": 6}


@app.function
def default_target_entropy(act_dim):
    """The target entropy that SACAgent.__init__ in ex4_sac.py sets when target_entropy is None: -act_dim."""
    return -float(act_dim)


@app.function
def boltzmann(q, alpha):
    """pi(a) = exp(Q(a)/alpha) / sum_b exp(Q(b)/alpha), along the last axis.

    alpha is a number or an array that broadcasts against q. Subtracting the largest Q/alpha first
    avoids an overflow and changes nothing. Haarnoja et al. 2017 (arXiv:1702.08165), theorem 1.
    """
    z = np.asarray(q, dtype=float) / np.asarray(alpha, dtype=float)
    z = z - z.max(axis=-1, keepdims=True)
    w = np.exp(z)
    return w / w.sum(axis=-1, keepdims=True)


@app.function
def entropy(p):
    """H(p) = -sum_a p(a) log p(a) in nats, along the last axis. 0 log 0 counts as 0."""
    p = np.asarray(p, dtype=float)
    logs = np.log(np.where(p > 0, p, 1.0))
    return -np.sum(p * logs, axis=-1)


@app.function
def soft_value(q, alpha):
    """V = alpha log sum_a exp(Q(a)/alpha), along the last axis.

    Computed as max Q + alpha log sum_a exp((Q(a) - max Q)/alpha), so that no exponent overflows.
    """
    q = np.asarray(q, dtype=float)
    top = q.max(axis=-1, keepdims=True)
    v = top + alpha * np.log(np.sum(np.exp((q - top) / alpha), axis=-1, keepdims=True))
    return v[..., 0]


@app.function
def soft_objective(pi, q, alpha):
    """F(pi) = E_pi[Q] + alpha H(pi): the mean value of policy pi plus its entropy bonus, along the last axis.

    Each step of the objective J adds a term of this form. Section 2 maximizes it over pi.
    """
    pi = np.asarray(pi, dtype=float)
    return np.sum(pi * np.asarray(q, dtype=float), axis=-1) + alpha * entropy(pi)


@app.function
def two_grasp_curve(q_top, q_side, alpha, n=201):
    """F on a grid of policies of two grasps, p = pi(top) in [0, 1].

    Returns p, the value part p Q_top + (1 - p) Q_side, and F(p) = value part + alpha H(p).
    """
    p = np.linspace(0.0, 1.0, n)
    pi = np.stack([p, 1.0 - p], axis=-1)
    q = np.array([q_top, q_side], dtype=float)
    return p, pi @ q, soft_objective(pi, q, alpha)


@app.function
def entropy_curve(q, alphas):
    """H(pi_alpha) of the Boltzmann policy for each temperature in alphas."""
    alphas = np.asarray(alphas, dtype=float)
    return entropy(boltzmann(np.asarray(q, dtype=float)[None, :], alphas[:, None]))


@app.function
def entropy_slope(q, alpha):
    """H' = dH(pi_alpha) / d log(alpha) = Var_pi[Q] / alpha^2 for the Boltzmann policy pi_alpha.

    The slope is positive for unequal values: a hotter policy is more random.
    """
    q = np.asarray(q, dtype=float)
    pi = boltzmann(q, alpha)
    mean = float(pi @ q)
    return float(pi @ (q - mean) ** 2) / alpha**2


@app.function
def temperature_for_entropy(q, target, lo=1e-4, hi=1e4):
    """The temperature alpha* with H(pi_alpha*) = target, by bisection on log(alpha).

    H(pi_alpha) grows with alpha from 0 to log n (entropy_slope > 0). So the root is unique
    for unequal values and 0 < target < log n.
    """
    a, b = math.log(lo), math.log(hi)
    for _ in range(100):
        mid = 0.5 * (a + b)
        if entropy(boltzmann(q, math.exp(mid))) < target:
            a = mid
        else:
            b = mid
    return math.exp(0.5 * (a + b))


@app.function
def temperature_run(q, target, lr, alpha0, steps):
    """The SAC temperature rule with an ideal actor, from alpha_0, for a number of steps.

    At step k the actor plays the Boltzmann policy pi_k at alpha_k. The rule then takes one gradient step
    on the expected loss of compute_alpha_loss in ex4_sac.py, L(log alpha) = log(alpha) (H(pi_k) - target):
    log alpha_{k+1} = log alpha_k - lr (H(pi_k) - target). log(alpha) stays in [log 1e-4, log 1e4].
    Returns the arrays alpha_0 ... alpha_steps and H(pi_0) ... H(pi_steps).
    """
    q = np.asarray(q, dtype=float)
    lo, hi = math.log(1e-4), math.log(1e4)
    log_a = math.log(alpha0)
    alphas, entropies = [], []
    for _ in range(steps + 1):
        alpha = math.exp(log_a)
        h = float(entropy(boltzmann(q, alpha)))
        alphas.append(alpha)
        entropies.append(h)
        log_a = min(max(log_a - lr * (h - target), lo), hi)
    return np.array(alphas), np.array(entropies)


@app.function
def settle_steps(alphas, alpha_star, tol=0.01):
    """The first step k from which |log alpha_k - log alpha*| stays below tol. len(alphas) if no such step."""
    err = np.abs(np.log(np.asarray(alphas, dtype=float)) - math.log(alpha_star))
    bad = np.nonzero(err >= tol)[0]
    return 0 if bad.size == 0 else int(bad[-1]) + 1


@app.function
def temperature_loss(log_alpha, logp, target):
    """The loss of compute_alpha_loss in ex4_sac.py, in numpy: -mean(log_alpha * (logp + target)).

    logp holds log pi(a) of actions that the policy sampled. The slope in log_alpha is
    -mean(logp + target): a Monte Carlo estimate of H(pi) - target.
    """
    return -float(np.mean(log_alpha * (np.asarray(logp, dtype=float) + target)))


@app.function
def soft_target_samples(q, alpha, pi, n, seed):
    """n samples of Q(a) - alpha log pi(a) with a ~ pi. Seeded.

    compute_critic_loss in ex4_sac.py forms the same term at the next state: q_next - alpha * next_logp.
    """
    rng = np.random.default_rng(seed)
    pi = np.asarray(pi, dtype=float)
    a = rng.choice(len(pi), size=n, p=pi)
    return np.asarray(q, dtype=float)[a] - alpha * np.log(pi[a])


@app.function
def soft_return(q, alpha, gamma, pi=None):
    """J = E[sum_t gamma^t (r_t + alpha H(pi))] for a robot that picks a grasp at every step of an endless episode.

    The task has one state, so every step adds the same mean F(pi) = E_pi[Q] + alpha H(pi).
    The geometric series gives the factor 1 / (1 - gamma). Without pi, the robot plays the Boltzmann policy.
    Haarnoja et al. 2018a (arXiv:1801.01290), equation 1, with the discount of ex4_sac.py.
    """
    if pi is None:
        pi = boltzmann(q, alpha)
    return float(soft_objective(pi, q, alpha)) / (1.0 - gamma)


@app.function
def soft_return_monte_carlo(q, alpha, gamma, pi, noise, episodes, horizon, seed):
    """Monte Carlo estimate of J: play episodes of `horizon` steps and sum gamma^t (r_t - alpha log pi(a_t)).

    Each reward is r_t = Q(a_t) + noise * N(0, 1), with a_t ~ pi. The bonus of a step is -alpha log pi(a_t)
    of the sampled grasp, as in compute_critic_loss. Its mean is alpha H(pi), but the estimate never calls entropy().
    Seeded. Returns the mean of the episode sums and its standard error.
    """
    rng = np.random.default_rng(seed)
    pi = np.asarray(pi, dtype=float)
    a = rng.choice(len(pi), size=(episodes, horizon), p=pi)
    r = np.asarray(q, dtype=float)[a] + noise * rng.standard_normal((episodes, horizon))
    g = (r - alpha * np.log(pi[a])) @ gamma ** np.arange(horizon)
    return float(g.mean()), float(g.std(ddof=1) / math.sqrt(episodes))


@app.function
def soft_value_iteration(q, alpha, gamma, iters):
    """Soft Bellman backups for the repeated grasp, from V = 0: V <- alpha log sum_a exp((Q(a) + gamma V) / alpha).

    Haarnoja et al. 2017 (arXiv:1702.08165), theorem 3. The critic of SAC learns Q(a) + gamma V, the term inside
    this backup, from samples. Returns V after each backup.
    """
    q = np.asarray(q, dtype=float)
    v, out = 0.0, []
    for _ in range(iters):
        v = float(soft_value(q + gamma * v, alpha))
        out.append(v)
    return np.array(out)


@app.function
def gaussian_entropy(sigma):
    """Differential entropy of N(mu, sigma^2) in nats: (1/2) log(2 pi e sigma^2)."""
    return 0.5 * math.log(2.0 * math.pi * math.e * sigma**2)


@app.function
def gaussian_sigma_for_entropy(h):
    """The standard deviation of the Gaussian with the differential entropy h nats: exp(h) / sqrt(2 pi e)."""
    return math.exp(h) / math.sqrt(2.0 * math.pi * math.e)


@app.function
def squashed_gaussian_entropy(mu, sigma, nodes=80):
    """Differential entropy in nats of a = tanh(u) with u ~ N(mu, sigma^2): one joint of the SAC actor.

    Change of variables: H(a) = H(u) + E[log(1 - tanh(u)^2)]. Gauss-Hermite quadrature gives the mean.
    log(1 - tanh(u)^2) = 2 log 2 - 2|u| - 2 log(1 + exp(-2|u|)) has no cancellation for large |u|.
    Each log term is negative, so the squash lowers the entropy. Haarnoja et al. 2018a (arXiv:1801.01290), appendix C.
    """
    x, w = np.polynomial.hermite_e.hermegauss(nodes)
    u = np.abs(mu + sigma * x)
    log_jacobian = 2.0 * math.log(2.0) - 2.0 * u - 2.0 * np.log1p(np.exp(-2.0 * u))
    return gaussian_entropy(sigma) + float(w @ log_jacobian) / math.sqrt(2.0 * math.pi)


@app.function
def squashed_entropy_peak(mu, lo=0.05, hi=2.5):
    """The largest squashed entropy of one joint over sigma in [lo, hi], and the sigma that gives it.

    Golden-section search on log(sigma). The entropy has one peak in sigma: a larger sigma pushes more samples
    into the flat ends of tanh, so the entropy drops again. Up to sigma = 2.5 and |mu| <= 3, the quadrature error
    of squashed_gaussian_entropy stays below 1e-5 (against a fine trapezoid grid in u).
    """
    ratio = (math.sqrt(5.0) - 1.0) / 2.0
    a, b = math.log(lo), math.log(hi)
    for _ in range(80):
        c, d = b - ratio * (b - a), a + ratio * (b - a)
        if squashed_gaussian_entropy(mu, math.exp(c)) < squashed_gaussian_entropy(mu, math.exp(d)):
            a = c
        else:
            b = d
    sigma = math.exp(0.5 * (a + b))
    return squashed_gaussian_entropy(mu, sigma), sigma


@app.function
def squashed_sigma_for_entropy(mu, h, lo=1e-3):
    """The smallest sigma at which one squashed joint at mean mu reaches h nats. None if no sigma reaches h.

    Bisection on log(sigma) between lo and the sigma of squashed_entropy_peak: there the entropy grows with sigma.
    """
    peak, top = squashed_entropy_peak(mu)
    if peak < h:
        return None
    a, b = math.log(lo), math.log(top)
    for _ in range(80):
        mid = 0.5 * (a + b)
        if squashed_gaussian_entropy(mu, math.exp(mid)) < h:
            a = mid
        else:
            b = mid
    return math.exp(0.5 * (a + b))


@app.function
def log_ticks(lo, hi):
    """Round tick values for a log axis on [lo, hi], 0 < lo < hi: about 3 to 8 of them (plot helper)."""
    decades = math.log10(hi / lo)
    if decades <= 0.7:
        mantissas = (1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0)
    elif decades <= 1.5:
        mantissas = (1.0, 2.0, 3.0, 5.0)
    elif decades <= 4.0:
        mantissas = (1.0, 3.0)
    else:
        mantissas = (1.0,)
    step = 2 if decades > 7.0 else 1
    ticks = []
    for k in range(math.floor(math.log10(lo)) - 1, math.ceil(math.log10(hi)) + 1, step):
        ticks += [float(f"{m * 10.0**k:.6g}") for m in mantissas if lo <= m * 10.0**k <= hi]
    return ticks


@app.function
def tex_number(x, digits=4):
    """x with `digits` significant digits as LaTeX, 1.304 \\times 10^{52} in place of 1.304e+52 (text helper)."""
    text = f"{x:.{digits}g}"
    if "e" not in text:
        return text
    mantissa, exponent = text.split("e")
    return rf"{mantissa} \times 10^{{{int(exponent)}}}"


@app.function
def teach_back_case():
    """Numbers of the teach-back question: alpha* of the three grasps at the reward scales 1 and 10."""
    q, target, scale = grasp_values(), 0.6, 10
    return {
        "target": target,
        "scale": scale,
        "alpha1": temperature_for_entropy(q, target),
        "alpha_scaled": temperature_for_entropy(scale * q, target),
    }


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("Write the Boltzmann policy of the values Q(a) at the temperature alpha.",
         "pi(a) = exp(Q(a)/alpha) / $\\sum_{b}$ exp(Q(b)/alpha). A small alpha gives an almost greedy policy, "
         "a large alpha an almost uniform one."),
        ("Which policy maximizes $E_{\\pi}$[Q] + alpha H(pi), and what is the maximum?",
         "The Boltzmann policy, pi(a) proportional to exp(Q(a)/alpha). "
         "The maximum is the soft value V = alpha log $\\sum_{a}$ exp(Q(a)/alpha)."),
        ("Between which two numbers lies the soft value V of n actions?",
         "max Q <= V <= max Q + alpha log n. As alpha goes to 0, V becomes max Q: the hard Bellman backup."),
        ("At the Boltzmann policy, what does one sample of Q(a) - alpha log pi(a) give?",
         "Exactly V, for every sampled a. For any other policy the mean lies below V. "
         "If every pi(a) > 0, the samples also spread. A greedy policy has no spread, but its mean is below V too."),
        ("The policy entropy is below the target entropy. What does the SAC temperature rule do?",
         "It raises alpha: log alpha <- log alpha - lambda (H - $H_{\\mathrm{bar}}$), and H - $H_{\\mathrm{bar}}$ < 0. "
         "Randomness then gets more weight, so the entropy rises."),
        ("Why does SAC learn alpha from a target entropy, and not use a fixed alpha?",
         "Only Q/alpha sets the policy. Rewards c times larger need an alpha c times larger. "
         "A target entropy makes alpha follow the reward scale."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Entropy: the average surprise",
         "The entropy of a policy is H(π) = -Σ π(a) log π(a), summed over all actions a: the average surprise -log π(a)."),
        ("T2", "Policy chances add to one",
         "The probabilities of a policy are at least 0, and they add up to 1."),
        ("T3", "Exp turns sums into products",
         "For all numbers x and y, $e^{x + y}$ = $e^{x}$ $e^{y}$, and $e^{x}$ > 0."),
        ("T4", "A gradient step follows the slope",
         "A gradient descent step changes a parameter by minus the step size times the slope of the loss."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("P", "Temperature turns values into policy", ["T2", "T3"]),
        ("V", "Soft value: best value plus entropy", ["P", "T1"]),
        ("R", "Rule steers entropy to set point", ["P", "T1", "T4"]),
        ("G", "SAC: soft values, learned temperature", ["V", "R"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "A softmax policy has the preferences (0, 0, 1). You add 5 to every preference. What happens?",
         "The probabilities stay the same", ["The largest probability grows", "The probabilities move towards equal"],
         r"$e^{\theta_a + 5} = e^5 e^{\theta_a}$, and the factor $e^5$ cancels in the ratio of the softmax. "
         "A shared shift changes no probability. Only differences of preferences count. "
         "If this was new, read [Policy gradient](06_policy_gradient.py), section 1."),
        ("footing", "A policy picks one of 4 actions, each with probability 1/4. What is its entropy in nats?",
         "1.39", ["4", "0.25"],
         r"Each action has the surprise $-\log(1/4) = \log 4$. The entropy is the average surprise, so $\log 4 = 1.386$. "
         "The answer 4 counts the actions and forgets the log. "
         "If this was new, read [Entropy, cross-entropy and KL divergence](../foundations/08_entropy_kl.py), section 1."),
        ("footing", "Each step pays 1, forever, with the discount 0.9. What is the discounted sum?",
         "10", ["9", "0.9", "No finite number"],
         r"The geometric series gives $\sum_t 0.9^t = 1/(1 - 0.9) = 10$. "
         "The answer 'no finite number' forgets that the discount shrinks the late steps. "
         "If this was new, read [Markov decision processes](01_mdp_bellman.py), section 2."),
        (1, "Values (1, 1.5, 2) at α = 0.5. You double the values and double α. What happens to π?",
         "It stays the same", ["It becomes greedier", "It becomes more uniform"],
         r"Only $Q/\alpha$ sets the policy, and doubling both keeps every ratio (T3). "
         "The answer 'greedier' looks only at the larger gaps between the values."),
        (1, "Values (1, 1.5, 2) at α = 0.5. What are the odds of pinch against top?",
         "About 7.4", ["About 2.7", "2"],
         r"$\pi(3)/\pi(1) = e^{(Q(3) - Q(1))/\alpha} = e^{1/0.5} = e^2 = 7.39$ (T3). "
         r"The answer 2.7 is $e^1$: it forgets to divide by $\alpha$. The answer 2 is the ratio of the values, not of their exponentials."),
        (2, "Two grasps have the same value Q, and α = 0.5. How far does V lie above max Q?",
         "0.35", ["0.00", "0.50"],
         r"$V = \alpha \log(2 e^{Q/\alpha}) = Q + \alpha \log 2 = Q + 0.347$. Equal values reach the upper bound. "
         "The answer 0 treats V as the hard maximum. The answer 0.5 drops the factor log 2."),
        (2, "Values Q(top) = 1 and Q(side) = 1.5, α = 0.5. Which π(top) gives the largest F?",
         "π(top) = 0.27", ["π(top) = 0", "π(top) = 0.5"],
         r"The Boltzmann policy maximizes $F$: $\pi(\text{top}) = 1/(1 + e^{1}) = 0.269$. "
         "The answer 0 maximizes the value part alone. The answer 0.5 maximizes the entropy alone."),
        (3, "Near α*, each step multiplies the error of log α by 1 - λ H'. When do the steps zigzag?",
         "For λ above 1/H'", ["For λ above 2/H'", "For λ below 1/H'"],
         r"For $\lambda H' > 1$ the factor $1 - \lambda H'$ is negative, so the error flips its sign at each step. "
         r"It still shrinks up to $\lambda H' = 2$. The answer $2/H'$ mixes up the zigzag with a run that never settles."),
        (3, "compute_alpha_loss detaches log π. Where does the temperature rule stop?",
         "Where H(π) meets the target", ["At the minimum of the loss L", "Where α equals init_alpha"],
         r"With $\log\pi$ fixed, the slope of $L$ in $\log\alpha$ is $\mathcal{H}(\pi) - \bar{\mathcal{H}}$ (T4). "
         r"A step is zero only where the gap is zero. With the policy moving, $L$ has a slope there, not 0 "
         "(derivation of the temperature rule). So the stop is no minimum of the loss."),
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
def test_boltzmann_limits_are_greedy_and_uniform():
    # Textbook limits: a cold policy is greedy with entropy 0, a hot policy is uniform with entropy log n.
    q = grasp_values()
    cold, hot = boltzmann(q, 1e-3), boltzmann(q, 1e6)
    assert abs(cold[np.argmax(q)] - 1.0) < 1e-12 and float(entropy(cold)) < 1e-12
    assert np.max(np.abs(hot - 1.0 / len(q))) < 1e-6
    assert abs(float(entropy(hot)) - math.log(len(q))) < 1e-9
    assert abs(float(entropy(np.full(5, 0.2))) - math.log(5)) < 1e-12


@app.function
def test_boltzmann_maximizes_value_plus_entropy():
    # Brute force: F(pi) = E_pi[Q] + alpha H(pi) on a grid over all policies of three grasps, spacing 0.002.
    q, alpha, h = grasp_values(), 0.5, 0.002
    p1, p2 = np.meshgrid(np.arange(0.0, 1.0 + h / 2, h), np.arange(0.0, 1.0 + h / 2, h), indexing="ij")
    keep = p1 + p2 <= 1.0 + 1e-12
    pi = np.stack([p1[keep], p2[keep], np.clip(1.0 - p1[keep] - p2[keep], 0.0, None)], axis=-1)
    f = soft_objective(pi, q, alpha)
    assert abs(f.max() - soft_value(q, alpha)) < 1e-5
    assert np.max(np.abs(pi[np.argmax(f)] - boltzmann(q, alpha))) < 2 * h


@app.function
def test_two_grasp_peak_is_the_soft_value():
    # A grid of 200,001 policies p = pi(top): the peak height is V, and the peak lies at the Boltzmann probability.
    for q_top, q_side, alpha in [(1.0, 1.5, 0.5), (2.0, -1.0, 0.3), (0.4, 0.4, 2.0)]:
        p, _, f = two_grasp_curve(q_top, q_side, alpha, n=200_001)
        assert abs(f.max() - soft_value([q_top, q_side], alpha)) < 1e-8
        assert abs(p[np.argmax(f)] - boltzmann([q_top, q_side], alpha)[0]) < 1e-4


@app.function
def test_soft_value_gradient_is_the_policy():
    # Central differences: dV/dQ(a) = pi(a). The error of the difference stays below 1e-11 here.
    q, alpha, eps = np.array([0.3, -1.2, 0.9, 0.5]), 0.7, 1e-5
    for a in range(len(q)):
        step = np.zeros_like(q)
        step[a] = eps
        slope = (soft_value(q + step, alpha) - soft_value(q - step, alpha)) / (2 * eps)
        assert abs(slope - boltzmann(q, alpha)[a]) < 1e-7


@app.function
def test_soft_value_lies_between_the_max_and_the_max_plus_alpha_log_n():
    # Bounds of log-sum-exp (Boyd and Vandenberghe, section 3.1.5), and its limits for small and large alpha.
    q = grasp_values()
    for alpha in [0.01, 0.1, 1.0, 10.0]:
        v = soft_value(q, alpha)
        assert q.max() <= v <= q.max() + alpha * math.log(len(q)) + 1e-12
    assert abs(soft_value(q, 1e-3) - q.max()) < 1e-6
    # For large alpha, V - alpha log n tends to the mean of Q. The gap is about Var(Q) / (2 alpha) < 1e-5.
    assert abs(soft_value(q, 1e4) - 1e4 * math.log(len(q)) - q.mean()) < 1e-4


@app.function
def test_every_soft_target_sample_equals_v_at_the_boltzmann_policy():
    # At pi = Boltzmann, Q(a) - alpha log pi(a) = V for every sample.
    # A greedy policy gives the same sample every time, Q(pinch): no spread, but a mean below V.
    # A policy with every pi(a) > 0 that is not Boltzmann: the Monte Carlo mean and variance of 200,000 samples
    # against the closed forms F(pi) and sum_a pi(a) (x(a) - F)^2. Each 6 SE tolerance fails a correct helper
    # with a probability below 1e-8.
    q, alpha = grasp_values(), 0.5
    v = float(soft_value(q, alpha))
    exact = soft_target_samples(q, alpha, boltzmann(q, alpha), 1000, seed=1)
    assert np.max(np.abs(exact - v)) < 1e-12
    greedy = soft_target_samples(q, alpha, np.array([0.0, 0.0, 1.0]), 1000, seed=3)
    assert np.all(greedy == q[2]) and q[2] < v
    other = np.array([0.5, 0.3, 0.2])
    s = soft_target_samples(q, alpha, other, 200_000, seed=2)
    x = q - alpha * np.log(other)
    f = float(soft_objective(other, q, alpha))
    var = float(other @ (x - f) ** 2)
    se_var = math.sqrt((float(other @ (x - f) ** 4) - var**2) / len(s))
    assert abs(s.mean() - f) < 6 * s.std(ddof=1) / math.sqrt(len(s))
    assert var > 0.1 and abs(s.var(ddof=1) - var) < 6 * se_var
    assert f < v


@app.function
def test_entropy_slope_matches_a_finite_difference():
    # H' = Var_pi[Q] / alpha^2 against a central difference in log(alpha).
    q, eps = grasp_values(), 1e-5
    for alpha in [0.1, 0.32, 1.0, 3.0]:
        u = math.log(alpha)
        h_up, h_down = entropy_curve(q, [math.exp(u + eps), math.exp(u - eps)])
        assert abs((h_up - h_down) / (2 * eps) - entropy_slope(q, alpha)) < 1e-6


@app.function
def test_alpha_loss_gradient_is_the_entropy_gap():
    # compute_alpha_loss of ex4_sac.py, in numpy: its slope in log(alpha) is a Monte Carlo estimate of H - target.
    # 100,000 samples give a standard error near 0.002. The 6 SE tolerance fails with a probability below 1e-8.
    q, alpha, target = grasp_values(), 0.5, 0.6
    pi = boltzmann(q, alpha)
    rng = np.random.default_rng(4)
    logp = np.log(pi[rng.choice(len(pi), size=100_000, p=pi)])
    u, eps = math.log(alpha), 1e-4
    slope = (temperature_loss(u + eps, logp, target) - temperature_loss(u - eps, logp, target)) / (2 * eps)
    se = logp.std(ddof=1) / math.sqrt(len(logp))
    assert abs(slope - (float(entropy(pi)) - target)) < 6 * se


@app.function
def test_alpha_star_is_no_minimum_of_the_loss_with_a_moving_policy():
    # g(u) = u (H(pi_alpha) - target) with alpha = e^u, and the policy pi_alpha moves with alpha (no detach).
    # Product rule at alpha*, where H = target: g'(u*) = u* H'. A central difference checks this closed form.
    q, target, eps = grasp_values(), 0.6, 1e-5
    alpha_star = temperature_for_entropy(q, target)
    u = math.log(alpha_star)
    g_up, g_down = (w * (float(entropy(boltzmann(q, math.exp(w)))) - target) for w in (u + eps, u - eps))
    slope = (g_up - g_down) / (2 * eps)
    assert abs(slope - u * entropy_slope(q, alpha_star)) < 1e-6
    assert abs(slope) > 0.1


@app.function
def test_temperature_rule_settles_where_the_entropy_meets_the_target():
    # The rule (an iteration) against bisection (a second algorithm) on the same function H(pi_alpha).
    q, target = grasp_values(), 0.6
    alpha_star = temperature_for_entropy(q, target)
    assert abs(float(entropy(boltzmann(q, alpha_star))) - target) < 1e-10
    for alpha0 in [0.01, 0.2, 5.0]:
        alphas, entropies = temperature_run(q, target, 0.5, alpha0, 200)
        assert abs(alphas[-1] / alpha_star - 1.0) < 1e-9
        assert abs(entropies[-1] - target) < 1e-9
        assert settle_steps(alphas, alpha_star) < 200


@app.function
def test_error_ratio_matches_the_linearization():
    # Near alpha*, the error of log(alpha) shrinks by the factor 1 - lr H' at each step.
    q, target, lr = grasp_values(), 0.6, 1.0
    alpha_star = temperature_for_entropy(q, target)
    alphas, _ = temperature_run(q, target, lr, alpha_star * 1.001, 3)
    err = np.log(alphas) - math.log(alpha_star)
    assert abs(err[2] / err[1] - (1.0 - lr * entropy_slope(q, alpha_star))) < 1e-3


@app.function
def test_step_size_above_two_over_the_slope_does_not_settle():
    # Below lr = 2 / H' the run reaches alpha*. Above it the run falls into a cycle around alpha*.
    q, target = grasp_values(), 0.6
    alpha_star = temperature_for_entropy(q, target)
    critical = 2.0 / entropy_slope(q, alpha_star)
    stable, _ = temperature_run(q, target, 0.9 * critical, alpha_star * 1.05, 400)
    unstable, _ = temperature_run(q, target, 1.1 * critical, alpha_star * 1.05, 400)
    assert abs(math.log(stable[-1] / alpha_star)) < 1e-6
    assert abs(math.log(unstable[-1] / alpha_star)) > 1e-2


@app.function
def test_temperature_scales_with_the_reward():
    # Only Q / alpha counts, so c times larger rewards need a c times larger alpha*.
    q, target = grasp_values(), 0.6
    base = temperature_for_entropy(q, target)
    for c in [0.1, 3.0, 10.0]:
        assert abs(temperature_for_entropy(c * q, target) / (c * base) - 1.0) < 1e-9


@app.function
def test_soft_return_matches_monte_carlo():
    # 20,000 episodes of 200 steps with gamma = 0.9; gamma^200 < 1e-9 cuts off nothing visible.
    # The episodes sample the reward and the bonus -alpha log pi(a_t), so both parts of J are checked.
    # The 6 SE tolerance fails a correct formula with a probability below 1e-8.
    q, alpha, gamma = grasp_values(), 0.5, 0.9
    for pi in [boltzmann(q, alpha), np.array([0.6, 0.3, 0.1])]:
        mean, se = soft_return_monte_carlo(q, alpha, gamma, pi, noise=0.5, episodes=20_000, horizon=200, seed=5)
        assert abs(mean - soft_return(q, alpha, gamma, pi)) < 6 * se
    assert soft_return(q, alpha, gamma, np.array([0.6, 0.3, 0.1])) < soft_return(q, alpha, gamma)


@app.function
def test_soft_value_iteration_reaches_the_closed_form():
    # Soft Bellman backups (an iteration) against the closed form V / (1 - gamma).
    q, alpha, gamma = grasp_values(), 0.5, 0.9
    values = soft_value_iteration(q, alpha, gamma, 400)
    assert abs(values[-1] - soft_value(q, alpha) / (1 - gamma)) < 1e-9
    assert abs(values[-1] - soft_return(q, alpha, gamma)) < 1e-9


@app.function
def test_gaussian_entropy_matches_a_grid_integral():
    # -integral p log p on a fine grid over +-14 sigma against (1/2) log(2 pi e sigma^2).
    for sigma in [0.089, 0.3, 2.0]:
        x = np.linspace(-14 * sigma, 14 * sigma, 400_001)
        p = np.exp(-0.5 * (x / sigma) ** 2) / (sigma * math.sqrt(2 * math.pi))
        assert abs(-np.trapezoid(p * np.log(p), x) - gaussian_entropy(sigma)) < 1e-8
        assert abs(gaussian_sigma_for_entropy(gaussian_entropy(sigma)) - sigma) < 1e-12


@app.function
def test_squashed_entropy_matches_a_grid_integral():
    # Second route: the density of a = tanh(u) is p(a) = N(u; mu, sigma^2) / (1 - a^2) with u = atanh(a).
    # -integral p log p over a grid in a (the images of mu +- 12 sigma), against the quadrature of the helper.
    for mu, sigma in [(0.0, 0.089), (0.0, 0.5), (1.5, 0.3), (2.0, 0.089), (-3.0, 0.7)]:
        u = np.linspace(mu - 12 * sigma, mu + 12 * sigma, 400_001)
        a = np.tanh(u)
        p = np.exp(-0.5 * ((u - mu) / sigma) ** 2) / (sigma * math.sqrt(2 * math.pi)) / (1.0 - a * a)
        grid = -np.trapezoid(np.where(p > 0, p * np.log(np.where(p > 0, p, 1.0)), 0.0), a)
        assert abs(np.trapezoid(p, a) - 1.0) < 1e-8
        assert abs(grid - squashed_gaussian_entropy(mu, sigma)) < 1e-7
        assert squashed_gaussian_entropy(mu, sigma) < gaussian_entropy(sigma)


@app.function
def test_squashed_target_needs_more_sigma_and_fails_near_a_joint_limit():
    # Second route: H(u) plus a trapezoid grid in u for the mean of log(1 - tanh^2 u) = -2 log cosh u,
    # and a grid of 401 values of sigma in place of the bisection and the golden-section search.
    def grid_entropy(mu, sigma):
        u = np.linspace(mu - 12 * sigma, mu + 12 * sigma, 20_001)
        w = np.exp(-0.5 * ((u - mu) / sigma) ** 2) / (sigma * math.sqrt(2 * math.pi))
        return gaussian_entropy(sigma) - 2.0 * float(np.trapezoid(w * np.log(np.cosh(u)), u))

    h = -1.0
    for mu in [0.0, 1.0]:
        sigma = squashed_sigma_for_entropy(mu, h)
        assert sigma > gaussian_sigma_for_entropy(h)
        assert abs(grid_entropy(mu, sigma) - h) < 1e-6 and grid_entropy(mu, 0.99 * sigma) < h
    sigmas = np.geomspace(0.05, 2.5, 401)
    grid = np.array([grid_entropy(2.0, s) for s in sigmas])
    peak, at = squashed_entropy_peak(2.0)
    assert -1e-6 < peak - grid.max() < 1e-4 and abs(math.log(at / sigmas[np.argmax(grid)])) < 0.02
    assert peak < h and squashed_sigma_for_entropy(2.0, h) is None


@app.function
def test_quiz_answers():
    # Footing: a shared shift leaves the softmax alone; the uniform policy of 4 actions has entropy log 4 = 1.39;
    # one-hot pays 1 per step with no entropy, so J = 1 / (1 - 0.9) = 10.
    base = np.array([0.0, 0.0, 1.0])
    assert np.allclose(boltzmann(base + 5.0, 1.0), boltzmann(base, 1.0), rtol=0.0, atol=1e-15)
    assert f"{float(entropy(np.full(4, 0.25))):.2f}" == "1.39"
    one_hot = np.array([1.0, 0.0, 0.0])
    assert abs(soft_return(one_hot, 0.5, 0.9, one_hot) - 10.0) < 1e-12
    # Section 1: doubling Q and alpha keeps pi; the odds of pinch against top at alpha = 0.5 are e^2 = 7.39.
    q = grasp_values()
    assert np.allclose(boltzmann(2.0 * q, 1.0), boltzmann(q, 0.5), rtol=1e-12)
    pi = boltzmann(q, 0.5)
    assert f"{pi[2] / pi[0]:.1f}" == "7.4" and f"{math.e:.1f}" == "2.7"
    # Section 2: equal values give V - max Q = alpha log 2 = 0.35; the best pi(top) for Q = (1, 1.5) is 0.27.
    assert f"{float(soft_value(np.array([1.0, 1.0]), 0.5)) - 1.0:.2f}" == "0.35"
    p, _, f = two_grasp_curve(1.0, 1.5, 0.5, n=200_001)
    assert f"{float(boltzmann(np.array([1.0, 1.5]), 0.5)[0]):.2f}" == "0.27" and abs(p[np.argmax(f)] - 0.269) < 1e-3
    # Section 3: below lambda = 1/H' the error keeps its sign; above it the sign flips at each step.
    alpha_star = temperature_for_entropy(q, 0.6)
    slope = entropy_slope(q, alpha_star)
    for factor, flips in [(0.8, False), (1.2, True)]:
        alphas, _ = temperature_run(q, 0.6, factor / slope, 1.05 * alpha_star, 10)
        signs = np.sign(np.log(alphas) - math.log(alpha_star))
        assert bool(np.all(signs[1:] != signs[:-1])) == flips and bool(np.all(signs == 1.0)) != flips
    # The detached rule stops where H = target; there the loss with a moving policy has a slope, not 0.
    assert abs(float(entropy(boltzmann(q, alpha_star))) - 0.6) < 1e-10
    assert abs(math.log(alpha_star) * slope) > 0.1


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
    DATA = {"light": "#147a68", "dark": "#5ed5bd"}
    WEIGHT = {"light": "#a23b78", "dark": "#f08bc2"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    return DATA, MODEL, ObservablePlot, STATE, TangleLatex, WEIGHT, mo


@app.cell(hide_code=True)
def _(mo):
    _names = grasp_names()
    mo.md(rf"""
    # Entropy-regularized RL and the SAC temperature

    A robot that always takes its best-rated action never learns whether another action is better.
    Entropy-regularized RL pays the robot a bonus for the randomness of its choices.
    The temperature $\alpha$ sets the size of that bonus. SAC, the soft actor-critic, learns $\alpha$ during training.

    | Where this idea lives in the repository | File |
    |---|---|
    | RL lesson: exercise 4 (SAC) and its teach-back questions | [`reinforcement_learning/README.md`](../../reinforcement_learning/README.md) |
    | SAC exercise: `compute_critic_loss`, `compute_actor_loss`, `compute_alpha_loss` | [`reinforcement_learning/exercises/ex4_sac.py`](../../reinforcement_learning/exercises/ex4_sac.py) |
    | SAC settings: `gamma`, `init_alpha`, `alpha_lr`, `target_entropy` | [`reinforcement_learning/exercises/ex4_sac_config.py`](../../reinforcement_learning/exercises/ex4_sac_config.py) |
    | Train and evaluate your SAC agent | [`reinforcement_learning/scripts/train_sac.py`](../../reinforcement_learning/scripts/train_sac.py), [`eval_sac.py`](../../reinforcement_learning/scripts/eval_sac.py) |
    | Squashed Gaussian actor: the tanh log-probability correction | [`reinforcement_learning/rl/networks.py`](../../reinforcement_learning/rl/networks.py) |
    | The softmax policy and the same three grasps | [`interactive_math/rl/06_policy_gradient.py`](06_policy_gradient.py) |

    Notation: a gripper picks one of three grasps $a$: {_names[0]} (1), {_names[1]} (2) or {_names[2]} (3).
    $Q(a)$ is the value of grasp $a$, its mean reward. The entropy $\mathcal{{H}}$ uses the natural log, so its unit is the nat.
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
    ## 1. Temperature turns values into a policy

    A greedy robot takes the grasp with the largest value every time. It never learns if another grasp is better.
    So the policy should prefer good grasps, but give every grasp a chance.
    The exponential $e^{Q(a)/\alpha}$ grows with the value and is always above zero (T3).
    Divide by the sum, so that the probabilities add up to 1 (T2). This is the Boltzmann policy:

    $$\pi(a) \propto \exp\big(Q(a)/\alpha\big), \qquad \pi(a) = \frac{e^{Q(a)/\alpha}}{\sum_b e^{Q(b)/\alpha}}.$$

    A small temperature $\alpha$ makes the policy almost greedy. A large $\alpha$ makes it almost uniform.
    Every grasp keeps a probability above zero, so the robot keeps trying each grasp.
    The entropy $\mathcal{H}(\pi) = -\sum_a \pi(a) \log \pi(a)$ measures the randomness of the policy (T1).
    Since $e^{x + y} = e^x e^y$ (T3), a shift of all values cancels in the ratio.
    The formula below also adds a shift $s$ to every value.

    Sources: Haarnoja et al. (2017), arXiv:1702.08165, theorem 1. Sutton and Barto, 2nd ed., equation 2.11.
    Cover and Thomas, *Elements of Information Theory*, 2nd ed., section 2.1, for the entropy.

    Drag the colored numbers sideways. Click a number to type a value.
    The Reset button sets all numbers of a formula back to their start values.
    """)
    return


@app.cell(hide_code=True)
def _(STATE, TangleLatex, WEIGHT, mo):
    _q = grasp_values()
    # [-6, 6] lets the learner double the values (Do task 3). The largest |Q(a) - Q(b)| / alpha is 12 / 0.02 = 600
    # on the grid of the entropy plot. e^-600 is above the smallest float, so no probability becomes 0 or NaN.
    _value = {"min_value": -6, "max_value": 6, "step": 0.1, "digits": 1, "color": STATE}
    policy = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"Q &= \big(\note{n1}{\tangle{q1}},\ \note{n2}{\tangle{q2}},\ \note{n3}{\tangle{q3}}\big) \\"
                r"\pi(a) &= \frac{e^{(Q(a) + s)/\alpha}}{\sum_b e^{(Q(b) + s)/\alpha}}, \quad "
                r"s = \note{ns}{\tangle{s}}, \quad \alpha = \note{nt}{\tangle{alpha}}"
                r"\end{aligned}"
            ),
            parameters={
                "q1": {**_value, "value": float(_q[0])},
                "q2": {**_value, "value": float(_q[1])},
                "q3": {**_value, "value": float(_q[2])},
                "s": {"value": 0.0, "min_value": -3, "max_value": 3, "step": 0.1, "digits": 1, "color": STATE},
                "alpha": {"value": 0.5, "min_value": 0.05, "max_value": 10, "step": 0.05, "digits": 2, "color": WEIGHT},
            },
            notes={
                "n1": "value of the top grasp",
                "n2": "value of the side grasp",
                "n3": "value of the pinch grasp",
                "ns": "shift added to every value",
                "nt": "temperature: small is greedy, large is random",
            },
            theme="light",
        )
    )
    return (policy,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, policy):
    _v, _v0 = policy.values, policy.committed_values
    _names = list(grasp_names())
    q_now = np.array([_v["q1"], _v["q2"], _v["q3"]]) + _v["s"]
    alpha_now = _v["alpha"]
    pi_now = boltzmann(q_now, alpha_now)
    h_now = float(entropy(pi_now))
    _exponents = q_now / alpha_now
    _q0 = np.array([_v0["q1"], _v0["q2"], _v0["q3"]]) + _v0["s"]
    _pi0 = boltzmann(_q0, _v0["alpha"])
    _hmax = math.log(len(_names))
    _grid = np.geomspace(0.02, 50.0, 161)
    _curve = [{"alpha": float(_a), "h": float(_h)} for _a, _h in zip(_grid, entropy_curve(q_now, _grid))]
    _curve0 = [{"alpha": float(_a), "h": float(_h)} for _a, _h in zip(_grid, entropy_curve(_q0, _grid))]
    _bars = [{"name": _n, "p": float(_p)} for _n, _p in zip(_names, pi_now)]
    _bars0 = [{"name": _n, "p": float(_p)} for _n, _p in zip(_names, _pi0)]
    bar_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginTop: 30, marginLeft: 48, marginBottom: 42, style: { fontSize: "12px" },
            x: { domain: names, label: "grasp a →", labelOffset: 36, padding: 0.35 },
            y: { domain: [0, 1], grid: true, label: "↑ probability π(a)" },
            marks: [
                Plot.barY(bars, { x: "name", y: "p", fill: "#a23b78", fillOpacity: 0.75 }),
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
    entropy_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginTop: 30, marginLeft: 48, marginBottom: 42, style: { fontSize: "12px" },
            x: { type: "log", domain: [0.02, 50], ticks: xticks, tickFormat: (d) => d3.format("~g")(d),
                 label: "temperature α →", labelOffset: 36 },
            y: { domain: [0, 1.25], grid: true, label: "↑ entropy H(π), nats" },
            marks: [
                Plot.ruleY([hmax], { stroke: "#444444", strokeDasharray: "4,4" }),
                Plot.text([{ a: 0.022, h: hmax }], { x: "a", y: "h", text: () => "uniform policy: log 3", dy: -8,
                                                     textAnchor: "start", fill: "#444444" }),
                Plot.line(before, { x: "alpha", y: "h", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(curve, { x: "alpha", y: "h", stroke: "#b45b1b", strokeWidth: 2 }),
                Plot.dot([now], { x: "alpha", y: "h", r: 5, fill: "#a23b78", stroke: "white" }),
            ],
        })
        """,
        variables={"curve": _curve, "before": _curve0, "now": {"alpha": alpha_now, "h": h_now}, "hmax": _hmax,
                   "xticks": log_ticks(0.02, 50.0)},
        width=440,
        height=280,
    )
    mo.vstack(
        [
            policy,
            mo.hstack([bar_plot, entropy_plot], justify="start", align="end", gap=1, wrap=True),
            mo.md(
                rf"""
                $\pi = ({pi_now[0]:.3f},\ {pi_now[1]:.3f},\ {pi_now[2]:.3f})$ and $\mathcal{{H}}(\pi) = {h_now:.3f}$ nats.
                The exponents $(Q(a) + s)/\alpha$ are $({_exponents[0]:.2f},\ {_exponents[1]:.2f},\ {_exponents[2]:.2f})$.
                The uniform policy has the largest entropy, $\log 3 = {_hmax:.3f}$.
                Left: the magenta bars are the probabilities. Right: the orange curve is the entropy at each temperature.
                The magenta dot marks your $\alpha$. While you drag, gray dashes show both plots from before the drag.
                """
            ),
        ],
        gap=0.6,
    )
    return alpha_now, h_now, pi_now, q_now


@app.cell(hide_code=True)
def _(alpha_now, h_now, mo, pi_now, q_now):
    _odds = pi_now[2] / pi_now[0]
    _ratio = (q_now[2] - q_now[0]) / alpha_now
    mo.md(rf"""
    **Analogy.** A music player on weighted shuffle plays better songs more often, but it plays every song sometimes.
    Cold, it plays your favorite song almost always, and hot, it plays all songs equally often.

    **Do.** Predict first, then drag to check:

    1. Drag $\alpha$ down to 0.05. Which bars remain?
    2. Press Reset. Drag the shift $s$ up to 2. Do the bars move?
    3. Note $\pi$. Then double the three values, and double $\alpha$. Does $\pi$ change?

    **Observe.** The odds of pinch against top are $\pi(3)/\pi(1) = e^{{(Q(3) - Q(1))/\alpha}} = {tex_number(_odds)}$.
    Only the ratio $(Q(3) - Q(1))/\alpha = {_ratio:.2f}$ sets these odds. The shift $s$ cancels in the difference.
    The least likely grasp still gets the probability ${tex_number(pi_now.min(), 3)}$.
    The entropy is {100 * h_now / math.log(len(pi_now)):.0f} % of its largest value.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_policy = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_policy])
    return (check_policy,)


@app.cell(hide_code=True)
def _(check_policy, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_policy.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. The soft value: the best mix of value and entropy

    Section 1 chose the Boltzmann policy by hand. Is it the best policy in some exact sense?
    To ask this, give each policy a one-step score: its mean value plus an entropy bonus (T1).
    So $F(\pi) = \mathbb{E}_\pi[Q] + \alpha\,\mathcal{H}(\pi)$. The Boltzmann policy of section 1 has the largest $F$ of all policies. That largest $F$ is the soft value:

    $$V = \alpha \log \sum_a e^{Q(a)/\alpha} = \max_\pi \big(\mathbb{E}_\pi[Q] + \alpha\,\mathcal{H}(\pi)\big).$$

    $V$ is a soft maximum: $\max_a Q(a) \le V \le \max_a Q(a) + \alpha \log n$ for $n$ actions.
    Keep two grasps, top and side. Then one number, $p = \pi(\text{top})$, describes a whole policy.
    So the plot shows $F$ for every policy at once.

    Sources: Haarnoja et al. (2017), theorem 1. Boyd and Vandenberghe, *Convex Optimization*, sections 3.1.5 and 3.3.
    """)
    return


@app.cell(hide_code=True)
def _(STATE, TangleLatex, WEIGHT, mo):
    _q = grasp_values()
    _value = {"min_value": -3, "max_value": 3, "step": 0.1, "digits": 1, "color": STATE}
    soft_formula = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"V &= \alpha \log \sum_a e^{Q(a)/\alpha} \\"
                r"&= \max_\pi \big(\mathbb{E}_\pi[Q] + \alpha\,\mathcal{H}(\pi)\big) \\"
                r"Q_{\text{top}} &= \note{nt}{\tangle{qt}}, \quad Q_{\text{side}} = \note{ns}{\tangle{qs}}, \quad "
                r"\alpha = \note{na}{\tangle{alpha}}"
                r"\end{aligned}"
            ),
            parameters={
                "qt": {**_value, "value": float(_q[0])},
                "qs": {**_value, "value": float(_q[1])},
                "alpha": {"value": 0.5, "min_value": 0.05, "max_value": 5, "step": 0.05, "digits": 2, "color": WEIGHT},
            },
            notes={
                "nt": "value of the top grasp",
                "ns": "value of the side grasp",
                "na": "weight of the entropy bonus",
            },
            theme="light",
        )
    )
    return (soft_formula,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, soft_formula):
    _v, _v0 = soft_formula.values, soft_formula.committed_values
    q_two = np.array([_v["qt"], _v["qs"]])
    alpha_two = _v["alpha"]
    _p, _value, _f = two_grasp_curve(q_two[0], q_two[1], alpha_two)
    _p0, _, _f0 = two_grasp_curve(_v0["qt"], _v0["qs"], _v0["alpha"])
    p_star = float(boltzmann(q_two, alpha_two)[0])
    v_two = float(soft_value(q_two, alpha_two))
    _f_star = float(soft_objective(np.array([p_star, 1.0 - p_star]), q_two, alpha_two))
    _p_grid = float(_p[np.argmax(_f)])
    _rows = [{"p": float(_a), "value": float(_b), "f": float(_c)} for _a, _b, _c in zip(_p, _value, _f)]
    _before = [{"p": float(_a), "f": float(_c)} for _a, _c in zip(_p0, _f0)]
    soft_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginTop: 30, marginLeft: 52, marginRight: 56, marginBottom: 42, style: { fontSize: "12px" },
            x: { domain: [0, 1], label: "policy p = π(top) →", labelOffset: 36 },
            y: { grid: true, label: "↑ one-step objective F" },
            marks: [
                Plot.areaY(rows, { x: "p", y1: "value", y2: "f", fill: "#b45b1b", fillOpacity: 0.2 }),
                Plot.ruleY([qmax], { stroke: "#444444", strokeDasharray: "4,4" }),
                Plot.text([{ p: 1, y: qmax }], { x: "p", y: "y", text: () => "max Q", dx: 8, textAnchor: "start",
                                                 fill: "#444444" }),
                Plot.line(rows, { x: "p", y: "value", stroke: "#246bce", strokeWidth: 2 }),
                Plot.line(before, { x: "p", y: "f", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(rows, { x: "p", y: "f", stroke: "#222222", strokeWidth: 2 }),
                Plot.dot([peak], { x: "p", y: "v", r: 5, fill: "#222222" }),
                Plot.text([peak], { x: "p", y: "v", text: (d) => "V = " + d.v.toFixed(3), dy: -12, fill: "#222222",
                                    fontSize: 12 }),
            ],
        })
        """,
        variables={"rows": _rows, "before": _before, "peak": {"p": p_star, "v": v_two}, "qmax": float(q_two.max())},
        width=620,
        height=300,
    )
    mo.vstack(
        [
            soft_formula,
            soft_plot,
            mo.md(
                rf"""
                The highest point of the plotted curve lies at $p = {_p_grid:.3f}$. The Boltzmann policy gives $p^* = {p_star:.3f}$.
                Its height is $F(p^*) = {_f_star:.4f}$, and $\alpha \log \sum_a e^{{Q(a)/\alpha}} = {v_two:.4f}$: the same number.
                Blue line: the value part $\mathbb{{E}}_\pi[Q]$. Orange band: the entropy bonus $\alpha\,\mathcal{{H}}(\pi)$.
                Black curve: their sum $F(p)$, with its peak $V$. Dark gray dashes: $\max_a Q(a)$.
                While you drag, light gray dashes show $F$ from before the drag.
                """
            ),
        ],
        gap=0.6,
    )
    return alpha_two, p_star, q_two, v_two


@app.cell(hide_code=True)
def _(alpha_two, mo, p_star, q_two, v_two):
    _gap = v_two - float(q_two.max())
    _bound = alpha_two * math.log(2)
    _value = p_star * q_two[0] + (1.0 - p_star) * q_two[1]
    _bonus = alpha_two * float(entropy(np.array([p_star, 1.0 - p_star])))
    mo.md(rf"""
    **Analogy.** Decibels add like the soft value: two equal machines are only a few decibels louder than one.
    A much quieter machine adds almost nothing to the level.

    **Do.** Predict first, then drag to check:

    1. Drag $\alpha$ down to 0.05. Where does the peak go?
    2. Press Reset. Set $Q_{{\text{{top}}}}$ equal to $Q_{{\text{{side}}}}$. Where is the peak? How far does $V$ lie above $\max Q$?
    3. Drag $Q_{{\text{{side}}}}$ far below $Q_{{\text{{top}}}}$. Does the orange band still lift the peak?

    **Observe.** Here $V - \max_a Q(a) = {_gap:.4f}$, and the bound is $\alpha \log 2 = {_bound:.4f}$.
    With the values {abs(q_two[0] - q_two[1]):.1f} apart, the gap is {100 * _gap / _bound:.0f} % of the bound. Equal values reach the bound.
    At $p^*$ the policy gives up {q_two.max() - _value:.4f} of value and gains {_bonus:.4f} of entropy bonus.
    As $\alpha \to 0$, $V$ becomes $\max_a Q(a)$, the backup of ordinary Q-learning.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_soft_value = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_soft_value])
    return (check_soft_value,)


@app.cell(hide_code=True)
def _(check_soft_value, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_soft_value.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. The objective over time, and the SAC temperature

    Sections 1 and 2 looked at one decision. But a robot acts at every step $t$ of an episode.
    So the bonus must count at every step. Entropy-regularized RL maximizes the objective

    $$J = \mathbb{E}\Big[\sum_t \gamma^t \big(r_t + \alpha\,\mathcal{H}(\pi(\cdot \mid s_t))\big)\Big].$$

    Each step pays its reward and the entropy bonus of its state.
    The critic of SAC learns this sum for a fixed first action, without the bonus of that first step.
    The best $\alpha$ depends on the reward scale, because only $Q/\alpha$ counts (section 1).
    So SAC fixes a target entropy $\bar{\mathcal{H}}$, a set point, and learns $\alpha$ with the loss $L(\alpha)$ of `compute_alpha_loss`.
    Each gradient step (T4) lowers $\alpha$ when the policy is more random than $\bar{\mathcal{H}}$. It raises $\alpha$ when the policy is less random.

    In this notebook the actor is ideal. At step $k$ it plays the Boltzmann policy $\pi_k$ of the grasps at $\alpha_k$.
    The gradient of $L$ holds $\pi_k$ fixed, because `compute_alpha_loss` detaches $\log \pi$.
    The exercise uses a network actor and Adam. This notebook uses plain gradient steps with the step size $\lambda$.
    The last number of the formula, $c$, scales every reward.

    Sources: Haarnoja et al. (2018a), arXiv:1801.01290, equation 1, with the discount $\gamma$ of `ex4_sac.py`.
    Haarnoja et al. (2018b), arXiv:1812.05905, section 5 and equation 18.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, TangleLatex, WEIGHT, mo):
    rule = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"L(\alpha) &= \log\alpha \cdot \big(\mathcal{H}(\pi_k) - \bar{\mathcal{H}}\big), \quad "
                r"\bar{\mathcal{H}} = \note{nh}{\tangle{hbar}} \\"
                r"\log\alpha_{k+1} &= \log\alpha_k - \lambda \cdot \big(\mathcal{H}(\pi_k) - \bar{\mathcal{H}}\big) \\"
                r"\lambda &= \note{nl}{\tangle{lr}}, \quad \alpha_0 = \note{na}{\tangle{a0}}, \quad "
                r"r \leftarrow \note{nc}{\tangle{scale}} \cdot r"
                r"\end{aligned}"
            ),
            parameters={
                # The target entropy is a set point of the rule, a constant like a threshold: the model color.
                "hbar": {"value": 0.6, "min_value": 0.05, "max_value": 1.05, "step": 0.05, "digits": 2, "color": MODEL},
                "lr": {"value": 0.5, "min_value": 0.05, "max_value": 5.0, "step": 0.05, "digits": 2, "color": WEIGHT},
                # 1 pixel for each step of 0.01: a drag from 0.01 to 5 is 499 pixels long (Do task 1).
                "a0": {"value": exercise_settings()["init_alpha"], "min_value": 0.01, "max_value": 5.0, "step": 0.01,
                       "digits": 2, "pixels_per_step": 1, "color": WEIGHT},
                "scale": {"value": 1.0, "min_value": 0.1, "max_value": 10.0, "step": 0.1, "digits": 1, "color": DATA},
            },
            notes={
                "nh": "set point: the entropy you want",
                "nl": "step size of the rule",
                "na": "start value: init_alpha",
                "nc": "reward scale c",
            },
            theme="light",
        )
    )
    return (rule,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, rule):
    _v, _v0 = rule.values, rule.committed_values
    run_steps, _tol = 30, 0.01
    q_scaled = _v["scale"] * grasp_values()
    alpha_star = temperature_for_entropy(q_scaled, _v["hbar"])
    run_alphas, run_entropies = temperature_run(q_scaled, _v["hbar"], _v["lr"], _v["a0"], run_steps)
    _before, _ = temperature_run(_v0["scale"] * grasp_values(), _v0["hbar"], _v0["lr"], _v0["a0"], run_steps)
    slope = entropy_slope(q_scaled, alpha_star)
    _settle = settle_steps(run_alphas, alpha_star, _tol)
    _all = np.concatenate([run_alphas, _before, [alpha_star]])
    _ydom = [float(_all.min() / 1.6), float(_all.max() * 1.6)]
    _xdom = [float(min(1e-3, run_alphas.min() / 2)), float(max(1e2, run_alphas.max() * 2))]
    _grid = np.geomspace(_xdom[0], _xdom[1], 181)
    _curve = [{"alpha": float(_a), "h": float(_h)} for _a, _h in zip(_grid, entropy_curve(q_scaled, _grid))]
    _run = [{"k": _k, "alpha": float(_a), "h": float(_h)} for _k, (_a, _h) in enumerate(zip(run_alphas, run_entropies))]
    _run0 = [{"k": _k, "alpha": float(_a)} for _k, _a in enumerate(_before)]
    run_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginTop: 30, marginLeft: 56, marginRight: 34, marginBottom: 42, style: { fontSize: "12px" },
            x: { domain: [0, steps], label: "update step k →", labelOffset: 36 },
            y: { type: "log", domain: ydom, ticks: yticks, tickFormat: (d) => d3.format("~g")(d), grid: true,
                 label: "↑ temperature αₖ" },
            marks: [
                Plot.ruleY([astar], { stroke: "#444444", strokeDasharray: "4,4" }),
                Plot.text([{ k: steps, a: astar }], { x: "k", y: "a", text: () => "α*", dx: 8, textAnchor: "start",
                                                      fill: "#444444" }),
                Plot.line(before, { x: "k", y: "alpha", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(run, { x: "k", y: "alpha", stroke: "#a23b78", strokeWidth: 2 }),
                Plot.dot(run, { x: "k", y: "alpha", fill: "#a23b78", r: 2.5 }),
            ],
        })
        """,
        variables={"run": _run, "before": _run0, "astar": alpha_star, "steps": run_steps, "ydom": _ydom,
                   "yticks": log_ticks(*_ydom)},
        width=440,
        height=280,
    )
    curve_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginTop: 30, marginLeft: 48, marginBottom: 42, style: { fontSize: "12px" },
            x: { type: "log", domain: xdom, ticks: xticks, tickFormat: (d) => d3.format("~g")(d),
                 label: "temperature α →", labelOffset: 36 },
            y: { domain: [0, 1.25], grid: true, label: "↑ entropy H(π), nats" },
            marks: [
                Plot.ruleY([hbar], { stroke: "#6f5cbd", strokeDasharray: "6,4", strokeWidth: 1.5 }),
                Plot.text([{ a: xdom[0], h: hbar }], { x: "a", y: "h", text: () => "set point H̄", dy: -8,
                                                       textAnchor: "start", fill: "#6f5cbd" }),
                Plot.line(curve, { x: "alpha", y: "h", stroke: "#b45b1b", strokeWidth: 2 }),
                Plot.dot(run, { x: "alpha", y: "h", fill: "#a23b78", r: 3 }),
                Plot.dot([{ alpha: astar, h: hbar }], { x: "alpha", y: "h", r: 5, fill: "#222222" }),
            ],
        })
        """,
        variables={"curve": _curve, "run": _run, "astar": alpha_star, "hbar": _v["hbar"], "xdom": _xdom,
                   "xticks": log_ticks(*_xdom)},
        width=440,
        height=280,
    )
    if _settle <= run_steps:
        _settle_text = rf"It stays within {_tol * 100:.0f} % of $\alpha^*$ from step {_settle} on."
    else:
        _settle_text = rf"It does not settle within {run_steps} steps."
    mo.vstack(
        [
            rule,
            mo.hstack([run_plot, curve_plot], justify="start", align="end", gap=1, wrap=True),
            mo.md(
                rf"""
                The run starts at $\alpha_0 = {_v["a0"]:.2f}$ with $\mathcal{{H}}(\pi_0) = {run_entropies[0]:.3f}$. {_settle_text}
                After {run_steps} steps, $\alpha_{{{run_steps}}} = {run_alphas[-1]:.4f}$.
                The fixed point is $\alpha^* = {alpha_star:.4f}$, where $\mathcal{{H}}(\pi_{{\alpha^*}}) = \bar{{\mathcal{{H}}}} = {_v["hbar"]:.2f}$.
                Left: the magenta run of $\alpha_k$, with $\alpha^*$ as dark gray dashes. Right: the orange curve is $\mathcal{{H}}(\pi_\alpha)$.
                The purple dashes mark the set point $\bar{{\mathcal{{H}}}}$. Magenta dots mark the run, and the black dot marks $\alpha^*$.
                While you drag, light gray dashes show the run from before the drag.
                """
            ),
        ],
        gap=0.6,
    )
    return alpha_star, q_scaled, run_steps, slope


@app.cell(hide_code=True)
def _(alpha_star, mo, q_scaled, rule, run_steps, slope):
    _v = rule.values
    _gamma = exercise_settings()["gamma"]
    _pi = boltzmann(q_scaled, alpha_star)
    _reward = float(_pi @ q_scaled)
    _bonus = alpha_star * float(entropy(_pi))
    _v_star = float(soft_value(q_scaled, alpha_star))
    _j = soft_return(q_scaled, alpha_star, _gamma)
    mo.md(rf"""
    **Analogy.** Cruise control presses the pedal harder when the car is slower than the set speed.
    SAC raises $\alpha$, its pedal, when the entropy is below the set point $\bar{{\mathcal{{H}}}}$.

    **Do.** Predict first, then drag to check:

    1. Drag $\alpha_0$ down to 0.01. Then drag it up to 5, and hold the mouse button. Do both runs reach the same $\alpha^*$?
    2. Set the reward scale to 10. Predict the new $\alpha^*$ before you look.
    3. Raise $\lambda$ slowly. At which $\lambda$ do the steps start to zigzag?

    **Observe.** The ratio $\alpha^*/c = {alpha_star / _v["scale"]:.4f}$ stays the same for every reward scale $c$. The rule follows the scale.
    Near $\alpha^*$, each step multiplies the error of $\log\alpha$ by $1 - \lambda H' = {1 - _v["lr"] * slope:.3f}$, with $H' = {slope:.3f}$.
    Near $\alpha^*$, the steps zigzag for $\lambda > 1/H' = {1 / slope:.2f}$. Just above that value, the zigzag is too small to see.
    Near $\alpha^*$, the steps never settle for $\lambda > 2/H' = {2 / slope:.2f}$.
    Close to $2/H'$, a run needs more than {run_steps} steps to settle.
    At $\alpha^*$, one step of $J$ pays the reward {_reward:.3f} and the bonus {_bonus:.3f}.
    Their sum is $V = {_v_star:.3f}$, the soft value of section 2 for the three grasps at $\alpha^*$.
    With $\gamma = {_gamma}$ of the exercise, $J = V/(1-\gamma) = {_j:.1f}$.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_temperature = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_temperature])
    return (check_temperature,)


@app.cell(hide_code=True)
def _(check_temperature, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_temperature.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    _settings = exercise_settings()
    _target = default_target_entropy(_settings["act_dim"])
    _per_joint = _target / _settings["act_dim"]
    _sigma = gaussian_sigma_for_entropy(_per_joint)
    _mu_mid, _mu_edge = 1.0, 2.0
    _h_center = squashed_gaussian_entropy(0.0, _sigma)
    _h_edge = squashed_gaussian_entropy(_mu_edge, _sigma)
    _need_center = squashed_sigma_for_entropy(0.0, _per_joint)
    _need_mid = squashed_sigma_for_entropy(_mu_mid, _per_joint)
    _peak, _peak_sigma = squashed_entropy_peak(_mu_edge)
    _case = teach_back_case()
    _moving_slope = math.log(_case["alpha1"]) * entropy_slope(grasp_values(), _case["alpha1"])
    mo.accordion(
        {
            "Derivation: the Boltzmann policy maximizes F": mo.md(r"""
            Why maximize $F$? Section 2 claims that the Boltzmann policy is the best mix of value and entropy.
            The probabilities must add up to 1 (T2), so this is a maximum under a constraint.
            Maximize $F(\pi) = \sum_a \pi(a)\,Q(a) - \alpha \sum_a \pi(a) \log \pi(a)$ under the constraint $\sum_a \pi(a) = 1$.
            Why a multiplier? It puts the constraint into the function. Add $\nu$ times the constraint, then set the derivative in $\pi(a)$ to zero:

            $$Q(a) - \alpha\,\big(\log \pi(a) + 1\big) + \nu = 0 \quad\Longrightarrow\quad \pi(a) = e^{Q(a)/\alpha}\, e^{\nu/\alpha - 1}.$$

            The last factor is the same for each $a$, so $\pi(a) \propto e^{Q(a)/\alpha}$. The sum $Z = \sum_b e^{Q(b)/\alpha}$ normalizes it.
            $F$ is strictly concave, because $-\pi \log \pi$ is. So this point is the only maximum.
            Insert $\alpha \log \pi(a) = Q(a) - \alpha \log Z$ into $F$:

            $$F(\pi) = \sum_a \pi(a)\,Q(a) - \sum_a \pi(a)\,\big(Q(a) - \alpha \log Z\big) = \alpha \log Z = V.$$

            The tests `test_boltzmann_maximizes_value_plus_entropy` and `test_two_grasp_peak_is_the_soft_value` search fine grids of policies.
            """),
            "Derivation: V is a soft maximum, and its slope is the policy": mo.md(r"""
            Why bound $V$? Section 2 calls $V$ a soft maximum. The bounds say how close it stays to $\max_a Q(a)$.
            The largest term bounds the sum from both sides: $e^{\max Q/\alpha} \le \sum_a e^{Q(a)/\alpha} \le n\,e^{\max Q/\alpha}$.
            Take $\alpha \log$ of all three parts: $\max_a Q(a) \le V \le \max_a Q(a) + \alpha \log n$.
            For $\alpha \to 0$, the soft value becomes the hard maximum. The slope of $V$ in one value is the policy:

            $$\frac{\partial V}{\partial Q(a)} = \alpha \cdot \frac{e^{Q(a)/\alpha} / \alpha}{\sum_b e^{Q(b)/\alpha}} = \pi(a).$$

            So a small rise of $Q(a)$ lifts $V$ by $\pi(a)$ times the rise.
            Tests: `test_soft_value_gradient_is_the_policy` and `test_soft_value_lies_between_the_max_and_the_max_plus_alpha_log_n`.
            """),
            "Derivation: the soft target of the SAC critic": mo.md(r"""
            Why look at single samples? The SAC critic never sees $V$ itself. It sees one sampled action in each state.
            The soft value of a policy $\pi$ in the state $s'$ is $\mathbb{E}_{a' \sim \pi}\big[Q(s', a') - \alpha \log \pi(a' \mid s')\big] = F(\pi)$.
            `compute_critic_loss` estimates it with one sampled action $a'$: `q_next - self.alpha * next_logp`.
            At the Boltzmann policy, $\alpha \log \pi(a') = Q(a') - V$. So every sample gives the same number:

            $$Q(a') - \alpha \log \pi(a') = Q(a') - \big(Q(a') - V\big) = V.$$

            For any other policy, the mean $F(\pi)$ lies below $V$. If every $\pi(a) > 0$, the samples also spread.
            Equal samples on every grasp would force $\pi(a) \propto e^{Q(a)/\alpha}$, the Boltzmann policy.
            A greedy policy has no spread: each sample is the value of its one grasp. Its mean still lies below $V$.
            The test `test_every_soft_target_sample_equals_v_at_the_boltzmann_policy` checks the Boltzmann and the greedy policy exactly.
            For a third policy, it checks the mean and the spread of the samples by Monte Carlo.
            """),
            "Derivation: the temperature rule and its speed": mo.md(rf"""
            Why a loss for $\alpha$? SAC changes $\alpha$ by gradient steps (T4), so it needs a loss whose slope is the entropy gap.
            `compute_alpha_loss` minimizes $L = -\log\alpha \cdot \frac{{1}}{{N}} \sum_i \big(\log \pi(a_i \mid s_i) + \bar{{\mathcal{{H}}}}\big)$.
            Its slope in $\log\alpha$ is $-\frac{{1}}{{N}} \sum_i \big(\log \pi(a_i \mid s_i) + \bar{{\mathcal{{H}}}}\big)$, a Monte Carlo estimate of $\mathcal{{H}}(\pi) - \bar{{\mathcal{{H}}}}$.
            A gradient step with the step size $\lambda$ gives the rule of section 3.
            Equation 18 of Haarnoja et al. (2018b) writes $\alpha$ where the code writes $\log\alpha$.
            The slope then gets the factor $\alpha > 0$: same sign, same fixed point.

            Why is the fixed point unique? The rule stops where $\mathcal{{H}}(\pi_{{\alpha^*}}) = \bar{{\mathcal{{H}}}}$. Write $\beta = 1/\alpha$, so $\mathcal{{H}} = -\beta\,\mathbb{{E}}_\pi[Q] + \log Z$.
            The derivative is $d\mathcal{{H}}/d\beta = -\beta \operatorname{{Var}}_\pi[Q]$, and so

            $$H' = \frac{{d\mathcal{{H}}}}{{d \log\alpha}} = \frac{{\operatorname{{Var}}_\pi[Q]}}{{\alpha^2}} > 0.$$

            So $\mathcal{{H}}$ grows with $\alpha$, and the fixed point is unique. Write $e_k = \log\alpha_k - \log\alpha^*$.
            Near the fixed point, $e_{{k+1}} \approx (1 - \lambda H')\,e_k$. The error shrinks for $0 < \lambda H' < 2$.
            It changes its sign at each step for $\lambda H' > 1$.

            Why does the detach matter? The slope above treats $\log \pi$ as a constant: the code detaches `logp_new + self.target_entropy`.
            So the rule finds the root of $\mathcal{{H}}(\pi_\alpha) = \bar{{\mathcal{{H}}}}$.
            It does not minimize $g(\alpha) = \log\alpha\,\big(\mathcal{{H}}(\pi_\alpha) - \bar{{\mathcal{{H}}}}\big)$, in which the policy moves with $\alpha$.
            At $\alpha^*$, the product rule gives $g$ the slope $\log\alpha^* \cdot H'$ in $\log\alpha$.
            For the three grasps and $\bar{{\mathcal{{H}}}} = {_case["target"]}$, $\alpha^* = {_case["alpha1"]:.3f}$ and this slope is ${_moving_slope:.3f}$, not 0.
            Tests: `test_alpha_loss_gradient_is_the_entropy_gap`, `test_entropy_slope_matches_a_finite_difference`,
            `test_error_ratio_matches_the_linearization`, `test_step_size_above_two_over_the_slope_does_not_settle`
            and `test_alpha_star_is_no_minimum_of_the_loss_with_a_moving_policy`.
            """),
            "Derivation: J of the repeated grasp, and the soft Bellman backup": mo.md(r"""
            Why a task with one state? Then $J$ has a closed form to check against.
            The repeated grasp has one state. So each step adds the same mean term $F(\pi)$. The geometric series gives

            $$J = \sum_t \gamma^t F(\pi) = \frac{F(\pi)}{1-\gamma}, \qquad \max_\pi J = \frac{V}{1-\gamma}.$$

            The soft Bellman backup $V \leftarrow \alpha \log \sum_a e^{(Q(a) + \gamma V)/\alpha}$ reaches the same number.
            The shift by $\gamma V$ leaves the policy alone, as the shift $s$ of section 1 does. It adds $\gamma V$ to the soft value.
            The critic target of `compute_critic_loss` is one sample of $Q(a) + \gamma V$, the term inside this backup.
            Source: Haarnoja et al. (2017), theorem 3, equations 8 and 9.
            Tests: `test_soft_return_matches_monte_carlo` plays noisy episodes and samples the bonus $-\alpha \log \pi(a_t)$.
            `test_soft_value_iteration_reaches_the_closed_form` runs the backup.
            """),
            "Derivation: the target entropy of the exercise": mo.md(rf"""
            Why a continuous action? The exercise sets its target in nats for six joints, not for three grasps.
            A continuous action has a differential entropy. A Gaussian $\mathcal{{N}}(\mu, \sigma^2)$ has $\mathcal{{H}} = \tfrac12 \log(2\pi e\,\sigma^2)$.
            This entropy is negative for $\sigma < 1/\sqrt{{2\pi e}} = {gaussian_sigma_for_entropy(0.0):.3f}$.
            `SACAgent` sets $\bar{{\mathcal{{H}}}} = -\dim(a) = {_target:.0f}$ when `target_entropy` is `None`.
            The SO-100 action has {_settings["act_dim"]} joints, so the target is ${_per_joint:.0f}$ nat for each joint on average.
            A Gaussian with this entropy has $\sigma = {_sigma:.3f}$.

            The actor squashes its Gaussian sample $u$ with tanh into $(-1, 1)$. The change of variables gives

            $$\mathcal{{H}}(\tanh u) = \mathcal{{H}}(u) + \mathbb{{E}}\big[\log\big(1 - \tanh^2 u\big)\big].$$

            Each log term is negative, so the squash lowers the entropy.
            At $\sigma = {_sigma:.3f}$ and $\mu = 0$, the squashed entropy is ${_h_center:.3f}$ nats.
            Near a joint limit, at $\mu = {_mu_edge:.0f}$ with $\tanh \mu = {math.tanh(_mu_edge):.3f}$, it drops to ${_h_edge:.3f}$ nats.

            If all joints share one $\sigma$, the actor needs at least $\sigma = {_sigma:.3f}$ to reach the target.
            This Gaussian bound ignores the squash, and the squash raises it.
            At $\mu = 0$, one joint needs at least $\sigma = {_need_center:.4f}$ for ${_per_joint:.0f}$ nat.
            At $\mu = {_mu_mid:.0f}$, it needs at least $\sigma = {_need_mid:.3f}$.
            At $\mu = {_mu_edge:.0f}$, no $\sigma$ reaches ${_per_joint:.0f}$ nat. The largest squashed entropy there is ${_peak:.3f}$ nats, at $\sigma = {_peak_sigma:.2f}$.
            A larger $\sigma$ pushes more samples into the flat ends of tanh, so the entropy drops again.
            Then the other joints must carry more entropy, or $\alpha$ keeps rising.

            Sources: Cover and Thomas, *Elements of Information Theory*, 2nd ed., example 8.1.2, for the Gaussian.
            Haarnoja et al. (2018a), appendix C, equation 21, for the squash.
            `SquashedGaussianActor.act` in `reinforcement_learning/rl/networks.py` subtracts `torch.log(1.0 - action.pow(2) + 1e-6)`.
            That is the same log term. The `1e-6` keeps the log finite when tanh rounds to $\pm 1$.
            Teach-back question 2 of exercise 4 asks why this correction is necessary.
            Tests: `test_gaussian_entropy_matches_a_grid_integral`, `test_squashed_entropy_matches_a_grid_integral`
            and `test_squashed_target_needs_more_sigma_and_fails_near_a_joint_limit`.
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

            **Teach back.** In your SAC run, the policy entropy stays below the target $\bar{{\mathcal{{H}}}}$ for many updates.
            What does $\alpha$ do, and why? Then a colleague multiplies every reward by {_case["scale"]}.
            Which $\alpha^*$ does the rule find now? Answer aloud before you open the answer.
            """),
            mo.accordion(
                {
                    "Answer": mo.md(rf"""
                    $\alpha$ rises. With the plain rule, each step adds $\lambda\,(\bar{{\mathcal{{H}}}} - \mathcal{{H}}) > 0$ to $\log\alpha$.
                    The exercise uses Adam. Its steps have the same sign, because the gap keeps its sign, but another size.
                    A larger $\alpha$ makes randomness worth more, so the policy spreads out until $\mathcal{{H}} = \bar{{\mathcal{{H}}}}$.
                    Only $Q/\alpha$ sets the policy. So rewards {_case["scale"]} times larger need an $\alpha^*$ {_case["scale"]} times larger.
                    For the three grasps and $\bar{{\mathcal{{H}}}} = {_case["target"]}$, $\alpha^*$ moves from {_case["alpha1"]:.3f} to {_case["alpha_scaled"]:.3f}.
                    The rule finds the new $\alpha^*$ with no new hand setting.
                    """)
                }
            ),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread section 3 and the derivation of the temperature rule.
            Then read section 5 of Haarnoja et al. (2018b) and `compute_alpha_loss` in
            [`reinforcement_learning/exercises/ex4_sac.py`](../../reinforcement_learning/exercises/ex4_sac.py).
            Teach-back question 3 of exercise 4 in the [RL README](../../reinforcement_learning/README.md) asks the first half of this question.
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
