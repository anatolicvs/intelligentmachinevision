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
    """Fixed numbers of the demos. Sections 1 and 2: the grasp log. Section 3: the TD3+BC example."""
    return {
        "best_angle": 1.0,  # true values Q(a) = 1 - ((a - best_angle) / value_width)^2
        "value_width": 4.0,
        "seed": 255,  # the one logged dataset of sections 1 and 2: a typical log (test_demo_log_is_typical)
        "rare_count": 5,  # an angle with fewer logged grasps than this counts as rare
        "mc_draws": 20_000,  # Monte Carlo logs of the live check in section 1
        "sweep_points": 40,  # CQL weights of the sweep plot in section 2, log-spaced, plus alpha = 0
        "sweep_min": 0.001,
        "sweep_max": 3.0,
        "td3_q_best": 3.0,  # section 3: true value Q0(pi) = td3_q_best - (pi - td3_best_action)^2
        "td3_best_action": 1.0,
        "td3_logged_action": 0.0,  # the one logged action a at the state s
        "td3_paper_alpha": 2.5,  # Fujimoto and Gu (2021) use alpha = 2.5 across their D4RL benchmark tasks
        "td3_alpha_max": 20.0,  # right end of the alpha axis in section 3
    }


@app.function
def grasp_angles():
    """The nine grasp angles a = -4 ... 4 of the example."""
    return np.arange(-4, 5)


@app.function
def true_values():
    """True value of each grasp angle: Q(a) = 1 - ((a - a_best) / width)^2. The best angle has value 1."""
    s = demo_settings()
    return 1.0 - ((grasp_angles() - s["best_angle"]) / s["value_width"]) ** 2


@app.function
def operator_habit(w):
    """Habit of the operator: rho(a) proportional to exp(-a^2 / (2 w^2)), normalized to sum 1."""
    a = grasp_angles().astype(float)
    x = np.exp(-a * a / (2.0 * w * w))
    return x / x.sum()


@app.function
def logged_counts(n_total, w):
    """Logged grasps of each angle: n_a = max(1, round(N rho(a))). Each angle appears at least once."""
    return np.maximum(1, np.rint(n_total * operator_habit(w))).astype(int)


@app.function
def data_shares(counts):
    """Behavior policy beta(a) = n_a / sum_b n_b: the share of each angle in the log, the data distribution of CQL."""
    counts = np.asarray(counts, dtype=float)
    return counts / counts.sum()


@app.function
def standard_errors(sigma, counts):
    """Standard error of the mean of n_a returns, each with noise sigma: sigma / sqrt(n_a)."""
    return sigma / np.sqrt(np.asarray(counts, dtype=float))


@app.function
def seeded_estimates(sigma, counts, seed):
    """One logged dataset: the mean return of each angle. Qhat(a) = Q(a) + SE(a) z_a with seeded z_a ~ N(0, 1).

    The mean of n_a returns N(Q(a), sigma^2) has the law N(Q(a), sigma^2 / n_a), so this is exact in law.
    Fixed z_a make the estimates move smoothly when sigma or N changes.
    """
    z = np.random.default_rng(seed).standard_normal(grasp_angles().size)
    return true_values() + standard_errors(sigma, counts) * z


@app.function
def data_average_error(sigma, counts, seed):
    """Error of the data average of one log, E_beta[Qhat - Q], in standard errors sigma / sqrt(sum_a n_a).

    E_beta[Qhat - Q] = (sigma / n) sum_a sqrt(n_a) z_a with n = sum_a n_a, so its standard error is sigma / sqrt(n).
    """
    counts = np.asarray(counts, dtype=float)
    err = float(data_shares(counts) @ (seeded_estimates(sigma, counts, seed) - true_values()))
    return err / (sigma / math.sqrt(counts.sum()))


@app.function
def fmt(x, sign=False):
    """x with 3 decimals for the text. A value that rounds to zero prints as 0.000, never as -0.000."""
    v = round(float(x), 3) + 0.0
    return f"{v:+.3f}" if sign else f"{v:.3f}"


@app.function
def round_consistently(base, rows):
    """Numbers with 3 decimals for the text that add up exactly, as in "1.019 - 0.066 = 0.953".

    Each printed number is a row of integer weights times the base numbers. Every base number is rounded down or up
    to whole thousandths. The choice keeps the largest distance between a printed number and its exact value
    smallest, then the total distance. test_round_consistently checks the sums and a distance below 0.001.
    """
    base = 1000.0 * np.asarray(base, dtype=float)
    rows = np.asarray(rows, dtype=float)
    exact = rows @ base
    best_key, best = None, None
    for k in range(2**base.size):
        pick = np.array([math.ceil(v) if (k >> i) & 1 else math.floor(v) for i, v in enumerate(base)], dtype=float)
        dev = np.abs(rows @ pick - exact)
        key = (round(float(dev.max()), 9), round(float(dev.sum()), 9))
        if best_key is None or key < best_key:
            best_key, best = key, pick
    return [float(x) / 1000.0 + 0.0 for x in rows @ best]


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
def greedy_pick_stats(means, ses):
    """Exact statistics of the greedy pick argmax_a Qhat(a), with independent Qhat(a) ~ N(Q(a), SE(a)^2).

    p(a) = int phi_a(x) prod_(b != a) Phi_b(x) dx is the chance that angle a wins.
    believed = E[max_a Qhat(a)] = int x sum_a phi_a(x) prod_(b != a) Phi_b(x) dx: the value the policy believes in.
    true = E[Q(pick)] = sum_a p(a) Q(a): the value the policy gets.
    The grid joins 401 points within 8 SE of each mean, so it resolves each density at its own scale.
    """
    means = np.asarray(means, dtype=float)
    ses = np.asarray(ses, dtype=float)
    z = np.linspace(-8.0, 8.0, 401)
    x = np.unique(np.concatenate([m + s * z for m, s in zip(means, ses)]))
    u = (x[None, :] - means[:, None]) / ses[:, None]
    cdf, pdf = normal_cdf(u), normal_pdf(u) / ses[:, None]
    wins = np.array([pdf[a] * np.prod(np.delete(cdf, a, axis=0), axis=0) for a in range(means.size)])
    p = trapezoid(wins, x)
    return {"p": p, "believed": float(trapezoid(x * wins.sum(axis=0), x)), "true": float(p @ means)}


@app.function
def monte_carlo_greedy(means, ses, n, seed):
    """Seeded Monte Carlo of the greedy pick over n logs: pick shares, mean believed value, mean true value."""
    rng = np.random.default_rng(seed)
    means = np.asarray(means, dtype=float)
    q = means + np.asarray(ses, dtype=float) * rng.standard_normal((n, means.size))
    pick = q.argmax(axis=1)
    return {"p": np.bincount(pick, minlength=means.size) / n, "believed": float(q.max(axis=1).mean()),
            "true": float(means[pick].mean())}


@app.function
def softmax(q, tau):
    """Soft-greedy policy: pi(a) proportional to exp(Q(a) / tau)."""
    z = np.asarray(q, dtype=float) / tau
    e = np.exp(z - z.max())
    return e / e.sum()


@app.function
def soft_value(q, tau):
    """Soft maximum tau log sum_a exp(Q(a) / tau), as in notebook 09. Its gradient is softmax(Q, tau)."""
    z = np.asarray(q, dtype=float) / tau
    m = z.max()
    return tau * (m + math.log(np.exp(z - m).sum()))


@app.function
def cql_objective(q, q_hat, beta, alpha, tau, push_up=True):
    """CQL(H) loss of one state with a learned table q = Q_theta and a temperature tau (tau = 1: Kumar et al. 2020, eq. 4).

    L(Q_theta) = alpha (tau log sum_a exp(Q_theta(a) / tau) - E_beta[Q_theta]) + 1/2 E_beta[(Q_theta - Qhat)^2].
    push_up=False drops the term -E_beta[Q_theta]: the structure of variant v1 of project_qvalues_cql in algorithms.py.
    That code scales alpha differently: per state, this alpha is cql_alpha / 2 (v1) or cql_alpha S A / 2 (v2).
    """
    q = np.asarray(q, dtype=float)
    up = float(beta @ q) if push_up else 0.0
    return alpha * (soft_value(q, tau) - up) + 0.5 * float(np.sum(beta * (q - q_hat) ** 2))


@app.function
def cql_solution(q_hat, beta, alpha, tau, push_up=True, start=None):
    """Minimizer of cql_objective: Newton's method with backtracking. The loss is strictly convex for beta > 0.

    At the minimum, Q_theta(a) = Qhat(a) - alpha (pi(a) / beta(a) - 1) with pi = softmax(Q_theta, tau) (v2),
    or Q_theta(a) = Qhat(a) - alpha pi(a) / beta(a) (v1). start is an optional first guess, for example the
    solution at a nearby alpha; damped Newton converges from any start on a strictly convex loss.
    """
    q_hat = np.asarray(q_hat, dtype=float)
    beta = np.asarray(beta, dtype=float)
    up = beta if push_up else 0.0
    q = q_hat.copy() if start is None else np.array(start, dtype=float)
    f = cql_objective(q, q_hat, beta, alpha, tau, push_up)
    for _ in range(80):
        p = softmax(q, tau)
        g = alpha * (p - up) + beta * (q - q_hat)
        if np.max(np.abs(g)) < 1e-12:
            break
        hessian = np.diag(beta + alpha / tau * p) - (alpha / tau) * np.outer(p, p)
        step = np.linalg.solve(hessian, g)
        t = 1.0
        while True:
            q_new = q - t * step
            f_new = cql_objective(q_new, q_hat, beta, alpha, tau, push_up)
            if f_new <= f - 1e-4 * t * float(g @ step) + 1e-15 * (1.0 + abs(f)) or t < 1e-6:
                break
            t *= 0.5
        q, f = q_new, f_new
        if np.max(np.abs(t * step)) < 1e-14:
            break
    return q


@app.function
def cql_shift(pi, beta, alpha, push_up=True):
    """How far CQL lowers each Q_theta(a) below Qhat(a) for a fixed policy pi: alpha (pi / beta - 1) (v2), or alpha pi / beta (v1)."""
    ratio = np.asarray(pi, dtype=float) / np.asarray(beta, dtype=float)
    return alpha * (ratio - 1.0) if push_up else alpha * ratio


@app.function
def cql_divergence(pi, beta):
    """D_CQL(pi, beta) = sum_a pi(a) (pi(a) / beta(a) - 1) = sum_a (pi(a) - beta(a))^2 / beta(a) >= 0."""
    pi, beta = np.asarray(pi, dtype=float), np.asarray(beta, dtype=float)
    return float(np.sum(pi * (pi / beta - 1.0)))


@app.function
def cql_sweep(q_hat, beta, tau, q_true):
    """Believed value E_pi[Q_theta] and true value E_pi[Q] of the CQL policy, for alpha = 0 and log-spaced alphas."""
    s = demo_settings()
    alphas = np.concatenate([[0.0], np.geomspace(s["sweep_min"], s["sweep_max"], s["sweep_points"])])
    believed, true = [], []
    q = np.asarray(q_hat, dtype=float)
    for alpha in alphas:
        q = cql_solution(q_hat, beta, alpha, tau, start=q)  # warm start from the previous alpha
        pi = softmax(q, tau)
        believed.append(float(pi @ q))
        true.append(float(pi @ q_true))
    return alphas, np.array(believed), np.array(true)


@app.function
def td3_true_value(pi):
    """True value of the action pi in reward units: Q0(pi) = q_best - (pi - a_best)^2."""
    s = demo_settings()
    return s["td3_q_best"] - (np.asarray(pi, dtype=float) - s["td3_best_action"]) ** 2


@app.function
def td3_critic(pi, b):
    """Critic in reward units: exact at the logged action a, too high by b (pi - a)^2 away from it."""
    a = demo_settings()["td3_logged_action"]
    return td3_true_value(pi) + b * (np.asarray(pi, dtype=float) - a) ** 2


@app.function
def td3_lambda(alpha, c):
    """lambda = alpha / mean |Qhat(s_i, a_i)| over the logged pairs. Here one pair (s, a): |c Q0(a)|."""
    return alpha / abs(c * float(td3_true_value(demo_settings()["td3_logged_action"])))


@app.function
def td3_objective(pi, alpha, b, c):
    """TD3+BC actor objective lambda Qhat(s, pi) - (pi - a)^2, with the critic Qhat = c (Q0 + b (pi - a)^2)."""
    a = demo_settings()["td3_logged_action"]
    return td3_lambda(alpha, c) * c * td3_critic(pi, b) - (np.asarray(pi, dtype=float) - a) ** 2


@app.function
def td3_action(alpha, b, c):
    """argmax of td3_objective. With kappa = lambda c = alpha / |Q0(a)|:

    pi(s) = (kappa a_best + (1 - kappa b) a) / (1 + kappa (1 - b)). The objective is concave for b < 1.
    The reward scale c cancels. alpha may be an array.
    """
    s = demo_settings()
    a, a_best = s["td3_logged_action"], s["td3_best_action"]
    kappa = td3_lambda(np.asarray(alpha, dtype=float), c) * c
    return (kappa * a_best + (1.0 - kappa * b) * a) / (1.0 + kappa * (1.0 - b))


@app.function
def td3_best_alpha(b):
    """The alpha at which the cloning term cancels the optimism: kappa b = 1, so alpha = |Q0(a)| / b. inf for b = 0."""
    q_logged = abs(float(td3_true_value(demo_settings()["td3_logged_action"])))
    return math.inf if b <= 0.0 else q_logged / b


@app.function
def teach_back_case():
    """The question of section 4: an edge angle and a middle angle, their shares in the log and in the policy."""
    alpha = 0.5
    rare_beta, rare_pi = 0.02, 0.4
    common_beta, common_pi = 0.5, 0.1
    shift = cql_shift(np.array([rare_pi, common_pi]), np.array([rare_beta, common_beta]), alpha)
    return {"alpha": alpha, "rare_beta": rare_beta, "rare_pi": rare_pi, "common_beta": common_beta,
            "common_pi": common_pi, "rare_drop": float(shift[0]), "common_gain": float(-shift[1]),
            "rare_ratio": rare_pi / rare_beta}


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    paper_alpha = demo_settings()["td3_paper_alpha"]
    return [
        ("A value table learned from a fixed log favors one action. Why does it overrate that action?",
         "The greedy pick is the argmax of noisy estimates, so it favors lucky errors. "
         "Rarely logged actions have the largest errors, and no new data corrects them."),
        ("Write the CQL term and say what each part does.",
         "alpha ($E_{\\pi}$[$Q_{\\theta}$] - $E_{D}$[$Q_{\\theta}$]), with $Q_{\\theta}$ the learned value. "
         "The first part pushes $Q_{\\theta}$ down at the actions of the policy. "
         "The second part pushes $Q_{\\theta}$ up at the logged actions."),
        ("One state, a table, a fixed policy pi: where does the CQL loss put the learned value $Q_{\\theta}$(a)?",
         "$Q_{\\theta}$(a) = Qhat(a) - alpha (pi(a) / beta(a) - 1). The data average of $Q_{\\theta}$ stays. "
         "The value of pi drops by alpha $\\sum_{a}$ (pi - beta)${}^{2}$ / beta."),
        ("What does CQL do with a very large alpha?",
         "The policy copies the data distribution beta. Its value tends to the value of the logged behavior, "
         "so CQL no longer beats the data."),
        ("Write the TD3+BC actor objective and its weight lambda.",
         f"max_pi E_D[lambda Qhat(s, pi(s)) - (pi(s) - a)^2], a mean over the logged pairs (s, a). "
         f"lambda = alpha / mean|Qhat(s_i, a_i)|, alpha = {paper_alpha:g}. The mean |Qhat| removes the reward scale."),
        ("In TD3+BC, what do alpha = 0 and a very large alpha give?",
         "alpha = 0 gives behavior cloning: pi(s) = a. A very large alpha follows the peak of the critic, "
         "also where no data checks the critic."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Offline: a fixed log only",
         "Offline RL learns from a fixed log. It collects no new data while it learns."),
        ("T2", "Independent variances add",
         "The variance of a sum of independent random variables is the sum of their variances."),
        ("T3", "Greedy takes the largest estimate",
         "The greedy policy takes the action with the largest estimated value."),
        ("T4", "Zero slope at an optimum",
         "At a minimum or maximum of a smooth function of free real variables, every partial derivative is zero."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("M", "The max picks lucky errors", ["T2", "T3"]),
        ("D", "Distribution shift goes uncorrected", ["M", "T1"]),
        ("C", "CQL lowers values off the data", ["D", "T4"]),
        ("B", "TD3+BC pulls to the logged action", ["D", "T4"]),
        ("G", "Trust only values the log checks", ["C", "B"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "One return has the noise σ = 0.8. What is the standard error of the mean of 16 returns?",
         "0.2", ["0.05", "0.8"],
         r"The variance of the mean is $\sigma^2 / n$, so the standard error is $0.8 / \sqrt{16} = 0.2$. "
         r"The answer 0.05 divides by $n$ instead of $\sqrt n$. 0.8 forgets that averaging removes noise. "
         "If this was new, read [Sampling and Monte Carlo](../foundations/06_sampling_monte_carlo.py), section 1."),
        ("footing", "Three actions all have the true value 0, with unbiased noisy estimates. Where does the largest estimate lie on average?",
         "Above 0", ["Exactly at 0", "Below 0"],
         r"The max picks whichever error is largest, so its average is positive: $3/(2\sqrt\pi) \approx 0.85$ for unit noise. "
         "Each single estimate is unbiased, but the max of them is not. "
         "If this was new, read [Q-learning and double Q-learning](05_q_learning_double_q.py), section 2."),
        ("footing", "What does the soft value τ log Σ exp(Q(a) / τ) approach as τ goes to 0?",
         "The largest Q(a)", ["The mean of the Q(a)", "The sum of the Q(a)"],
         r"As $\tau \to 0$ the largest term dominates the sum, and $\tau \log e^{\max Q / \tau} = \max Q$. "
         "A small τ puts all the weight on the best action, not equal weights on all. "
         "If this was new, read [Entropy-regularized RL](09_soft_rl_entropy.py), section 2."),
        (1, "Take the default log and multiply N by ten. What happens to the overestimation of the greedy pick?",
         "It shrinks", ["It stays the same", "It grows"],
         r"Ten times the grasps cut each standard error by about $\sqrt{10}$ (T2). "
         "Smaller errors give the max less luck to pick: the gap falls from 0.45 to 0.12. "
         "The answer 'stays the same' treats the bias as a property of the max alone."),
        (1, "Default log: σ = 0.8, N = 200, w = 1.2. Does the greedy policy beat the logged behavior?",
         "No, it gets 0.79 against 0.84", ["Yes, it gets 1.24 against 0.84", "They tie at 0.84"],
         "The greedy policy believes in 1.24, but that is the max of lucky errors. Its true value is 0.79. "
         "The tempting answer reads the belief as the truth. "
         "In 42 % of the logs the pick has fewer than 5 logged grasps."),
        (2, "A fixed policy has π(a) = 0.3 where the log has β(a) = 0.1, and α = 0.2. How far does CQL lower Q(a)?",
         "By 0.4", ["By 0.6", "By 0.04"],
         r"The shift is $\alpha\,(\pi/\beta - 1) = 0.2 \cdot (3 - 1) = 0.4$. "
         r"The answer 0.6 drops the push-up term, as variant v1 does. 0.04 uses $\pi - \beta$ instead of $\pi / \beta$."),
        (2, "You drag α to its largest values. Which policy does CQL approach?",
         "The share of each angle in the log", ["The greedy pick of the plain estimates", "The best angle a = 1"],
         r"A large $\alpha$ lowers every action that $\pi$ uses more than $\beta$ until $\pi \to \beta$. "
         "Its value then tends to the logged behavior, so CQL no longer beats the data. "
         "Conservative does not mean best."),
        (3, "You multiply the reward scale c by ten. What happens to the TD3+BC action?",
         "It stays where it is", ["It moves ten times further from a", "It moves back to a"],
         r"$\lambda = \alpha / \overline{|\hat Q|}$ divides by the size of the critic. "
         r"The factor $c$ cancels, so $\pi(s)$ stays. The tempting answer forgets this normalization."),
        (3, "Critic optimism b = 0.5. Which α gives π(s) the best true value?",
         "4", ["2.5", "20"],
         r"At $\kappa b = 1$ the cloning term cancels the optimism, so $\alpha = |Q_0(a)| / b = 2 / 0.5 = 4$. "
         "2.5 is the paper's default for all tasks. 20 assumes that more trust in the critic is always better."),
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
def test_standard_error_matches_monte_carlo():
    # 20,000 logs of n = 7 returns. The sample SD of 20,000 means has a relative error of about 0.5 %.
    # A 4 % tolerance is 8 standard errors: a correct formula fails with a probability below 1e-12.
    rng = np.random.default_rng(11)
    sigma, n = 0.8, 7
    means = rng.normal(0.0, sigma, size=(20_000, n)).mean(axis=1)
    assert abs(means.std() / standard_errors(sigma, [n])[0] - 1.0) < 0.04


@app.function
def test_demo_log_is_typical():
    # The data average E_beta[Qhat - Q] of a log has the standard error sigma / sqrt(sum_a n_a). A Monte Carlo run over
    # 20,000 logs checks it: a 4 % tolerance is 8 standard errors of the sample SD, so a false failure is below 1e-12.
    # The log of sections 1 and 2 lies within 0.5 standard errors on the data average, as most logs do.
    counts = logged_counts(200, 1.2)
    z = np.random.default_rng(12).standard_normal((20_000, counts.size))
    errors = (standard_errors(0.8, counts) * z) @ data_shares(counts)
    assert abs(errors.std() / (0.8 / math.sqrt(counts.sum())) - 1.0) < 0.04
    assert abs(data_average_error(0.8, counts, demo_settings()["seed"])) < 0.5


@app.function
def test_round_consistently():
    # 5,000 seeded cases of the split of section 2: the printed sums hold exactly in whole thousandths,
    # and each printed number lies within 0.001 of its exact value. A value near zero never prints as -0.000.
    rng = np.random.default_rng(21)
    rows = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, -1, 0], [1, 0, -1], [1, -1, -1]]
    for _ in range(5_000):
        base = rng.uniform(-3.0, 3.0, 3)
        printed = np.array(round_consistently(base, rows))
        whole = np.rint(1000.0 * printed)
        assert np.allclose(1000.0 * printed, whole, rtol=0.0, atol=1e-6)
        assert whole[3] == whole[0] - whole[1] and whole[4] == whole[0] - whole[2] and whole[5] == whole[3] - whole[2]
        assert np.max(np.abs(printed - np.asarray(rows, dtype=float) @ base)) < 1e-3
    assert round_consistently([0.25, 0.25 + 2e-16], [[1, 0], [0, 1], [1, -1]])[2] == 0.0
    assert fmt(-2e-16) == "0.000" and fmt(-2e-16, sign=True) == "+0.000" and fmt(0.0841, sign=True) == "+0.084"


@app.function
def test_greedy_pick_stats_match_monte_carlo():
    # 400,000 logs: each pick share has a standard error below 0.0008, each mean below 0.002 (measured: 0.0018).
    # Tolerances of 0.005 and 0.01 are at least 5.4 standard errors: a false failure has a probability below 1e-7.
    q = true_values()
    for sigma, n_total, w in [(0.8, 200, 1.2), (0.3, 1000, 2.0), (2.0, 20, 0.5)]:
        ses = standard_errors(sigma, logged_counts(n_total, w))
        exact = greedy_pick_stats(q, ses)
        mc = monte_carlo_greedy(q, ses, 400_000, seed=5)
        assert abs(exact["p"].sum() - 1.0) < 1e-4
        assert np.max(np.abs(exact["p"] - mc["p"])) < 0.005
        assert abs(exact["believed"] - mc["believed"]) < 0.01
        assert abs(exact["true"] - mc["true"]) < 0.01


@app.function
def test_greedy_pick_matches_textbook_values():
    # Tied actions: each wins with chance 1/K. Mean max of 2 standard normals: 1/sqrt(pi); of 3: 3/(2 sqrt(pi)).
    for k, e_k in [(2, 1.0 / math.sqrt(math.pi)), (3, 1.5 / math.sqrt(math.pi))]:
        stats = greedy_pick_stats(np.zeros(k), np.ones(k))
        assert np.allclose(stats["p"], 1.0 / k, atol=1e-6)
        assert abs(stats["believed"] - e_k) < 1e-6 and abs(stats["true"]) < 1e-12


@app.function
def test_greedy_pick_never_underestimates():
    # The optimizer's curse: E[Qhat(pick) - Q(pick)] >= 0 for independent unbiased estimates. 200 seeded cases.
    rng = np.random.default_rng(3)
    for _ in range(200):
        k = int(rng.integers(2, 10))
        stats = greedy_pick_stats(rng.normal(0.0, 1.0, k), rng.uniform(0.05, 2.0, k))
        assert stats["believed"] - stats["true"] > -1e-6


@app.function
def test_cql_solution_is_stationary():
    # A central finite difference of the loss, independent of the analytic gradient, vanishes at the minimum.
    counts = logged_counts(200, 1.2)
    beta = data_shares(counts)
    q_hat, q_true = seeded_estimates(0.8, counts, seed=demo_settings()["seed"]), true_values()
    for alpha, tau, up in [(0.1, 0.1, True), (1.0, 0.05, True), (0.3, 0.5, False), (2.0, 1.0, True)]:
        q = cql_solution(q_hat, beta, alpha, tau, push_up=up)
        for a in range(q.size):
            e = np.zeros(q.size)
            e[a] = 1e-6
            fd = (cql_objective(q + e, q_hat, beta, alpha, tau, up) - cql_objective(q - e, q_hat, beta, alpha, tau, up)) / 2e-6
            assert abs(fd) < 1e-7
        pi = softmax(q, tau)
        assert np.allclose(q, q_hat - cql_shift(pi, beta, alpha, up), rtol=0.0, atol=1e-8)
        if up:  # belief - truth = -alpha D_CQL(pi, beta) + E_pi[Qhat - Q]: the penalty and the log's own error under pi
            gap = float(pi @ q) - float(pi @ q_true)
            assert abs(gap - (-alpha * cql_divergence(pi, beta) + float(pi @ (q_hat - q_true)))) < 1e-9


@app.function
def test_cql_solution_matches_gradient_descent():
    # Plain gradient descent with step 1/L is a second solver of the same convex loss.
    counts = logged_counts(200, 1.2)
    beta = data_shares(counts)
    q_hat = seeded_estimates(0.8, counts, seed=demo_settings()["seed"])
    alpha, tau = 0.3, 0.1
    q = q_hat.copy()
    for _ in range(200_000):
        g = alpha * (softmax(q, tau) - beta) + beta * (q - q_hat)
        if np.max(np.abs(g)) < 1e-11:
            break
        q = q - g / (beta.max() + alpha / tau)
    assert np.max(np.abs(q - cql_solution(q_hat, beta, alpha, tau))) < 1e-7


@app.function
def test_cql_sweep_matches_cold_starts():
    # The sweep warm-starts Newton at the previous alpha. Cold starts, and a start far away, must give the same points.
    counts = logged_counts(200, 1.2)
    beta = data_shares(counts)
    q_hat, q_true = seeded_estimates(0.8, counts, seed=demo_settings()["seed"]), true_values()
    alphas, believed, true = cql_sweep(q_hat, beta, 0.05, q_true)
    for k in (0, 10, 25, alphas.size - 1):
        q = cql_solution(q_hat, beta, alphas[k], 0.05)
        far = cql_solution(q_hat, beta, alphas[k], 0.05, start=q_hat + 5.0 * np.cos(np.arange(q_hat.size)))
        pi = softmax(q, 0.05)
        assert abs(float(pi @ q) - believed[k]) < 1e-9 and abs(float(pi @ q_true) - true[k]) < 1e-9
        assert np.max(np.abs(far - q)) < 1e-8


@app.function
def test_cql_closed_form_matches_a_grid_search():
    # For a fixed policy pi the loss splits into one parabola per angle. A grid search finds each minimum.
    counts = logged_counts(200, 1.2)
    beta = data_shares(counts)
    q_hat = seeded_estimates(0.8, counts, seed=demo_settings()["seed"])
    pi, alpha = softmax(q_hat, 0.1), 0.1
    grid = np.linspace(-30.0, 10.0, 400_001)
    q_cql = q_hat - cql_shift(pi, beta, alpha)
    for a in range(q_hat.size):
        loss = alpha * (pi[a] - beta[a]) * grid + 0.5 * beta[a] * (grid - q_hat[a]) ** 2
        assert abs(grid[np.argmin(loss)] - q_cql[a]) < 2e-4
    assert abs(float(pi @ (q_hat - q_cql)) - alpha * cql_divergence(pi, beta)) < 1e-12
    assert abs(float(beta @ (q_hat - q_cql))) < 1e-12
    assert abs(cql_divergence(pi, beta) - float(np.sum((pi - beta) ** 2 / beta))) < 1e-9


@app.function
def test_cql_v1_shifts_v2_down_by_alpha():
    # v1 drops the push-up term. softmax ignores a constant shift, so v1 = v2 - alpha with the same policy.
    counts = logged_counts(200, 1.2)
    beta = data_shares(counts)
    q_hat = seeded_estimates(0.8, counts, seed=demo_settings()["seed"])
    for alpha, tau in [(0.1, 0.1), (1.0, 0.3)]:
        q1 = cql_solution(q_hat, beta, alpha, tau, push_up=False)
        q2 = cql_solution(q_hat, beta, alpha, tau, push_up=True)
        assert np.max(np.abs(q1 - (q2 - alpha))) < 1e-9


@app.function
def test_cql_policy_tends_to_the_data():
    # As alpha grows, softmax(Q_theta / tau) tends to beta; the gap shrinks like 1 / alpha. alpha = 0 keeps Qhat.
    counts = logged_counts(200, 1.2)
    beta = data_shares(counts)
    q_hat = seeded_estimates(0.8, counts, seed=demo_settings()["seed"])
    gaps = [np.max(np.abs(softmax(cql_solution(q_hat, beta, alpha, 0.1), 0.1) / beta - 1.0)) for alpha in (10.0, 1000.0)]
    assert gaps[1] < 0.02 and gaps[1] < gaps[0] / 50.0
    assert np.allclose(cql_solution(q_hat, beta, 0.0, 0.1), q_hat, rtol=0.0, atol=1e-12)


@app.function
def test_td3_action_matches_a_grid_search():
    # A brute-force argmax of the objective on a grid with step 1e-5, for alpha = 0 (pure cloning) and larger.
    grid = np.linspace(-5.0, 15.0, 2_000_001)
    for alpha, b, c in [(0.0, 0.5, 1.0), (2.5, 0.5, 1.0), (10.0, 0.8, 3.0), (20.0, 0.0, 0.2)]:
        best = grid[np.argmax(td3_objective(grid, alpha, b, c))]
        assert abs(best - td3_action(alpha, b, c)) < 2e-5
    assert td3_action(0.0, 0.5, 1.0) == demo_settings()["td3_logged_action"]


@app.function
def test_td3_action_ignores_the_reward_scale():
    # lambda = alpha / mean|Q| divides out the reward scale c: the grid argmax is the same for every c.
    grid = np.linspace(-5.0, 15.0, 2_000_001)
    picks = [grid[np.argmax(td3_objective(grid, 2.5, 0.5, c))] for c in (0.1, 1.0, 10.0, 100.0)]
    assert max(picks) - min(picks) < 2e-5


@app.function
def test_best_alpha_matches_a_sweep():
    # Sweep alpha on a fine grid: the true value Q0(pi(s)) peaks where kappa b = 1, and there pi(s) = a_best.
    alphas = np.linspace(0.01, 40.0, 400_000)
    for b in (0.25, 0.5, 0.8):
        best = alphas[np.argmax(td3_true_value(td3_action(alphas, b, 1.0)))]
        assert abs(best - td3_best_alpha(b)) < 2e-4
        assert abs(float(td3_action(td3_best_alpha(b), b, 1.0)) - demo_settings()["td3_best_action"]) < 1e-12


@app.function
def test_td3_huge_alpha_follows_the_critic_peak():
    # For a huge alpha the cloning term vanishes: pi(s) is the grid argmax of the critic, (a_best - b a) / (1 - b).
    s = demo_settings()
    grid = np.linspace(-5.0, 15.0, 2_000_001)
    for b in (0.0, 0.5, 0.8):
        peak = grid[np.argmax(td3_critic(grid, b))]
        assert abs(float(td3_action(1e9, b, 1.0)) - peak) < 2e-5
        assert abs(peak - (s["td3_best_action"] - b * s["td3_logged_action"]) / (1.0 - b)) < 2e-5


@app.function
def test_td3_exact_critic_gains_from_every_alpha():
    # With b = 0 the critic is exact. A grid argmax of the objective, without td3_action, gives a true value
    # that rises with alpha; the closed form rises on a dense alpha grid over the whole axis of section 3.
    s = demo_settings()
    grid = np.linspace(-5.0, 15.0, 2_000_001)
    values = [float(td3_true_value(grid[np.argmax(td3_objective(grid, alpha, 0.0, 1.0))]))
              for alpha in (0.0, 1.0, 2.5, 5.0, 10.0, 20.0)]
    assert all(later > earlier for earlier, later in zip(values, values[1:]))
    dense = td3_true_value(td3_action(np.linspace(0.0, s["td3_alpha_max"], 2001), 0.0, 1.0))
    assert np.all(np.diff(dense) > 0.0)


@app.function
def test_quiz_answers():
    # Footing: 0.8 / sqrt(16) = 0.2; the mean max of three tied unit-noise estimates is 3 / (2 sqrt(pi)) = 0.85 > 0;
    # the soft value tends to the largest value as tau shrinks.
    assert abs(float(standard_errors(0.8, [16])[0]) - 0.2) < 1e-12 and abs(0.8 / 16 - 0.05) < 1e-12
    assert f"{greedy_pick_stats(np.zeros(3), np.ones(3))['believed']:.2f}" == "0.85"
    q = np.array([0.2, 1.0, -0.5])
    assert abs(soft_value(q, 1e-3) - 1.0) < 1e-6 and soft_value(q, 1.0) > 1.0
    # Section 1, default log (sigma 0.8, w 1.2): the gap of the greedy pick falls from 0.45 (N = 200) to 0.12
    # (N = 2000). At N = 200 it believes 1.24, gets 0.79, the log earns 0.84, 42 % of picks are rare angles.
    stats = {}
    for n_total in (200, 2000):
        counts = logged_counts(n_total, 1.2)
        stats[n_total] = (greedy_pick_stats(true_values(), standard_errors(0.8, counts)), counts)
    gaps = [st["believed"] - st["true"] for st, _ in stats.values()]
    assert f"{gaps[0]:.2f}" == "0.45" and f"{gaps[1]:.2f}" == "0.12"
    st, counts = stats[200]
    assert f"{st['believed']:.2f}" == "1.24" and f"{st['true']:.2f}" == "0.79"
    assert f"{float(data_shares(counts) @ true_values()):.2f}" == "0.84"
    assert f"{float(st['p'][counts < demo_settings()['rare_count']].sum()):.0%}" == "42%"
    # Section 2: pi = 0.3, beta = 0.1, alpha = 0.2: v2 lowers by 0.4, v1 by 0.6, and alpha (pi - beta) = 0.04.
    shift = float(cql_shift(np.array([0.3]), np.array([0.1]), 0.2)[0])
    assert abs(shift - 0.4) < 1e-12
    assert abs(float(cql_shift(np.array([0.3]), np.array([0.1]), 0.2, push_up=False)[0]) - 0.6) < 1e-12
    assert abs(0.2 * (0.3 - 0.1) - 0.04) < 1e-12
    # A huge alpha drives the CQL policy to the data shares of the default log.
    beta = data_shares(counts)
    q_hat = seeded_estimates(0.8, counts, demo_settings()["seed"])
    assert np.max(np.abs(softmax(cql_solution(q_hat, beta, 1000.0, 0.1), 0.1) - beta)) < 1e-3
    # Section 3: the action ignores c; with b = 0.5 the best alpha is |Q0(0)| / b = 2 / 0.5 = 4.
    assert abs(float(td3_action(2.5, 0.5, 1.0)) - float(td3_action(2.5, 0.5, 10.0))) < 1e-12
    assert abs(float(td3_true_value(0.0)) - 2.0) < 1e-12 and td3_best_alpha(0.5) == 4.0
    assert demo_settings()["td3_paper_alpha"] == 2.5 and demo_settings()["td3_alpha_max"] == 20.0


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
    return DATA, ObservablePlot, TangleLatex, UNCERTAINTY, WEIGHT, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Offline RL: distribution shift and conservative values

    A robot arm learns to grasp from a fixed log, because each new trial costs time and risks the hardware.
    Offline reinforcement learning (RL) learns a policy from such a log alone, here a log of teleoperated grasps.
    Its main danger is a policy that trusts values the log cannot check.
    Here you drag the numbers of this danger and of two repairs: CQL and TD3+BC.

    | Where this idea lives in the repository | File |
    |---|---|
    | Lesson: fitted Q-iteration and CQL, NeurIPS 2020 tutorial | [`reinforcement_learning/offline_rl/README.md`](../../reinforcement_learning/offline_rl/README.md) |
    | CQL terms v1 and v2 in `project_qvalues_cql` | [`reinforcement_learning/offline_rl/algorithms.py`](../../reinforcement_learning/offline_rl/algorithms.py) |
    | Alpha sweep and finite logs, 5 seeds | [`reinforcement_learning/offline_rl/experiments.py`](../../reinforcement_learning/offline_rl/experiments.py) |
    | Tests of the lesson, slide by slide | [`reinforcement_learning/offline_rl/tests/test_offline_rl.py`](../../reinforcement_learning/offline_rl/tests/test_offline_rl.py) |
    | Behavior cloning and its compounding error | [`imitation_learning/tutorials/icml2018_il/`](../../imitation_learning/tutorials/icml2018_il/README.md) |
    | The max of noisy estimates, notebook 05 | [`05_q_learning_double_q.py`](05_q_learning_double_q.py) |
    | The soft value, notebook 09 | [`09_soft_rl_entropy.py`](09_soft_rl_entropy.py) |

    Notation: $Q(a)$ is the true value of an action $a$, and $\hat Q(a)$ an estimate from the log.
    $Q_\theta$ is the value that CQL learns in section 2. $\beta$ is the share of each action in the log, and $\pi$ the learned policy.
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
    _s = demo_settings()
    _a = grasp_angles()
    mo.md(rf"""
    ## 1. Distribution shift: the max finds the holes in the data

    A policy learned from the log must choose a grasp angle. The greedy policy takes the largest estimate (T3).
    Can it trust that estimate? Each estimate is a mean of noisy returns, and the log holds few of some angles.
    The robot can grasp at {_a.size} angles $a = {_a[0]}, \dots, {_a[-1]}$, with the true values $Q(a) = 1 - \big((a - {_s["best_angle"]:g}) / {_s["value_width"]:g}\big)^2$.
    So angle ${_s["best_angle"]:g}$ is best. The operator preferred the middle angles, with the habit $\rho(a)$ of the formula below.
    The log holds $n_a$ grasps of angle $a$, and their shares $\beta(a) = n_a / \sum_b n_b$ form the behavior policy.
    The estimate $\hat Q(a)$ is the mean return of these grasps, with the standard error $\sigma / \sqrt{{n_a}}$ (T2).
    The greedy policy takes $\hat a = \arg\max_a \hat Q(a)$, and the max prefers estimates with a lucky positive error.
    The largest errors sit where the log is thin, here at the edge angles.
    So the policy acts where the log has little data: this is distribution shift. Offline, no new grasp corrects the error (T1).
    Sources: Levine, Kumar, Tucker and Fu (2020); tutorial slides S40 and S42; Smith and Winkler (2006).

    Drag the colored numbers sideways. Click a number to type a value.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, TangleLatex, UNCERTAINTY, mo):
    log_widget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\hat Q(a) &\sim \mathcal N\big(Q(a),\ \sigma^2 / n_a\big), \quad \sigma = \note{ns}{\tangle{sigma}} \\"
                r"n_a &= \max\big(1,\ \operatorname{round}(N\,\rho(a))\big), \quad N = \note{nn}{\tangle{N}} \\"
                r"\rho(a) &\propto \exp\big(-a^2 / (2 \cdot \note{nw}{\tangle{w}}^2)\big)"
                r"\end{aligned}"
            ),
            parameters={
                "sigma": {"value": 0.8, "min_value": 0.05, "max_value": 2.0, "step": 0.05, "digits": 2, "color": UNCERTAINTY},
                "N": {"value": 200, "min_value": 20, "max_value": 5000, "step": 10, "digits": 0, "color": DATA},
                "w": {"value": 1.2, "min_value": 0.5, "max_value": 4.0, "step": 0.1, "digits": 1, "color": DATA},
            },
            notes={
                "ns": "noise of one logged return",
                "nn": "target size of the log",
                "nw": "spread of the operator's angles",
            },
            theme="light",
        )
    )
    return (log_widget,)


@app.cell(hide_code=True)
def _(ObservablePlot, log_widget, mo):
    _v, _v0, _s = log_widget.values, log_widget.committed_values, demo_settings()
    _a, _q = grasp_angles(), true_values()
    _n = logged_counts(_v["N"], _v["w"])
    _se = standard_errors(_v["sigma"], _n)
    _beta = data_shares(_n)
    _est = seeded_estimates(_v["sigma"], _n, _s["seed"])
    _stats = greedy_pick_stats(_q, _se)
    _mc = monte_carlo_greedy(_q, _se, _s["mc_draws"], _s["seed"])
    _n0 = logged_counts(_v0["N"], _v0["w"])
    _est0 = seeded_estimates(_v0["sigma"], _n0, _s["seed"])
    _p0 = greedy_pick_stats(_q, standard_errors(_v0["sigma"], _n0))["p"]
    _pick = int(np.argmax(_est))
    _rows = [{"a": int(_x), "q": float(_t), "est": float(_e), "lo": float(_e - 2 * _d), "hi": float(_e + 2 * _d)}
             for _x, _t, _e, _d in zip(_a, _q, _est, _se)]
    values_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            color: { legend: true, domain: ["true value Q(a)", "estimate from the log", "estimate ± 2 SE"],
                     range: ["#444444", "#246bce", "#b45b1b"] },
            x: { domain: [-4.6, 4.6], label: "grasp angle a", ticks: [-4, -3, -2, -1, 0, 1, 2, 3, 4] },
            y: { domain: [ylo, yhi], grid: true, label: "value" },
            marks: [
                Plot.ruleX(rows, { x: "a", y1: "lo", y2: "hi", stroke: d => "estimate ± 2 SE", strokeWidth: 3, strokeOpacity: 0.6, clip: true }),
                Plot.line(rows, { x: "a", y: "q", stroke: d => "true value Q(a)", strokeWidth: 1.5 }),
                Plot.line(before, { x: "a", y: "est", stroke: "#888888", strokeDasharray: "4,4", clip: true }),
                Plot.dot(rows, { x: "a", y: "est", fill: d => "estimate from the log", r: 4, clip: true }),
                Plot.dot([pick], { x: "a", y: "est", stroke: "#444444", strokeWidth: 2, r: 9, clip: true }),
            ],
        })
        """,
        variables={"rows": _rows, "pick": _rows[_pick],
                   "before": [{"a": int(_x), "est": float(_e)} for _x, _e in zip(_a, _est0)],
                   "ylo": min(-2.5, math.floor(float(_est.min()) - 0.5)),
                   "yhi": max(2.5, math.ceil(float(_est.max()) + 0.5))},
        width=520,
        height=300,
    )
    _bars = []
    for _x, _b, _p in zip(_a, _beta, _stats["p"]):
        _bars.append({"x1": float(_x) - 0.4, "x2": float(_x), "p": float(_b), "series": "share in the log β(a)"})
        _bars.append({"x1": float(_x), "x2": float(_x) + 0.4, "p": float(_p), "series": "chance of the greedy pick"})
    shares_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            color: { legend: true, domain: ["share in the log β(a)", "chance of the greedy pick"], range: ["#147a68", "#a23b78"] },
            x: { domain: [-4.6, 4.6], label: "grasp angle a", ticks: [-4, -3, -2, -1, 0, 1, 2, 3, 4] },
            y: { domain: [0, ytop], grid: true, label: "probability" },
            marks: [
                Plot.rectY(bars, { x1: "x1", x2: "x2", y: "p", fill: "series" }),
                Plot.line(before, { x: "x", y: "p", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.ruleY([0]),
            ],
        })
        """,
        variables={"bars": _bars, "before": [{"x": float(_x) + 0.2, "p": float(_p)} for _x, _p in zip(_a, _p0)],
                   "ytop": min(1.0, 0.2 * math.ceil((max(_beta.max(), _stats["p"].max(), _p0.max()) + 0.05) / 0.2))},
        width=520,
        height=300,
    )
    s1 = {
        "counts": _n, "beta": _beta, "est": _est, "pick": _pick, "stats": _stats, "mc": _mc,
        "behavior": float(_beta @ _q), "best": float(_q.max()), "rare": float(_stats["p"][_n < _s["rare_count"]].sum()),
    }
    mo.vstack(
        [
            log_widget,
            mo.hstack([values_plot, shares_plot], justify="start", gap=1),
            mo.md(
                rf"""
                Left: one log. Blue dots are the estimates, orange bars span $\pm 2$ standard errors, the gray line is the truth.
                The gray ring marks the greedy pick of this log: angle $a = {_a[_pick]}$, with $n_{{{_a[_pick]}}} = {_n[_pick]}$ in the log.
                Right: teal is the share of each angle in the log.
                Magenta is the chance that the greedy policy picks the angle, over all logs.
                While you drag, the dashed gray lines keep the state from the start of the drag.
                """
            ),
        ],
        gap=0.6,
    )
    return (s1,)


@app.cell(hide_code=True)
def _(log_widget, mo, s1):
    _s, _st = demo_settings(), s1["stats"]
    _a, _n = grasp_angles(), s1["counts"]
    # The printed gap is the difference of the two printed values. The gap is >= 0 by theorem;
    # max(0, .) removes a rounding noise of about 1e-16 below zero.
    _b, _t, _gap = round_consistently([_st["believed"], _st["true"]], [[1, 0], [0, 1], [1, -1]])
    _t_txt, _l_txt = fmt(_t), fmt(s1["behavior"])
    _verdict = ("as well as" if _t_txt == _l_txt else
                ("worse than" if float(_t_txt) < float(_l_txt) else "better than"))
    mo.md(rf"""
    **Analogy.** One restaurant has a single five-star review, another has hundreds of good ones.
    The single review wins the ranking, but mostly by luck.

    **Do.** Predict first, then drag to check:

    1. Multiply $N$ by ten. Do the edge angles stop winning?
    2. Drag the spread of the operator's angles to its largest value. What happens to the magenta bars?
    3. Make $\sigma$ tiny. Does the greedy policy now beat the logged behavior?

    **Observe.** The greedy policy believes in $\mathbb E[\max_a \hat Q(a)] = {fmt(_b)}$. It gets $\mathbb E[Q(\hat a)] = {_t_txt}$.
    The gap ${fmt(max(0.0, _gap))}$ is the overestimation, and it never falls below zero.
    The logged behavior earns $\mathbb E_{{a \sim \beta}}[Q(a)] = {_l_txt}$, so the greedy policy does {_verdict} the log.
    The best angle gives ${fmt(s1["best"])}$.
    In {s1["rare"]:.0%} of the logs, the greedy pick has fewer than {_s["rare_count"]} logged grasps.
    A Monte Carlo run with {_s["mc_draws"]:,} logs gives ${fmt(s1["mc"]["believed"])}$ and ${fmt(s1["mc"]["true"])}$.
    Here $\sigma = {log_widget.values["sigma"]:.2f}$, and the log holds $\sum_a n_a = {int(_n.sum())}$ grasps for $N = {log_widget.values["N"]:.0f}$.
    The edge angles hold $n_{{{_a[0]}}} = {_n[0]}$ and $n_{{{_a[-1]}}} = {_n[-1]}$ grasps.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_shift = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_shift])
    return (check_shift,)


@app.cell(hide_code=True)
def _(check_shift, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_shift.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. CQL: push the learned value down where the policy leaves the data

    Section 1 showed the danger: the max lands on values that the log barely checks.
    One repair lowers the learned values where the policy leaves the data.
    Conservative Q-learning (CQL) learns a table $Q_\theta$ from the log.
    It adds the term $\alpha\,\big(\mathbb E_{a \sim \pi}[Q_\theta(a)] - \mathbb E_{a \sim \mathcal D}[Q_\theta(a)]\big)$ to the regression loss.
    The first part lowers $Q_\theta$ at the actions of the policy $\pi$. The second part raises it at the logged actions.
    For one state and a fixed $\pi$, the slope of the loss is zero at its minimum (T4). There $Q_\theta(a) = \hat Q(a) - \alpha\,\big(\pi(a)/\beta(a) - 1\big)$.
    So an action that the policy takes more often than the log ($\pi > \beta$) loses value. An action with $\pi < \beta$ gains value.
    CQL(H) uses the policy that maximizes $\mathbb E_\pi[Q_\theta] + \tau H(\pi)$: the soft-greedy $\pi \propto e^{Q_\theta/\tau}$.
    Then the first part becomes the soft value $\tau \log \sum_a e^{Q_\theta(a)/\tau}$ of notebook 09.
    Notebook 09 writes this temperature as $\alpha$. Here $\alpha$ is the CQL weight.
    Sources: Kumar, Zhou, Tucker and Levine (2020), section 3 and equation 4; tutorial slides S54 to S56.
    """)
    return


@app.cell(hide_code=True)
def _(TangleLatex, WEIGHT, mo):
    cql_widget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\text{CQL(H): }\ & \note{na}{\tangle{alpha}} \cdot \big(\tau \log \textstyle\sum_a e^{Q_\theta(a)/\tau} - \mathbb E_{a \sim \mathcal D}[Q_\theta(a)]\big) \\"
                r"& + \tfrac12\,\mathbb E_{a \sim \mathcal D}\big[(Q_\theta(a) - \hat Q(a))^2\big] \;\to\; \min_{Q_\theta} \\"
                r"& \pi(a) \propto e^{Q_\theta(a)/\tau}, \quad \tau = \note{nt}{\tangle{tau}}"
                r"\end{aligned}"
            ),
            parameters={
                "alpha": {"value": 0.1, "min_value": 0.0, "max_value": 3.0, "step": 0.01, "digits": 2, "color": WEIGHT},
                "tau": {"value": 0.1, "min_value": 0.02, "max_value": 1.0, "step": 0.01, "digits": 2, "color": WEIGHT},
            },
            notes={
                "na": "weight of the conservative penalty",
                "nt": "temperature: how soft the policy is",
            },
            theme="light",
        )
    )
    return (cql_widget,)


@app.cell(hide_code=True)
def _(ObservablePlot, cql_widget, log_widget, mo, s1):
    _v, _v0, _s = cql_widget.values, cql_widget.committed_values, demo_settings()
    _a, _q = grasp_angles(), true_values()
    _beta, _est, _n = s1["beta"], s1["est"], s1["counts"]
    _alpha, _tau = _v["alpha"], _v["tau"]
    _qc = cql_solution(_est, _beta, _alpha, _tau)
    _pi = softmax(_qc, _tau)
    _greedy = int(np.argmax(_qc))
    _d = cql_divergence(_pi, _beta)
    # The state before the last drag of either formula.
    _l0 = log_widget.committed_values
    _n0 = logged_counts(_l0["N"], _l0["w"])
    _beta0, _est0 = data_shares(_n0), seeded_estimates(_l0["sigma"], _n0, _s["seed"])
    _qc0 = cql_solution(_est0, _beta0, _v0["alpha"], _v0["tau"])
    _pi0 = softmax(_qc0, _v0["tau"])
    _alphas, _believed, _true = cql_sweep(_est, _beta, _tau, _q)
    _same = _v0 == _v and _l0 == log_widget.values
    _true0 = _true if _same else cql_sweep(_est0, _beta0, _v0["tau"], _q)[2]
    _rows = [{"a": int(_x), "q": float(_t), "est": float(_e), "cql": float(_c)} for _x, _t, _e, _c in zip(_a, _q, _est, _qc)]
    cql_values_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            color: { legend: true, domain: ["true value", "plain estimate", "CQL value"],
                     range: ["#444444", "#9dbbe8", "#246bce"] },
            x: { domain: [-4.6, 4.6], label: "grasp angle a", ticks: [-4, -3, -2, -1, 0, 1, 2, 3, 4] },
            y: { domain: [ylo, yhi], grid: true, label: "value" },
            marks: [
                Plot.line(rows, { x: "a", y: "q", stroke: d => "true value", strokeWidth: 1.5 }),
                Plot.line(before, { x: "a", y: "cql", stroke: "#888888", strokeDasharray: "4,4", clip: true }),
                Plot.arrow(rows, { x1: "a", x2: "a", y1: "est", y2: "cql", stroke: "#444444", strokeWidth: 1.5, headLength: 6, clip: true }),
                Plot.dot(rows, { x: "a", y: "est", fill: d => "plain estimate", r: 3.5, clip: true }),
                Plot.dot(rows, { x: "a", y: "cql", fill: d => "CQL value", r: 4, clip: true }),
                Plot.dot([greedy], { x: "a", y: "cql", stroke: "#444444", strokeWidth: 2, r: 9, clip: true }),
            ],
        })
        """,
        variables={"rows": _rows, "greedy": _rows[_greedy],
                   "before": [{"a": int(_x), "cql": float(_c)} for _x, _c in zip(_a, _qc0)],
                   "ylo": min(-2.5, math.floor(float(min(_est.min(), _qc.min())) - 0.5)),
                   "yhi": max(2.5, math.ceil(float(max(_est.max(), _qc.max())) + 0.5))},
        width=520,
        height=300,
    )
    _bars = []
    for _x, _b, _p in zip(_a, _beta, _pi):
        _bars.append({"x1": float(_x) - 0.4, "x2": float(_x), "p": float(_b), "series": "share in the log β(a)"})
        _bars.append({"x1": float(_x), "x2": float(_x) + 0.4, "p": float(_p), "series": "CQL policy π(a)"})
    policy_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            color: { legend: true, domain: ["share in the log β(a)", "CQL policy π(a)"], range: ["#147a68", "#a23b78"] },
            x: { domain: [-4.6, 4.6], label: "grasp angle a", ticks: [-4, -3, -2, -1, 0, 1, 2, 3, 4] },
            y: { domain: [0, ytop], grid: true, label: "probability" },
            marks: [
                Plot.rectY(bars, { x1: "x1", x2: "x2", y: "p", fill: "series" }),
                Plot.line(before, { x: "x", y: "p", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.ruleY([0]),
            ],
        })
        """,
        variables={"bars": _bars, "before": [{"x": float(_x) + 0.2, "p": float(_p)} for _x, _p in zip(_a, _pi0)],
                   "ytop": min(1.0, 0.2 * math.ceil((max(_beta.max(), _pi.max(), _pi0.max()) + 0.05) / 0.2))},
        width=520,
        height=300,
    )
    _sweep = [{"alpha": float(_x), "value": float(_y), "curve": "value the policy believes"} for _x, _y in zip(_alphas, _believed)]
    _sweep += [{"alpha": float(_x), "value": float(_y), "curve": "true value of the policy"} for _x, _y in zip(_alphas, _true)]
    sweep_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            color: { legend: true, domain: ["value the policy believes", "true value of the policy", "value of the logged behavior β"],
                     range: ["#246bce", "#444444", "#147a68"] },
            x: { type: "symlog", constant: 0.001, domain: [0, xmax], ticks: [0, 0.001, 0.01, 0.1, 1], tickFormat: d => String(d),
                 label: "CQL weight α" },
            y: { grid: true, label: "value of the CQL policy" },
            marks: [
                Plot.ruleY([behavior], { stroke: d => "value of the logged behavior β", strokeDasharray: "6,3" }),
                Plot.line(before, { x: "alpha", y: "value", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(rows, { x: "alpha", y: "value", stroke: "curve", strokeWidth: 2 }),
                Plot.ruleX([now.alpha], { stroke: "#a23b78", strokeWidth: 1.5 }),
                Plot.dot([now], { x: "alpha", y: "believed", fill: "#246bce", r: 5 }),
                Plot.dot([now], { x: "alpha", y: "true", fill: "#444444", r: 5 }),
            ],
        })
        """,
        variables={"rows": _sweep, "behavior": s1["behavior"], "xmax": _s["sweep_max"],
                   "now": {"alpha": _alpha, "believed": float(_pi @ _qc), "true": float(_pi @ _q)},
                   "before": [{"alpha": float(_x), "value": float(_y)} for _x, _y in zip(_alphas, _true0)]},
        width=1050,
        height=260,
    )
    s2 = {"q_cql": _qc, "pi": _pi, "greedy": _greedy, "divergence": _d, "believed": float(_pi @ _qc),
          "true": float(_pi @ _q), "plain": float(_pi @ _est), "penalty": max(0.0, _alpha * _d), "data_avg_cql": float(_beta @ _qc),
          "data_avg_plain": float(_beta @ _est), "rare": float(_pi[_n < _s["rare_count"]].sum())}
    mo.vstack(
        [
            cql_widget,
            mo.hstack([cql_values_plot, policy_plot], justify="start", gap=1),
            sweep_plot,
            mo.md(
                rf"""
                Top left: the same log as in section 1. Gray arrows move each plain estimate (pale blue) to its CQL value (blue).
                The gray ring marks the greedy angle of the CQL values: $a = {_a[_greedy]}$. Top right: the log (teal) and the CQL policy (magenta).
                Bottom: the value of the CQL policy for every $\alpha$. Blue is the belief, dark gray the truth.
                The dashed teal line is the value of the logged behavior $\beta$. The magenta rule marks your $\alpha$.
                While you drag, the dashed gray lines keep the state from the start of the drag.
                """
            ),
        ],
        gap=0.6,
    )
    return (s2,)


@app.cell(hide_code=True)
def _(mo, s1, s2):
    _s = demo_settings()
    _a, _q = grasp_angles(), true_values()
    _g = s2["greedy"]
    # Printed numbers that add up: belief = E_pi[Qhat] - penalty, error = E_pi[Qhat] - truth, gap = error - penalty.
    _plain, _pen, _truth, _belief, _err, _gap = round_consistently(
        [s2["plain"], s2["penalty"], s2["true"]],
        [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, -1, 0], [1, 0, -1], [1, -1, -1]],
    )
    _verdict = ("the belief matches the truth" if _gap == 0.0 else
                ("the belief lies above the truth" if _gap > 0.0 else "the belief lies below the truth"))
    mo.md(rf"""
    **Analogy.** A bank values the houses behind a loan from recent sales nearby.
    It marks down the houses that the loan relies on more than the sales do, and marks up the others.

    **Do.** Predict first, then drag to check:

    1. Set $\alpha$ to 0. Which angle does the policy favor now?
    2. Raise $\alpha$ in small steps. At which $\alpha$ does the belief fall below the truth for this log?
    3. Drag $\alpha$ to its largest value. How close does the true value come to the logged behavior?

    **Observe.** The greedy angle is $a = {_a[_g]}$, with $n_{{{_a[_g]}}} = {s1["counts"][_g]}$ in the log and true value ${fmt(_q[_g])}$.
    For this $\pi$, the penalty lowers $\mathbb E_\pi[\hat Q] = {fmt(_plain)}$ to $\mathbb E_\pi[Q_\theta] = {fmt(_belief)}$, a drop of $\alpha\,D_{{CQL}}(\pi, \beta) = {fmt(_pen)}$.
    The true value is $\mathbb E_\pi[Q] = {fmt(_truth)}$, so the log's own error under $\pi$ is $\mathbb E_\pi[\hat Q - Q] = {fmt(_err, sign=True)}$.
    So belief minus truth is ${fmt(_err, sign=True)} - {fmt(_pen)} = {fmt(_gap, sign=True)}$: for this log, {_verdict}.
    The belief falls below the truth exactly when the penalty beats the log's error.
    The data average stays: $\mathbb E_{{\mathcal D}}[Q_\theta] = {fmt(s2["data_avg_cql"])}$ and $\mathbb E_{{\mathcal D}}[\hat Q] = {fmt(s2["data_avg_plain"])}$.
    The policy puts {s2["rare"]:.0%} of its weight on angles with fewer than {_s["rare_count"]} logged grasps.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_cql = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_cql])
    return (check_cql,)


@app.cell(hide_code=True)
def _(check_cql, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_cql.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    _s = demo_settings()
    mo.md(rf"""
    ## 3. TD3+BC: stay close to the logged action

    Section 2 lowered the critic's values off the data. Can the actor avoid the holes of the log instead?
    TD3+BC keeps the critic and holds the actor near the logged actions.
    For a continuous action, the actor maximizes $\mathbb E_{{(s, a) \sim \mathcal D}}\big[\lambda\, \hat Q(s, \pi(s)) - (\pi(s) - a)^2\big]$ over the logged pairs.
    The second term is behavior cloning: it pulls $\pi(s)$ back to the logged action $a$.
    The weight $\lambda = \alpha / \tfrac1M \sum_i |\hat Q(s_i, a_i)|$ divides by the mean size of $\hat Q$ on the $M$ logged pairs.
    So $\alpha$ does not depend on the reward scale, and the paper uses $\alpha = {_s["td3_paper_alpha"]:g}$ across its benchmark tasks.
    TD3+BC calls its weight $\alpha$ too, but it is not the CQL weight of section 2.
    The example has one state with the logged action $a = {_s["td3_logged_action"]:g}$ and the true value $Q(s, \pi) = c\,Q_0(\pi)$.
    Here $Q_0(\pi) = {_s["td3_q_best"]:g} - (\pi - {_s["td3_best_action"]:g})^2$.
    The critic $\hat Q$ is exact at $a$ and too high by $c\,b\,(\pi - a)^2$ away from it, as section 1 predicts.
    Sources: Fujimoto and Gu (2021), TD3+BC; Fujimoto, van Hoof and Meger (2018), TD3.
    No lesson of this repository implements TD3+BC. The reference code is `github.com/sfujim/TD3_BC`.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, TangleLatex, UNCERTAINTY, WEIGHT, mo):
    bc_widget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"& \lambda = \note{nal}{\tangle{alpha}} \,\Big/\, \tfrac1M \textstyle\sum_i |\hat Q(s_i, a_i)| \\"
                r"\text{TD3+BC: }\ & \pi(s) = \arg\max_\pi\ \big(\lambda\,\hat Q(s, \pi) - (\pi - a)^2\big) \\"
                r"& \hat Q(s, \pi) = \note{nc}{\tangle{c}} \cdot \big(Q_0(\pi) + \note{nb}{\tangle{b}} \cdot (\pi - a)^2\big)"
                r"\end{aligned}"
            ),
            parameters={
                "alpha": {"value": 2.5, "min_value": 0.0, "max_value": 20.0, "step": 0.1, "digits": 1, "color": WEIGHT},
                "c": {"value": 1.0, "min_value": 0.1, "max_value": 10.0, "step": 0.1, "digits": 1, "color": DATA},
                "b": {"value": 0.5, "min_value": 0.0, "max_value": 0.8, "step": 0.05, "digits": 2, "color": UNCERTAINTY},
            },
            notes={
                "nal": {"text": "weight of the critic against cloning", "side": "top"},
                "nc": {"text": "scale of all rewards", "side": "bottom"},
                "nb": {"text": "critic's optimism away from the logged action", "side": "bottom"},
            },
            theme="light",
        )
    )
    return (bc_widget,)


@app.cell(hide_code=True)
def _(ObservablePlot, bc_widget, mo):
    _v, _v0, _s = bc_widget.values, bc_widget.committed_values, demo_settings()
    _alpha, _b, _c = _v["alpha"], _v["b"], _v["c"]
    _a = _s["td3_logged_action"]
    _pi = float(td3_action(_alpha, _b, _c))
    _xs = np.linspace(-1.0, 3.5, 181)
    _rows = [{"x": float(_x), "y": float(_c * _t), "curve": "true value c Q0"} for _x, _t in zip(_xs, td3_true_value(_xs))]
    _rows += [{"x": float(_x), "y": float(_c * _h), "curve": "critic"} for _x, _h in zip(_xs, td3_critic(_xs, _b))]
    _band = [{"x": float(_x), "y1": float(_c * _t), "y2": float(_c * _h)}
             for _x, _t, _h in zip(_xs, td3_true_value(_xs), td3_critic(_xs, _b))]
    _before = [{"x": float(_x), "y": float(_v0["c"] * _h)} for _x, _h in zip(_xs, td3_critic(_xs, _v0["b"]))]
    _marks = {"logged": {"x": _a, "y": float(_c * td3_true_value(_a))},
              "pi": {"x": _pi, "y": float(_c * td3_true_value(_pi)), "yc": float(_c * td3_critic(_pi, _b))}}
    critic_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            color: { legend: true, domain: ["true value c Q0", "critic", "critic error", "logged action a", "TD3+BC action π(s)"],
                     range: ["#444444", "#9dbbe8", "#b45b1b", "#147a68", "#246bce"] },
            x: { label: "action π" },
            y: { grid: true, label: "value" },
            marks: [
                Plot.areaY(band, { x: "x", y1: "y1", y2: "y2", fill: d => "critic error", fillOpacity: 0.15 }),
                Plot.line(before, { x: "x", y: "y", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(rows, { x: "x", y: "y", stroke: "curve", strokeWidth: 2 }),
                Plot.ruleX([marks.logged.x], { stroke: d => "logged action a", strokeDasharray: "4,3" }),
                Plot.dot([marks.logged], { x: "x", y: "y", fill: d => "logged action a", r: 5 }),
                Plot.ruleX([marks.pi.x], { stroke: d => "TD3+BC action π(s)", strokeWidth: 1.5 }),
                Plot.dot([marks.pi], { x: "x", y: "y", fill: d => "TD3+BC action π(s)", r: 5 }),
                Plot.dot([marks.pi], { x: "x", y: "yc", stroke: "#246bce", strokeWidth: 1.5, r: 5 }),
            ],
        })
        """,
        variables={"rows": _rows, "band": _band, "before": _before, "marks": _marks},
        width=520,
        height=300,
    )
    _alphas = np.linspace(0.0, _s["td3_alpha_max"], 201)
    _sweep = [{"alpha": float(_x), "value": float(_c * td3_true_value(_p)), "curve": "true value of π(s)"}
              for _x, _p in zip(_alphas, td3_action(_alphas, _b, _c))]
    _sweep += [{"alpha": float(_x), "value": float(_c * td3_critic(_p, _b)), "curve": "critic's value of π(s)"}
               for _x, _p in zip(_alphas, td3_action(_alphas, _b, _c))]
    _sweep0 = [{"alpha": float(_x), "value": float(_v0["c"] * td3_true_value(_p))}
               for _x, _p in zip(_alphas, td3_action(_alphas, _v0["b"], _v0["c"]))]
    _best = td3_best_alpha(_b)
    alpha_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            color: { legend: true, domain: ["true value of π(s)", "critic's value of π(s)"], range: ["#444444", "#9dbbe8"] },
            x: { domain: [0, xmax], label: "TD3+BC weight α" },
            y: { grid: true, label: "value" },
            marks: [
                Plot.ruleX(best, { stroke: "#a23b78", strokeWidth: 1.5, strokeDasharray: "5,4" }),
                Plot.line(before, { x: "alpha", y: "value", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(rows, { x: "alpha", y: "value", stroke: "curve", strokeWidth: 2 }),
                Plot.dot([now], { x: "alpha", y: "value", fill: "#a23b78", r: 5 }),
            ],
        })
        """,
        variables={"rows": _sweep, "before": _sweep0, "xmax": _s["td3_alpha_max"],
                   "best": [_best] if _best <= _s["td3_alpha_max"] else [],
                   "now": {"alpha": _alpha, "value": float(_c * td3_true_value(_pi))}},
        width=520,
        height=300,
    )
    s3 = {"pi": _pi, "lambda": td3_lambda(_alpha, _c), "q_pi": float(_c * td3_true_value(_pi)),
          "critic_pi": float(_c * td3_critic(_pi, _b)), "q_logged": float(_c * td3_true_value(_a)),
          "q_best": float(_c * _s["td3_q_best"]), "best_alpha": _best, "mean_abs_q": float(abs(_c * td3_true_value(_a))),
          "alpha_max": _s["td3_alpha_max"]}
    if _best <= _s["td3_alpha_max"]:
        _rule = r"The dashed magenta rule marks the best $\alpha$."
    elif math.isfinite(_best):
        _rule = rf"The best $\alpha = {_best:.2f}$ lies beyond the right end of the axis."
    else:
        _rule = r"With $b = 0$ no $\alpha$ is best: the true value rises along the whole axis."
    mo.vstack(
        [
            bc_widget,
            mo.hstack([critic_plot, alpha_plot], justify="start", gap=1),
            mo.md(
                rf"""
                Left: the true value (dark gray) and the critic (pale blue). The orange band is the critic's error.
                The teal dot is the logged action $a$. The blue dot is the TD3+BC action $\pi(s) = {fmt(_pi)}$.
                The blue ring marks the critic's value of $\pi(s)$.
                Right: the true value and the critic's value of $\pi(s)$ for every $\alpha$. The magenta dot marks your $\alpha$.
                {_rule}
                While you drag, the dashed gray curves keep the state from the start of the drag.
                """
            ),
        ],
        gap=0.6,
    )
    return (s3,)


@app.cell(hide_code=True)
def _(bc_widget, mo, s3):
    _v = bc_widget.values
    _ba = s3["best_alpha"]
    if not math.isfinite(_ba):
        _best = r"With $b = 0$ the critic is exact, and a larger $\alpha$ is always better."
    else:
        _best = (rf"The true value peaks at $\alpha = |Q_0(a)|/b = {_ba:.2f}$"
                 + ("." if _ba <= s3["alpha_max"] else ", beyond the right end of the $\\alpha$ axis.")
                 + " There the cloning term cancels the optimism of the critic exactly."
                 + " The exact cancellation comes from the shape of this toy critic.")
    # The printed overrating is the difference of the two printed values.
    _crit, _true, _over = round_consistently([s3["critic_pi"], s3["q_pi"]], [[1, 0], [0, 1], [1, -1]])
    mo.md(rf"""
    **Analogy.** A new driver follows a navigation app but stays near known roads, because the map may be wrong off them.
    A small $\alpha$ keeps her on known roads, and a large $\alpha$ trusts the map.

    **Do.** Predict first, then drag to check:

    1. Set $\alpha$ to 0. Where does $\pi(s)$ land?
    2. Set $b$ to 0, so the critic is exact. Is a larger $\alpha$ now always better?
    3. Multiply the reward scale $c$ by ten. Does $\pi(s)$ move?

    **Observe.** Now $\lambda = {_v["alpha"]:.1f} / {s3["mean_abs_q"]:.2f} = {fmt(s3["lambda"])}$ and $\pi(s) = {fmt(s3["pi"])}$.
    Its true value is ${fmt(_true)}$, against ${fmt(s3["q_logged"])}$ at the logged action and ${fmt(s3["q_best"])}$ at the best action.
    The critic claims ${fmt(_crit)}$, so it overrates $\pi(s)$ by ${fmt(max(0.0, _over))}$.
    {_best}
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_bc = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_bc])
    return (check_bc,)


@app.cell(hide_code=True)
def _(check_bc, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_bc.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    _s = demo_settings()
    mo.accordion(
        {
            "Derivation: the greedy pick lies too high on average": mo.md(r"""
            Why can the pick lie too high when each estimate is right on average? The pick depends on the errors (T3).
            Write each estimate as $\hat Q(a) = Q(a) + \varepsilon_a$, with independent errors and $\mathbb E[\varepsilon_a] = 0$.
            The overestimation of the pick $\hat a = \arg\max_a \hat Q(a)$ splits into one term for each action:

            $$\mathbb E\big[\hat Q(\hat a) - Q(\hat a)\big] = \sum_a \mathbb E\big[\mathbf 1\{\hat a = a\}\,\varepsilon_a\big].$$

            Fix all errors except $\varepsilon_a$. The indicator $\mathbf 1\{\hat a = a\}$ can only switch on as $\varepsilon_a$ grows.
            An increasing function of $\varepsilon_a$ has a nonnegative covariance with $\varepsilon_a$, so each term is at least 0.
            This is Chebyshev's association inequality: Boucheron, Lugosi and Massart (2013), section 2.10.
            `test_greedy_pick_never_underestimates` checks the sign on 200 random cases.

            Why compute the chance of each pick? It shows how often the policy lands on a thin angle.
            Angle $a$ wins when its estimate lies above all others. With the density $\phi_a$ and the CDF $\Phi_b$ of the estimates:

            $$p(a) = \int \phi_a(x) \prod_{b \ne a} \Phi_b(x)\,dx, \qquad \mathbb E\big[\max_a \hat Q(a)\big] = \int x \sum_a \phi_a(x) \prod_{b \ne a} \Phi_b(x)\,dx.$$

            These integrals describe the maximum of independent estimates with different laws: David and Nagaraja (2003), chapter 5.
            `greedy_pick_stats` computes both integrals on a grid. `test_greedy_pick_stats_match_monte_carlo` compares them with 400,000 logs.
            `test_greedy_pick_matches_textbook_values` checks $\mathbb E[\max] = 1/\sqrt\pi$ for two tied actions and $3/(2\sqrt\pi)$ for three.
            David and Nagaraja (2003), chapter 3, treat such expected values of order statistics.
            """),
            "Derivation: the CQL minimum in a table": mo.md(r"""
            Why solve for the minimum? It shows which values CQL lowers, and by how much.
            For one state, write the loss with the data shares $\beta(a)$ and a fixed policy $\pi$:

            $$L(Q_\theta) = \alpha \sum_a \big(\pi(a) - \beta(a)\big)\,Q_\theta(a) + \tfrac12 \sum_a \beta(a)\,\big(Q_\theta(a) - \hat Q(a)\big)^2.$$

            At the minimum every slope is zero (T4). Set $\partial L / \partial Q_\theta(a) = \alpha\,\big(\pi(a) - \beta(a)\big) + \beta(a)\,\big(Q_\theta(a) - \hat Q(a)\big) = 0$:

            $$Q_\theta(a) = \hat Q(a) - \alpha\Big(\frac{\pi(a)}{\beta(a)} - 1\Big).$$

            Average the shift under the data: $\sum_a \beta(a)\,\big(\pi(a)/\beta(a) - 1\big) = 1 - 1 = 0$. So the data average of $Q_\theta$ stays.
            Average it under the policy: $\sum_a \pi(a)\,\big(\pi(a)/\beta(a) - 1\big) = \sum_a (\pi(a) - \beta(a))^2 / \beta(a) = D_{CQL}(\pi, \beta) \ge 0$.
            So the value of $\pi$ drops by $\alpha\,D_{CQL}(\pi, \beta)$. `test_cql_closed_form_matches_a_grid_search` checks all three lines.

            Why compare with the truth? Section 1 found a belief above the truth, and CQL should remove that gap.
            Subtract the true value $\mathbb E_\pi[Q]$ from the belief $\mathbb E_\pi[Q_\theta]$:

            $$\mathbb E_\pi[Q_\theta] - \mathbb E_\pi[Q] = -\alpha\,D_{CQL}(\pi, \beta) + \mathbb E_\pi\big[\hat Q - Q\big].$$

            The second part is the error of this log under $\pi$. The belief lies below the truth exactly when the penalty beats this error.
            `test_cql_solution_is_stationary` checks the split. Kumar et al. (2020), Theorem 3.2, give the general condition.
            There, $\alpha$ must exceed a bound on the error of the log, divided by $D_{CQL}(\pi, \beta)$.

            Why a soft value? CQL(H) needs a policy that follows the learned values themselves.
            CQL(H) replaces $\mathbb E_\pi[Q_\theta]$ by the soft value $\tau \log \sum_a e^{Q_\theta(a)/\tau} = \max_\pi \big(\mathbb E_\pi[Q_\theta] + \tau H(\pi)\big)$.
            Its gradient is $\pi = \operatorname{softmax}(Q_\theta/\tau)$. So the same equation holds, with $\pi$ the soft-greedy policy of the solution itself.
            The loss is strictly convex, so the solution is unique. `cql_solution` finds it with Newton's method.
            `test_cql_solution_is_stationary` and `test_cql_solution_matches_gradient_descent` check it.

            Why compare with the lesson code? Its weight has another scale, so the numbers differ.
            With $\tau = 1$, `project_qvalues_cql(variant="v2")` in `algorithms.py` has the same two terms, but its weight `cql_alpha` has another scale.
            That code averages the loss over all $S A$ entries of a table with $S$ states and $A$ actions.
            Per state, the $\alpha$ here is `cql_alpha` $/\,2$ for v1 and `cql_alpha` $\cdot\, S A / 2$ for v2.

            Why look at v1? The lesson code has it, and it drops one of the two terms.
            Variant v1 drops the term $-\mathbb E_{\mathcal D}[Q_\theta]$. Then $Q_\theta(a) = \hat Q(a) - \alpha\,\pi(a)/\beta(a)$, so every value drops.
            A constant shift leaves the softmax unchanged. In this one-state table, v1 equals v2 minus $\alpha$, with the same policy.
            `test_cql_v1_shifts_v2_down_by_alpha` checks it. For a large $\alpha$ the policy tends to $\beta$: `test_cql_policy_tends_to_the_data`.
            """),
            "Derivation: the TD3+BC action": mo.md(rf"""
            Why solve for the action? It shows how $\alpha$ trades the critic against the logged action.
            The one logged pair gives $\tfrac1M \sum_i |\hat Q(s_i, a_i)| = c\,|Q_0(a)|$, with $M = 1$. Write $\kappa = \lambda c = \alpha / |Q_0(a)|$.
            The paper takes this mean on the logged pairs. The reference code takes $|\hat Q|$ at the actions $\pi(s_i)$ of the actor instead.
            Put the critic $\hat Q = c\,\big(Q_0 + b\,(\pi - a)^2\big)$ into the objective. The factor $c$ meets $\lambda$, and the objective reads

            $$\kappa\,\big(Q_0(\pi) + b\,(\pi - a)^2\big) - (\pi - a)^2, \qquad Q_0(\pi) = q^* - (\pi - a^*)^2.$$

            Here $q^* = {_s["td3_q_best"]:g}$, $a^* = {_s["td3_best_action"]:g}$ and $a = {_s["td3_logged_action"]:g}$.
            The derivative is $-2\kappa\,(\pi - a^*) + 2\,(\kappa b - 1)\,(\pi - a)$. At the maximum it is zero (T4):

            $$\pi(s) = \frac{{\kappa\,a^* + (1 - \kappa b)\,a}}{{1 + \kappa\,(1 - b)}}.$$

            For $b < 1$ the objective is concave, so this point is the maximum. `test_td3_action_matches_a_grid_search` checks it.
            With $b = 0$ it is a weighted mean of $a$ and $a^*$, with the weights $1$ and $\kappa$.
            The reward scale $c$ cancels in $\kappa$: `test_td3_action_ignores_the_reward_scale`.
            At $\kappa b = 1$ the cloning term cancels the optimism exactly, and $\pi(s) = a^*$.
            So the best weight is $\alpha = |Q_0(a)| / b$. `test_best_alpha_matches_a_sweep` checks it with a sweep over $\alpha$.
            The exact cancellation needs a critic error with the shape of the cloning term, as in this toy critic.
            For $b = 0$, a larger $\alpha$ always moves $\pi(s)$ closer to $a^*$: `test_td3_exact_critic_gains_from_every_alpha`.
            As $\alpha$ grows without bound, $\pi(s)$ tends to the peak $(a^* - b\,a)/(1 - b)$ of the critic: `test_td3_huge_alpha_follows_the_critic_peak`.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _t = teach_back_case()
    mo.vstack(
        [
            mo.md(rf"""
            ## 4. Teach back

            **Teach back.** An edge angle has the share $\beta = {_t["rare_beta"]:g}$ in the log, and the current policy uses it with $\pi = {_t["rare_pi"]:g}$.
            A middle angle has $\beta = {_t["common_beta"]:g}$ and $\pi = {_t["common_pi"]:g}$. CQL runs with $\alpha = {_t["alpha"]:g}$.
            Why does CQL move the two values so differently, and where does the policy go next? Answer aloud before you open the answer.
            """),
            mo.accordion(
                {
                    "Answer": mo.md(
                        rf"""
                        The edge angle drops by $\alpha\,(\pi/\beta - 1) = {_t["alpha"]:g} \cdot ({_t["rare_pi"]:g}/{_t["rare_beta"]:g} - 1) = {_t["rare_drop"]:.2f}$.
                        The middle angle gains $\alpha\,(1 - \pi/\beta) = {_t["alpha"]:g} \cdot (1 - {_t["common_pi"]:g}/{_t["common_beta"]:g}) = {_t["common_gain"]:.2f}$.
                        The shift grows with $\pi/\beta$. The policy uses the edge angle {_t["rare_ratio"]:g} times as often as the log does.
                        Few data check its value, so CQL cuts it hard.
                        The soft-greedy policy then moves back to the well-logged middle angles.
                        """
                    )
                }
            ),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread section 2 and the derivation of the CQL minimum.
            Then read slides S54 to S56 of the NeurIPS 2020 tutorial in `reinforcement_learning/offline_rl/`, or Kumar et al. (2020), section 3.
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
