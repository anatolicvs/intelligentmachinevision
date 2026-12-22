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
def obstacle_task():
    """The toy task: the action is the side offset of the path at the obstacle, as one normalized number.

    Demonstrations pass at -d or +d with the spread s. The obstacle covers |a| < w.
    """
    return {"d": 1.0, "s": 0.2, "w": 0.4}


@app.function
def two_sides(d, s):
    """Demonstrations that pass left or right with equal chance: 0.5 N(-d, s^2) + 0.5 N(d, s^2)."""
    return np.array([-d, d]), np.array([s, s]), np.array([0.5, 0.5])


@app.function
def one_side(d, s):
    """Demonstrations that always pass on the right: N(d, s^2) as a mixture with one mode."""
    return np.array([float(d)]), np.array([float(s)]), np.array([1.0])


@app.function
def mixture_pdf(x, mix):
    """Density of the Gaussian mixture mix = (means, spreads, weights) at x."""
    means, sds, weights = mix
    z = (np.asarray(x, dtype=float)[..., None] - means) / sds
    return np.sum(weights * np.exp(-0.5 * z * z) / (sds * math.sqrt(2.0 * math.pi)), axis=-1)


@app.function
def normal_cdf(x):
    """Phi(x), the CDF of N(0, 1), elementwise."""
    return 0.5 * (1.0 + np.vectorize(math.erf, otypes=[float])(np.asarray(x, dtype=float) / math.sqrt(2.0)))


@app.function
def mean_and_variance(mix):
    """Mean and variance of the actions of a mixture."""
    means, sds, weights = mix
    mean = float(np.sum(weights * means))
    return mean, float(np.sum(weights * (sds**2 + means**2)) - mean**2)


@app.function
def noisy_action(a, eps, t):
    """x_t = t eps + (1 - t) a, line 199 of pi0.py. t = 1 is noise, t = 0 is the action."""
    return t * eps + (1.0 - t) * a


@app.function
def explain(x, t, mix):
    """The actions that can stand behind x_t = x, as a mixture with the last axis over the modes: (means, spreads, shares).

    Mode k gives x_t the density N((1-t) mu_k, c_k^2) with c_k^2 = (1-t)^2 s_k^2 + t^2. Bayes' rule weights the modes with it.
    Inside a mode, a given x is Gaussian with mean mu_k + (1-t) s_k^2 / c_k^2 (x - (1-t) mu_k) and spread s_k t / c_k.
    """
    means, sds, weights = mix
    x = np.asarray(x, dtype=float)[..., None]
    c2 = (1.0 - t) ** 2 * sds**2 + t * t
    gap = x - (1.0 - t) * means
    log_share = np.log(weights) - 0.5 * np.log(c2) - 0.5 * gap**2 / c2
    share = np.exp(log_share - log_share.max(axis=-1, keepdims=True))
    share = share / share.sum(axis=-1, keepdims=True)
    return means + (1.0 - t) * sds**2 / c2 * gap, sds * t / np.sqrt(c2), share


@app.function
def mean_action(x, t, mix):
    """E[a | x_t = x]: the mean of all actions that can stand behind x."""
    means, _, share = explain(x, t, mix)
    return np.sum(share * means, axis=-1)


@app.function
def best_velocity(x, t, mix):
    """v*(x, t) = E[eps - a | x_t = x] = (x - E[a | x_t = x]) / t, for 0 < t <= 1."""
    return (np.asarray(x, dtype=float) - mean_action(x, t, mix)) / t


@app.function
def velocity_floor(x, t, mix):
    """Var(eps - a | x_t = x) = Var(a | x_t = x) / t^2: the squared error that even v* keeps at this x."""
    means, sds, share = explain(x, t, mix)
    mean = np.sum(share * means, axis=-1)
    return (np.sum(share * (sds**2 + means**2), axis=-1) - mean**2) / (t * t)


@app.function
def loss_floor(t, mix):
    """The lowest possible training loss at the time t: velocity_floor averaged over all x_t (grid integral)."""
    means, sds, weights = mix
    c = np.sqrt((1.0 - t) ** 2 * sds**2 + t * t)
    x = np.linspace(-9.0, 9.0, 3601)
    density = np.sum(weights * np.exp(-0.5 * ((x[:, None] - (1.0 - t) * means) / c) ** 2) / c, axis=1) / math.sqrt(2.0 * math.pi)
    return float(np.sum(density * velocity_floor(x, t, mix)) * (x[1] - x[0]))


@app.function
def step_times(n):
    """The times at which a sampler with n steps asks the network: 1, 1 - 1/n, ..., 1/n."""
    return 1.0 - np.arange(n) / n


@app.function
def euler_path(eps, n, mix):
    """n steps x <- x - v*(x, t) / n from the noise eps at t = 1 (pi0.py, lines 228 and 271). All n + 1 points."""
    x = np.asarray(eps, dtype=float)
    path = [x]
    for t in step_times(n):
        x = x - best_velocity(x, t, mix) / n
        path.append(x)
    return np.array(path)


@app.function
def exact_path(eps, t, mix):
    """Where the exact flow carries the noise eps at the time t. eps and t are numbers or arrays that broadcast.

    In one dimension two paths cannot cross. So each path keeps its quantile: solve P(x_t < x) = Phi(eps) by bisection.
    """
    means, sds, weights = mix
    eps, t = np.broadcast_arrays(np.asarray(eps, dtype=float), np.asarray(t, dtype=float))
    c = np.sqrt((1.0 - t[..., None]) ** 2 * sds**2 + t[..., None] ** 2)
    centers, target = (1.0 - t[..., None]) * means, normal_cdf(eps)
    lo, hi = np.full(eps.shape, -12.0), np.full(eps.shape, 12.0)
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        below = np.sum(weights * normal_cdf((mid[..., None] - centers) / c), axis=-1) < target
        lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
    return 0.5 * (lo + hi)


@app.function
def even_noise(n):
    """n noise values that split the probability of N(0, 1) into n equal parts: Phi^-1((i + 0.5) / n) by bisection."""
    target = (np.arange(n) + 0.5) / n
    lo, hi = np.full(n, -9.0), np.full(n, 9.0)
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        below = normal_cdf(mid) < target
        lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
    return 0.5 * (lo + hi)


@app.function
def sampler_error(n, mix, noise, exact):
    """RMS distance between the actions after n Euler steps and the exact ends, over the given noise values."""
    return float(np.sqrt(np.mean((euler_path(noise, n, mix)[-1] - exact) ** 2)))


@app.function
def hit_share(actions, w):
    """Share of the actions inside the obstacle |a| < w."""
    return float(np.mean(np.abs(np.asarray(actions)) < w))


@app.function
def upstream_time():
    """The constants of line 197 of pi0.py: time = Beta(1.5, 1) * 0.999 + 0.001."""
    return {"alpha": 1.5, "width": 0.999, "low": 0.001}


@app.function
def time_density(t, alpha):
    """Density of t = 0.001 + 0.999 b with b ~ Beta(alpha, 1): alpha b^(alpha - 1) / 0.999. 0 below t = 0.001."""
    u = upstream_time()
    b = (np.asarray(t, dtype=float) - u["low"]) / u["width"]
    return np.where(b > 0.0, alpha * np.maximum(b, 1e-12) ** (alpha - 1.0) / u["width"], 0.0)


@app.function
def share_above(t, alpha):
    """P(time > t) = 1 - ((t - 0.001) / 0.999)^alpha."""
    u = upstream_time()
    return 1.0 - max(0.0, (t - u["low"]) / u["width"]) ** alpha


@app.function
def mean_time(alpha):
    """E[t] = 0.001 + 0.999 alpha / (alpha + 1)."""
    u = upstream_time()
    return u["low"] + u["width"] * alpha / (alpha + 1.0)


@app.function
def measured_call():
    """Measured values of integrations/openpi/README.md, stages 1 to 3.

    pi05_libero on one NVIDIA H200 NVL: milliseconds, and RMS distances in model units over 32 frames.
    The bend of the small two-mode model is 1 for a demonstration and 0 for a straight line into the middle.
    """
    return {"prefix_ms": 18.6, "step_ms": 2.17, "one_to_ten_rms": 0.060, "two_seeds_rms": 0.066,
            "bend_1": 0.08, "bend_10": 0.98}


@app.function
def measured_loss():
    """Flow loss of pi05_libero at fixed times (integrations/openpi/README.md, stage 2): 16 frames, 2 noise draws each."""
    return (0.02, 0.1, 0.3, 0.5, 0.7, 0.9, 0.999), (0.3966, 0.0762, 0.0112, 0.0078, 0.0053, 0.0039, 0.0034)


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("Write the training sample of pi0 in the time convention of the openpi code.",
         "$x_{t}$ = t eps + (1 - t) a with the target u = eps - a. t = 1 is pure noise and t = 0 is the action."),
        ("How do the pi0 paper and the openpi code differ in time?",
         "The paper has noise at 0 and the action at 1: tau = 1 - t. Its target a - eps is the negative of the target in the code. "
         "Both describe the same path and the same Euler step."),
        ("One $x_{t}$ fits a left action and a right action. What does a perfect network answer?",
         "The conditional mean E[eps - a | $x_{t}$]. It is the average over all pairs that can stand behind $x_{t}$, "
         "so it can differ from every single target."),
        ("Why does the flow loss of a perfect network stay above 0?",
         "Many pairs (a, eps) give the same $x_{t}$. The floor is Var(a | $x_{t}$) / $t^{2}$, averaged over $x_{t}$."),
        ("Regression and a flow policy with one step give the same action. Which one, and why?",
         "The mean action. At t = 1 the input is pure noise, so v* = eps - E[a], and one full step gives E[a]."),
        ("When is one Euler step enough?",
         "When the velocity stays constant along the path. That is the case if the observation allows one exact action. "
         "Two possible actions bend the paths, and few steps then land between them."),
        ("From which distribution does pi0 draw the training time, and what is its mean?",
         "t = 0.001 + 0.999 b with b from Beta(1.5, 1). The mean is close to 0.6, so noisy samples come more often."),
        ("Why may the training skip very small times?",
         "A sampler with N steps never asks below t = 1/N. The cut at 0.001 allows up to 1,000 steps."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Squared error picks the mean",
         "For each input, the guess with the smallest mean squared error is the mean of the targets for that input."),
        ("T2", "Bayes: prior times likelihood",
         "Bayes rule: the probability of a cause, given the data, is its prior times the likelihood of the data, "
         "scaled to sum 1."),
        ("T3", "Euler follows the current velocity",
         r"One Euler step of length $\Delta$ moves $x$ by $\Delta$ times the velocity at the current point."),
        ("T4", "Beta of alpha and 1",
         r"A variable $b \sim \mathrm{Beta}(\alpha, 1)$ has $P(b \le x) = x^\alpha$ for every $x$ in $[0, 1]$."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("V", "Best velocity is a conditional mean", ["T1", "T2"]),
        ("O", "One step gives the mean action", ["V", "T3"]),
        ("B", "Two sides bend the paths", ["V", "T3"]),
        ("W", "Beta times favour noisy samples", ["T4"]),
        ("G", "Choose steps and training times", ["O", "B", "W"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "A flow-matching network sees only a point $x_{t}$ and the time t. Many straight training lines "
                    "cross that point. What does a squared error teach the network there?",
         "The mean velocity of those lines", ["The velocity of the likeliest line", "The velocity of one random line",
                                               "A velocity of zero"],
         "A squared error is smallest at the mean of the targets (T1). The network cannot tell the lines apart. "
         "'The likeliest line' would need a loss that rewards the mode, not the mean. "
         "If this was new, read [Diffusion and flow matching](../learning/03_diffusion_flow.py), section 3."),
        ("footing", "Two causes have the same prior. The data is twice as likely under cause A as under cause B. "
                    "What is P(A | data)?",
         "2/3", ["1/2", "2", "1"],
         r"Prior times likelihood, scaled to sum 1 (T2): $\frac{0.5 \cdot 2}{0.5 \cdot 2 + 0.5 \cdot 1} = 2/3$. "
         "1/2 ignores the data. 2 forgets to scale to sum 1. "
         "If this was new, read [Bayes rule](../foundations/04_bayes_rule.py), section 1."),
        (1, "t = 0.25, noise ε = 1 and action a = -1, in the convention of the code. What are $x_{t}$ and the target u?",
         "xₜ = -0.5 and u = 2", ["xₜ = 0.5 and u = 2", "xₜ = -0.5 and u = -2"],
         r"$x_t = 0.25 \cdot 1 + 0.75 \cdot (-1) = -0.5$ and $u = \varepsilon - a = 2$. "
         r"$x_t = 0.5$ swaps the roles of action and noise. $u = -2$ is the target $a - \varepsilon$ of the paper."),
        (1, "At t = 1, which direction does the best velocity v* point to?",
         "To the mean action of all demonstrations", ["To the side of the nearer demonstration",
                                                       "To the action a of this training pair"],
         r"At $t = 1$ the input is pure noise, so it says nothing about the side (T2). "
         r"$v^* = \varepsilon - \mathbb{E}[a]$ points to the mean action (T1). "
         "'The nearer side' needs a smaller t, where $x_{t}$ shows the side."),
        (2, "Two sides at -1 and +1, and the sampler takes N = 1 step. Where do the sampled actions land?",
         "All at 0, inside the obstacle", ["Half near -1, half near +1", "Each at its own noise draw"],
         r"One step from $t = 1$ gives $\varepsilon - v^* = \mathbb{E}[a] = 0$ for every draw (T3). "
         "'Half near each side' is what many steps do."),
        (2, "One right action only: exactly 0.8, with no spread. How many Euler steps reach it exactly?",
         "One step", ["Ten steps", "No finite number"],
         r"The velocity $\varepsilon - 0.8$ stays constant along the straight path, so one Euler step is exact (T3). "
         "'Ten steps' copies the default of openpi, which is for bent paths."),
        (3, "openpi draws training times with α = 1.5. What share of the samples has t > 0.5?",
         "About 65 %", ["About 50 %", "About 35 %", "About 75 %"],
         r"$P(t > 0.5) = 1 - (0.499/0.999)^{1.5} = 0.65$ (T4). 50 % holds for uniform times, $\alpha = 1$. "
         "35 % is the share below 0.5."),
        (3, "The sampler takes N = 10 steps. Below which training time do samples never help it?",
         "Below t = 0.1", ["Below t = 0.001", "Below t = 0.9", "Below t = 0.01"],
         r"The last question of the sampler is at $t = 1/N = 0.1$. "
         "0.001 is the lower cut of the training times, not the last time that the sampler asks."),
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
def grid_posterior(x, t, mix):
    """For the tests: a grid of actions and the weight of each one given x_t = x, from Bayes' rule without any Gaussian formula."""
    a = np.linspace(-4.0, 4.0, 80_001)
    log_weight = np.log(mixture_pdf(a, mix) + 1e-300) - 0.5 * ((x - (1.0 - t) * a) / t) ** 2
    weight = np.exp(log_weight - log_weight.max())
    return a, weight / weight.sum()


@app.function
def test_best_velocity_and_floor_match_a_grid_posterior():
    # Unequal modes as well: the closed form must not rely on the symmetry of the toy.
    uneven = (np.array([-1.2, 0.3, 1.5]), np.array([0.3, 0.15, 0.4]), np.array([0.2, 0.5, 0.3]))
    for mix in (two_sides(1.0, 0.2), uneven):
        for x, t in [(0.1, 0.6), (-0.7, 0.3), (1.4, 0.9), (0.05, 1.0)]:
            a, p = grid_posterior(x, t, mix)
            u = (x - a) / t  # eps - a for the one eps that leads from a to x
            assert abs(np.sum(p * u) - best_velocity(x, t, mix)) < 1e-6
            assert abs(np.sum(p * u**2) - np.sum(p * u) ** 2 - velocity_floor(x, t, mix)) < 1e-6
            # The loss of a guess v is a parabola with its lowest point at v*.
            guesses = np.linspace(-6.0, 6.0, 2401)
            losses = np.array([np.sum(p * (g - u) ** 2) for g in guesses])
            assert abs(guesses[np.argmin(losses)] - best_velocity(x, t, mix)) < 0.0051
            assert np.allclose(losses, (guesses - best_velocity(x, t, mix)) ** 2 + velocity_floor(x, t, mix), atol=1e-5)


@app.function
def test_training_pairs_average_to_the_best_velocity():
    # Draw 1,500,000 pairs (a, eps), keep those with x_t near x, and average the target eps - a.
    # The tolerance is 6 standard errors plus 0.005 for the width of the window. False failure: below 1e-8 for the 3 cases.
    rng = np.random.default_rng(0)
    n, task = 1_500_000, obstacle_task()
    a = rng.choice([-1.0, 1.0], n) * task["d"] + task["s"] * rng.standard_normal(n)
    eps = rng.standard_normal(n)
    for x, t in [(0.1, 0.6), (0.5, 0.5), (-0.8, 0.8)]:
        near = np.abs(noisy_action(a, eps, t) - x) < 0.02
        u = (eps - a)[near]
        assert abs(u.mean() - best_velocity(x, t, two_sides(task["d"], task["s"]))) < 6.0 * u.std() / math.sqrt(u.size) + 0.005


@app.function
def test_one_step_gives_the_regression_answer():
    # Regression: search the constant answer with the lowest squared error over sampled demonstrations.
    # The standard error of the sample mean is 0.0023 and the grid step 0.005. A false failure at 0.02 has a probability below 1e-9.
    rng = np.random.default_rng(1)
    uneven = (np.array([-1.0, 1.0]), np.array([0.2, 0.2]), np.array([0.3, 0.7]))
    a = np.where(rng.random(200_000) < 0.3, -1.0, 1.0) + 0.2 * rng.standard_normal(200_000)
    guesses = np.linspace(-1.5, 1.5, 601)
    regression = guesses[np.argmin([np.mean((a[:20_000] - g) ** 2) for g in guesses])]
    one_step = euler_path(np.array([-2.0, 0.0, 0.7, 2.5]), 1, uneven)[-1]
    assert np.allclose(one_step, mean_and_variance(uneven)[0], atol=1e-12)
    assert abs(regression - one_step[0]) < 0.05 and abs(a.mean() - one_step[0]) < 0.02


@app.function
def test_exact_path_solves_the_flow_equation():
    # Runge-Kutta (order 4) integrates dx/dt = v*(x, t) from t = 1 to t = 0.02. exact_path never uses v*.
    for mix in (two_sides(1.0, 0.2), two_sides(1.6, 0.2), one_side(1.0, 0.2)):
        eps = np.array([-1.7, -0.2, 0.05, 0.4, 2.1])
        x, t, h = eps.copy(), 1.0, -0.98 / 3000
        for _ in range(3000):
            k1 = best_velocity(x, t, mix)
            k2 = best_velocity(x + 0.5 * h * k1, t + 0.5 * h, mix)
            k3 = best_velocity(x + 0.5 * h * k2, t + 0.5 * h, mix)
            k4 = best_velocity(x + h * k3, t + h, mix)
            x, t = x + h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4), t + h
        assert np.allclose(x, exact_path(eps, 0.02, mix), atol=1e-5)
        assert np.allclose(euler_path(eps, 4000, mix)[-1], exact_path(eps, 0.0, mix), atol=5e-3)


@app.function
def test_a_single_action_gives_a_straight_path():
    # Spread 0: the velocity along the path is eps - a everywhere, so one step and many steps agree.
    eps, point = np.linspace(-2.5, 2.5, 11), one_side(0.8, 0.0)
    for t in (1.0, 0.6, 0.1):
        assert np.allclose(best_velocity(noisy_action(0.8, eps, t), t, point), eps - 0.8, atol=1e-12)
    assert np.allclose(euler_path(eps, 1, point)[-1], 0.8, atol=1e-12)
    assert np.allclose(euler_path(eps, 7, point)[-1], 0.8, atol=1e-12)
    # With spread s, the exact end is mu + s eps and one step gives mu. So the one-step error is s times the RMS of eps.
    noise = np.linspace(-2.0, 2.0, 41)
    error = sampler_error(1, one_side(0.8, 0.2), noise, exact_path(noise, 0.0, one_side(0.8, 0.2)))
    assert abs(error - 0.2 * math.sqrt(np.mean(noise**2))) < 1e-9


@app.function
def test_the_euler_error_halves_when_the_steps_double():
    noise = even_noise(200)
    for mix in (two_sides(1.0, 0.2), one_side(1.0, 0.2)):
        exact = exact_path(noise, 0.0, mix)
        ratio = sampler_error(200, mix, noise, exact) / sampler_error(400, mix, noise, exact)
        assert 1.8 < ratio < 2.2


@app.function
def test_the_two_time_conventions_give_the_same_step():
    # Paper: A_tau = tau a + (1 - tau) eps, target a - eps, step A + delta v, tau = 0.999 (1 - b) with b ~ Beta(1.5, 1).
    rng, u = np.random.default_rng(2), upstream_time()
    a, eps, b = rng.normal(size=100), rng.normal(size=100), rng.beta(u["alpha"], 1.0, size=100)
    t, tau = u["low"] + u["width"] * b, 0.999 * (1.0 - b)
    assert np.allclose(t, 1.0 - tau, atol=1e-12)
    assert np.allclose(noisy_action(a, eps, t), tau * a + (1.0 - tau) * eps, atol=1e-12)
    code_step = noisy_action(a, eps, t) + (-1.0 / 10) * (eps - a)
    paper_step = tau * a + (1.0 - tau) * eps + (1.0 / 10) * (a - eps)
    assert np.allclose(code_step, paper_step, atol=1e-12)


@app.function
def test_step_times_match_the_upstream_loop():
    # The loop of pi0.py, lines 271 to 278: ask at `time`, add dt, stop when time < -dt / 2.
    for n in (1, 3, 10, 50):
        dt, time, asked = -1.0 / n, 1.0, []
        while time >= -dt / 2:
            asked.append(time)
            time += dt
        assert len(asked) == n and np.allclose(asked, step_times(n), atol=1e-12)


@app.function
def test_training_times_match_sampled_times():
    # 200,000 draws with the generator of NumPy, transformed as in line 197 of pi0.py.
    # Dvoretzky-Kiefer-Wolfowitz: a CDF gap above 0.01 has a probability below 2 exp(-2 n 0.01^2) = 9e-18 for each alpha.
    rng, u = np.random.default_rng(3), upstream_time()
    grid = np.linspace(0.01, 0.99, 50)
    for alpha in (1.0, u["alpha"], 3.0):
        t = np.sort(rng.beta(alpha, 1.0, size=200_000) * u["width"] + u["low"])
        above = 1.0 - np.searchsorted(t, grid, side="right") / t.size
        assert np.max(np.abs(above - [share_above(g, alpha) for g in grid])) < 0.01
        # The standard deviation of t is below 0.3, so the standard error is below 0.0007.
        assert abs(t.mean() - mean_time(alpha)) < 0.005
        fine = np.linspace(u["low"], 1.0, 200_001)
        assert abs(np.trapezoid(time_density(fine, alpha), fine) - 1.0) < 1e-4


@app.function
def test_loss_floor_matches_sampled_losses():
    # Average (eps - a - v*)^2 over 400,000 pairs. Tolerance: 6 standard errors, false failure below 1e-8 for the 6 cases.
    rng, task = np.random.default_rng(4), obstacle_task()
    for mix in (two_sides(task["d"], task["s"]), one_side(task["d"], task["s"])):
        a = rng.choice(mix[0], 400_000) + task["s"] * rng.standard_normal(400_000)
        eps = rng.standard_normal(400_000)
        for t in (0.15, 0.5, 1.0):
            losses = (eps - a - best_velocity(noisy_action(a, eps, t), t, mix)) ** 2
            assert abs(losses.mean() - loss_floor(t, mix)) < 6.0 * losses.std() / math.sqrt(losses.size)
        assert abs(loss_floor(1.0, mix) - mean_and_variance(mix)[1]) < 1e-9
    # One mode: the closed form s^2 / ((1 - t)^2 s^2 + t^2).
    for t in (0.05, 0.3, 0.8):
        s = task["s"]
        assert abs(loss_floor(t, one_side(task["d"], s)) - s * s / ((1.0 - t) ** 2 * s * s + t * t)) < 1e-9


@app.function
def test_quiz_answers():
    # Footing 1: the mean of the targets (x - a) / t over a grid posterior equals best_velocity (T1).
    mix = two_sides(1.0, 0.2)
    a, p = grid_posterior(0.3, 0.6, mix)
    assert abs(float(np.sum(p * (0.3 - a) / 0.6)) - float(best_velocity(0.3, 0.6, mix))) < 1e-6
    # Footing 2: equal priors and a likelihood ratio of 2 give 2/3.
    assert abs(0.5 * 2.0 / (0.5 * 2.0 + 0.5 * 1.0) - 2.0 / 3.0) < 1e-12
    # Section 1: x_t = -0.5, u = 2; with the roles swapped x_t = 0.5; the paper's target is -2.
    assert abs(noisy_action(-1.0, 1.0, 0.25) + 0.5) < 1e-12 and abs(noisy_action(1.0, -1.0, 0.25) - 0.5) < 1e-12
    assert 1.0 - (-1.0) == 2.0 and -1.0 - 1.0 == -2.0
    # Section 1: at t = 1 the mean action given x is E[a] = 0 for every x.
    assert np.allclose(mean_action(np.array([-2.0, 0.3, 1.7]), 1.0, mix), 0.0, atol=1e-12)
    # Section 2: one step lands every draw at 0, inside the obstacle; one exact action is reached in one step.
    ends = euler_path(even_noise(50), 1, mix)[-1]
    assert np.allclose(ends, 0.0, atol=1e-12) and hit_share(ends, obstacle_task()["w"]) == 1.0
    assert np.allclose(euler_path(np.array([-1.3, 0.4, 2.0]), 1, one_side(0.8, 0.0))[-1], 0.8, atol=1e-12)
    # Section 3: P(t > 0.5) = 0.65 for alpha = 1.5, 0.50 for alpha = 1; the last asked time for N = 10 is 0.1.
    assert abs(share_above(0.5, 1.5) - 0.65) < 0.005 and abs(share_above(0.5, 1.0) - 0.50) < 0.005
    assert abs(1.0 - share_above(0.5, 1.5) - 0.35) < 0.005
    assert abs(float(step_times(10).min()) - 0.1) < 1e-12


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
    # The noise draw is the uncertainty. The demonstrations are data. Times, step counts and thresholds are model numbers.
    UNCERTAINTY = {"light": "#b45b1b", "dark": "#ffad66"}
    DATA = {"light": "#147a68", "dark": "#5ed5bd"}
    WEIGHT = {"light": "#a23b78", "dark": "#f08bc2"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    return DATA, MODEL, ObservablePlot, TangleLatex, UNCERTAINTY, WEIGHT, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # pi0: an action chunk as a flow from noise

    A robot policy sees camera images, a sentence and its own state. It must answer with the next actions, the action chunk.
    Often more than one answer is right: a hand can pass a cup on the left or on the right.
    The model $\pi_0$ starts from random numbers and moves them in a few steps to one of the right answers.

    | Where this idea lives in the repository | File |
    |:---|:---|
    | The real model opened up: one call in steps, with measured numbers | [`integrations/openpi/README.md`](../../integrations/openpi/README.md) |
    | A small model with the structure of $\pi_0$ that trains on a CPU | [`integrations/openpi/tiny_pi.py`](../../integrations/openpi/tiny_pi.py) |
    | Flow matching for robot actions, as a lesson | [`fundamentals/flow_matching/README.md`](../../fundamentals/flow_matching/README.md) |
    | The general theory: noise schedules, diffusion, flow matching | [`interactive_math/learning/03_diffusion_flow.py`](../learning/03_diffusion_flow.py) |

    | Source on the web | Link |
    |:---|:---|
    | $\pi_0$: Black et al. (2024), section IV and appendix B | [arXiv 2410.24164](https://arxiv.org/abs/2410.24164) |
    | Training loss in openpi | [`pi0.py`, lines 189 to 214](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/models/pi0.py#L189-L214) |
    | Sampler in openpi | [`pi0.py`, lines 217 to 279](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/models/pi0.py#L217-L279) |

    The real chunk has $H$ actions with 32 numbers each. The mixture, the target and the step act on each number in the same way.
    So this notebook uses one number $a$: the side offset of the path at an obstacle. $\varepsilon$ is a noise draw from $\mathcal{N}(0, 1)$.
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
    _task = obstacle_task()
    mo.md(rf"""
    ## 1. One training sample, and the best answer

    Often two actions are right. A regression to one number lands between them, so $\pi_0$ learns a way from noise to an action.
    What can one training sample teach about that way? Training takes one action $a$ of a demonstration, one noise draw $\varepsilon$ and one time $t$.
    It mixes the action and the noise. The network sees the mixture $x_t$, the time and the observation.
    It must name the direction from the action to the noise:

    $$x_t = t\,\varepsilon + (1 - t)\,a, \qquad u = \varepsilon - a, \qquad L = \big(v_\theta(x_t, t, o) - u\big)^2.$$

    The code of openpi and the paper count the time in opposite directions. This notebook follows the code.
    A comment above line 228 of `pi0.py` names the difference.

    | | Code of openpi, and here | Paper, section IV |
    |:---|:---|:---|
    | Pure noise | $t = 1$ | $\tau = 0$ |
    | Clean action | $t = 0$ | $\tau = 1$ |
    | Noisy action | $t\,\varepsilon + (1 - t)\,a$ | $\tau\,a + (1 - \tau)\,\varepsilon$ |
    | Target | $\varepsilon - a$ | $a - \varepsilon$ |
    | One step of the sampler | $x - v/N$ | $x + \delta\,v$ |

    The network never sees $a$ and $\varepsilon$ apart. One mixture $x_t$ can come from a left pass or from a right pass.
    A squared error then rewards the average over all pairs that fit (T1). Bayes rule (T2) weighs the pairs:

    $$v^*(x, t) = \mathbb{{E}}[\varepsilon - a \mid x_t = x] = \frac{{x - \mathbb{{E}}[a \mid x_t = x]}}{{t}}.$$

    In the toy, half of the demonstrations pass at $-{_task["d"]:.0f}$ and half at $+{_task["d"]:.0f}$, with the spread ${_task["s"]:.1f}$.
    The obstacle covers $|a| < {_task["w"]:.1f}$.

    Drag the colored numbers sideways. Click a number to type a value.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, TangleLatex, UNCERTAINTY, mo):
    sample_widget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"x_t &= \note{nt}{\tangle{t}} \cdot \varepsilon + (1 - \tangle{t}) \cdot a \\"
                r"u &= \varepsilon - a, \quad \varepsilon = \note{ne}{\tangle{eps}}, \quad a = \note{na}{\tangle{a}}"
                r"\end{aligned}"
            ),
            parameters={
                "t": {"value": 0.6, "min_value": 0.05, "max_value": 1.0, "step": 0.05, "digits": 2, "color": MODEL},
                "eps": {"value": -0.5, "min_value": -2.5, "max_value": 2.5, "step": 0.1, "digits": 1, "color": UNCERTAINTY},
                "a": {"value": 1.0, "min_value": -1.6, "max_value": 1.6, "step": 0.1, "digits": 1, "color": DATA},
            },
            notes={
                "nt": "time: 1 is noise, 0 is the action",
                "ne": "noise draw",
                "na": "action of the demonstration",
            },
            theme="light",
        )
    )
    return (sample_widget,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, sample_widget):
    _v, _task = sample_widget.values, obstacle_task()
    _mix = two_sides(_task["d"], _task["s"])
    sample_x = float(noisy_action(_v["a"], _v["eps"], _v["t"]))
    sample_v = float(best_velocity(sample_x, _v["t"], _mix))
    sample_floor = float(velocity_floor(sample_x, _v["t"], _mix))
    sample_mean = float(mean_action(sample_x, _v["t"], _mix))
    sample_shares = explain(sample_x, _v["t"], _mix)[2]
    _a = np.linspace(-2.0, 2.0, 401)
    _means, _sds, _shares = explain(sample_x, _v["t"], _mix)
    _names = ["all demonstrations", "actions that fit this x"]
    _curves = [{"a": float(_x), "p": float(_p), "curve": _n}
               for _n, _m in zip(_names, (_mix, (_means, _sds, _shares))) for _x, _p in zip(_a, mixture_pdf(_a, _m))]
    _top = 1.12 * max(_r["p"] for _r in _curves)
    _dots = [{"a": _v["a"], "what": "a", "color": "#147a68"}, {"a": sample_mean, "what": "mean", "color": "#246bce"}]
    actions_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 42, marginBottom: 40,
            color: { legend: true, domain: names, range: ["#147a68", "#246bce"] },
            x: { domain: [-2, 2], label: "action a (side offset)" },
            y: { domain: [0, top], grid: true, label: "density" },
            marks: [
                Plot.rect([0], { x1: -w, x2: w, y1: 0, y2: top, fill: "#444444", fillOpacity: 0.13 }),
                Plot.text([0], { x: 0, y: top, text: () => "obstacle", dy: 9, dx: 30, textAnchor: "start", fill: "#444444", fontSize: 12 }),
                Plot.areaY(curves.filter(d => d.curve === names[0]), { x: "a", y: "p", fill: "#147a68", fillOpacity: 0.18 }),
                Plot.line(curves, { x: "a", y: "p", z: "curve", stroke: "curve", strokeWidth: 2.2 }),
                Plot.ruleX([regression], { stroke: "#b45b1b", strokeWidth: 2, strokeDasharray: "5,3" }),
                Plot.ruleY([0]),
                Plot.dot(dots, { x: "a", y: 0, fill: "color", stroke: "white", r: 7 }),
            ],
        })
        """,
        variables={"curves": _curves, "names": _names, "dots": _dots, "w": _task["w"], "top": _top,
                   "regression": mean_and_variance(_mix)[0]},
        width=420,
        height=300,
    )
    _guess = np.linspace(sample_v - 3.0, sample_v + 3.0, 121)
    _u = _v["eps"] - _v["a"]
    _parabola = [{"v": float(_g), "loss": float((_g - sample_v) ** 2 + sample_floor)} for _g in _guess]
    _reach = [min(sample_v - 3.0, _u - 0.3), max(sample_v + 3.0, _u + 0.3)]
    guess_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 45, marginBottom: 40,
            x: { domain: reach, label: "guess v of the network" },
            y: { domain: [0, top], grid: true, label: "mean squared error at this x" },
            marks: [
                Plot.ruleY([floor], { stroke: "#888888", strokeDasharray: "4,3" }),
                Plot.line(parabola, { x: "v", y: "loss", stroke: "#222222", strokeWidth: 2.4 }),
                Plot.ruleX([target], { stroke: "#147a68", strokeWidth: 2 }),
                Plot.text([target], { x: d => d, y: top, text: () => "target u", dx: 5, dy: 8, textAnchor: "start", fill: "#147a68", fontSize: 12 }),
                Plot.dot([best], { x: d => d, y: floor, fill: "#246bce", stroke: "white", r: 7 }),
                Plot.text([best], { x: d => d, y: floor, text: () => "v*", dy: 16, fill: "#246bce", fontSize: 13 }),
                Plot.ruleY([0]),
            ],
        })
        """,
        variables={"parabola": _parabola, "floor": sample_floor, "best": sample_v, "target": _u, "reach": _reach,
                   "top": sample_floor + 9.5},
        width=380,
        height=300,
    )
    mo.vstack(
        [
            sample_widget,
            mo.hstack([actions_plot, guess_plot], justify="start", align="end", gap=1),
            mo.md(
                r"""
                Left: the demonstrations (teal) and the actions that can stand behind this $x_t$ (blue).
                The teal dot is your action, and the blue dot is the mean of the blue curve. The dashed orange line is the answer of regression.
                Right: the mean squared error of each possible guess $v$ at this $x_t$. The dashed gray line is the floor.
                """
            ),
        ],
        gap=0.6,
    )
    return sample_floor, sample_mean, sample_shares, sample_v, sample_x


@app.cell(hide_code=True)
def _(mo, sample_floor, sample_mean, sample_shares, sample_v, sample_widget, sample_x):
    _v, _task = sample_widget.values, obstacle_task()
    _mix = two_sides(_task["d"], _task["s"])
    _regression = mean_and_variance(_mix)[0] + 0.0
    _inside = float(np.diff(0.5 * normal_cdf((np.array([-_task["w"], _task["w"]]) - _task["d"]) / _task["s"])
                            + 0.5 * normal_cdf((np.array([-_task["w"], _task["w"]]) + _task["d"]) / _task["s"]))[0])
    _u = _v["eps"] - _v["a"]
    mo.md(rf"""
    **Analogy.** You see a car at a junction and must point back to its garage. Two garages are possible.
    If you pay for the squared error, you point between them. Near one garage, you point at that one.

    **Do.** Predict first, then drag to check:

    1. Drag $t$ to 1. Which actions still fit $x_t$? Compare the blue curve with the teal one.
    2. Keep $a = 1$ and drag $t$ slowly down to 0.2. When does the blue curve lose its left peak?
    3. At $t = 0.6$, drag $\varepsilon$ until the blue dot leaves the obstacle. Does the floor rise or fall?

    **Observe.** The network sees $x_t = {sample_x:.3f}$. A left pass explains it with probability ${sample_shares[0]:.3f}$, a right pass with ${sample_shares[1]:.3f}$.
    Your pair has the target $u = {_u:.2f}$. The best guess is $v^* = {sample_v:.3f}$, and its mean squared error is ${sample_floor:.3f}$.
    So the loss does not reach 0, even for a perfect network.
    From here, one jump $x_t - t\,v^*$ leads to ${sample_mean:.3f}$: the mean of the blue curve.

    | Policy | Answer | What the robot does |
    |:---|:---|:---|
    | Regression on the action | always $\mathbb{{E}}[a] = {_regression:.2f}$ | {"It drives into the obstacle." if abs(_regression) < _task["w"] else "It passes the obstacle."} |
    | Flow policy at the start, $t = 1$ | also points to $\mathbb{{E}}[a]$ | It only starts to move. |
    | Flow policy later, small $t$ | points to one side | It passes the obstacle. |

    Only {100.0 * _inside:.2f} % of the demonstrations lie inside the obstacle, but the mean action lies in its center.
    The flow policy also learns a mean. It is the mean for the present $x_t$, and a smaller $t$ shows more of the side.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_sample = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_sample])
    return (check_sample,)


@app.cell(hide_code=True)
def _(check_sample, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_sample.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    _m = measured_call()
    mo.md(rf"""
    ## 2. From noise to an action in N steps

    Section 1 gives the best velocity at every point. How does a sampler turn velocities into an action?
    It starts at $t = 1$ with a noise draw and walks to $t = 0$.
    Each Euler step asks the network for the velocity and moves $1/N$ of the way against it (T3):

    $$x \leftarrow x - \tfrac1N\, v^*(x, t), \qquad t = 1,\; 1 - \tfrac1N,\; \dots,\; \tfrac1N.$$

    The default of openpi is $N = 10$. The model reads the images and the prompt once and keeps the result.
    Each step runs only the small action expert. On one measured GPU, the call takes about ${_m["prefix_ms"]} + {_m["step_ms"]}\,N$ milliseconds.
    Source: [`integrations/openpi/README.md`](../../integrations/openpi/README.md), stage 1.

    An Euler step assumes that the velocity stays the same until the next question.
    If one exact action is right, this is true: the path is a straight line, and one step is enough.
    If two actions are right, the first velocity points between them. The path must turn later, and few steps miss the turn.

    Here the velocity $v^*$ is exact. So every error in the plots comes from the number of steps, not from the training.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, TangleLatex, UNCERTAINTY, mo):
    steps_widget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"x &\leftarrow x - \tfrac{1}{N}\, v^*(x, t), \quad N = \note{nn}{\tangle{N}}, \quad x_1 = \varepsilon = \note{ne}{\tangle{eps}} \\"
                r"a &\sim \tfrac12\, \mathcal{N}(-\tangle{d},\ 0.2^2) + \tfrac12\, \mathcal{N}(\note{nd}{\tangle{d}},\ 0.2^2)"
                r"\end{aligned}"
            ),
            parameters={
                "N": {"value": 3, "min_value": 1, "max_value": 40, "step": 1, "digits": 0, "color": MODEL},
                "eps": {"value": 0.4, "min_value": -2.5, "max_value": 2.5, "step": 0.1, "digits": 1, "color": UNCERTAINTY},
                "d": {"value": 1.0, "min_value": 0.0, "max_value": 2.0, "step": 0.1, "digits": 1, "color": DATA},
            },
            notes={
                "nn": "steps from noise to action",
                "ne": "noise draw of the black path",
                "nd": "offset of each side",
            },
            theme="light",
        )
    )
    return (steps_widget,)


@app.cell(hide_code=True)
def _():
    noise_draws = even_noise(200)
    return (noise_draws,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, noise_draws, steps_widget):
    _v, _task = steps_widget.values, obstacle_task()
    _n, _d, _eps = int(round(_v["N"])), _v["d"], _v["eps"]
    _two, _one = two_sides(_d, _task["s"]), one_side(_d, _task["s"])
    step_ends = euler_path(noise_draws, _n, _two)[-1]
    _mine = euler_path(_eps, _n, _two)
    # Top view: the offset a at the obstacle gives the whole path a sin(pi s).
    _s = np.linspace(0.0, 1.0, 41)
    _rows = lambda _ends: [{"s": float(_q), "y": float(_e * math.sin(math.pi * _q)), "id": _j}
                           for _j, _e in enumerate(_ends) for _q in _s]
    top_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 40, marginBottom: 40, marginTop: 28,
            x: { domain: [0, 1], label: "way from the start to the goal", ticks: 5 },
            y: { domain: [-2.7, 2.7], grid: true, label: "side offset" },
            marks: [
                Plot.line(paths, { x: "s", y: "y", z: "id", stroke: "#246bce", strokeOpacity: 0.45, strokeWidth: 1.3, clip: true }),
                Plot.line(demos, { x: "s", y: "y", z: "id", stroke: "#147a68", strokeWidth: 2, strokeDasharray: "5,4" }),
                Plot.rect([0], { x1: 0.46, x2: 0.54, y1: -w, y2: w, fill: "#444444", rx: 4 }),
                Plot.line(mine, { x: "s", y: "y", stroke: "#222222", strokeWidth: 3, clip: true }),
            ],
        })
        """,
        variables={"paths": _rows(step_ends[4::8]), "demos": _rows([-_d, _d]), "mine": _rows([_mine[-1]]), "w": _task["w"]},
        width=330,
        height=310,
    )
    _t = np.linspace(0.004, 1.0, 140)
    _flow = exact_path(_eps, _t, _two)
    _exact = np.array([float(best_velocity(_x, _q, _two)) for _x, _q in zip(_flow, _t)])
    _single = np.array([float(best_velocity(_x, _q, _one)) for _x, _q in zip(exact_path(_eps, _t, _one), _t)])
    _times = step_times(_n)
    _used = (_mine[:-1] - _mine[1:]) * _n
    _names = ["two sides", "right side only"]
    _lines = [{"t": float(_a), "v": float(_b), "curve": _c} for _c, _vs in zip(_names, (_exact, _single)) for _a, _b in zip(_t, _vs)]
    velocity_range = [float(np.ptp(_exact)), float(np.ptp(_single))]
    _all = np.concatenate([_exact, _single, _used])
    velocity_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 40, marginBottom: 40,
            color: { legend: true, domain: names, range: ["#222222", "#b45b1b"] },
            x: { domain: [1, 0], label: "time t", labelAnchor: "center" },
            y: { domain: [low, high], grid: true, label: "velocity along your path" },
            marks: [
                Plot.rect(steps, { x1: "t1", x2: "t2", y1: 0, y2: "v", fill: "#6f5cbd", fillOpacity: 0.22 }),
                Plot.line(lines, { x: "t", y: "v", z: "curve", stroke: "curve", strokeWidth: 2.4 }),
                Plot.dot(steps, { x: "t1", y: "v", fill: "#6f5cbd", stroke: "white", r: 4.5 }),
                Plot.ruleY([0]),
            ],
        })
        """,
        variables={"lines": _lines, "names": _names,
                   "steps": [{"t1": float(_a), "t2": float(_a - 1.0 / _n), "v": float(_b)} for _a, _b in zip(_times, _used)],
                   "low": float(min(_all.min(), 0.0) - 0.3), "high": float(max(_all.max(), 0.0) + 0.3)},
        width=345,
        height=310,
    )
    _counts = sorted({1, 2, 3, 5, 7, 10, 14, 20, 28, 40, _n})
    _errors = []
    error_now = {}
    for _name, _mix in zip(_names, (_two, _one)):
        _ends = exact_path(noise_draws, 0.0, _mix)
        for _k in _counts:
            _e = sampler_error(_k, _mix, noise_draws, _ends)
            _errors.append({"n": _k, "e": max(_e, 1e-4), "curve": _name})
            if _k == _n:
                error_now[_name] = _e
    error_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 45, marginBottom: 40,
            color: { legend: true, domain: names, range: ["#222222", "#b45b1b"] },
            x: { type: "log", domain: [0.9, 45], ticks: [1, 2, 5, 10, 20, 40], tickFormat: "d", label: "steps N" },
            y: { type: "log", domain: [0.002, 3], ticks: [0.01, 0.1, 1], tickFormat: "~g", grid: true, label: "RMS error of the action" },
            marks: [
                Plot.ruleX([now], { stroke: "#6f5cbd", strokeWidth: 1.5 }),
                Plot.line(errors, { x: "n", y: "e", z: "curve", stroke: "curve", strokeWidth: 2.4, clip: true }),
                Plot.dot(errors.filter(d => d.n === now), { x: "n", y: "e", fill: "curve", stroke: "white", r: 6, clip: true }),
            ],
        })
        """,
        variables={"errors": _errors, "names": _names, "now": _n},
        width=345,
        height=310,
    )
    step_mine = {"end": float(_mine[-1]), "exact": float(exact_path(_eps, 0.0, _two)), "first": float(_used[0])}
    mo.vstack(
        [
            steps_widget,
            mo.hstack([top_plot, velocity_plot, error_plot], justify="start", align="end", gap=0.5),
            mo.md(
                rf"""
                Left: top view of the paths after $N = {_n}$ steps, for {step_ends[4::8].size} evenly spread noise draws (blue). Black is your draw.
                The dashed teal paths are the two typical demonstrations. The gray block is the obstacle.
                Center: the exact velocity along the path of your draw. A flat line is a straight path.
                The purple bars are the velocities that your $N$ steps use. Their total area is the whole move.
                Right: the RMS distance to the exact action over {noise_draws.size} noise draws.
                """
            ),
        ],
        gap=0.6,
    )
    return error_now, step_ends, step_mine, velocity_range


@app.cell(hide_code=True)
def _(error_now, mo, noise_draws, step_ends, step_mine, steps_widget, velocity_range):
    _v, _task, _m = steps_widget.values, obstacle_task(), measured_call()
    _n, _d = int(round(_v["N"])), _v["d"]
    _two = two_sides(_d, _task["s"])
    _share = lambda _k: 100.0 * hit_share(euler_path(noise_draws, _k, _two)[-1], _task["w"])
    _ms = lambda _k: _m["prefix_ms"] + _m["step_ms"] * _k
    mo.md(rf"""
    **Analogy.** You drive in fog and look at the map once for each kilometre.
    On a straight road, one look is enough. Before a fork, a driver with few looks runs into the middle of the fork.

    **Do.** Predict first, then drag to check:

    1. Set $N = 1$. Where do all the blue paths go, whatever the noise is?
    2. Raise $N$ from 1 to 10. Which draws reach a side last: those near $\varepsilon = 0$ or the large ones?
    3. Set $d = 0$, then raise it to 2. Which of the two error curves moves, and why does the other one stay?

    **Observe.** Your draw ends at ${step_mine["end"]:.3f}$ after {_n} {"step" if _n == 1 else "steps"}. The exact flow ends at ${step_mine["exact"]:.3f}$.
    The first velocity is ${step_mine["first"]:.3f}$. It points to the mean action 0, because at $t = 1$ the noise says nothing about the side.
    Along the exact path the velocity changes by ${velocity_range[0]:.2f}$. With one side only, it changes by ${velocity_range[1]:.2f}$.

    | Steps | Paths inside the obstacle | Time of the real call |
    |---:|---:|---:|
    | 1 | {_share(1):.0f} % | {_ms(1):.1f} ms |
    | {_n} (yours) | {100.0 * hit_share(step_ends, _task["w"]):.0f} % | {_ms(_n):.1f} ms |
    | 10 (default) | {_share(10):.0f} % | {_ms(10):.1f} ms |

    At your $N$, the RMS error is ${error_now["two sides"]:.3f}$ with two sides and ${error_now["right side only"]:.3f}$ with one side.
    One step loses the spread of the demonstrations in both cases. With two sides it also loses the choice.

    Two measurements of the repository fit this picture. The checkpoint `pi05_libero` has nearly one answer for each training frame.
    There, 1 step and 10 steps differ by {_m["one_to_ten_rms"]:.3f} RMS, less than two noise draws do ({_m["two_seeds_rms"]:.3f}).
    The small model of the lesson learns a task with two good paths. Its path has {100.0 * _m["bend_1"]:.0f} % of the full bend after 1 step, and {100.0 * _m["bend_10"]:.0f} % after 10 steps.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_steps = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_steps])
    return (check_steps,)


@app.cell(hide_code=True)
def _(check_steps, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_steps.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    _u = upstream_time()
    mo.md(rf"""
    ## 3. Which times the training sees

    Each training sample needs a time $t$, and the budget of samples is fixed. Which times deserve the most samples?
    openpi does not draw the time uniformly. It takes a number $b$ from a Beta distribution and maps it:

    $$t = {_u["low"]} + {_u["width"]}\, b, \qquad b \sim \mathrm{{Beta}}(\alpha, 1), \qquad \alpha = {_u["alpha"]}.$$

    The cumulative distribution of $b$ is $b^\alpha$ (T4), so its density is $\alpha\, b^{{\alpha - 1}}$. For $\alpha = {_u["alpha"]}$ it grows like $\sqrt{{t}}$, and the mean time is {mean_time(_u["alpha"]):.3f}.
    So training sees noisy samples more often than nearly clean ones. Source:
    [`pi0.py`, line 197](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/models/pi0.py#L197).

    Appendix B of the paper gives the reason. Near pure noise, the network must know the mean action for this observation.
    The authors call this much harder than to predict the mean image for a caption. A robot observation says much more about the answer.
    The lowest times are not necessary: a sampler with $N$ steps asks for the last time at $t = 1/N$.
    The cut at {_u["low"]} allows up to 1,000 steps.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, WEIGHT, mo):
    time_widget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"P(t > \note{nT}{\tangle{T}}) &= 1 - \left(\frac{\tangle{T} - 0.001}{0.999}\right)^{\note{na}{\tangle{alpha}}} \\[6pt]"
                r"t_{\text{last}} &= 1/N, \quad N = \note{nn}{\tangle{N}}"
                r"\end{aligned}"
            ),
            parameters={
                "T": {"value": 0.5, "min_value": 0.05, "max_value": 0.95, "step": 0.05, "digits": 2, "color": MODEL},
                "alpha": {"value": upstream_time()["alpha"], "min_value": 1.0, "max_value": 4.0, "step": 0.1, "digits": 1, "color": WEIGHT},
                "N": {"value": 10, "min_value": 2, "max_value": 50, "step": 1, "digits": 0, "color": MODEL},
            },
            notes={
                "nT": "threshold on the time",
                "na": r"$\alpha$: 1 gives uniform times",
                "nn": "steps of the sampler",
            },
            theme="light",
        )
    )
    return (time_widget,)


@app.cell(hide_code=True)
def _():
    floor_times = np.round(np.concatenate([np.linspace(0.02, 0.2, 10), np.linspace(0.25, 1.0, 16)]), 3)
    floor_curves = {
        "two sides": [loss_floor(float(_t), two_sides(obstacle_task()["d"], obstacle_task()["s"])) for _t in floor_times],
        "right side only": [loss_floor(float(_t), one_side(obstacle_task()["d"], obstacle_task()["s"])) for _t in floor_times],
    }
    return floor_curves, floor_times


@app.cell(hide_code=True)
def _(ObservablePlot, floor_curves, floor_times, mo, time_widget):
    _v = time_widget.values
    _t = np.linspace(0.002, 1.0, 250)
    _density = [{"t": float(_a), "p": float(_b)} for _a, _b in zip(_t, time_density(_t, _v["alpha"]))]
    density_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 42, marginBottom: 40,
            x: { domain: [0, 1], label: "time t (0: action, 1: noise)" },
            y: { domain: [0, 4.2], grid: true, label: "density of the training times" },
            marks: [
                Plot.areaY(density.filter(d => d.t >= T), { x: "t", y: "p", fill: "#a23b78", fillOpacity: 0.2 }),
                Plot.line(density, { x: "t", y: "p", stroke: "#a23b78", strokeWidth: 2.6 }),
                Plot.line([[0, 1], [1, 1]], { stroke: "#888888", strokeWidth: 1.5, strokeDasharray: "5,4" }),
                Plot.ruleX([T], { stroke: "#6f5cbd", strokeWidth: 2 }),
                Plot.ruleY([0]),
                Plot.ruleX(asked, { x: d => d, y1: 0, y2: 0.22, stroke: "#222222", strokeWidth: 2 }),
            ],
        })
        """,
        variables={"density": _density, "T": _v["T"], "asked": [float(_q) for _q in step_times(int(round(_v["N"])))]},
        width=400,
        height=300,
    )
    _names = [*floor_curves, "pi05_libero, measured"]
    _floors = [{"t": float(_a), "l": float(_b), "curve": _c} for _c, _ls in floor_curves.items() for _a, _b in zip(floor_times, _ls)]
    _now = [{"t": _v["T"], "l": float(np.interp(_v["T"], floor_times, _ls)), "curve": _c} for _c, _ls in floor_curves.items()]
    floor_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 48, marginBottom: 40,
            color: { legend: true, domain: names, range: ["#222222", "#b45b1b", "#147a68"] },
            x: { domain: [0, 1.01], label: "time t (0: action, 1: noise)" },
            y: { type: "log", domain: [0.002, 3], ticks: [0.01, 0.1, 1], tickFormat: "~g", grid: true, label: "loss for each number" },
            marks: [
                Plot.ruleX([T], { stroke: "#6f5cbd", strokeWidth: 2 }),
                Plot.line(floors, { x: "t", y: "l", z: "curve", stroke: "curve", strokeWidth: 2.4 }),
                Plot.dot(now, { x: "t", y: "l", fill: "curve", stroke: "white", r: 5.5 }),
                Plot.dot(measured, { x: "t", y: "l", fill: "#147a68", r: 4 }),
            ],
        })
        """,
        variables={"floors": _floors, "now": _now, "names": _names, "T": _v["T"],
                   "measured": [{"t": _a, "l": _b} for _a, _b in zip(*measured_loss())]},
        width=420,
        height=300,
    )
    mo.vstack(
        [
            time_widget,
            mo.hstack([density_plot, floor_plot], justify="start", align="end", gap=1),
            mo.md(
                r"""
                Left: the density of the training times (magenta) against a uniform draw (dashed gray). The colored area is $P(t > T)$.
                The black ticks are the times at which a sampler with $N$ steps asks the network.
                Right: the lowest possible loss at each time, for the toy with two sides and with one side.
                The teal dots are the measured loss of a trained model.
                """
            ),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(floor_curves, floor_times, mo, time_widget):
    _v, _u = time_widget.values, upstream_time()
    _last = 1.0 / int(round(_v["N"]))
    _row = lambda _a: (f"{100.0 * share_above(_v['T'], _a):.1f} %", f"{mean_time(_a):.3f}", f"{100.0 * (1.0 - share_above(_last, _a)):.1f} %")
    _at = {_c: float(np.interp(_v["T"], floor_times, _ls)) for _c, _ls in floor_curves.items()}
    _times, _losses = measured_loss()
    mo.md(rf"""
    **Analogy.** A student trains for an exam with ten questions. The first question decides all later ones.
    So the student practises the start more often. Questions that the exam never asks get little practice.

    **Do.** Predict first, then drag to check:

    1. Keep $\alpha = 1.5$ and drag $T$ to the value that splits the samples in two halves.
    2. Set $\alpha = 1$. How does the share of samples below $1/N$ change?
    3. Raise $N$ to 50. Which samples become useful that were useless for $N = 10$?

    **Observe.**

    | Draw | $P(t > {_v["T"]:.2f})$ | Mean time | Share below $1/N = {_last:.3f}$ |
    |:---|---:|---:|---:|
    | Yours, $\alpha = {_v["alpha"]:.1f}$ | {" | ".join(_row(_v["alpha"]))} |
    | openpi, $\alpha = {_u["alpha"]}$ | {" | ".join(_row(_u["alpha"]))} |
    | Uniform, $\alpha = 1$ | {" | ".join(_row(1.0))} |

    The last column is effort for times that the sampler never asks for. Beta times waste less of it than uniform times.

    At $t = {_v["T"]:.2f}$ the lowest possible loss is ${_at["two sides"]:.3f}$ with two sides and ${_at["right side only"]:.3f}$ with one side.
    At $t = 1$ it is the variance of the demonstrations. Two sides make it large, and no training removes it.
    Near $t = 0$ it goes to 1 in both cases: the variance of the noise. The input is almost the action and hides the noise of the target.
    So a high loss near $t = 0$ does not mean a bad policy.

    The measured loss falls from {_losses[0]:.3f} at $t = {_times[0]}$ to {_losses[-1]:.4f} at $t = {_times[-1]}$.
    It falls with $t$ like the curve for one side. The values need not agree: the toy has another spread.
    And a real chunk holds many numbers that depend on each other.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_times = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_times])
    return (check_times,)


@app.cell(hide_code=True)
def _(check_times, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_times.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Derivations
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: the best velocity is a conditional mean": mo.md(r"""
            Why a mean? The network sees only $x$ and $t$, and a squared error picks the mean of the targets (T1).
            Fix $x_t = x$ and $t$. Many pairs $(a, \varepsilon)$ give this $x$. Let $v^*$ be the mean of their targets $u = \varepsilon - a$.
            Write the error of a guess $v$ as $v - u = (v - v^*) + (v^* - u)$ and square it.
            The mixed term has the mean 0, because $\mathbb{E}[v^* - u \mid x] = 0$:

            $$\mathbb{E}\big[(v - u)^2 \mid x\big] = (v - v^*)^2 + \mathrm{Var}(u \mid x).$$

            The first term is 0 at $v = v^*$. The second term is the floor, and no guess removes it.

            The noise follows from $x$ and $a$: $\varepsilon = (x - (1 - t)\,a)/t$. Insert it into the target:

            $$u = \varepsilon - a = \frac{x - (1 - t)\,a - t\,a}{t} = \frac{x - a}{t}.$$

            So $v^* = (x - \mathbb{E}[a \mid x])/t$ and $\mathrm{Var}(u \mid x) = \mathrm{Var}(a \mid x)/t^2$.
            Tests: `test_best_velocity_and_floor_match_a_grid_posterior`, `test_training_pairs_average_to_the_best_velocity`.
            """),
            "Derivation: the closed form for two sides": mo.md(r"""
            Why Bayes rule? Each side is a cause that can produce the point $x$ (T2).
            Let side $k$ have the mean $\mu_k$ and the spread $s$. Then $x_t = t\,\varepsilon + (1 - t)\,a$ is Gaussian for each side.
            Its mean is $(1 - t)\,\mu_k$, and its variance is $c^2 = (1 - t)^2 s^2 + t^2$.

            Bayes' rule gives the probability of each side. With equal weights it is

            $$r_k = \frac{\exp\!\big(-(x - (1 - t)\mu_k)^2 / 2c^2\big)}{\sum_j \exp\!\big(-(x - (1 - t)\mu_j)^2 / 2c^2\big)}.$$

            Inside one side, $a$ and $x_t$ are jointly Gaussian with the covariance $(1 - t)\,s^2$. The rule for Gaussian conditioning gives

            $$\mathbb{E}[a \mid x, k] = \mu_k + \frac{(1 - t)\,s^2}{c^2}\,\big(x - (1 - t)\mu_k\big), \qquad
              \mathbb{E}[a \mid x] = \sum_k r_k\, \mathbb{E}[a \mid x, k].$$

            At $t = 1$ the means $(1 - t)\mu_k$ agree, so $r_k$ is the share of each side in the data. The noise says nothing about the side.
            For a small $t$, the side with the nearer mean takes almost all the probability.
            Test: `test_best_velocity_and_floor_match_a_grid_posterior` uses Bayes' rule on a grid, also for three unequal modes.
            """),
            "Derivation: one step gives the regression answer, and when paths are straight": mo.md(r"""
            Why look at $t = 1$? A sampler with $N = 1$ asks the network only there.
            At $t = 1$ the input is $x = \varepsilon$, and $\mathbb{E}[a \mid x] = \mathbb{E}[a]$. So $v^* = \varepsilon - \mathbb{E}[a]$.
            One step with $N = 1$ gives $\varepsilon - v^* = \mathbb{E}[a]$ for every noise draw.
            Regression with a squared error has the same answer, because $\mathbb{E}[(a - g)^2]$ is lowest at $g = \mathbb{E}[a]$.

            Now let only one exact action $\mu$ be right, with the spread 0. Then $v^*(x, t) = (x - \mu)/t$.
            On the line $x_t = t\,\varepsilon + (1 - t)\,\mu$ this is $\varepsilon - \mu$ at every time. The velocity is constant, so each Euler step stays on the line.

            With one side of spread $s$, the exact end is $\mu + s\,\varepsilon$. One step gives $\mu$, so its error is $s\,|\varepsilon|$.
            In general the error of the Euler method falls like $1/N$ for large $N$.
            Tests: `test_one_step_gives_the_regression_answer`, `test_a_single_action_gives_a_straight_path`,
            `test_the_euler_error_halves_when_the_steps_double`.
            """),
            "Derivation: the exact end of a path without any step": mo.md(r"""
            Why an exact path? The error plot of section 2 needs a reference without any step error.
            The flow carries the distribution of $x_t$ from the noise at $t = 1$ to the demonstrations at $t = 0$.
            In one dimension two paths cannot cross, because one point has only one velocity. So the order of the points never changes.
            A path that starts with 70 % of the noise below it always has 70 % of the points below it.

            Let $F_t$ be the cumulative distribution of $x_t$. Then the path of the noise $\varepsilon$ solves

            $$F_t(x_t) = \Phi(\varepsilon), \qquad F_t(x) = \sum_k w_k\, \Phi\!\left(\frac{x - (1 - t)\mu_k}{c_k}\right).$$

            Here $w_k$ is the share of mode $k$ in the demonstrations, and $\Phi$ is the cumulative distribution of $\mathcal{N}(0, 1)$.
            Bisection solves the equation for any $t$. This exact path is the reference for the error plot of section 2.
            A chunk with many numbers has no such order, so this trick works only in one dimension.
            Test: `test_exact_path_solves_the_flow_equation` integrates the velocity with a Runge-Kutta method and gets the same points.
            """),
            "Derivation: the training times in both conventions": mo.md(r"""
            Why two conventions? The paper and the code count the time in opposite directions.
            The paper defines the time $\tau$ through $p(\tau) = \mathrm{Beta}\big(\tfrac{s - \tau}{s};\, 1.5,\, 1\big)$ with $s = 0.999$ (appendix B).
            So $b = (s - \tau)/s$ has the distribution $\mathrm{Beta}(1.5, 1)$, and $\tau = s\,(1 - b)$. Turn the time around:

            $$t = 1 - \tau = 1 - 0.999\,(1 - b) = 0.001 + 0.999\,b.$$

            This is line 197 of `pi0.py`. The cumulative distribution of $b$ is $b^{\alpha}$ (T4), so $P(t > T) = 1 - \big(\tfrac{T - 0.001}{0.999}\big)^{\alpha}$.
            The mean of $b$ is $\int_0^1 b \cdot \alpha\, b^{\alpha - 1}\,db = \alpha/(\alpha + 1)$, which is 0.6 for $\alpha = 1.5$.

            The other rows of the table in section 1 follow in the same way. The velocity changes its sign and the step changes its sign.
            So one Euler step moves $x$ by the same amount in both conventions.
            Tests: `test_the_two_time_conventions_give_the_same_step`, `test_training_times_match_sampled_times`,
            `test_step_times_match_the_upstream_loop`, `test_loss_floor_matches_sampled_losses`.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _u = upstream_time()
    _tau = 0.75
    _t = 1.0 - _tau
    mo.vstack(
        [
            mo.md(rf"""
            ## 5. Teach back

            **Teach back.** A policy grasps a mug, always by the handle. With $N = 1$ it works as well as with $N = 10$.
            Then you add demonstrations that grasp the rim, for the same observations. What happens with $N = 1$, and why?
            A colleague reads the paper and asks for the loss at $\tau = {_tau}$. Which time do you set in openpi?
            How many training samples have more noise than that? Answer aloud before you open the answer.
            """),
            mo.accordion(
                {
                    "Answer": mo.md(rf"""
                    With one grasp, the paths from noise to action are almost straight, so one step is nearly exact.
                    With two grasps, one step gives the mean of the two chunks. The hand then closes between the handle and the rim.
                    More steps let $x_t$ show the choice, and the later velocities point to one grasp.

                    The paper counts from noise to action, so $t = 1 - \tau = {_t:.2f}$. More noise means a larger $t$.
                    The share is $P(t > {_t:.2f}) = {100.0 * share_above(_t, _u["alpha"]):.1f}$ %.
                    """)
                }
            ),
            mo.md(r"""
            **Gap check.** If $N = 1$ surprised you, set $N = 1$ in section 2 and drag $\varepsilon$. The end does not move.
            If the time was wrong, reread the table of section 1 and drag $t$ to 1.
            Then read `compute_loss` and `sample_actions` in
            [`pi0.py`](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/models/pi0.py#L189-L279).
            """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.vstack(
        [
            mo.md("## 6. Recall\n\nAnswer each question from memory, then open it. The recall deck repeats these questions on later days."),
            mo.accordion({q: mo.md(a) for q, a in recall_cards()}),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
