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
def action_modes():
    """The toy demonstrations of this notebook, with one action dimension.

    Two modes at -m and +m with spread s: left and right of an obstacle of half-width w at 0.
    m^2 + s^2 = 1, so the actions have mean 0 and variance 1, like normalized training actions.
    """
    return {"m": 0.96, "s": 0.28, "w": 0.4}


@app.function
def two_modes(m, s):
    """The mixture 0.5 N(-m, s^2) + 0.5 N(m, s^2) as (means, spreads, weights)."""
    return np.array([-m, m]), np.array([s, s]), np.array([0.5, 0.5])


@app.function
def point_mass(x0):
    """One action x0 as a mixture with a single mode of spread 0."""
    return np.array([float(x0)]), np.array([0.0]), np.array([1.0])


@app.function
def uneven_modes():
    """A mixture for the tests: three modes with unequal centers, spreads and weights. Its mean action is not 0."""
    return np.array([-1.0, 0.5, 2.0]), np.array([0.3, 0.2, 0.5]), np.array([0.2, 0.5, 0.3])


@app.function
def mixture_pdf(x, mix):
    """Density of the Gaussian mixture mix = (means, spreads, weights) at x (x can be an array)."""
    means, sds, weights = (np.asarray(a, dtype=float) for a in mix)
    z = (np.asarray(x, dtype=float)[..., None] - means) / sds
    return np.sum(weights * np.exp(-0.5 * z * z) / (sds * math.sqrt(2.0 * math.pi)), axis=-1)


@app.function
def normal_cdf(x):
    """Phi(x), the CDF of N(0, 1), elementwise."""
    x = np.asarray(x, dtype=float)
    return 0.5 * (1.0 + np.vectorize(math.erf)(x / math.sqrt(2.0)))


@app.function
def mixture_cdf(x, mix):
    """CDF of the Gaussian mixture mix at x."""
    means, sds, weights = (np.asarray(a, dtype=float) for a in mix)
    return np.sum(weights * normal_cdf((np.asarray(x, dtype=float)[..., None] - means) / sds), axis=-1)


@app.function
def mixture_moments(mix):
    """Mean and variance of a Gaussian mixture."""
    means, sds, weights = (np.asarray(a, dtype=float) for a in mix)
    mean = float(np.sum(weights * means))
    return mean, float(np.sum(weights * (sds**2 + means**2)) - mean**2)


@app.function
def even_quantiles(cdf, n):
    """The n points F^-1((i - 0.5) / n), i = 1 ... n, of a CDF F: an even spread of its probability. Bisection."""
    u = (np.arange(n) + 0.5) / n
    lo, hi = np.full(n, -12.0), np.full(n, 12.0)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        below = cdf(mid) < u
        lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
    return 0.5 * (lo + hi)


@app.function
def forward_noise(x0, eps, abar):
    """The forward process in one jump: x_t = sqrt(abar) x0 + sqrt(1 - abar) eps (Ho et al. 2020, Eq. 4)."""
    return math.sqrt(abar) * x0 + math.sqrt(1.0 - abar) * eps


@app.function
def snr(abar):
    """Signal-to-noise ratio of x_t: signal power abar over noise power 1 - abar (Kingma et al. 2021)."""
    abar = np.asarray(abar, dtype=float)
    return abar / (1.0 - abar)


@app.function
def abar_of_snr(ratio):
    """The abar that gives a signal-to-noise ratio: abar = SNR / (1 + SNR)."""
    return ratio / (1.0 + ratio)


@app.function
def noisy_modes(mix, abar):
    """Density of x_t when x0 comes from mix: mode k moves to sqrt(abar) mu_k, its variance becomes abar s_k^2 + 1 - abar."""
    means, sds, weights = (np.asarray(a, dtype=float) for a in mix)
    return math.sqrt(abar) * means, np.sqrt(abar * sds**2 + 1.0 - abar), weights


@app.function
def merge_snr(m, s):
    """The SNR below which the noisy 0.5 N(-m, s^2) + 0.5 N(m, s^2) has one peak: 1 / (m^2 - s^2)."""
    return 1.0 / (m * m - s * s) if m > s else math.inf


@app.function
def count_peaks(y):
    """Number of strict local maxima of a sampled curve."""
    y = np.asarray(y, dtype=float)
    return int(np.sum((y[1:-1] > y[:-2]) & (y[1:-1] > y[2:])))


@app.function
def ddpm_constants():
    """DDPM's linear schedule and its reported end point (Ho et al. 2020, section 4).

    T = 1000 steps, beta_t rises linearly from 1e-4 to 0.02, and L_T is about 1e-5 bits per dimension.
    """
    return {"T": 1000, "beta_first": 1e-4, "beta_last": 0.02, "L_T_bits": 1e-5}


@app.function
def linear_schedule(beta_last):
    """abar_0 ... abar_T of DDPM's schedule with the last step noise beta_T = beta_last: abar_t = prod_j (1 - beta_j)."""
    c = ddpm_constants()
    betas = np.linspace(c["beta_first"], beta_last, c["T"])
    return np.concatenate([[1.0], np.cumprod(1.0 - betas)])


@app.function
def cosine_schedule(offset=0.008, max_beta=0.999):
    """abar_0 ... abar_T of the cosine schedule (Nichol and Dhariwal 2021, Eq. 17), T as in DDPM, beta_t <= max_beta.

    offset is the small offset that the paper calls s. It is not the spread s of a mode.
    """
    steps = ddpm_constants()["T"]
    f = np.cos((np.arange(steps + 1) / steps + offset) / (1.0 + offset) * math.pi / 2.0) ** 2
    betas = np.minimum(1.0 - f[1:] / f[:-1], max_beta)
    return np.concatenate([[1.0], np.cumprod(1.0 - betas)])


@app.function
def merge_step(abar, snr_star):
    """The first step t with SNR(t) <= snr_star. From there on, x_t has one peak. None if SNR stays above."""
    hits = np.nonzero(snr(abar[1:]) <= snr_star)[0]
    return int(hits[0]) + 1 if hits.size else None


@app.function
def prior_kl_bits(x0, abar_last):
    """L_T = D_KL(q(x_T | x0) || N(0, 1)) in bits: how far the last noisy copies of x0 are from pure noise."""
    x0 = np.asarray(x0, dtype=float)
    return 0.5 * (abar_last * x0 * x0 - abar_last - math.log(1.0 - abar_last)) / math.log(2.0)


@app.function
def prior_kl_bits_uniform(abar_last):
    """L_T averaged over x0 uniform on [-1, 1]. L_T is linear in x0^2, and x0^2 has the mean 1/3 there."""
    return float(prior_kl_bits(math.sqrt(1.0 / 3.0), abar_last))


@app.function
def straight_path_modes(mix, t):
    """Density of x_t = (1 - t) x0 + t x1 with x1 ~ N(0, 1): mode k has mean (1 - t) mu_k and variance (1 - t)^2 s_k^2 + t^2."""
    means, sds, weights = (np.asarray(a, dtype=float) for a in mix)
    return (1.0 - t) * means, np.sqrt((1.0 - t) ** 2 * sds**2 + t * t), weights


@app.function
def straight_path_time(ratio):
    """On the straight path SNR(t) = ((1 - t) / t)^2. It equals ratio at t = 1 / (1 + sqrt(ratio))."""
    return 1.0 / (1.0 + math.sqrt(ratio))


@app.function
def denoised_action(x, t, mix):
    """D(x, t) = E[x0 | x_t = x] on the straight path, for 0 < t <= 1.

    In each mode, Gaussian conditioning gives mu + (1 - t) s^2 / c^2 (x - (1 - t) mu) with c^2 = (1 - t)^2 s^2 + t^2.
    D weights the modes by their share of the density at x.
    """
    means, sds, weights = (np.asarray(a, dtype=float) for a in mix)
    x = np.asarray(x, dtype=float)[..., None]
    centers = (1.0 - t) * means
    var = (1.0 - t) ** 2 * sds**2 + t * t
    log_share = np.log(weights) - 0.5 * np.log(var) - 0.5 * (x - centers) ** 2 / var
    share = np.exp(log_share - log_share.max(axis=-1, keepdims=True))
    share /= share.sum(axis=-1, keepdims=True)
    return np.sum(share * (means + (1.0 - t) * sds**2 / var * (x - centers)), axis=-1)


@app.function
def ddpm_denoised_action(x, abar, mix):
    """E[x0 | x_t = x] on the DDPM path, for 0 < abar < 1.

    At equal SNR the straight-path x_t is the DDPM x_t times (1 - t) / sqrt(abar) (Kingma et al. 2021, section 5.1).
    """
    t = straight_path_time(float(snr(abar)))
    return denoised_action((1.0 - t) / math.sqrt(abar) * np.asarray(x, dtype=float), t, mix)


@app.function
def flow_velocity(x, t, mix):
    """The velocity of a perfectly trained network: E[x1 - x0 | x_t = x] = (x - D(x, t)) / t, for 0 < t <= 1."""
    x = np.asarray(x, dtype=float)
    return (x - denoised_action(x, t, mix)) / t


@app.function
def euler_paths(x1, k, mix):
    """K Euler steps x <- x - (1/K) v(x, t) from the noise x1 at t = 1 down to t = 0. Returns all K + 1 points."""
    x = np.asarray(x1, dtype=float)
    points = [x]
    for i in range(k):
        x = x - flow_velocity(x, 1.0 - i / k, mix) / k
        points.append(x)
    return np.array(points)


@app.function
def antithetic_average(x1, k, mix):
    """Average of the actions sampled from +x1 and -x1, as FlowMatchingVLA.sample_actions(deterministic=True) forms it.

    x1 can be a number or an array of noise draws. K Euler steps for each sign.
    """
    x1 = np.asarray(x1, dtype=float)
    ends = euler_paths(np.stack([x1, -x1]), k, mix)[-1]
    return 0.5 * (ends[0] + ends[1])


@app.function
def sample_pairs(n, mix, seed):
    """n seeded training pairs (x0, x1): x0 from the action mixture, x1 from N(0, 1)."""
    means, sds, weights = (np.asarray(a, dtype=float) for a in mix)
    rng = np.random.default_rng(seed)
    k = rng.choice(weights.size, size=n, p=weights)
    return means[k] + sds[k] * rng.standard_normal(n), rng.standard_normal(n)


@app.function
def obstacle_share(mix, w):
    """Probability that an action of the mixture lies inside the obstacle |a| < w."""
    return float(mixture_cdf(w, mix) - mixture_cdf(-w, mix))


@app.function
def collision_share(actions, w):
    """Share of the given actions inside the obstacle |a| < w."""
    return float(np.mean(np.abs(np.asarray(actions, dtype=float)) < w))


@app.function
def wasserstein_1(actions, reference):
    """W1 distance between n actions and n reference points: the mean gap after sorting both."""
    return float(np.mean(np.abs(np.sort(actions) - np.sort(reference))))


@app.function
def density_histogram(samples, lo, hi, bins):
    """Bar edges and heights of a histogram scaled to a density: count / (n * bar width)."""
    edges = np.linspace(lo, hi, bins + 1)
    counts = np.histogram(samples, bins=edges)[0]
    return edges, counts / (len(samples) * np.diff(edges))


@app.function
def one_side(mix, k):
    """The actions when the input also shows the side: mode k of the mixture alone, with weight 1."""
    means, sds, _ = (np.asarray(a, dtype=float) for a in mix)
    return means[k : k + 1], sds[k : k + 1], np.array([1.0])


@app.function
def open_loop_mse(actions, mix):
    """Mean squared error of the given actions against one recorded action x0 of mix, drawn independently.

    E[(a - x0)^2] = E[(a - mu)^2] + Var(x0): the cross term is zero because E[x0 - mu] = 0.
    """
    mean, var = mixture_moments(mix)
    return float(np.mean((np.asarray(actions, dtype=float) - mean) ** 2) + var)


@app.function
def teach_back_case(k_repo=8, k_more=40):
    """Numbers for the teach-back question: the toy actions, sampled as FlowMatchingVLA.sample_actions does.

    k_repo = 8 is denoise_steps of FlowMatchingVLA in vla/vla_lab/models.py, k_more is the most steps of section 3.
    deterministic=True (the default) averages the actions from +eps and -eps. deterministic=False keeps one draw.
    """
    toy = action_modes()
    mix = two_modes(toy["m"], toy["s"])
    starts = even_quantiles(normal_cdf, 2000)
    case = {"w": toy["w"], "k": k_repo, "k_more": k_more, "mean": mixture_moments(mix)[0] + 0.0,
            "share_data": obstacle_share(mix, toy["w"])}
    for name, k in (("repo", k_repo), ("more", k_more)):
        case["average_" + name] = collision_share(antithetic_average(starts, k, mix), toy["w"])
        case["single_" + name] = collision_share(euler_paths(starts, k, mix)[-1], toy["w"])
    return case


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("Write the forward process of DDPM in one jump. Why the square roots?",
         "$x_{t}$ = sqrt($\\bar\\alpha_{t}$) $x_{0}$ + sqrt(1 - $\\bar\\alpha_{t}$) eps. The squares of the two factors add to 1, "
         "so actions with variance 1 keep variance 1."),
        ("What is SNR(t), and why does it matter more than the step t?",
         "SNR(t) = $\\bar\\alpha_{t}$ / (1 - $\\bar\\alpha_{t}$): signal power over noise power. "
         "Within DDPM schedules, equal SNR gives the same density of $x_{t}$. "
         "The straight path gives a scaled copy of that density (Kingma et al. 2021). "
         "A schedule only maps the step t to an SNR."),
        ("Two action modes at -m and +m with spread s, and m > s. Below which SNR does $x_{t}$ show only one peak?",
         "Below SNR = 1 / ($m^{2}$ - $s^{2}$). The threshold depends on the actions only, not on the schedule. "
         "For m <= s, $x_{t}$ has one peak at every SNR."),
        ("What does a flow-matching network learn at a point (x, t)?",
         "The average velocity of all straight paths through that point: E[$x_{1}$ - $x_{0}$ | $x_{t}$ = x]. "
         "Not the velocity of one pair."),
        ("Why does one Euler step from t = 1 give the mean action?",
         "With independent training pairs, the point at t = 1 is pure noise and tells nothing about $x_{0}$. "
         "So vhat(x, 1) = x - E[$x_{0}$], and x - vhat(x, 1) = E[$x_{0}$] for every start."),
        ("openpi's pi0.py and vla_lab/models.py run time in opposite directions. How do they relate?",
         "In openpi, the noise sits at t = 1 and the action at t = 0, as in this notebook. "
         "In vla_lab/models.py, tau = 1 - t, so its target A - eps equals -v."),
        ("Why can fewer denoising steps give a smaller open-loop error?",
         "Few steps give actions near the mean action. Against one recorded action, the mean action scores Var(x0) "
         "and a perfect sample scores 2 Var(x0). So the open-loop error rewards the average, even when the average hits the box."),
        ("Why does inverse dynamics match the recorded actions better than a policy?",
         "It gets the future frames as clean input, so only one action sequence fits them. The variance of the answer falls, "
         "and so does the error against the recording. A policy sees one frame, and several futures fit it."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Independent variances add",
         r"For independent $X$ and $Y$ and numbers $a$, $b$: "
         r"$\operatorname{Var}(aX + bY) = a^2 \operatorname{Var}(X) + b^2 \operatorname{Var}(Y)$."),
        ("T2", "SNR: signal power over noise",
         r"The signal-to-noise ratio of $x_t = a\,x_0 + b\,\varepsilon$ is the signal power over the noise power: "
         r"$a^2/b^2$ for actions and noise of variance 1."),
        ("T3", "Squared error picks the mean",
         r"Among all fixed guesses $c$, the mean of $X$ gives the smallest mean squared error $\mathbb{E}\,(X - c)^2$."),
        ("T4", "Euler follows the current velocity",
         r"One Euler step of length $\Delta$ moves $x$ by $\Delta$ times the velocity at the current point."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("F", "Noise keeps the variance at one", ["T1"]),
        ("S", "The SNR fixes the noisy density", ["T2", "F"]),
        ("M", "Modes merge below one SNR", ["S"]),
        ("V", "The network learns the average velocity", ["T3"]),
        ("E", "One Euler step gives the mean", ["V", "T4"]),
        ("G", "Enough steps keep both modes", ["M", "E"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "X and Y are independent, each with variance 1. What is the variance of 0.6 X + 0.8 Y?",
         "1", ["1.4", "1.96", "0.48"],
         r"$0.6^2 \cdot 1 + 0.8^2 \cdot 1 = 0.36 + 0.64 = 1$ (T1). "
         "1.4 adds the factors, and 1.96 adds standard deviations. Neither holds for independent terms. "
         "If this was new, read [Gaussians](../foundations/05_gaussians.py), section 3."),
        ("footing", "You guess a random number X with one fixed value c. The score is the mean of the squared gap. "
                    "Which c scores best?",
         "The mean of X", ["The median of X", "The most likely value of X", "The middle of the range of X"],
         r"$\mathbb{E}\,(X - c)^2 = (\mathbb{E}X - c)^2 + \operatorname{Var}(X)$ is smallest at $c = \mathbb{E}X$ (T3). "
         "The median wins for the mean absolute gap, not for the squared gap. "
         "If this was new, read [Least squares](../foundations/07_least_squares.py), section 1."),
        ("footing", "x changes with the velocity v. Now x = 2 and v = -2. Where does one Euler step of length 0.5 land?",
         "1", ["3", "0", "1.5"],
         r"$x + \Delta\,v = 2 + 0.5 \cdot (-2) = 1$ (T4). The answer 3 steps against the velocity. "
         "0 takes a step of length 1. "
         "If this was new, read [Derivatives and Jacobians](../foundations/03_derivatives_jacobians.py), section 1: "
         "an Euler step follows the tangent line."),
        (1, "ᾱ = 0.64, x0 = 1 and ε = 0.5. What is $x_{t}$?",
         "1.1", ["0.82", "0.8", "1.3"],
         r"$\sqrt{0.64} \cdot 1 + \sqrt{0.36} \cdot 0.5 = 0.8 + 0.3 = 1.1$. "
         r"0.82 uses $\bar\alpha_t$ and $1 - \bar\alpha_t$ without the square roots. "
         "1.3 forgets the factor in front of the noise."),
        (1, "The demonstrations have variance 1. You lower ᾱ from 0.9 to 0.3. What happens to the variance of $x_{t}$?",
         "It stays 1", ["It grows", "It shrinks"],
         r"$\bar\alpha_t \cdot 1 + (1 - \bar\alpha_t) \cdot 1 = 1$ (T1). The weights move power from the action to the noise. "
         "'It grows' assumes that more noise adds power on top of the action."),
        (2, "A linear and a cosine schedule reach the same SNR at different steps t. "
            "How do their noisy actions $x_{t}$ compare there?",
         "They have the same density", ["The later step has more noise", "The cosine one keeps more signal"],
         r"The SNR fixes $\bar\alpha_t$ (T2), and $\bar\alpha_t$ alone fixes the density of $x_t$. "
         "The step t is only a label. 'The later step has more noise' reads the clock as the noise level."),
        (2, "Two modes sit at -0.96 and +0.96, each with spread 0.28. Below which SNR does $x_{t}$ have one peak?",
         "About 1.19", ["About 0.84", "About 1.09", "About 1.47"],
         r"$1/(m^2 - s^2) = 1/(0.9216 - 0.0784) = 1.19$ (second derivation). "
         r"0.84 is $m^2 - s^2$ without the inverse. 1.09 is $1/m^2$: it ignores the spread of each mode."),
        (3, "K = 1: one Euler step from any noise draw $x_{1}$. Where does the sampled action land?",
         "At the mean action", ["At the nearest mode", "At x₁ itself", "At a random demonstration"],
         r"At $t = 1$ the noise tells nothing about $x_0$, so $\hat v(x, 1) = x - \mathbb{E}[x_0]$ (T3). "
         r"One step lands on $\mathbb{E}[x_0]$ from every start (T4). "
         "'The nearest mode' expects a choice that only many steps make."),
        (3, "An open-loop test scores actions against one recorded action. Which action scores the smaller error?",
         "The mean action", ["A perfect sample", "Both score the same"],
         r"The mean action scores $\operatorname{Var}(x_0)$, a perfect sample $2\operatorname{Var}(x_0)$ (last derivation). "
         "'A perfect sample' trusts the test, but the test rewards the average, even inside the obstacle."),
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
def test_many_small_steps_equal_one_jump():
    # 300 DDPM steps x_t = sqrt(1 - beta_t) x_{t-1} + sqrt(beta_t) eps_t against forward_noise in one jump.
    # 100,000 seeded samples each. x0 = 0.96 is fixed, so both are Gaussian with Var(x_t | x0) = 1 - abar_300 = 0.60.
    # The standard error (SE) of the mean difference is 0.0035, of the variance difference 0.0038, of the chain mean 0.0025.
    # The tolerances are 5.8, 7.9 and 8.1 SE, so a false failure has a probability below 1e-8 (union bound).
    c = ddpm_constants()
    abar = linear_schedule(c["beta_last"])
    betas = np.linspace(c["beta_first"], c["beta_last"], c["T"])
    rng = np.random.default_rng(0)
    x0, steps, n = 0.96, 300, 100_000
    chain = np.full(n, x0)
    for b in betas[:steps]:
        chain = math.sqrt(1.0 - b) * chain + math.sqrt(b) * rng.standard_normal(n)
    jump = forward_noise(x0, rng.standard_normal(n), abar[steps])
    assert abs(chain.mean() - jump.mean()) < 0.02
    assert abs(chain.var() - jump.var()) < 0.03
    assert abs(chain.mean() - math.sqrt(abar[steps]) * x0) < 0.02
    # The variance recursion v_t = (1 - beta_t) v_{t-1} + beta_t gives 1 - abar_t, step by step, without noise.
    v = 0.0
    for b in betas:
        v = (1.0 - b) * v + b
    assert abs(v - (1.0 - abar[-1])) < 1e-12


@app.function
def test_noisy_densities_match_monte_carlo():
    # Empirical CDFs of 200,000 seeded samples against noisy_modes and straight_path_modes.
    # Dvoretzky-Kiefer-Wolfowitz: a deviation above 0.01 has a probability below 2 exp(-2 n 0.01^2) = 8e-18.
    toy = action_modes()
    mix = two_modes(toy["m"], toy["s"])
    x0, x1 = sample_pairs(200_000, mix, seed=2)
    grid = np.linspace(-3.0, 3.0, 61)
    for abar in (0.9, 0.5, 0.1):
        xt = np.sort(forward_noise(x0, x1, abar))
        empirical = np.searchsorted(xt, grid) / xt.size
        assert np.max(np.abs(empirical - mixture_cdf(grid, noisy_modes(mix, abar)))) < 0.01
    for t in (0.2, 0.5, 0.8):
        xt = np.sort((1.0 - t) * x0 + t * x1)
        empirical = np.searchsorted(xt, grid) / xt.size
        assert np.max(np.abs(empirical - mixture_cdf(grid, straight_path_modes(mix, t)))) < 0.01


@app.function
def test_noisy_actions_keep_variance_one():
    # Grid integrals of the noisy density: mean 0 and variance 1 at every abar, as mixture_moments says.
    toy = action_modes()
    mix = two_modes(toy["m"], toy["s"])
    x = np.linspace(-12.0, 12.0, 240_001)
    for abar in (1.0, 0.7, 0.3, 0.01):
        p = mixture_pdf(x, noisy_modes(mix, abar))
        mean = np.trapezoid(x * p, x)
        var = np.trapezoid((x - mean) ** 2 * p, x)
        assert abs(mean) < 1e-9 and abs(var - 1.0) < 1e-9
        assert abs(var - mixture_moments(noisy_modes(mix, abar))[1]) < 1e-9
    # The obstacle share from the CDF against a grid integral of the density over |a| < w.
    inside = np.linspace(-toy["w"], toy["w"], 40_001)
    assert abs(np.trapezoid(mixture_pdf(inside, mix), inside) - obstacle_share(mix, toy["w"])) < 1e-9


@app.function
def test_ddpm_schedule_ends_near_pure_noise():
    # Textbook value: Ho et al. (2020), section 4, report L_T of about 1e-5 bits per dimension for data in [-1, 1].
    # Average the closed form over x0 uniform on [-1, 1] on a grid, and compare with prior_kl_bits_uniform.
    c = ddpm_constants()
    abar_last = float(linear_schedule(c["beta_last"])[-1])
    bits = float(np.mean(prior_kl_bits(np.linspace(-1.0, 1.0, 20_001), abar_last)))
    assert 0.5 * c["L_T_bits"] < bits < 2.0 * c["L_T_bits"]
    assert abs(bits / prior_kl_bits_uniform(abar_last) - 1.0) < 1e-3
    # The closed form of the KL divergence against a grid integral, at a larger abar.
    abar, x0 = 0.3, 0.8
    x = np.linspace(-12.0, 12.0, 240_001)
    q = mixture_pdf(x, noisy_modes(point_mass(x0), abar))
    p = np.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)
    grid_bits = np.trapezoid(q * np.log(q / p), x) / math.log(2.0)
    assert abs(grid_bits - float(prior_kl_bits(x0, abar))) < 1e-9


@app.function
def test_cosine_schedule_matches_the_paper_formula():
    # Nichol and Dhariwal (2021), Eq. 17: abar_t = f(t) / f(0), f(t) = cos^2((t/T + s) / (1 + s) pi/2), offset s = 0.008.
    # The helper builds abar from clipped betas. Below the clip it must equal the formula; at T the clip keeps abar > 0.
    abar = cosine_schedule()
    steps = abar.size - 1

    def f(t):
        return math.cos((t / steps + 0.008) / 1.008 * math.pi / 2.0) ** 2

    for t in (1, 100, 500, 900, 990):
        assert abs(abar[t] - f(t) / f(0)) < 1e-12
    assert 0.0 < abar[-1] < 1e-6 and np.all(np.diff(abar) < 0.0)


@app.function
def test_merge_snr_matches_a_peak_count():
    # Brute force: count the peaks of the noisy density on a fine grid, just above and just below the closed form.
    toy = action_modes()
    mix = two_modes(toy["m"], toy["s"])
    x = np.linspace(-3.0, 3.0, 60_001)
    snr_star = merge_snr(toy["m"], toy["s"])
    for factor, peaks in [(1.02, 2), (0.98, 1)]:
        abar = abar_of_snr(snr_star * factor)
        assert count_peaks(mixture_pdf(x, noisy_modes(mix, abar))) == peaks
    t_star = straight_path_time(snr_star)
    for t, peaks in [(t_star - 0.01, 2), (t_star + 0.01, 1)]:
        assert count_peaks(mixture_pdf(x, straight_path_modes(mix, t))) == peaks
    for abar in (linear_schedule(ddpm_constants()["beta_last"]), cosine_schedule()):
        t = merge_step(abar, snr_star)
        assert count_peaks(mixture_pdf(x, noisy_modes(mix, abar[t - 1]))) == 2
        assert count_peaks(mixture_pdf(x, noisy_modes(mix, abar[t]))) == 1


@app.function
def test_velocity_matches_a_monte_carlo_regression():
    # What a network trained with squared error converges to: the mean of x1 - x0 among pairs with nearly the same x_t.
    # 400,000 seeded pairs at t = 0.4, 30 bins of x_t. Within a bin, x1 - x0 scatters around the field with an SD
    # of 0.65 to 2.11 (largest near x_t = 0, where x0 can come from either mode). The bins hold 2,434 to 18,959 pairs
    # (expected), so the standard error (SE) of a bin mean is at most 0.017. The tolerance 0.1 is at least 5.9 SE:
    # all 30 bins pass with probability > 1 - 1e-8 (union bound, normal approximation).
    toy = action_modes()
    mix = two_modes(toy["m"], toy["s"])
    x0, x1 = sample_pairs(400_000, mix, seed=5)
    t = 0.4
    xt = (1.0 - t) * x0 + t * x1
    target, field = x1 - x0, flow_velocity(xt, t, mix)
    bins = np.digitize(xt, np.linspace(-1.5, 1.5, 31)) - 1
    for b in range(30):
        inside = bins == b
        assert inside.sum() > 2000
        assert abs(target[inside].mean() - field[inside].mean()) < 0.1


@app.function
def test_velocity_solves_the_continuity_equation():
    # The exact flow moves the density like a fluid: dp/dt + d(p v)/dx = 0 (Lipman et al. 2023, Eq. 26).
    # Central differences on a fine grid. The uneven mixture has unequal spreads: there the posterior weights
    # of denoised_action need their log-variance term.
    toy = action_modes()
    x = np.linspace(-5.0, 5.0, 4001)
    h = 1e-5
    for mix in (two_modes(toy["m"], toy["s"]), uneven_modes()):
        for t in (0.2, 0.5, 0.8):
            dpdt = (mixture_pdf(x, straight_path_modes(mix, t + h)) - mixture_pdf(x, straight_path_modes(mix, t - h))) / (2 * h)
            flux = mixture_pdf(x, straight_path_modes(mix, t)) * flow_velocity(x, t, mix)
            assert np.max(np.abs(dpdt + np.gradient(flux, x))) < 1e-3


@app.function
def test_one_euler_step_returns_the_mean_action():
    # An uneven mixture, so the mean action is not 0. A grid integral gives the mean independently.
    mix = uneven_modes()
    x = np.linspace(-8.0, 10.0, 180_001)
    mean = np.trapezoid(x * mixture_pdf(x, mix), x)
    ends = euler_paths(np.linspace(-3.0, 3.0, 13), 1, mix)[-1]
    assert np.max(np.abs(ends - mean)) < 1e-9


@app.function
def test_many_euler_steps_map_noise_quantiles_to_action_quantiles():
    # In one dimension the exact flow keeps the order of the samples, so a noise quantile becomes the same action quantile.
    # Deterministic inputs. 4,000 Euler steps leave a CDF error of 1.0e-4 at most; 400 steps leave 1.0e-3.
    # The tolerance 5e-4 passes the first and fails the second, and the ratio of the errors shows the order 1/K.
    toy = action_modes()
    mix = two_modes(toy["m"], toy["s"])
    x1 = np.array([-1.5, -0.6, -0.1, 0.3, 1.2])
    errors = [np.max(np.abs(mixture_cdf(euler_paths(x1, k, mix)[-1], mix) - normal_cdf(x1))) for k in (400, 4000)]
    assert errors[1] < 5e-4 < errors[0]
    assert 8.0 < errors[0] / errors[1] < 12.0


@app.function
def test_euler_error_shrinks_like_one_over_k():
    # Euler's method has order 1: doubling K about halves the W1 distance to the demonstration quantiles.
    # Deterministic inputs (even quantiles), so the ratios carry no sampling noise.
    toy = action_modes()
    mix = two_modes(toy["m"], toy["s"])
    starts = even_quantiles(normal_cdf, 2000)
    target = even_quantiles(lambda v: mixture_cdf(v, mix), 2000)
    w = [wasserstein_1(euler_paths(starts, k, mix)[-1], target) for k in (8, 16, 32)]
    assert 0.4 < w[1] / w[0] < 0.6 and 0.4 < w[2] / w[1] < 0.6


@app.function
def test_antithetic_average_returns_the_mean_action():
    # Two mirror modes make the flow odd: v(-x, t) = -v(x, t). So +x1 and -x1 end at mirror actions.
    toy = action_modes()
    mix = two_modes(toy["m"], toy["s"])
    x = np.linspace(-8.0, 8.0, 160_001)
    mean = np.trapezoid(x * mixture_pdf(x, mix), x)
    for x1 in (-2.0, -0.3, 0.7, 1.9):
        for k in (1, 4, 10):
            assert abs(antithetic_average(x1, k, mix) - mean) < 1e-9
    # One sample alone lands near a mode, far from the mean.
    assert abs(euler_paths(np.array([0.7]), 10, mix)[-1, 0] - mean) > 0.5
    # Without mirror modes the average is still the mean of the two end points, but no longer the mean action.
    uneven = uneven_modes()
    x = np.linspace(-8.0, 10.0, 180_001)
    uneven_mean = np.trapezoid(x * mixture_pdf(x, uneven), x)
    for x1 in (-1.2, 0.7):
        ends = [euler_paths(np.array([sign * x1]), 10, uneven)[-1, 0] for sign in (1.0, -1.0)]
        assert abs(antithetic_average(x1, 10, uneven) - 0.5 * (ends[0] + ends[1])) < 1e-12
    assert abs(antithetic_average(0.7, 10, uneven) - uneven_mean) > 0.1


@app.function
def test_even_quantiles_and_w1_match_textbook_values():
    # Normal table: Phi^-1(0.975) = 1.959964. The last of 20 even quantiles sits at u = 19.5 / 20 = 0.975.
    z = even_quantiles(normal_cdf, 20)
    assert abs(z[-1] - 1.959964) < 1e-6 and np.max(np.abs(z + z[::-1])) < 1e-12
    # W1 of two samples equals the integral of |F - G| of their empirical CDFs (Peyre and Cuturi 2019, Remark 2.30),
    # here on a fine grid. The samples are not sorted, so wasserstein_1 must sort them (Remark 2.28).
    a, b = np.array([0.5, -1.0, 2.0, 0.2]), np.array([1.5, 3.0, 0.0, 0.1])
    x = np.linspace(-2.0, 4.0, 600_001)
    fa, fb = np.searchsorted(np.sort(a), x, side="right") / 4, np.searchsorted(np.sort(b), x, side="right") / 4
    assert abs(np.trapezoid(np.abs(fa - fb), x) - wasserstein_1(a, b)) < 1e-4


@app.function
def test_equal_snr_gives_a_scaled_copy_and_the_ddpm_denoised_action():
    # Kingma et al. (2021), section 5.1: at equal SNR the straight-path x_t is the DDPM x_t times (1 - t) / sqrt(abar).
    # Ho et al. (2020), Eq. 15: E[x0 | x_t] = (x_t - sqrt(1 - abar) E[eps | x_t]) / sqrt(abar).
    # The uneven mixture has unequal spreads. Closed forms and grid integrals, no sampling.
    mix = uneven_modes()
    x = np.linspace(-3.0, 3.0, 25)
    for abar in (0.2, 0.6, 0.9):
        t = straight_path_time(float(snr(abar)))
        scale = (1.0 - t) / math.sqrt(abar)
        ddpm = mixture_pdf(x, noisy_modes(mix, abar))
        assert np.max(np.abs(ddpm - scale * mixture_pdf(scale * x, straight_path_modes(mix, t)))) < 1e-12
        # E[eps | x_t = x] by a grid integral over x0. The Gaussian factor of x_t given x0 is exp(-eps^2 / 2).
        x0 = np.linspace(-6.0, 8.0, 70_001)
        eps = (x[:, None] - math.sqrt(abar) * x0) / math.sqrt(1.0 - abar)
        weight = mixture_pdf(x0, mix) * np.exp(-0.5 * eps * eps)
        eps_hat = np.trapezoid(weight * eps, x0, axis=1) / np.trapezoid(weight, x0, axis=1)
        denoised = (x - math.sqrt(1.0 - abar) * eps_hat) / math.sqrt(abar)
        assert np.max(np.abs(denoised - ddpm_denoised_action(x, abar, mix))) < 1e-8


@app.function
def test_open_loop_error_is_var_for_the_mean_and_twice_for_a_sample():
    # Monte Carlo: 200,000 seeded recorded actions x0, each paired with one action a. (a - x0)^2 has a mean near 2 and a
    # variance below 8 here, so the standard error (SE) of its mean is below 0.0064. The tolerance 0.05 is 7.8 SE:
    # each of the four comparisons fails by chance with a probability below 1e-14.
    toy = action_modes()
    mix = two_modes(toy["m"], toy["s"])
    n = 200_000
    mean, var = mixture_moments(mix)
    record = sample_pairs(n, mix, seed=21)[0]
    sample = sample_pairs(n, mix, seed=22)[0]
    assert abs(np.mean((sample - record) ** 2) - 2.0 * var) < 0.05
    assert abs(open_loop_mse(sample, mix) - 2.0 * var) < 0.05
    # The closed form against independent records for the actions of a sampler: K = 8 Euler steps from 2,000 starts.
    actions = np.tile(euler_paths(even_quantiles(normal_cdf, 2000), 8, mix)[-1], n // 2000)
    assert abs(np.mean((actions - record) ** 2) - open_loop_mse(actions, mix)) < 0.05
    # The mean action scores exactly Var(x0); for the uneven mixture too, whose mean is not 0.
    for m in (mix, uneven_modes()):
        assert abs(open_loop_mse([mixture_moments(m)[0]], m) - mixture_moments(m)[1]) < 1e-12
    assert abs(np.mean((mean - record) ** 2) - var) < 0.05


@app.function
def test_loss_at_pure_noise_is_the_action_variance():
    # At t = 1 the exact field is x - E[x0], so the flow-matching loss there is the variance of x0.
    # Monte Carlo with 200,000 seeded pairs: the relative SE of a sample variance is below 0.4 % for these mixtures.
    # The 3 % tolerance is more than 7 SE: a false failure has a probability below 1e-12 for each mixture.
    toy = action_modes()
    two = two_modes(toy["m"], toy["s"])
    for mix in (two, uneven_modes(), one_side(two, 1)):
        x0, x1 = sample_pairs(200_000, mix, seed=23)
        mean, var = mixture_moments(mix)
        assert np.max(np.abs(flow_velocity(x1, 1.0, mix) - (x1 - mean))) < 1e-9
        loss = np.mean((flow_velocity(x1, 1.0, mix) - (x1 - x0)) ** 2)
        assert abs(loss / var - 1.0) < 0.03


@app.function
def test_side_input_leaves_one_mode_that_one_step_reaches():
    toy = action_modes()
    two = two_modes(toy["m"], toy["s"])
    right = one_side(two, 1)
    assert np.allclose(mixture_moments(right), (toy["m"], toy["s"] ** 2), rtol=0.0, atol=1e-12)
    starts = even_quantiles(normal_cdf, 2000)
    one_step = euler_paths(starts, 1, right)[-1]
    assert np.max(np.abs(one_step - toy["m"])) < 1e-9 and collision_share(one_step, toy["w"]) == 0.0
    # Deterministic inputs: with one mode, one step lands closer to the demonstrations than with two modes.
    w1_side = wasserstein_1(one_step, even_quantiles(lambda v: mixture_cdf(v, right), 2000))
    w1_two = wasserstein_1(euler_paths(starts, 1, two)[-1], even_quantiles(lambda v: mixture_cdf(v, two), 2000))
    assert w1_side < 0.5 * w1_two


@app.function
def test_quiz_answers():
    # Footing 1: Var(0.6 X + 0.8 Y) = 1 with forward_noise at abar = 0.36. 400,000 seeded draws; the sample variance
    # has a relative standard error of sqrt(2 / 400,000) = 0.22 %. A 2 % tolerance fails a correct claim with p < 1e-12.
    rng = np.random.default_rng(31)
    mixed = forward_noise(rng.standard_normal(400_000), rng.standard_normal(400_000), 0.36)
    assert abs(float(np.var(mixed)) - 1.0) < 0.02
    assert abs(0.6 + 0.8 - 1.4) < 1e-12 and abs((0.6 + 0.8) ** 2 - 1.96) < 1e-12 and abs(0.6 * 0.8 - 0.48) < 1e-12
    # Footing 2: the mean beats every other fixed guess, the median included (uneven mixture: mean 0.65, median 0.55).
    uneven = uneven_modes()
    mean, var = mixture_moments(uneven)
    median = float(even_quantiles(lambda v: mixture_cdf(v, uneven), 1)[0])
    assert abs(open_loop_mse([mean], uneven) - var) < 1e-12
    assert all(open_loop_mse([c], uneven) >= var for c in np.linspace(-2.0, 3.0, 501))
    assert open_loop_mse([median], uneven) > var + 1e-3
    # Footing 3: one Euler step 2 + 0.5 * (-2) = 1; against the velocity 3; a full step 0.
    assert 2.0 + 0.5 * -2.0 == 1.0 and 2.0 - 0.5 * -2.0 == 3.0 and 2.0 + 1.0 * -2.0 == 0.0
    # Section 1: x_t = 1.1; without square roots 0.82; without the noise factor 1.3. The variance stays 1.
    assert abs(forward_noise(1.0, 0.5, 0.64) - 1.1) < 1e-12
    assert abs(0.64 * 1.0 + 0.36 * 0.5 - 0.82) < 1e-12 and abs(0.8 + 0.5 - 1.3) < 1e-12
    toy = action_modes()
    mix = two_modes(toy["m"], toy["s"])
    for abar in (0.9, 0.3):
        assert abs(mixture_moments(noisy_modes(mix, abar))[1] - 1.0) < 1e-12
    # Section 2: the SNR fixes abar; the two schedules reach the merge SNR at different steps.
    snr_star = merge_snr(toy["m"], toy["s"])
    assert abs(float(snr(abar_of_snr(snr_star))) - snr_star) < 1e-12
    assert merge_step(linear_schedule(0.02), snr_star) != merge_step(cosine_schedule(), snr_star)
    # Section 2: merge SNR 1.19; m^2 - s^2 = 0.84; 1/m^2 = 1.09; 1/(m - s) = 1.47.
    assert abs(snr_star - 1.19) < 0.005
    m, s = toy["m"], toy["s"]
    assert abs(m * m - s * s - 0.84) < 0.005 and abs(1.0 / (m * m) - 1.09) < 0.005 and abs(1.0 / (m - s) - 1.47) < 0.005
    # Section 3: one Euler step lands on the mean action from every start.
    assert np.max(np.abs(euler_paths(np.linspace(-3.0, 3.0, 13), 1, uneven)[-1] - mean)) < 1e-9
    # Section 3: the mean action scores Var(x0), seeded samples score about 2 Var(x0). With 200,000 samples the
    # standard error is below 0.0064; the 0.05 tolerance is 7.8 standard errors, so p < 1e-14.
    mean2, var2 = mixture_moments(mix)
    samples = sample_pairs(200_000, mix, seed=22)[0]
    assert abs(open_loop_mse([mean2], mix) - var2) < 1e-12
    assert abs(open_loop_mse(samples, mix) - 2.0 * var2) < 0.05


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
    # The plots use the light colors of the same roles. Truth and neutral results are dark gray.
    PLOT = {
        "state": STATE["light"],
        "uncertainty": UNCERTAINTY["light"],
        "data": DATA["light"],
        "weight": WEIGHT["light"],
        "model": MODEL["light"],
        "truth": "#222222",
        "neutral": "#444444",
        "before": "#888888",
    }

    def sci(x, digits=2):
        """A number for LaTeX: fixed point for 0.01 <= |x| < 1000, else a mantissa times a power of ten."""
        x = float(x)
        if x == 0.0 or 0.01 <= abs(x) < 1000.0:
            return f"{x:.{digits}f}"
        e = math.floor(math.log10(abs(x)))
        mantissa = round(x / 10.0**e, digits)
        if abs(mantissa) >= 10.0:
            mantissa, e = mantissa / 10.0, e + 1
        if digits == 0 and mantissa == 1.0:
            return rf"10^{{{e}}}"
        return rf"{mantissa:.{digits}f} \times 10^{{{e}}}"

    return DATA, MODEL, ObservablePlot, PLOT, TangleLatex, UNCERTAINTY, WEIGHT, mo, sci


@app.cell(hide_code=True)
def _():
    # The toy demonstrations and the even spreads of noise and actions that sections 1 to 3 share.
    toy = action_modes()
    mix = two_modes(toy["m"], toy["s"])
    snr_star = merge_snr(toy["m"], toy["s"])
    starts = even_quantiles(normal_cdf, 2000)
    action_quantiles = even_quantiles(lambda v: mixture_cdf(v, mix), 2000)
    return action_quantiles, mix, snr_star, starts, toy


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Diffusion and flow matching for actions

    A robot arm must pass a box. Almost all demonstrations pass it on the left or on the right, half on each side.
    A policy trained with a squared error predicts the average action: straight into the box.
    Diffusion Policy (Chi et al., 2023) and $\pi_0$ (Black et al., 2024) learn the whole action distribution.
    A sample from that distribution goes left or right, like the demonstrations.

    | Where this idea lives in the repository | File |
    |---|---|
    | Flow matching against ACT in Tutorial 05; discrete diffusion and openpi in lessons C to E | [`vla/README.md`](../../vla/README.md) |
    | `FlowMatchingVLA`: the loss in `compute_loss`, the Euler steps in `sample_actions` | [`vla/vla_lab/models.py`](../../vla/vla_lab/models.py) |
    | The training run of Tutorial 05 | [`vla/tutorials/05_train_vla_flow_matching_vs_act.py`](../../vla/tutorials/05_train_vla_flow_matching_vs_act.py) |
    | $\pi_0$ in openpi: `compute_loss` from line 189, `sample_actions` from line 217 | [`third_party/openpi/src/openpi/models/pi0.py`](../../third_party/openpi/src/openpi/models/pi0.py) |
    | One $\pi_{0.5}$ call in steps: the prefix cache, step counts on the real model and on a two-mode toy | [`integrations/openpi/README.md`](../../integrations/openpi/README.md) |
    | Cosmos 3: clean and noisy parts of one request, inverse dynamics against a policy, action scaling | [`integrations/cosmos3/README.md`](../../integrations/cosmos3/README.md) |
    | The Cosmos 3 action path in NumPy: `flow_interpolate`, `sigma_schedule`, `normalize_action` | [`integrations/cosmos3/cosmos3_methods.py`](../../integrations/cosmos3/cosmos3_methods.py) |
    | Linear and cosine schedules of a DiT action head (starVLA), lines 102 to 137 | [`.../DiT_modules/gaussian_diffusion.py`](../../third_party/RoboDojo/XPolicyLab/policy/Spark_0/source_starvla/starVLA/model/modules/action_model/DiT_modules/gaussian_diffusion.py) |

    Notation: the action is one number here, so each density fits in one plot. $x_0$ is a clean action.
    $\varepsilon$ and $x_1$ are noise draws from $\mathcal{N}(0, 1)$. In both processes of this notebook, a larger $t$ means more noise.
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
    ## 1. The forward process: blend the action with noise

    A sampler needs a start that is easy to draw: pure noise. So training needs a road from each action to noise.
    How can each point of that road keep the same size as the actions? Mix with weights whose squares add to 1 (T1).
    Training starts from a clean action $x_0$ of a demonstration.
    The forward process blends it with noise $\varepsilon \sim \mathcal{N}(0, 1)$:

    $$x_t = \sqrt{\bar\alpha_t}\, x_0 + \sqrt{1-\bar\alpha_t}\, \varepsilon.$$

    Source: Ho et al. (2020), Eq. (4).
    The weight $\bar\alpha_t$ falls from 1 at $t = 0$ to almost 0 at the last step.
    The squares of the two factors add to 1. So actions with variance 1 keep variance 1 at every step (T1).
    Robot actions come in metres, radians and gripper flags, so training first scales each action number.
    Cosmos 3 maps the 1st and 99th percentile of the data to $-1$ and $1$ and clips the rest.
    Then clean actions and noise have about the same size.
    Source: `normalize_action` in `integrations/cosmos3/cosmos3_methods.py`.
    DDPM trains a network to predict $\varepsilon$ from $x_t$ and $t$ (Ho et al. 2020, Eq. (14) and Algorithm 1).
    The sampler then removes the noise step by step (Algorithm 2).

    Drag the colored numbers sideways. Click a number to type a value.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, TangleLatex, UNCERTAINTY, WEIGHT, mo):
    noise_box = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"x_t &= \sqrt{\bar\alpha_t}\; x_0 + \sqrt{1-\bar\alpha_t}\; \varepsilon \\"
                r"&= \sqrt{\note{ab}{\tangle{abar}}} \cdot \note{a}{\tangle{x0}}"
                r" + \sqrt{1-\tangle{abar}} \cdot \bigl(\note{e}{\tangle{eps}}\bigr)"
                r"\end{aligned}"
            ),
            parameters={
                "abar": {"value": 0.7, "min_value": 0.01, "max_value": 0.99, "step": 0.01, "digits": 2, "color": WEIGHT},
                "x0": {"value": 0.96, "min_value": -2.0, "max_value": 2.0, "step": 0.02, "digits": 2, "color": DATA},
                "eps": {"value": -0.8, "min_value": -3.0, "max_value": 3.0, "step": 0.05, "digits": 2, "color": UNCERTAINTY},
            },
            notes={
                "ab": "share of signal power",
                "a": "clean action of a demonstration",
                "e": "one draw of Gaussian noise",
            },
            theme="light",
        )
    )
    return (noise_box,)


@app.cell(hide_code=True)
def _(ObservablePlot, PLOT, mix, mo, noise_box, toy):
    _v, _v0 = noise_box.values, noise_box.committed_values
    _ab, _x0, _eps = _v["abar"], _v["x0"], _v["eps"]
    xt_now = forward_noise(_x0, _eps, _ab)
    _xs = np.linspace(-4.0, 4.0, 321)
    _names = ["demonstrations x₀", "all noisy actions xₜ", "noisy copies of this x₀"]
    _curves = [
        mixture_pdf(_xs, mix),
        mixture_pdf(_xs, noisy_modes(mix, _ab)),
        mixture_pdf(_xs, noisy_modes(point_mass(_x0), _ab)),
    ]
    _rows = [{"x": float(_x), "y": float(_y), "curve": _n} for _n, _c in zip(_names, _curves) for _x, _y in zip(_xs, _c)]
    _before = [{"x": float(_x), "y": float(_y)} for _x, _y in zip(_xs, mixture_pdf(_xs, noisy_modes(mix, _v0["abar"])))]
    _plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 44, marginBottom: 44,
            style: { fontSize: "13px" },
            color: { legend: true, domain: names, range: [c.data, c.truth, c.state] },
            x: { domain: [-4, 4], label: "action value", labelAnchor: "center", labelOffset: 36 },
            y: { domain: [0, 1.1], grid: true, label: "density" },
            marks: [
                Plot.ruleY([0]),
                Plot.areaY(rows.filter((d) => d.curve === names[0]), { x: "x", y: "y", fill: c.data, fillOpacity: 0.12 }),
                Plot.line(before, { x: "x", y: "y", stroke: c.before, strokeDasharray: "4,4", clip: true }),
                Plot.line(rows, { x: "x", y: "y", z: "curve", stroke: "curve", strokeWidth: 2.2, clip: true }),
                Plot.dot([x0], { x: (d) => d, y: 0, fill: c.data, r: 6 }),
                Plot.dot([xt], { x: (d) => d, y: 0, fill: c.state, stroke: "white", r: 6 }),
            ],
        })
        """,
        variables={"rows": _rows, "before": _before, "names": _names, "x0": _x0, "xt": xt_now, "c": PLOT},
        width=640,
        height=320,
    )
    _signal, _noise = math.sqrt(_ab) * _x0, math.sqrt(1.0 - _ab) * _eps

    def _term(value, digits):
        """A term of a sum: in parentheses when it is negative."""
        return f"({value:.{digits}f})" if value < 0 else f"{value:.{digits}f}"

    mo.vstack(
        [
            noise_box,
            _plot,
            mo.md(
                rf"""
                $x_t = \sqrt{{{_ab:.2f}}} \cdot {_term(_x0, 2)} + \sqrt{{{1.0 - _ab:.2f}}} \cdot {_term(_eps, 2)}
                = {_term(_signal, 3)} + {_term(_noise, 3)} = {xt_now:.3f}$.
                Teal: the demonstrations, two modes at $\pm {toy["m"]:.2f}$ with spread ${toy["s"]:.2f}$.
                Black: the density of $x_t$ over all demonstrations.
                Blue: the noisy copies of this $x_0$, the density $\mathcal{{N}}(\sqrt{{\bar\alpha_t}}\, x_0,\ 1-\bar\alpha_t)$.
                The teal dot is $x_0$ and the blue dot is $x_t$.
                While you drag, the dashed gray curve shows the black curve from before the drag.
                """
            ),
        ],
        gap=0.6,
    )
    return (xt_now,)


@app.cell(hide_code=True)
def _(mix, mo, noise_box, xt_now):
    _v = noise_box.values
    _ab = _v["abar"]
    _signal, _noise = math.sqrt(_ab) * _v["x0"], math.sqrt(1.0 - _ab) * _v["eps"]
    _var = mixture_moments(noisy_modes(mix, _ab))[1]
    _var0 = mixture_moments(mix)[1]
    _peaks = count_peaks(mixture_pdf(np.linspace(-4.0, 4.0, 8001), noisy_modes(mix, _ab)))
    mo.md(rf"""
    **Analogy.** A mixing desk has two faders: the song and the crowd noise.
    When you raise one fader, the desk lowers the other. So the total loudness stays the same.

    **Do.** Predict first, then drag to check:

    1. Drag $\bar\alpha_t$ to 0.99. Which curve does the black curve copy?
    2. With $\bar\alpha_t$ at 0.05, drag $x_0$ from $-2$ to 2. How far does the blue curve move, compared with its spread?
    3. Lower $\bar\alpha_t$ slowly from 0.9. Do the two peaks of the black curve merge above or below 0.5?

    **Observe.** The signal part is ${_signal:.3f}$ and the noise part is ${_noise:.3f}$, so $x_t = {xt_now:.3f}$.
    The blue curve has its center at the signal part and the spread ${math.sqrt(1.0 - _ab):.3f}$.
    The black curve has variance ${_var:.3f}$ at every $\bar\alpha_t$, because the demonstrations have variance ${_var0:.3f}$.
    It shows {_peaks} peak{"s" if _peaks != 1 else ""} now.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_forward = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_forward])
    return (check_forward,)


@app.cell(hide_code=True)
def _(check_forward, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_forward.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    _c = ddpm_constants()
    mo.md(rf"""
    ## 2. The signal-to-noise ratio: one number for the noise level

    Two schedules reach the same noise level at different steps $t$. So the step alone cannot describe the noise.
    Which number does? In $x_t$ the action carries the power $\bar\alpha_t$, and the noise carries $1 - \bar\alpha_t$.
    Their ratio is the signal-to-noise ratio (T2):

    $$\text{{SNR}}(t) = \frac{{\bar\alpha_t}}{{1-\bar\alpha_t}}.$$

    Equal SNR means equal $\bar\alpha_t$, so the noisy actions $x_t$ have the same density. The step $t$ is only a label.
    A schedule decides how fast the SNR falls.
    DDPM raises the step noise $\beta_t$ linearly from ${_c["beta_first"]:g}$ to $\beta_T = {_c["beta_last"]:g}$ over $T = {_c["T"]}$ steps.
    The cosine schedule shapes $\bar\alpha_t$ directly.
    The sampler starts from pure noise $\mathcal{{N}}(0, 1)$. So the last step must leave almost no signal.
    $L_T$ measures in bits how far the noisy copies $x_T$ of an action are from pure noise.
    Sources: Kingma et al. (2021), Eq. (2), for the SNR.
    Ho et al. (2020), section 4, and Nichol and Dhariwal (2021), Eq. (17), for the schedules and $L_T$.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, UNCERTAINTY, mo):
    schedule_box = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\text{SNR}(t) &= \frac{\bar\alpha_t}{1-\bar\alpha_t}, \qquad t = \note{tt}{\tangle{t}} \\"
                r"\bar\alpha_t &= \prod_{j=1}^{t} (1-\beta_j), \qquad \beta_T = \note{bb}{\tangle{bT}}"
                r"\end{aligned}"
            ),
            parameters={
                "t": {"value": 250, "min_value": 10, "max_value": 1000, "step": 10, "digits": 0, "pixels_per_step": 3,
                      "color": MODEL},
                "bT": {"value": 0.02, "min_value": 0.002, "max_value": 0.04, "step": 0.001, "digits": 3,
                       "color": UNCERTAINTY},
            },
            notes={
                "tt": "step of the forward process",
                "bb": "noise variance added in the last step",
            },
            theme="light",
        )
    )
    return (schedule_box,)


@app.cell(hide_code=True)
def _(ObservablePlot, PLOT, mo, schedule_box, snr_star):
    _v, _v0 = schedule_box.values, schedule_box.committed_values
    _t = int(round(_v["t"]))
    lin_abar = linear_schedule(_v["bT"])
    cos_abar = cosine_schedule()
    _lin0 = linear_schedule(_v0["bT"])
    _T = lin_abar.size - 1
    _ts = np.arange(0, _T + 1, 5)
    _names = ["linear (DDPM)", "cosine"]
    _abar_rows, _snr_rows = [], []
    for _n, _a in zip(_names, (lin_abar, cos_abar)):
        _abar_rows += [{"t": int(_s), "a": float(_a[_s]), "schedule": _n} for _s in _ts]
        _snr_rows += [{"t": int(_s), "l": float(np.log10(snr(_a[_s]))), "schedule": _n} for _s in _ts[1:]]
    _abar_before = [{"t": int(_s), "a": float(_lin0[_s])} for _s in _ts]
    _snr_before = [{"t": int(_s), "l": float(np.log10(snr(_lin0[_s])))} for _s in _ts[1:]]
    _now = [{"t": _t, "a": float(_a[_t]), "l": float(np.log10(snr(_a[_t]))), "schedule": _n}
            for _n, _a in zip(_names, (lin_abar, cos_abar))]
    _common = {"names": _names, "now": _now, "t": _t, "T": _T, "c": PLOT}
    _abar_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 48, marginBottom: 44,
            style: { fontSize: "13px" },
            color: { legend: true, domain: names, range: [c.uncertainty, c.neutral] },
            x: { domain: [0, T], label: "step t", labelAnchor: "center", labelOffset: 36 },
            y: { domain: [0, 1], grid: true, label: "ᾱₜ: share of signal power" },
            marks: [
                Plot.ruleY([astar], { stroke: c.data, strokeDasharray: "6,4", strokeWidth: 1.5 }),
                Plot.text([astar], { x: T, y: (d) => d, text: () => "modes merge", textAnchor: "end", dy: -8, fill: c.data }),
                Plot.line(before, { x: "t", y: "a", stroke: c.before, strokeDasharray: "4,4" }),
                Plot.line(rows, { x: "t", y: "a", z: "schedule", stroke: "schedule", strokeWidth: 2.2 }),
                Plot.ruleX([t], { stroke: c.model, strokeWidth: 1.5 }),
                Plot.dot(now, { x: "t", y: "a", fill: "schedule", stroke: "white", r: 5 }),
            ],
        })
        """,
        variables={**_common, "rows": _abar_rows, "before": _abar_before, "astar": float(abar_of_snr(snr_star))},
        width=440,
        height=300,
    )
    _snr_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 48, marginBottom: 44,
            style: { fontSize: "13px" },
            color: { domain: names, range: [c.uncertainty, c.neutral] },
            x: { domain: [0, T], label: "step t", labelAnchor: "center", labelOffset: 36 },
            y: { domain: [-9, 4.5], grid: true, label: "log₁₀ SNR(t)" },
            marks: [
                Plot.ruleY([lstar], { stroke: c.data, strokeDasharray: "6,4", strokeWidth: 1.5 }),
                Plot.text([lstar], { x: T, y: (d) => d, text: () => "modes merge", textAnchor: "end", dy: -8, fill: c.data }),
                Plot.line(before, { x: "t", y: "l", stroke: c.before, strokeDasharray: "4,4", clip: true }),
                Plot.line(rows, { x: "t", y: "l", z: "schedule", stroke: "schedule", strokeWidth: 2.2, clip: true }),
                Plot.ruleX([t], { stroke: c.model, strokeWidth: 1.5 }),
                Plot.dot(now, { x: "t", y: "l", fill: "schedule", stroke: "white", r: 5, clip: true }),
            ],
        })
        """,
        variables={**_common, "rows": _snr_rows, "before": _snr_before, "lstar": float(math.log10(snr_star))},
        width=440,
        height=300,
    )
    mo.vstack(
        [
            schedule_box,
            mo.hstack([_abar_plot, _snr_plot], justify="start", align="end", gap=1),
            mo.md(
                r"""
                Left: $\bar\alpha_t$ of the linear schedule (orange, with your $\beta_T$) and of the cosine schedule (dark gray).
                Right: the same schedules as $\log_{10}$ SNR. The dashed teal line marks where the two modes merge.
                The purple line is your step $t$.
                While you drag, the dashed gray curve shows the linear schedule from before the drag.
                """
            ),
        ],
        gap=0.6,
    )
    return cos_abar, lin_abar


@app.cell(hide_code=True)
def _(cos_abar, lin_abar, mo, schedule_box, sci, snr_star, toy):
    _t = int(round(schedule_box.values["t"]))
    _c = ddpm_constants()
    _merge_lin, _merge_cos = merge_step(lin_abar, snr_star), merge_step(cos_abar, snr_star)
    # Steps 1 ... merge - 1 keep two peaks. Without a merge, all T steps keep them.
    _two_lin = _merge_lin - 1 if _merge_lin else _c["T"]
    _two_cos = _merge_cos - 1 if _merge_cos else _c["T"]
    _bits = float(prior_kl_bits(toy["m"], lin_abar[-1]))
    _bits_avg = prior_kl_bits_uniform(lin_abar[-1])
    mo.md(rf"""
    **Analogy.** Two drivers leave a radio station at different speeds. The song fades with the distance, not with the clock.
    The SNR is the loudness of the song, and the step $t$ is only the clock.

    **Do.** Predict first, then drag to check:

    1. Drag $t$ to where the orange curve crosses the teal line. Is the cosine curve still above the line there?
    2. Raise $\beta_T$ to 0.04. Does the merge step of the linear schedule move earlier or later?
    3. Lower $\beta_T$ to 0.005. Does $L_T$ stay near the ${sci(_c["L_T_bits"], 0)}$ bits of DDPM?

    **Observe.** At step {_t} the SNR is ${sci(snr(lin_abar[_t]))}$ (linear) and ${sci(snr(cos_abar[_t]))}$ (cosine).
    The modes merge at SNR $= {snr_star:.3f}$, that is at $\bar\alpha_t = {abar_of_snr(snr_star):.3f}$.
    The linear schedule gets there at step {_merge_lin if _merge_lin else "never"}, the cosine schedule at step {_merge_cos if _merge_cos else "never"}.
    A sampler runs from step {_c["T"]} down to 0. The two modes form only in steps {_two_lin} to 1 of the linear schedule.
    The cosine schedule gives them steps {_two_cos} to 1.
    Nichol and Dhariwal (2021), section 3.2, tested images of 32 and 64 pixels.
    There the noisiest steps of the linear schedule add little to sample quality.
    At the last step the linear schedule keeps SNR $= {sci(snr(lin_abar[-1]))}$.
    The noisy copies of a mode center then differ from pure noise by $L_T = {sci(_bits)}$ bits.
    For $x_0$ uniform on $[-1, 1]$, the average is $L_T = {sci(_bits_avg)}$ bits.
    Ho et al. (2020), section 4, report about ${sci(_c["L_T_bits"], 0)}$ bits per dimension for images scaled to $[-1, 1]$.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_snr = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_snr])
    return (check_snr,)


@app.cell(hide_code=True)
def _(check_snr, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_snr.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Flow matching: straight paths and a few Euler steps

    DDPM removes the noise in many small steps. Can a sampler reach an action in a few large steps?
    Euler steps follow the current velocity (T4), so they stay exact on straight paths with constant velocity.
    Flow matching joins an action $x_0$ and a noise draw $x_1 \sim \mathcal{N}(0, 1)$ with a straight line:

    $$x_t = (1-t)\, x_0 + t\, x_1, \qquad v = x_1 - x_0.$$

    Along each line the velocity $v$ is constant. The network sees only $x_t$ and $t$, not the pair.
    Many lines cross each point. So under a squared error, the best answer is their average (T3): $\hat v(x, t) = \mathbb{E}[x_1 - x_0 \mid x_t = x]$.
    Sampling starts at noise, $t = 1$, and takes $K$ Euler steps back to $t = 0$.
    Here $\hat v$ is exact: the field of a perfectly trained network. Sources: Lipman et al. (2023) and Liu et al. (2023).

    openpi's `pi0.py` runs time in this direction: `x_t = time_expanded * noise + (1 - time_expanded) * actions`.
    It samples with `num_steps=10` steps from `time = 1`.
    The $\pi_0$ paper counts time the other way, and so does `vla_lab/models.py`: $\tau = 1 - t$.
    Its `FlowMatchingVLA` samples with `denoise_steps=8` Euler steps.

    Each Euler step calls the network once. $\pi_0$ reads the images and the prompt in one pass and keeps their keys and values.
    Each step then runs only the small action expert on the noisy chunk, so one more step costs little.
    Cosmos 3, a world-action model, trains on the same straight path with the same target $x_1 - x_0$.
    A request gives some frames or actions as clean input, and the model draws the rest from noise.
    The steps matter where the paths bend. Paths bend most where one input allows several actions.
    More clean input leaves fewer such actions.
    Sources: `sample_actions` in `pi0.py`; `flow_interpolate` and `sequence_plan` in `integrations/cosmos3/cosmos3_methods.py`.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, UNCERTAINTY, mo):
    flow_box = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"x_t &= (1-t)\, x_0 + t\, x_1, \qquad x_1 = \note{z}{\tangle{x1}} \\"
                r"v &= x_1 - x_0, \qquad \hat v(x, t) = \mathbb{E}[\, v \mid x_t = x \,] \\"
                r"x &\leftarrow x - \Delta\, \hat v(x, t), \qquad \Delta = 1/\note{kk}{\tangle{K}}"
                r"\end{aligned}"
            ),
            parameters={
                "x1": {"value": 0.3, "min_value": -2.5, "max_value": 2.5, "step": 0.05, "digits": 2, "color": UNCERTAINTY},
                "K": {"value": 8, "min_value": 1, "max_value": 40, "step": 1, "digits": 0, "color": MODEL},
            },
            notes={
                "z": "noise draw of the black path",
                "kk": "Euler steps from noise to action",
            },
            theme="light",
        )
    )
    return (flow_box,)


@app.cell(hide_code=True)
def _(ObservablePlot, PLOT, action_quantiles, flow_box, mix, mo, snr_star, starts, toy):
    _v, _v0 = flow_box.values, flow_box.committed_values
    _k, _x1 = int(round(_v["K"])), _v["x1"]
    _paths = euler_paths(starts, _k, mix)
    sampled = _paths[-1]
    _times = 1.0 - np.arange(_k + 1) / _k
    _show = np.arange(40, starts.size, 80)
    _path_rows = [{"t": float(_times[_i]), "x": float(_paths[_i, _j]), "id": int(_j)} for _j in _show for _i in range(_k + 1)]
    black_path = euler_paths(np.array([_x1]), _k, mix)[:, 0]
    _black_rows = [{"t": float(_times[_i]), "x": float(black_path[_i])} for _i in range(_k + 1)]
    _k0 = int(round(_v0["K"]))
    _black0 = euler_paths(np.array([_v0["x1"]]), _k0, mix)[:, 0]
    _before_rows = [{"t": float(1.0 - _i / _k0), "x": float(_black0[_i])} for _i in range(_k0 + 1)]
    _a0, _a1 = sample_pairs(40, mix, seed=1)
    _pair_rows = [{"t": _tt, "x": float(_p), "id": _j} for _j, (_q0, _q1) in enumerate(zip(_a0, _a1))
                  for _tt, _p in ((0.0, _q0), (1.0, _q1))]
    t_star = straight_path_time(snr_star)
    # Share of the noisy actions x_t inside the width of the obstacle, at the merge time and at t = 0.
    _band_star = obstacle_share(straight_path_modes(mix, t_star), toy["w"])
    _band_end = obstacle_share(straight_path_modes(mix, 0.0), toy["w"])
    _path_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 44, marginBottom: 44,
            style: { fontSize: "13px" },
            x: { domain: [1.03, -0.03], ticks: [1, 0.8, 0.6, 0.4, 0.2, 0], label: "time t: noise (left) to action (right)",
                 labelAnchor: "center", labelOffset: 36 },
            y: { domain: [-2.6, 2.6], grid: true, label: "x" },
            marks: [
                Plot.line(pairs, { x: "t", y: "x", z: "id", stroke: "#999999", strokeOpacity: 0.35, clip: true }),
                Plot.ruleX([tstar], { stroke: c.data, strokeDasharray: "6,4", strokeWidth: 1.5 }),
                Plot.line(paths, { x: "t", y: "x", z: "id", stroke: c.state, strokeOpacity: 0.5, strokeWidth: 1.3, clip: true }),
                Plot.line(before, { x: "t", y: "x", stroke: c.before, strokeDasharray: "4,4", strokeWidth: 2, clip: true }),
                Plot.line(black, { x: "t", y: "x", stroke: c.truth, strokeWidth: 2.6, clip: true }),
                Plot.dot(black, { x: "t", y: "x", fill: c.truth, r: 3.2, clip: true }),
                Plot.dot(black.slice(0, 1), { x: "t", y: "x", fill: c.uncertainty, stroke: "white", r: 6.5, clip: true }),
                Plot.ruleX([0], { y1: -w, y2: w, stroke: c.neutral, strokeWidth: 7 }),
            ],
        })
        """,
        variables={"pairs": _pair_rows, "paths": _path_rows, "black": _black_rows, "before": _before_rows,
                   "tstar": t_star, "w": toy["w"], "c": PLOT},
        width=470,
        height=330,
    )
    # 51 bars of width 0.1 with 0 at the center of a bar: at K = 1 all actions are exactly 0.
    _edges, _heights = density_histogram(sampled, -2.55, 2.55, 51)
    _bars = [{"x1": float(_a), "x2": float(_b), "y": float(_h)} for _a, _b, _h in zip(_edges[:-1], _edges[1:], _heights)]
    _xs = np.linspace(-2.5, 2.5, 251)
    _data_rows = [{"x": float(_x), "y": float(_y)} for _x, _y in zip(_xs, mixture_pdf(_xs, mix))]
    _hist_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 44, marginBottom: 44,
            style: { fontSize: "13px" },
            x: { domain: [-2.5, 2.5], label: "sampled action", labelAnchor: "center", labelOffset: 36 },
            y: { domain: [0, 1.2], grid: true, label: "density" },
            marks: [
                Plot.rect([0], { x1: -w, x2: w, y1: 0, y2: 1.2, fill: c.neutral, fillOpacity: 0.12 }),
                Plot.text([0], { x: 0, y: 1.14, text: () => "obstacle", fill: c.neutral }),
                Plot.rectY(bars, { x1: "x1", x2: "x2", y: "y", fill: c.state, fillOpacity: 0.5, inset: 0.5, clip: true }),
                Plot.line(data, { x: "x", y: "y", stroke: c.data, strokeWidth: 2.2 }),
                Plot.ruleY([0]),
            ],
        })
        """,
        variables={"bars": _bars, "data": _data_rows, "w": toy["w"], "c": PLOT},
        width=400,
        height=330,
    )
    mo.vstack(
        [
            flow_box,
            mo.hstack([_path_plot, _hist_plot], justify="start", gap=1),
            mo.md(
                rf"""
                Left: sampling runs from noise at $t = 1$ to the action at $t = 0$.
                Gray: the straight lines of {_a0.size} training pairs. Blue: Euler paths from {_show.size} evenly spread noise draws.
                Black: the path from your $x_1$, with the orange start. The gray bar at $t = 0$ is the obstacle.
                Right of the dashed teal line, where $t < t^* = {t_star:.3f}$, the noisy actions have two peaks.
                So the paths must leave the middle there.
                At $t^*$, {_band_star * 100:.1f} % of the noisy actions lie in $|x| < {toy["w"]:.1f}$.
                At $t = 0$, only {_band_end * 100:.1f} % do.
                Right: the {sampled.size} sampled actions (blue bars) against the demonstrations (teal).
                While you drag, the dashed gray path shows the black path from before the drag.
                """
            ),
        ],
        gap=0.6,
    )
    return black_path, sampled


@app.cell(hide_code=True)
def _(action_quantiles, black_path, flow_box, mix, mo, sampled, starts, toy):
    _k, _x1 = int(round(flow_box.values["K"])), flow_box.values["x1"]
    _share = collision_share(sampled, toy["w"])
    _w1 = wasserstein_1(sampled, action_quantiles)
    _w1_double = wasserstein_1(euler_paths(starts, 2 * _k, mix)[-1], action_quantiles)
    _avg = float(antithetic_average(_x1, _k, mix)) + 0.0
    _ol = open_loop_mse(sampled, mix)
    _mean, _var = mixture_moments(mix)
    mo.md(rf"""
    **Analogy.** Walkers cross a square from all sides to two exits. At the start, their average direction points between the exits.
    Follow the average in small steps, and the walkers near you lead you to one exit.

    **Do.** Predict first, then drag to check:

    1. Set $K = 1$. Where do all the sampled actions land? What is their open-loop error?
    2. Raise $K$ one step at a time. At which $K$ does the black path leave the obstacle? Does the open-loop error rise?
    3. Drag $x_1$ from negative to positive values. Where does the black path switch from one mode to the other?

    **Observe.** With $K = {_k}$, {_share * 100:.1f} % of the {sampled.size} sampled actions hit the obstacle.
    The demonstrations hit it {obstacle_share(mix, toy["w"]) * 100:.1f} % of the time, in the tails of the two modes.
    On average, a sampled action lies ${_w1:.3f}$ from the demonstration at the same quantile: the distance $W_1$.
    In one dimension, $W_1$ pairs the sorted samples (Peyré and Cuturi 2019, Remark 2.28).
    With $2K = {2 * _k}$ steps, $W_1$ falls to ${_w1_double:.3f}$.
    Euler's method has order 1 (Burden and Faires, section 5.2). So for large $K$, doubling $K$ about halves $W_1$.
    The black path starts at $x_1 = {_x1:.2f}$ and ends at ${black_path[-1]:.3f}$.
    `FlowMatchingVLA.sample_actions` in `vla_lab/models.py` averages the actions from $+\varepsilon$ and $-\varepsilon$ by default.
    For your $x_1$ that average is ${_avg:.3f}$: the mean action, {"inside" if abs(_avg) < toy["w"] else "outside"} the obstacle.
    So on mirror modes, the default sampler gives the same action as a regression policy.
    An open-loop test scores each sampled action against one recorded demonstration.
    Here the mean squared error is ${_ol:.3f}$. The mean action scores ${_var:.3f}$, the lowest possible value.
    Yet the mean action, at ${_mean + 0.0:.2f}$, {"lies inside" if abs(_mean) < toy["w"] else "misses"} the obstacle.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_flow = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_flow])
    return (check_flow,)


@app.cell(hide_code=True)
def _(check_flow, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_flow.value)})
    return


@app.cell(hide_code=True)
def _(action_quantiles, mix, mo, starts, toy):
    # Numbers of the last derivation. The cell computes them once; no drag changes them.
    _mean, _var = mixture_moments(mix)
    _ends = {_k: euler_paths(starts, _k, mix)[-1] for _k in (1, 8, 40)}
    _ol = {_k: open_loop_mse(_a, mix) for _k, _a in _ends.items()}
    _right = one_side(mix, 1)
    _m, _s2 = mixture_moments(_right)
    # One Gaussian mode: its even quantiles are m + s z, with z the even quantiles of N(0, 1).
    _side_quantiles = _m + math.sqrt(_s2) * starts
    _w1_side = wasserstein_1(euler_paths(starts, 1, _right)[-1], _side_quantiles)
    _w1_two = wasserstein_1(_ends[1], action_quantiles)
    _open_loop = mo.md(rf"""
    Why can fewer steps look better in a test? An open-loop test compares an action $a$ with one recorded action $x_0$ for the same input.
    Given the input, $a$ and $x_0$ are independent, so the cross term is zero:

    $$\mathbb{{E}}\,(a - x_0)^2 = (\mathbb{{E}}\,a - \mathbb{{E}}\,x_0)^2 + \operatorname{{Var}}(a) + \operatorname{{Var}}(x_0).$$

    The mean action $a = \mathbb{{E}}\,x_0$ gives $\operatorname{{Var}}(x_0)$, the smallest value.
    A perfect sampler draws $a$ from the same distribution as $x_0$. It gives $2\operatorname{{Var}}(x_0)$.
    In the toy, $\operatorname{{Var}}(x_0) = {_var:.3f}$.
    The Euler sampler scores {_ol[1]:.3f} with $K = 1$, {_ol[8]:.3f} with $K = 8$ and {_ol[40]:.3f} with $K = 40$.
    So fewer steps look better in this test.
    Yet with $K = 1$, {collision_share(_ends[1], toy["w"]) * 100:.0f} % of the actions hit the obstacle.

    The same spread sets the floor of the training loss. At $t = 1$ the point $x_1$ tells nothing about $x_0$.
    So $\hat v(x_1, 1) = x_1 - \mathbb{{E}}\,x_0$, and the smallest loss there is
    $\mathbb{{E}}\,(\mathbb{{E}}\,x_0 - x_0)^2 = \operatorname{{Var}}(x_0)$.
    A small loss near $t = 1$ means one narrow answer for each input. Then one step lands near the result of many.

    A clean part of the input can narrow the answer.
    Inverse dynamics gets the future frames as clean input, so only one action sequence fits them.
    In the toy, give the side of the box as input. The actions then have one mode, with the variance $s^2 = {_s2:.4f}$.
    One Euler step lands on its center ${_m:.2f}$, outside the obstacle.
    Its $W_1$ is {_w1_side:.3f}, against {_w1_two:.3f} without the side.
    A perfect sample now scores $2s^2 = {2.0 * _s2:.3f}$ against a recording, {_var / _s2:.1f} times less than without the side.
    `test_open_loop_error_is_var_for_the_mean_and_twice_for_a_sample` checks the two scores with seeded samples.
    `test_loss_at_pure_noise_is_the_action_variance` and `test_side_input_leaves_one_mode_that_one_step_reaches`
    check the loss floor and the single mode.
    """)
    mo.accordion(
        {
            "Derivation: many small noise steps make one jump": mo.md(r"""
            Why one jump? Training wants $x_t$ for any $t$ without running $t$ noise steps.
            DDPM adds a little noise in each step: $x_t = \sqrt{1-\beta_t}\, x_{t-1} + \sqrt{\beta_t}\, \varepsilon_t$.
            Assume $x_{t-1} = \sqrt{\bar\alpha_{t-1}}\, x_0 + \sqrt{1-\bar\alpha_{t-1}}\, \varepsilon'$ and insert it:

            $$x_t = \sqrt{(1-\beta_t)\,\bar\alpha_{t-1}}\; x_0 + \sqrt{(1-\beta_t)(1-\bar\alpha_{t-1})}\; \varepsilon' + \sqrt{\beta_t}\; \varepsilon_t.$$

            The two noise terms are independent Gaussians, so their variances add (T1):
            $(1-\beta_t)(1-\bar\alpha_{t-1}) + \beta_t = 1 - (1-\beta_t)\,\bar\alpha_{t-1} = 1 - \bar\alpha_t$.
            So $x_t = \sqrt{\bar\alpha_t}\, x_0 + \sqrt{1-\bar\alpha_t}\, \varepsilon$ with $\bar\alpha_t = \prod_{j \le t} (1-\beta_j)$.
            `test_many_small_steps_equal_one_jump` runs the chain of steps with seeded noise and compares.
            `test_noisy_densities_match_monte_carlo` checks the density of $x_t$ over all demonstrations.
            """),
            "Derivation: when the two modes merge": mo.md(r"""
            Why look for the merge? At a high SNR $x_t$ shows two peaks, at a low SNR only one. Where is the switch?
            Each mode of $x_t$ has the center $\pm a$ with $a = \sqrt{\bar\alpha_t}\, m$.
            Its variance is $\sigma^2 = \bar\alpha_t s^2 + 1 - \bar\alpha_t$.
            The sum of two equal Gaussians at $\pm a$ has its stationary points where $x = a \tanh(a x / \sigma^2)$.
            $x = 0$ is always one of them.
            The right side is concave for $x > 0$, with the slope $a^2/\sigma^2$ at 0.
            So a peak away from 0 exists exactly for $a > \sigma$. Then $x = 0$ is the valley between two peaks.
            Schilling, Watkins and Watkins (2002) give this condition as $2a > 2\sigma$.
            Here it reads $\bar\alpha_t m^2 > \bar\alpha_t s^2 + 1 - \bar\alpha_t$.
            Divide by $1 - \bar\alpha_t$. For $m > s$:

            $$\text{SNR}(t)\,(m^2 - s^2) > 1 \quad\Longleftrightarrow\quad \text{SNR}(t) > \frac{1}{m^2 - s^2}.$$

            For $m \le s$ the noisy actions have one peak at every SNR.
            The threshold depends on the actions only.
            The straight path of section 3 has the factors $1-t$ and $t$, so its SNR is $((1-t)/t)^2$.
            At equal SNR its $x_t$ is a scaled copy of the DDPM $x_t$ (Kingma et al. 2021, section 5.1).
            A scale factor does not change the number of peaks, so the same threshold holds.
            `test_merge_snr_matches_a_peak_count` counts the peaks on a fine grid, for both paths and at the merge step.
            `test_equal_snr_gives_a_scaled_copy_and_the_ddpm_denoised_action` checks the scaled copy.
            """),
            "Derivation: the network learns the average velocity": mo.md(r"""
            Why an average? Many straight lines cross each point, and the network sees only the point.
            The loss of flow matching is $\mathbb{E}\,\big(v_\theta(x_t, t) - (x_1 - x_0)\big)^2$.
            At each point $(x, t)$, a squared error is smallest at the mean of the targets (T3): $\hat v(x, t) = \mathbb{E}[x_1 - x_0 \mid x_t = x]$.
            From $x_t = (1-t)\, x_0 + t\, x_1$ follows $x_1 - x_0 = (x_t - x_0)/t$.
            So $\hat v(x, t) = (x - D(x, t))/t$ with the denoised action $D(x, t) = \mathbb{E}[x_0 \mid x_t = x]$.
            In one mode $\mathcal{N}(\mu, s^2)$, $x_t$ has the mean $(1-t)\mu$ and the variance $c^2 = (1-t)^2 s^2 + t^2$.
            Gaussian conditioning (Bishop 2006, section 2.3.1) gives

            $$\mathbb{E}[x_0 \mid x_t = x] = \mu + \frac{(1-t)\, s^2}{c^2}\,\big(x - (1-t)\,\mu\big).$$

            $D$ weights the modes by their share of the density at $x$.
            DDPM's network also gives a denoised action, with $\hat\varepsilon = \mathbb{E}[\varepsilon \mid x_t]$ (Ho et al. 2020, Eq. (15)):

            $$\mathbb{E}[x_0 \mid x_t] = \big(x_t - \sqrt{1-\bar\alpha_t}\, \hat\varepsilon\big) / \sqrt{\bar\alpha_t}.$$

            So an $\varepsilon$-network and a flow network both learn the denoised action of their path.
            `test_velocity_matches_a_monte_carlo_regression` averages $x_1 - x_0$ over seeded pairs in bins of $x_t$.
            `test_velocity_solves_the_continuity_equation` checks $\partial_t p + \partial_x (p\, \hat v) = 0$ with finite differences.
            Lipman et al. (2023), Eq. (26), state this continuity equation.
            `test_equal_snr_gives_a_scaled_copy_and_the_ddpm_denoised_action` checks the DDPM form with a grid integral.
            """),
            "Derivation: one Euler step returns the mean action": mo.md(r"""
            Why start at $t = 1$? Every sampler takes its first step there, and $K = 1$ takes no other step.
            At $t = 1$ the point $x_1$ is pure noise, independent of $x_0$.
            So $D(x, 1) = \mathbb{E}[x_0]$ and $\hat v(x, 1) = x - \mathbb{E}[x_0]$.
            One Euler step gives $x_1 - \hat v(x_1, 1) = \mathbb{E}[x_0]$ for every start: the answer of a squared-error regression.
            This holds for a flow trained on independent pairs, without reflow or distillation.
            The last of $K$ steps starts at $t = 1/K$ and lands on $D(x, 1/K)$: the average action, given the current point.
            With many steps, the paths follow the exact flow. In one dimension two paths never cross.
            So the noise quantile $u$ ends at the action quantile $u$.
            Euler's method has order 1, so its error shrinks like $1/K$ (Burden and Faires, section 5.2).
            `test_euler_error_shrinks_like_one_over_k` measures the ratio.
            For two mirror modes the flow is odd: $\hat v(-x, t) = -\hat v(x, t)$. Each Euler step keeps this symmetry.
            So $+\varepsilon$ and $-\varepsilon$ end at mirror actions, and their average is $\mathbb{E}[x_0]$.
            Tests: `test_one_euler_step_returns_the_mean_action`, `test_many_euler_steps_map_noise_quantiles_to_action_quantiles`
            and `test_antithetic_average_returns_the_mean_action`.
            """),
            "Derivation: an open-loop error prefers the mean action": _open_loop,
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _c = teach_back_case()
    mo.vstack(
        [
            mo.md(rf"""
            ## 4. Teach back

            **Teach back.** A team trains `FlowMatchingVLA` on demonstrations that pass a box on the left or on the right.
            Its default `sample_actions` runs {_c["k"]} Euler steps from $+\varepsilon$ and from $-\varepsilon$, then averages the two actions.
            The gripper hits the box, so the team raises the Euler steps to {_c["k_more"]}.
            Does the gripper now pass the box? Why? Answer aloud before you open the answer.
            """),
            mo.accordion(
                {
                    "Answer": mo.md(rf"""
                    No, it still goes into the box. The two modes are mirror images, so the flow is odd.
                    Each Euler step keeps this symmetry. So for every $K$, $+\varepsilon$ and $-\varepsilon$ end at mirror actions.
                    Their average is the mean action ${_c["mean"]:.3f}$, inside the obstacle $|x_0| < {_c["w"]:.1f}$.
                    With the default `deterministic=True`, {_c["average_repo"] * 100:.0f} % of the actions hit the box at $K = {_c["k"]}$.
                    At $K = {_c["k_more"]}$, {_c["average_more"] * 100:.0f} % do.
                    A regression policy trained with a squared error gives the same action.
                    More steps only make each of the two actions more accurate.
                    With `deterministic=False`, each action comes from one noise draw.
                    Then {_c["single_repo"] * 100:.1f} % hit the box at $K = {_c["k"]}$, and {_c["single_more"] * 100:.1f} % at $K = {_c["k_more"]}$.
                    The demonstrations hit it {_c["share_data"] * 100:.1f} % of the time.
                    """)
                }
            ),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread section 3 and the derivation of one Euler step.
            Then read `sample_actions` of `FlowMatchingVLA` in `vla/vla_lab/models.py`.
            Compare `sample_actions` in `third_party/openpi/src/openpi/models/pi0.py`, lines 217 to 279: one noise draw, no average.
            Stage 2 of the openpi lesson counts steps on the real model. Stage 3 repeats this on a small model with two good paths.
            Lesson 3 of the Cosmos 3 lesson compares inverse dynamics with a policy on one robot clip.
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
