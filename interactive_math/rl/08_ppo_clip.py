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
def gaussian_pdf(x, mu, sd):
    """Density of N(mu, sd^2) at x (x can be an array)."""
    x = np.asarray(x, dtype=float)
    return np.exp(-0.5 * ((x - mu) / sd) ** 2) / (sd * math.sqrt(2.0 * math.pi))


@app.function
def gaussian_logpdf(x, mu, sd):
    """Log density of N(mu, sd^2) at x: the logp of the code. It stays finite where the density underflows."""
    x = np.asarray(x, dtype=float)
    return -0.5 * ((x - mu) / sd) ** 2 - math.log(sd) - 0.5 * math.log(2.0 * math.pi)


@app.function
def log_ratio(a, mu, sd, mu_old=0.0, sd_old=1.0):
    """log r = log pi_new(a) - log pi_old(a) for two 1D Gaussian policies: the logp - old_logp of the code."""
    a = np.asarray(a, dtype=float)
    return math.log(sd_old / sd) - 0.5 * ((a - mu) / sd) ** 2 + 0.5 * ((a - mu_old) / sd_old) ** 2


@app.function
def ratio(a, mu, sd, mu_old=0.0, sd_old=1.0):
    """r = pi_new(a) / pi_old(a), computed as exp(log r) like exercises/ex3_ppo.py line 172."""
    return np.exp(log_ratio(a, mu, sd, mu_old, sd_old))


@app.function
def ratio_mean_under_old(mu, sd, mu_old=0.0, sd_old=1.0):
    """E_old[r] as a grid integral of pi_old(a) r(a). It equals 1 for every new policy."""
    lo = min(mu - 12.0 * sd, mu_old - 12.0 * sd_old)
    hi = max(mu + 12.0 * sd, mu_old + 12.0 * sd_old)
    a = np.linspace(lo, hi, 20001)
    return float(np.trapezoid(gaussian_pdf(a, mu_old, sd_old) * ratio(a, mu, sd, mu_old, sd_old), a))


@app.function
def ratio_second_moment(mu, sd, mu_old=0.0, sd_old=1.0):
    """E_old[r^2] of two 1D Gaussian policies in closed form; infinite when sd^2 >= 2 sd_old^2.

    N old samples have Kish's effective size of about N / E_old[r^2] for the new policy.
    """
    gap = 2.0 * sd_old**2 - sd**2
    if gap <= 0.0:
        return math.inf
    return sd_old**2 / (sd * math.sqrt(gap)) * math.exp((mu - mu_old) ** 2 / gap)


@app.function
def ratio_moment_is_finite(k, sd, sd_old=1.0):
    """True when E_old[r^k] of two 1D Gaussian policies is finite: sd^2 < k / (k - 1) sd_old^2.

    Complete the square in the exponent of pi_new^k pi_old^(1 - k). Its precision c = k / sd^2 + (1 - k) / sd_old^2
    must be positive, or the integral diverges. The means do not matter.
    """
    return k / sd**2 + (1.0 - k) / sd_old**2 > 0.0


@app.function
def log_ratio_moment(k, mu, sd, mu_old=0.0, sd_old=1.0):
    """log E_old[r^k] of two 1D Gaussian policies in closed form; math.inf only when the moment is infinite.

    Complete the square in the exponent of pi_new^k pi_old^(1 - k). Its precision is c = k / sd^2 + (1 - k) / sd_old^2.
    The log has no exp, so it cannot overflow: E_old[r^4] is near e^740 for mu = 2, sd = 1.15, above the largest float.
    """
    if not ratio_moment_is_finite(k, sd, sd_old):
        return math.inf
    c = k / sd**2 + (1.0 - k) / sd_old**2
    d = mu - mu_old
    return ((k - 1) * math.log(sd_old) - k * math.log(sd) - 0.5 * math.log(c)
            + k * (k - 1) * d * d / (2.0 * sd**2 * sd_old**2 * c))


@app.function
def ratio_spread(mu, sd, mu_old=0.0, sd_old=1.0):
    """The numbers of the section 1 Observe text for the new policy N(mu, sd^2).

    m2 = E_old[r^2], variance = m2 - 1 (the variance of r), share = 100 / m2: the large-N Kish share in %.
    heavy is True when E_old[r^4] is infinite. It comes from the closed-form condition, so E_old[r^4] is never evaluated.
    """
    m2 = ratio_second_moment(mu, sd, mu_old, sd_old)
    return {
        "m2": m2,
        "variance": m2 - 1.0 if m2 - 1.0 > 1e-12 else 0.0,
        "share": 100.0 / m2,
        "heavy": not ratio_moment_is_finite(4, sd, sd_old),
    }


@app.function
def kish_size(weights):
    """Kish's effective sample size (sum w)^2 / sum w^2 of importance weights."""
    w = np.asarray(weights, dtype=float)
    return float(w.sum() ** 2 / np.sum(w * w))


@app.function
def gaussian_kl(mu_old, sd_old, mu, sd):
    """KL(pi_old || pi_new) of two 1D Gaussians: the formula of compute_kl_mean in exercises/ex3_ppo.py."""
    return math.log(sd / sd_old) + (sd_old**2 + (mu_old - mu) ** 2) / (2.0 * sd**2) - 0.5


@app.function
def kl_target():
    """target_kl of the course PPO: exercises/ex3_ppo_config.py line 15.

    adjust_learning_rate in exercises/ex3_ppo.py lowers the step size above twice the target and raises it below
    two thirds of it. integrations/drone_mujoco/rl/ppo.py (line 43) uses the same target with a similar rule.
    """
    return 0.01


@app.function
def spread_examples():
    """Old spreads sigma_old for the table of the derivation: a wide, a medium and a narrow policy."""
    return (1.0, 0.5, 0.25)


@app.function
def mean_step_for_kl(sd_old, kl):
    """Mean shift D of a Gaussian at an unchanged spread with KL(old || new) = kl: D = sd_old sqrt(2 kl)."""
    return sd_old * math.sqrt(2.0 * kl)


@app.function
def clip_edge_step(sd_old, z, eps):
    """Mean shift D at which the ratio of a sample z old spreads from the old mean first reaches 1 + eps.

    At an unchanged spread, log r = z u - u^2 / 2 with u = D / sd_old. The smaller root of z u - u^2/2 = log(1 + eps)
    is u = z - sqrt(z^2 - 2 log(1 + eps)). It exists for z^2 >= 2 log(1 + eps).
    """
    return sd_old * (z - math.sqrt(z * z - 2.0 * math.log1p(eps)))


@app.function
def clip_term(r, adv, eps):
    """One term of Eq. (7) of the PPO paper: min(r A, clip(r, 1 - eps, 1 + eps) A). r can be an array."""
    r = np.asarray(r, dtype=float)
    return np.minimum(r * adv, np.clip(r, 1.0 - eps, 1.0 + eps) * adv)


@app.function
def clip_term_slope(r, adv, eps):
    """d/dr of clip_term away from its kinks: A, or 0 where the clipped copy is the minimum (Figure 1)."""
    r = np.asarray(r, dtype=float)
    flat = ((adv > 0) & (r > 1.0 + eps)) | ((adv < 0) & (r < 1.0 - eps))
    return np.where(flat, 0.0, float(adv))


@app.function
def clip_term_side_slopes(r, adv, eps, tol=1e-9):
    """One-sided slopes (left, right) of clip_term at one r.

    They differ only on the kink of Figure 1: r = 1 + eps for A > 0, r = 1 - eps for A < 0.
    An r within tol of the kink counts as on it, because the widget gives r and eps as decimals.
    """
    if adv == 0:
        return 0.0, 0.0
    kink = 1.0 + eps if adv > 0 else 1.0 - eps
    if abs(r - kink) <= tol:
        return (float(adv), 0.0) if adv > 0 else (0.0, float(adv))
    slope = float(clip_term_slope(r, adv, eps))
    return slope, slope


@app.function
def push_return(p, h):
    """True return of the push task: J(p) = p - h p^2.

    Phase 1: a push (probability p) earns 1 and starts phase 2; a wait ends the episode.
    Phase 2 is the last step: a push (probability p) costs h, a wait costs nothing.
    """
    p = np.asarray(p, dtype=float)
    return p - h * p * p


@app.function
def push_terms(p_old, h):
    """The four (state, action) pairs of the old policy: (weight rho_old(s) pi_old(a|s), advantage A_old(s, a), action).

    Values of the old policy: V(s2) = -h p_old, Q(s1, push) = 1 + V(s2), V(s1) = p_old Q(s1, push).
    """
    v2 = -h * p_old
    q1 = 1.0 + v2
    v1 = p_old * q1
    return [
        (p_old, q1 - v1, "push"),
        (1.0 - p_old, -v1, "wait"),
        (p_old * p_old, -h - v2, "push"),
        (p_old * (1.0 - p_old), -v2, "wait"),
    ]


@app.function
def push_ratio(p, p_old, action):
    """r of one action of the push task: p / p_old for a push, (1 - p) / (1 - p_old) for a wait."""
    p = np.asarray(p, dtype=float)
    return p / p_old if action == "push" else (1.0 - p) / (1.0 - p_old)


@app.function
def push_surrogates(p, p_old, h, eps):
    """Exact L^CPI(p) and L^CLIP(p) of the push task: weighted sums over the four old (state, action) pairs.

    The weights are expected visits per episode. They add up to 1 + p_old, so the sums are no averages.
    """
    p = np.asarray(p, dtype=float)
    plain, clipped = np.zeros_like(p), np.zeros_like(p)
    for weight, adv, action in push_terms(p_old, h):
        r = push_ratio(p, p_old, action)
        plain = plain + weight * r * adv
        clipped = clipped + weight * clip_term(r, adv, eps)
    return plain, clipped


@app.function
def push_slopes(p, p_old, h, eps):
    """dL^CPI/dp and dL^CLIP/dp of the push task at one p, by the chain rule through each ratio."""
    plain = clipped = 0.0
    for weight, adv, action in push_terms(p_old, h):
        dr = 1.0 / p_old if action == "push" else -1.0 / (1.0 - p_old)
        r = float(push_ratio(p, p_old, action))
        plain += weight * adv * dr
        clipped += weight * float(clip_term_slope(r, adv, eps)) * dr
    return plain, clipped


@app.function
def clip_top(p_old, h, eps):
    """The top of L^CLIP(p) on [0, 1]: its value, the interval [lo, hi] of p that reach it, and the slopes beside it.

    L^CLIP is concave and piecewise linear in p, so the ends of its top are kinks or ends of [0, 1].
    The kinks are p_old (1 -+ eps) for a push and p_old -+ eps (1 - p_old) for a wait.
    left and right are the slopes of the pieces just below lo and just above hi (None at an end of [0, 1]).
    """
    kinks = (p_old * (1.0 - eps), p_old * (1.0 + eps), p_old - eps * (1.0 - p_old), p_old + eps * (1.0 - p_old))
    points = np.array(sorted({0.0, 1.0, float(p_old)} | {float(k) for k in kinks if 0.0 < k < 1.0}))
    values = push_surrogates(points, p_old, h, eps)[1]
    top = float(np.max(values))
    index = np.flatnonzero(values >= top - 1e-12)
    i, j = int(index[0]), int(index[-1])
    left = push_slopes(0.5 * (points[i - 1] + points[i]), p_old, h, eps)[1] if i > 0 else None
    right = push_slopes(0.5 * (points[j] + points[j + 1]), p_old, h, eps)[1] if j < points.size - 1 else None
    return {"top": top, "lo": float(points[i]), "hi": float(points[j]), "left": left, "right": right}


@app.function
def push_epochs(p_old, h, eps, epochs, step):
    """Gradient ascent on theta = log(p / (1 - p)) from p_old, one step per epoch.

    Returns p after each epoch, for the plain surrogate L^CPI and for the clipped surrogate L^CLIP.
    """
    runs = {}
    for name, index in (("plain", 0), ("clipped", 1)):
        theta = math.log(p_old / (1.0 - p_old))
        ps = [p_old]
        for _ in range(epochs):
            p = 0.5 * (1.0 + math.tanh(0.5 * theta))
            theta += step * push_slopes(p, p_old, h, eps)[index] * p * (1.0 - p)
            ps.append(min(max(0.5 * (1.0 + math.tanh(0.5 * theta)), 1e-9), 1.0 - 1e-9))
        runs[name] = np.array(ps)
    return runs


@app.function
def bernoulli_kl(p_old, p):
    """Mean KL(pi_old || pi_new) of the push task. Both phases use the same p, so it is one Bernoulli KL."""
    p = np.asarray(p, dtype=float)
    return p_old * np.log(p_old / p) + (1.0 - p_old) * np.log((1.0 - p_old) / (1.0 - p))


@app.function
def best_push(h):
    """The p in [0, 1] that maximizes J(p) = p - h p^2: p* = min(1, 1 / (2 h))."""
    return min(1.0, 1.0 / (2.0 * h))


@app.function
def ratio_sliders():
    """Slider settings of the section 1 formula: start value, range, step, digits. The widget and the tests use them."""
    return {
        "a": {"value": 1.5, "min_value": -3, "max_value": 3, "step": 0.1, "digits": 1},
        "mu": {"value": 0.5, "min_value": -2, "max_value": 2, "step": 0.05, "digits": 2},
        "sd": {"value": 1.0, "min_value": 0.3, "max_value": 1.4, "step": 0.05, "digits": 2},
    }


@app.function
def clip_sliders():
    """Slider settings of the section 2 formula: start value, range, step, digits. The widget and the tests use them."""
    return {
        "r": {"value": 1.1, "min_value": 0, "max_value": 2.5, "step": 0.01, "digits": 2},
        "A": {"value": 1.0, "min_value": -2, "max_value": 2, "step": 0.1, "digits": 1},
        "eps": {"value": 0.2, "min_value": 0, "max_value": 0.9, "step": 0.01, "digits": 2},
    }


@app.function
def slider_values(spec):
    """Every value that a TangleLatex number with these settings can send: min_value + n step for n = 0, 1, ...

    latex-tangle.js snaps a typed value to this grid and rounds each value to two more decimals than step.
    So 0.3 + 17 * 0.05 = 1.1500000000000001 arrives as 1.15.
    """
    decimals = len(f"{spec['step']:g}".partition(".")[2]) + 2
    count = int(round((spec["max_value"] - spec["min_value"]) / spec["step"]))
    return [round(spec["min_value"] + n * spec["step"], decimals) for n in range(count + 1)]


@app.function
def epoch_settings():
    """Fixed numbers of section 3: the step size on theta and the number of grid points in p."""
    return {"step": 1.0, "grid": 201}


@app.function
def paper_table1():
    """Average normalized scores of Table 1, page 6, Schulman et al. (2017), arXiv 1707.06347.

    Page 6: the scores of each task are shifted and scaled so that a random policy scores 0 and the best result 1.
    """
    return {"no_clip": -0.39, "clip": 0.82, "eps": 0.2, "random": 0.0, "best": 1.0}


@app.function
def tex_number(x, digits=3):
    """x rounded to `digits` significant digits as LaTeX: 1.87, 0.0234 or 3.15 \\times 10^{-7}.

    The exponent is the one of the rounded value, so 9.99996 with 4 digits gives 10.00 and not 10.000.
    Below 10^4 the integer part keeps all its digits: 1234.5 with 3 digits gives 1234.
    """
    if x == 0.0:
        return "0"
    if not math.isfinite(x):
        return r"\mathrm{NaN}" if math.isnan(x) else (r"\infty" if x > 0 else r"-\infty")
    mantissa, exponent = f"{x:.{digits - 1}e}".split("e")
    exponent = int(exponent)
    if -3 <= exponent < 4:
        return f"{x:.{max(digits - 1 - exponent, 0)}f}"
    return rf"{mantissa} \times 10^{{{exponent}}}"


@app.function
def read_tex_number(text):
    """The float that a tex_number string shows: 2.742 \\times 10^{-6} gives 2.742e-6. The tests use it."""
    mantissa, _, power = text.partition(r" \times 10^")
    return float(mantissa) * 10.0 ** int(power.strip("{}") or "0")


@app.function
def teach_back_case():
    """The sample of the teach-back question: ratio, advantage and clip range."""
    return {"r": 1.5, "adv": -2.0, "eps": 0.2}


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("What is the probability ratio $r_{t}$, and what is its value before the first update step?",
         "$r_{t}$ = $\\pi_{\\theta}$($a_{t}$|$s_{t}$) / pi_theta_old($a_{t}$|$s_{t}$). Before the first step theta = $\\theta_{\\mathrm{old}}$, so $r_{t}$ = 1."),
        ("Why is the average of $r_{t}$ under the old policy always 1?",
         "$E_{\\mathrm{old}}$[r] = integral of $\\pi_{\\mathrm{old}}$ * $\\pi_{\\mathrm{new}}$ / $\\pi_{\\mathrm{old}}$ = integral of $\\pi_{\\mathrm{new}}$ = 1. The ratio only moves weight between actions."),
        ("For an advantage A > 0, where is the clipped term flat, and what is its gradient there?",
         "For r > 1 + eps. The term equals (1 + eps) A, so its gradient is 0. Pushing r further earns nothing."),
        ("Which changes of r does PPO never clip away?",
         "Changes that make the term worse: A > 0 with r < 1 - eps, and A < 0 with r > 1 + eps. The min keeps r A."),
        ("Why can many epochs of gradient ascent on $L^{\\mathrm{CPI}}$ hurt?",
         "$L^{\\mathrm{CPI}}$ keeps the old advantages and the old state visits: a first-order model. Far from $\\theta_{\\mathrm{old}}$ it promises false gains."),
        ("Does the clip set a hard limit on the KL divergence of one PPO update?",
         "No. It only removes the gradient of clipped samples. In the push task with h $p_{\\mathrm{old}}$ >= 1, $L^{\\mathrm{CLIP}}$ never falls "
         "on the way down to p = 0, so one large step can land far away. The course code also adapts the learning rate "
         "to target_kl."),
        ("A PPO update keeps the KL near a target delta. How far can the mean of a Gaussian policy move?",
         "About $\\sigma_{\\mathrm{old}}$ sqrt(2 delta) at an unchanged spread, because KL = (mu - $\\mu_{\\mathrm{old}}$)${}^{2}$ / (2 $\\sigma_{\\mathrm{old}}^{2}$). "
         "The step scales with the old spread: a policy that narrowed its spread on an old task moves its mean "
         "in shorter steps on a new task."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Average: chance times value",
         "The average of f under a policy π is the sum of π(a) f(a) over all actions a. For a density it is an integral."),
        ("T2", "Policy chances add to one",
         "The probabilities of all actions of a policy add up to 1. A density integrates to 1."),
        ("T3", "Advantage: Q minus V",
         "The advantage of action a in state s is A(s, a) = Q(s, a) - V(s): its value minus the average value of s."),
        ("T4", "A gradient step follows the slope",
         "A gradient ascent step changes θ by the step size times the slope of the objective. Zero slope, no change."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("W", "Ratio reweights old samples", ["T1", "T2"]),
        ("C", "Clip flattens gains past the band", ["T3", "T4"]),
        ("S", "Plain surrogate is a tangent", ["W", "T3"]),
        ("G", "Many epochs on one batch", ["C", "S"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "Samples come from q, but you want an average under p. Which weight does a sample x get?",
         "p(x) / q(x)", ["q(x) / p(x)", "p(x) - q(x)", "1 for every sample"],
         "The weight p/q turns the q-average into the p-average: the q in the weight cancels the q of the samples. "
         "The swap q/p turns the correction upside down. "
         "If this was new, read [Sampling and Monte Carlo](../foundations/06_sampling_monte_carlo.py), section 3."),
        ("footing", "A policy acts in state s. What is the average advantage of its actions there?",
         "0", ["V(s)", "The largest Q(s, a)"],
         r"$A = Q - V$, and $V(s)$ is the policy's own average of $Q(s, a)$. So the advantages average to 0. "
         "A positive advantage means better than the policy's average, not a positive reward. "
         "If this was new, read [Generalized advantage estimation](07_gae.py), section 1."),
        ("footing", "A sample has a positive advantage. What does a policy-gradient step do to the chance of its action?",
         "It rises", ["It falls", "It stays the same"],
         r"The gradient of $\log \pi_\theta(a)\,A$ points to a larger $\pi_\theta(a)$ when $A > 0$. "
         "A negative advantage pushes the other way. "
         "If this was new, read [Policy gradient](06_policy_gradient.py), section 2."),
        (1, "You drag μ and σ to any values. What happens to the old policy's average of the ratio r?",
         "It stays at 1", ["It grows as μ moves away", "It falls as σ shrinks"],
         r"$\mathbb{E}_{old}[r] = \int \pi_{old}\,\pi_{new}/\pi_{old} = \int \pi_{new} = 1$ (T1, T2). "
         "Large ratios on some actions come with small ratios on others. "
         "Only the second moment grows."),
        (1, "Old policy N(0, 1), new policy N(1, 1). By about what factor does the useful batch shrink?",
         "About 2.7 times", ["About 1.6 times", "It does not shrink"],
         r"$n_{\text{eff}} \to N / \mathbb{E}_{old}[r^2]$, and here $\mathbb{E}_{old}[r^2] = e^{1} \approx 2.72$. "
         r"The answer 1.6 is $e^{\mathrm{KL}} = e^{0.5}$: the KL divergence is not the loss of the batch. "
         r"An average ratio of 1 does not mean that every sample still counts."),
        (2, "A sample has A = 1, ε = 0.2 and its ratio grew to r = 1.5. What is the slope of $L_{t}$ in r?",
         "0", ["1", "1.2"],
         r"The clipped copy $(1 + \epsilon)\hat A = 1.2$ is smaller than $r\hat A = 1.5$. "
         "So the minimum is a constant, and its slope is 0 (T4: no push). "
         "The answer 1 assumes that the minimum keeps the plain term. 1.2 is the value of the term, not its slope."),
        (2, "A sample has A = 1, ε = 0.2 and its ratio fell to r = 0.6. Does it still push r up?",
         "Yes, with slope 1", ["No, its slope is 0", "No, it pushes r down"],
         r"Here $r\hat A = 0.6$ is smaller than the clipped copy $0.8$, so the minimum keeps the plain term. "
         "A change that made the term worse always counts in full. "
         "The answer 0 assumes that the clip cuts both sides of the band."),
        (3, "Take h = 1.5, $p_{\\mathrm{old}}$ = 0.2 and 30 epochs. Where does the plain run end?",
         "Near p = 0.77", ["At p* = 0.33", "Near p = 0.24"],
         r"$L^{CPI}$ is a straight line with the slope $J'(p_{old}) = 0.4$. A line has no top inside $(0, 1)$. "
         r"So each epoch raises $p$, far past $p^* = 1/3$, and the true change is negative. "
         "The answer p* assumes that the surrogate knows where J has its top. 0.24 is where the clipped run ends."),
        (3, "Take h = 2 and $p_{\\mathrm{old}}$ = 0.6, so h $p_{\\mathrm{old}}$ = 1.2. Does $L^{\\mathrm{CLIP}}$ pull a run back to $p_{\\mathrm{old}}$?",
         "No, it is flat from p = 0 to 0.48", ["Yes, its top lies near p_old", "Yes, its top lies at p* = 0.25"],
         r"With $h\,p_{old} \ge 1$, every push advantage is $\le 0$ and every wait advantage is $\ge 0$. "
         "So each term gains as p falls, until its clip makes it flat. Nothing pulls the run back. "
         "The tempting answer treats the clip as a hard limit on the step."),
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
def test_ratio_averages_to_one_under_the_old_policy():
    for mu, sd in [(0.0, 1.0), (1.5, 0.5), (-2.0, 1.3), (0.7, 0.3)]:
        assert abs(ratio_mean_under_old(mu, sd) - 1.0) < 1e-9


@app.function
def test_importance_weights_turn_old_averages_into_new_ones():
    # E_old[r f] = E_new[f] for f(a) = a^2, with E_new[a^2] = mu^2 + sd^2. Here r is bounded, and one weighted
    # sample has a spread of about 1.55. With 400,000 samples the standard error is about 0.0025; the tolerance
    # 0.03 is 12 standard errors, so a false failure has a probability far below 1e-6.
    rng = np.random.default_rng(0)
    a = rng.normal(0.0, 1.0, 400_000)
    mu, sd = 0.5, 0.8
    estimate = float(np.mean(ratio(a, mu, sd) * a**2))
    assert abs(estimate - (mu**2 + sd**2)) < 0.03


@app.function
def test_log_densities_give_the_log_ratio():
    # The log ratio of the code is the difference of two log densities. exp gives the density back.
    a = np.linspace(-3.0, 3.0, 61)
    for mu, sd in [(0.5, 1.0), (2.0, 0.3), (-2.0, 1.4)]:
        difference = gaussian_logpdf(a, mu, sd) - gaussian_logpdf(a, 0.0, 1.0)
        assert np.allclose(difference, log_ratio(a, mu, sd), rtol=0.0, atol=1e-12)
        assert np.allclose(np.exp(gaussian_logpdf(a, mu, sd)), gaussian_pdf(a, mu, sd), rtol=1e-12, atol=0.0)


@app.function
def test_second_moment_matches_a_grid_integral():
    a = np.linspace(-30.0, 30.0, 600_001)
    for mu, sd in [(0.0, 1.0), (0.8, 1.0), (-1.0, 0.6), (0.5, 1.3), (1.5, 0.3)]:
        # pi_old(a) r(a)^2, written in log space so that no factor overflows.
        integrand = np.exp(2.0 * log_ratio(a, mu, sd) - 0.5 * a * a - 0.5 * math.log(2.0 * math.pi))
        assert abs(float(np.trapezoid(integrand, a)) / ratio_second_moment(mu, sd) - 1.0) < 1e-9
    assert ratio_second_moment(0.0, 1.5) == math.inf


@app.function
def test_ratio_moments_match_grid_integrals():
    # E_old[r^k] as a grid integral of pi_old r^k, in log space. It is finite only for sd^2 < k / (k - 1) sd_old^2.
    def log_integrand(x, k, mu, sd):
        return k * log_ratio(x, mu, sd) - 0.5 * x * x - 0.5 * math.log(2.0 * math.pi)

    a = np.linspace(-40.0, 40.0, 800_001)
    for k in (1, 2, 3, 4):
        for mu, sd in [(0.0, 1.0), (0.8, 0.9), (-0.5, 1.1), (1.2, 0.6)]:
            grid = math.log(float(np.trapezoid(np.exp(log_integrand(a, k, mu, sd)), a)))
            assert abs(grid - log_ratio_moment(k, mu, sd)) < 1e-9
    # mu = 2 and sigma = 1.15 are slider values of section 1. There E_old[r^4] is larger than the largest float.
    # A coarse grid finds the far peak of the integrand. Subtract the top of the log before exp, add it back after.
    coarse = np.linspace(-2000.0, 2000.0, 400_001)
    peak = float(coarse[np.argmax(log_integrand(coarse, 4, 2.0, 1.15))])
    fine = np.linspace(peak - 300.0, peak + 300.0, 600_001)
    values = log_integrand(fine, 4, 2.0, 1.15)
    top = float(np.max(values))
    grid = top + math.log(float(np.trapezoid(np.exp(values - top), fine)))
    assert grid > math.log(np.finfo(float).max)
    assert abs(grid - log_ratio_moment(4, 2.0, 1.15)) < 1e-9
    assert abs(math.exp(log_ratio_moment(2, 0.7, 1.2)) / ratio_second_moment(0.7, 1.2) - 1.0) < 1e-12
    for k, wide, narrow in [(4, 1.16, 1.15), (3, 1.23, 1.22)]:
        assert math.isinf(log_ratio_moment(k, 0.0, wide)) and math.isfinite(log_ratio_moment(k, 0.0, narrow))
        assert not ratio_moment_is_finite(k, wide) and ratio_moment_is_finite(k, narrow)


@app.function
def test_kish_size_matches_the_second_moment():
    # n_eff / N -> 1 / E_old[r^2] for many samples. With equal spreads all moments of r are finite.
    # Over 200 seeds the product below scatters with a standard deviation near 0.002; the tolerance 0.02 is
    # 10 standard deviations, so a false failure has a probability far below 1e-6.
    rng = np.random.default_rng(1)
    a = rng.normal(0.0, 1.0, 200_000)
    share = kish_size(ratio(a, 0.6, 1.0)) / a.size
    assert abs(share * ratio_second_moment(0.6, 1.0) - 1.0) < 0.02


@app.function
def test_kish_share_of_a_wide_new_policy_stays_high():
    # mu = 0, sd = 1.4: sd^2 > 4/3, so E_old[r^4] is infinite. The large-N share 1 / E_old[r^2] is 0.28.
    # The median share of 200 seeded batches of 4096 samples must exceed twice that value. In 20,000 extra batches
    # one batch fell below it with a chance of 0.27, so a false failure has a probability near 1e-11.
    rng = np.random.default_rng(2)
    shares = [kish_size(ratio(rng.normal(0.0, 1.0, 4096), 0.0, 1.4)) / 4096 for _ in range(200)]
    assert math.isinf(log_ratio_moment(4, 0.0, 1.4))
    assert float(np.median(shares)) > 2.0 / ratio_second_moment(0.0, 1.4)


@app.function
def test_gaussian_kl_matches_a_grid_integral():
    a = np.linspace(-20.0, 20.0, 400_001)
    for mu, sd in [(0.5, 1.0), (-1.2, 0.6), (0.3, 1.4)]:
        grid = float(np.trapezoid(gaussian_pdf(a, 0.0, 1.0) * -log_ratio(a, mu, sd), a))
        assert abs(grid - gaussian_kl(0.0, 1.0, mu, sd)) < 1e-9


@app.function
def test_the_kl_step_scales_with_the_old_spread():
    # At an unchanged spread, the mean step D = sd_old sqrt(2 kl) gives exactly that KL, for every old mean.
    # The KL and the ratio depend on (mu - mu_old) / sd_old and sd / sd_old only: a scaled copy gives the same numbers.
    for sd_old in (2.0, 1.0, 0.5, 0.25, 0.1):
        for kl in (0.001, kl_target(), 0.05):
            for mu_old in (-1.0, 0.0, 3.0):
                d = mean_step_for_kl(sd_old, kl)
                assert abs(gaussian_kl(mu_old, sd_old, mu_old + d, sd_old) - kl) < 1e-12
        a = np.linspace(-3.0, 3.0, 13)
        assert np.allclose(ratio(sd_old * a, 0.4 * sd_old, 0.9 * sd_old, 0.0, sd_old), ratio(a, 0.4, 0.9), rtol=1e-12)
        assert abs(gaussian_kl(0.0, sd_old, 0.4 * sd_old, 0.9 * sd_old) - gaussian_kl(0.0, 1.0, 0.4, 0.9)) < 1e-12


@app.function
def test_clip_edge_step_matches_a_scan_of_the_ratio():
    # Brute force: move the mean in steps of 1e-6 old spreads and find the first shift at which the ratio of the
    # sample z spreads from the old mean reaches 1 + eps. The closed form must lie within one scan step.
    shifts = np.arange(0.0, 2.0, 1e-6)
    for sd_old in (1.0, 0.25):
        for z, eps in [(1.0, 0.2), (2.0, 0.2), (1.0, 0.1), (1.5, 0.3)]:
            r = ratio(z * sd_old, shifts * sd_old, sd_old, 0.0, sd_old)
            first = shifts[np.argmax(r >= 1.0 + eps)] * sd_old
            assert abs(first - clip_edge_step(sd_old, z, eps)) <= 1e-6 * sd_old + 1e-12


@app.function
def test_a_concave_return_pulls_the_spread_down():
    # For R(a) = -c (a - a*)^2 and a ~ N(mu, sd^2), E[R] = -c ((mu - a*)^2 + sd^2) (grid integral). Its slope in sd is
    # -2 c sd < 0: the plain gradient never widens the policy. A spread change by the factor rho costs
    # KL = log rho + 1/(2 rho^2) - 1/2, about (rho - 1)^2 near rho = 1 (second difference).
    a = np.linspace(-30.0, 30.0, 600_001)
    for c, a_star, mu, sd in [(1.0, 1.0, 0.0, 0.5), (3.0, -0.5, 0.2, 0.25), (0.5, 2.0, 2.0, 1.0)]:
        grid = float(np.trapezoid(gaussian_pdf(a, mu, sd) * -c * (a - a_star) ** 2, a))
        assert abs(grid + c * ((mu - a_star) ** 2 + sd**2)) < 1e-8
        h = 1e-6
        slope = (-c * (sd + h) ** 2 + c * (sd - h) ** 2) / (2 * h)
        assert abs(slope + 2.0 * c * sd) < 1e-6 and slope < 0.0
    d = 1e-4
    kl = [gaussian_kl(0.0, 1.0, 0.0, 1.0 + k * d) for k in (-1, 0, 1)]
    assert abs((kl[0] - 2.0 * kl[1] + kl[2]) / d**2 - 2.0) < 1e-4


@app.function
def test_tex_number_rounds_to_significant_digits():
    # Known strings: the fixed and the power-of-ten form, a carry in each form, zero, infinity and a sign.
    cases = [((2.742e-6, 4), r"2.742 \times 10^{-6}"), ((1.8682, 4), "1.868"), ((0.0, 3), "0"), ((math.inf, 3), r"\infty"),
             ((0.0234, 3), "0.0234"), ((387.21107637334467, 4), "387.2"), ((12345.6, 3), r"1.23 \times 10^{4}"),
             ((1234.5, 3), "1234"), ((9.99996, 4), "10.00"), ((99.96, 3), "100"),
             ((9.9996e-5, 4), r"1.000 \times 10^{-4}"), ((-0.5, 3), "-0.500"), ((-math.inf, 3), r"-\infty")]
    for (x, digits), text in cases:
        assert tex_number(x, digits) == text, (x, digits, tex_number(x, digits))
    # 2,000 seeded numbers from 1e-60 to 1e45, the range of the section 1 numbers. Rounding to d significant
    # digits moves a number by at most half a unit of its last digit: 0.5 * 10^(1 - d) of its size.
    # This bound holds for every number, so the seeded test cannot fail by chance.
    for x in 10.0 ** np.random.default_rng(3).uniform(-60.0, 45.0, 2000):
        for digits in (3, 4):
            assert abs(read_tex_number(tex_number(float(x), digits)) - x) <= 0.501 * 10.0 ** (1 - digits) * x


@app.function
def test_section_1_numbers_hold_on_the_slider_grid():
    # Every (a_t, mu, sigma) that the section 1 widget can send: 61 x 81 x 23 settings, no randomness.
    # Independent references: integer hundredths for the condition sigma^2 >= 4/3 of an infinite E_old[r^4],
    # log_ratio_moment for E_old[r^2], the grid integral E_old[r] for the variance E_old[r^2] - E_old[r]^2,
    # and each shown string read back as a number.
    sliders = ratio_sliders()
    for spec in sliders.values():
        assert spec["value"] in slider_values(spec)
    actions = np.array(slider_values(sliders["a"]))
    for mu in slider_values(sliders["mu"]):
        for sd in slider_values(sliders["sd"]):
            hundredths = round(100.0 * sd)
            assert abs(100.0 * sd - hundredths) < 1e-9
            numbers = ratio_spread(mu, sd)
            assert numbers["heavy"] == (3 * hundredths**2 >= 40_000) == math.isinf(log_ratio_moment(4, mu, sd))
            m2, mean = math.exp(log_ratio_moment(2, mu, sd)), ratio_mean_under_old(mu, sd)
            assert f"{mean:.4f}" == "1.0000" and 1.0 <= numbers["m2"] < math.inf
            assert abs(numbers["m2"] / m2 - 1.0) < 1e-12 and abs(numbers["share"] * m2 / 100.0 - 1.0) < 1e-12
            assert abs(numbers["variance"] - (m2 - mean**2)) <= 1e-9 * m2
            shown = [(numbers["m2"], 4), (numbers["variance"], 3), (numbers["share"], 3)]
            for x, digits in shown + [(float(r), 4) for r in ratio(actions, mu, sd)]:
                assert abs(read_tex_number(tex_number(x, digits)) - x) <= 0.501 * 10.0 ** (1 - digits) * x
            assert math.isfinite(gaussian_kl(0.0, 1.0, mu, sd))


@app.function
def test_clip_term_is_a_lower_bound_of_the_plain_term():
    r = np.linspace(0.0, 3.0, 301)
    for adv in np.linspace(-2.0, 2.0, 41):
        for eps in (0.0, 0.1, 0.2, 0.3, 0.9):
            assert np.all(clip_term(r, adv, eps) <= r * adv + 1e-12)


@app.function
def test_clip_term_slope_matches_finite_differences():
    # The four cases of Figure 1 (sign of A, side of the band) and two points inside the band.
    eps, d = 0.2, 1e-6
    for adv in (1.3, -0.7):
        for r in (0.5, 0.95, 1.1, 1.5):
            fd = (float(clip_term(r + d, adv, eps)) - float(clip_term(r - d, adv, eps))) / (2.0 * d)
            assert abs(fd - float(clip_term_slope(r, adv, eps))) < 1e-6


@app.function
def test_side_slopes_match_one_sided_differences():
    # On the kink r = 1 + eps (A > 0) or r = 1 - eps (A < 0) the two sides differ; elsewhere they agree.
    d = 1e-7
    for adv in (1.3, -0.7):
        for eps in (0.0, 0.2):
            for r in (0.5, 1.0 - eps, 1.0, 1.0 + eps, 1.6):
                left = (float(clip_term(r, adv, eps)) - float(clip_term(r - d, adv, eps))) / d
                right = (float(clip_term(r + d, adv, eps)) - float(clip_term(r, adv, eps))) / d
                assert np.allclose(clip_term_side_slopes(r, adv, eps), (left, right), rtol=0.0, atol=1e-6)
    # The widget sends decimals. In floats 1 - 0.90 = 0.09999999999999998, not 0.1, but r = 0.10 sits on the kink.
    for r, eps in [(0.10, 0.90), (0.11, 0.89), (0.15, 0.85)]:
        assert r != 1.0 - eps
        assert clip_term_side_slopes(r, -0.7, eps) == (0.0, -0.7)


@app.function
def test_side_slopes_hold_on_the_clip_slider_grid():
    # Every (r, eps) that the section 2 widget can send, for A = -1 and A = 1. Integer hundredths R and E give the
    # exact kink: R = 100 + E for A > 0, R = 100 - E for A < 0. Of these 182 kinks, 44 differ from 1 +- eps in floats.
    sliders = clip_sliders()
    for spec in sliders.values():
        assert spec["value"] in slider_values(spec)
    kinks = misses = 0
    for r in slider_values(sliders["r"]):
        for eps in slider_values(sliders["eps"]):
            R, E = round(100.0 * r), round(100.0 * eps)
            assert abs(100.0 * r - R) < 1e-9 and abs(100.0 * eps - E) < 1e-9
            assert clip_term_side_slopes(r, 0.0, eps) == (0.0, 0.0)
            for adv in (-1.0, 1.0):
                if adv > 0:
                    kink, edge = 100 + E, 1.0 + eps
                    expected = (adv if R <= kink else 0.0, adv if R < kink else 0.0)
                else:
                    kink, edge = 100 - E, 1.0 - eps
                    expected = (adv if R > kink else 0.0, adv if R >= kink else 0.0)
                assert clip_term_side_slopes(r, adv, eps) == expected, (r, adv, eps)
                kinks += R == kink
                misses += R == kink and r != edge
    assert (kinks, misses) == (182, 44)


@app.function
def test_clip_and_plain_agree_to_first_order_at_ratio_one():
    d = 1e-6
    for adv in (1.3, -0.7):
        for eps in (0.05, 0.2):
            assert abs(float(clip_term(1.0, adv, eps)) - adv) < 1e-12
            fd = (float(clip_term(1.0 + d, adv, eps)) - float(clip_term(1.0 - d, adv, eps))) / (2.0 * d)
            assert abs(fd - adv) < 1e-6


@app.function
def test_push_return_matches_an_enumeration_of_episodes():
    # Brute force over the episodes: wait | push, wait | push, push.
    for p, h in [(0.2, 1.5), (0.7, 0.4), (0.5, 3.0)]:
        total = 0.0
        for first in ("push", "wait"):
            if first == "wait":
                continue  # the episode ends with return 0
            for second in ("push", "wait"):
                chance = p * (p if second == "push" else 1.0 - p)
                total += chance * (1.0 - (h if second == "push" else 0.0))
        assert abs(total - float(push_return(p, h))) < 1e-12


@app.function
def test_weights_and_advantages_match_an_enumeration_of_episodes():
    # Independent policy evaluation: list the three episodes with their chances under the old policy.
    # The weight of a pair is its expected number of visits. Q(s, a) and V(s) are mean returns after a visit.
    for p_old, h in [(0.2, 1.5), (0.6, 0.5), (0.8, 3.0), (0.4, 2.5)]:
        episodes = [(1.0 - p_old, [("s1", "wait", 0.0)]),
                    (p_old * (1.0 - p_old), [("s1", "push", 1.0), ("s2", "wait", 0.0)]),
                    (p_old * p_old, [("s1", "push", 1.0), ("s2", "push", -h)])]
        visits, returns, state_visits, state_returns = {}, {}, {}, {}
        for chance, steps in episodes:
            for t, (state, action, _) in enumerate(steps):
                g = sum(reward for _, _, reward in steps[t:])
                visits[state, action] = visits.get((state, action), 0.0) + chance
                returns[state, action] = returns.get((state, action), 0.0) + chance * g
                state_visits[state] = state_visits.get(state, 0.0) + chance
                state_returns[state] = state_returns.get(state, 0.0) + chance * g
        pairs = [("s1", "push"), ("s1", "wait"), ("s2", "push"), ("s2", "wait")]
        for (weight, adv, action), (state, name) in zip(push_terms(p_old, h), pairs):
            q = returns[state, name] / visits[state, name]
            v = state_returns[state] / state_visits[state]
            assert action == name
            assert abs(weight - visits[state, name]) < 1e-12
            assert abs(adv - (q - v)) < 1e-12


@app.function
def test_plain_surrogate_is_the_tangent_of_the_true_return():
    d = 1e-6
    p = np.linspace(0.01, 0.99, 50)
    for p_old, h in [(0.2, 1.5), (0.6, 0.5), (0.35, 2.5)]:
        slope = (float(push_return(p_old + d, h)) - float(push_return(p_old - d, h))) / (2.0 * d)
        plain, _ = push_surrogates(p, p_old, h, 0.2)
        assert np.allclose(plain, slope * (p - p_old), atol=1e-8)


@app.function
def test_push_slopes_match_finite_differences():
    # The plain slope is J'(p_old) at every p. The clipped slope is checked away from the kinks of L^CLIP.
    d = 1e-6
    for p_old, h, eps in [(0.2, 1.5, 0.2), (0.6, 0.5, 0.1), (0.8, 3.0, 0.3), (0.35, 2.5, 0.05)]:
        j_slope = (float(push_return(p_old + d, h)) - float(push_return(p_old - d, h))) / (2.0 * d)
        kinks = np.array([p_old * (1.0 - eps), p_old * (1.0 + eps), p_old - eps * (1.0 - p_old), p_old + eps * (1.0 - p_old)])
        for p in np.linspace(0.02, 0.98, 49):
            if np.min(np.abs(kinks - p)) < 1e-3:
                continue
            plain, clipped = push_surrogates(np.array([p - d, p + d]), p_old, h, eps)
            slopes = push_slopes(p, p_old, h, eps)
            assert abs(slopes[0] - j_slope) < 1e-6
            assert abs(slopes[0] - (plain[1] - plain[0]) / (2.0 * d)) < 1e-6
            assert abs(slopes[1] - (clipped[1] - clipped[0]) / (2.0 * d)) < 1e-6


@app.function
def test_clip_top_matches_a_grid_search():
    # Brute force: the highest value of L^CLIP on a grid, the grid points that reach it, and one-sided differences
    # beside the top. Cases: one kink, a flat top near p_old, flat tops down to 0, tops at an end of [0, 1].
    grid = np.linspace(0.0, 1.0, 100_001)
    step = grid[1] - grid[0]
    for p_old, h, eps in [(0.2, 1.5, 0.2), (0.6, 0.5, 0.1), (0.5, 1.0, 0.2), (0.8, 1.5, 0.2), (0.6, 3.0, 0.01),
                          (0.35, 3.0, 0.9), (0.3, 2.8, 0.5), (0.6, 0.1, 0.9)]:
        value = push_surrogates(grid, p_old, h, eps)[1]
        top = clip_top(p_old, h, eps)
        at = grid[value >= value.max() - 1e-12]
        # The slope of L^CLIP is at most 3 in size here, so the grid misses the top by less than 3 grid steps.
        assert value.max() - 1e-12 <= top["top"] <= value.max() + 3.0 * step
        assert abs(at.min() - top["lo"]) <= step and abs(at.max() - top["hi"]) <= step
        d = 1e-6
        for side, ends in (("left", (top["lo"] - d, top["lo"])), ("right", (top["hi"], top["hi"] + d))):
            if top[side] is not None:
                pair = push_surrogates(np.array(ends), p_old, h, eps)[1]
                assert abs((pair[1] - pair[0]) / d - top[side]) < 1e-6


@app.function
def test_the_top_stays_near_p_old_unless_h_p_old_is_at_least_one():
    # Brute force on a grid of p and of the widget ranges. If h p_old < 1, every top point lies within
    # eps max(p_old, 1 - p_old) of p_old. If h p_old >= 1, L^CLIP never rises with p: its top reaches p = 0.
    p = np.linspace(0.0, 1.0, 4001)
    step = p[1] - p[0]
    for p_old in np.round(np.arange(0.05, 0.951, 0.05), 2):
        for h in np.round(np.arange(0.1, 3.001, 0.1), 1):
            for eps in (0.01, 0.05, 0.2, 0.5, 0.9):
                value = push_surrogates(p, p_old, h, eps)[1]
                if h * p_old < 1.0 - 1e-9:
                    at = p[value >= value.max() - 1e-12]
                    assert np.max(np.abs(at - p_old)) <= eps * max(p_old, 1.0 - p_old) + step
                else:
                    assert np.all(np.diff(value) <= 1e-12)


@app.function
def test_epochs_on_the_clipped_objective_reach_its_top():
    # Brute force: the top of L^CLIP on a fine grid, and its largest slope S. One epoch moves p by at most
    # step * S / 16, because p (1 - p) <= 1/4 appears twice. L^CLIP is concave, so each epoch moves p towards
    # its top. Once a run is within step * S / 16 of the top, it stays there. Its value is then at most
    # step * S^2 / 16 below the top. The last two cases use the step and the largest K of the widget.
    grid = np.linspace(0.0, 1.0, 20_001)
    for p_old, h, eps, step, epochs in [(0.2, 1.5, 0.2, 0.1, 1500), (0.5, 3.0, 0.2, 0.1, 1500),
                                        (0.6, 0.5, 0.1, 0.1, 1500), (0.3, 1.0, 0.3, 0.1, 1500),
                                        (0.2, 1.5, 0.2, 1.0, 100), (0.6, 3.0, 0.01, 1.0, 100)]:
        value = push_surrogates(grid, p_old, h, eps)[1]
        slope = float(np.max(np.abs(np.diff(value) / np.diff(grid))))
        at = grid[value >= value.max() - 1e-12]
        late = push_epochs(p_old, h, eps, epochs, step)["clipped"][-50:]
        assert np.all(late >= at.min() - step * slope / 16.0 - 1e-4)
        assert np.all(late <= at.max() + step * slope / 16.0 + 1e-4)
        assert float(np.min(push_surrogates(late, p_old, h, eps)[1])) >= float(value.max()) - step * slope**2 / 16.0


@app.function
def test_bernoulli_kl_curvature_is_the_fisher_information():
    # Near p_old, KL(p_old || p) = (p - p_old)^2 / (2 p_old (1 - p_old)) + O((p - p_old)^3).
    d = 1e-4
    for p_old in (0.1, 0.2, 0.5, 0.8):
        kl = [float(bernoulli_kl(p_old, p_old + k * d)) for k in (-1, 0, 1)]
        fisher = 1.0 / (p_old * (1.0 - p_old))
        assert abs((kl[0] - 2.0 * kl[1] + kl[2]) / d**2 - fisher) < 1e-4 * fisher


@app.function
def test_bernoulli_kl_is_the_mean_log_ratio_of_episodes():
    # KL(pi_old || pi_new) per visited state: the mean log ratio of whole episodes under the OLD policy, divided
    # by the mean number of decisions. The episode chances are products of action chances; nothing else differs.
    for p_old, p in [(0.2, 0.7697), (0.5, 0.3), (0.9, 0.95)]:
        episodes = [("wait",), ("push", "wait"), ("push", "push")]
        old = [math.prod(p_old if a == "push" else 1.0 - p_old for a in e) for e in episodes]
        new = [math.prod(p if a == "push" else 1.0 - p for a in e) for e in episodes]
        mean_log_ratio = sum(c * math.log(c / n) for c, n in zip(old, new))
        decisions = sum(c * len(e) for c, e in zip(old, episodes))
        assert abs(mean_log_ratio / decisions - float(bernoulli_kl(p_old, p))) < 1e-12


@app.function
def test_best_push_matches_a_grid_search():
    p = np.linspace(0.0, 1.0, 100_001)
    for h in (0.3, 0.5, 1.5, 3.0):
        assert abs(float(p[np.argmax(push_return(p, h))]) - best_push(h)) < 1e-4


@app.function
def test_quiz_answers():
    # Footing: the weight p/q is the ratio of the two densities; the advantages of one state average to 0 under
    # the policy; a positive advantage gives a positive slope in r, so gradient ascent raises the action's chance.
    a = np.linspace(-3.0, 3.0, 61)
    assert np.allclose(ratio(a, 0.5, 0.8), gaussian_pdf(a, 0.5, 0.8) / gaussian_pdf(a, 0.0, 1.0), rtol=1e-12)
    for p_old, h in [(0.2, 1.5), (0.6, 2.0)]:
        (w_push, a_push, _), (w_wait, a_wait, _) = push_terms(p_old, h)[:2]
        assert abs(w_push * a_push + w_wait * a_wait) < 1e-12
    assert float(clip_term_slope(1.0, 0.5, 0.2)) == 0.5
    # Section 1: E_old[r] = 1 for any new policy; N(0, 1) to N(1, 1) gives E_old[r^2] = e, and e^KL = e^0.5 = 1.65.
    for mu, sd in [(1.5, 0.5), (-2.0, 1.3)]:
        assert abs(ratio_mean_under_old(mu, sd) - 1.0) < 1e-9
    assert f"{ratio_second_moment(1.0, 1.0):.1f}" == "2.7" and abs(ratio_second_moment(1.0, 1.0) - math.e) < 1e-12
    assert f"{math.exp(gaussian_kl(0.0, 1.0, 1.0, 1.0)):.1f}" == "1.6"
    # Section 2: A = 1, eps = 0.2. At r = 1.5 the term is 1.2 and flat; at r = 0.6 it is 0.6 with slope 1.
    assert abs(float(clip_term(1.5, 1.0, 0.2)) - 1.2) < 1e-12 and float(clip_term_slope(1.5, 1.0, 0.2)) == 0.0
    assert abs(float(clip_term(0.6, 1.0, 0.2)) - 0.6) < 1e-12 and float(clip_term_slope(0.6, 1.0, 0.2)) == 1.0
    assert abs(float(np.clip(0.6, 0.8, 1.2)) - 0.8) < 1e-12
    # Section 3: h = 1.5, p_old = 0.2, 30 epochs: the plain run ends near 0.77, past p* = 1/3, with a negative
    # true change; the clipped run ends near 0.24. h = 2, p_old = 0.6: L^CLIP is flat from 0 to 0.48, p* = 0.25.
    runs = push_epochs(0.2, 1.5, 0.2, 30, epoch_settings()["step"])
    assert f"{runs['plain'][-1]:.2f}" == "0.77" and f"{runs['clipped'][-1]:.2f}" == "0.24"
    assert abs(push_slopes(0.2, 0.2, 1.5, 0.2)[0] - 0.4) < 1e-12 and f"{best_push(1.5):.2f}" == "0.33"
    assert float(push_return(runs["plain"][-1], 1.5)) < float(push_return(0.2, 1.5))
    top = clip_top(0.6, 2.0, 0.2)
    assert top["lo"] == 0.0 and abs(top["hi"] - 0.48) < 1e-12 and best_push(2.0) == 0.25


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
    # A probability and a ratio are weights, as in rl/01 and rl/03. The plain surrogate L^CPI takes the
    # uncertainty color: section 3 shows how its error against the true return grows with the step.
    STATE = {"light": "#246bce", "dark": "#75a7ff"}
    UNCERTAINTY = {"light": "#b45b1b", "dark": "#ffad66"}
    DATA = {"light": "#147a68", "dark": "#5ed5bd"}
    WEIGHT = {"light": "#a23b78", "dark": "#f08bc2"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    return DATA, MODEL, ObservablePlot, STATE, TangleLatex, UNCERTAINTY, WEIGHT, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # PPO: the clipped objective

    Exercise 3 of the course trains PPO on the SO-100 arm: its end effector tracks a target.
    Each batch of simulated steps costs time, so PPO reuses one batch for many gradient epochs.
    The clip on the probability ratio removes the incentive to move far from the policy that collected the batch.

    | Where this idea lives in the repository | File |
    |---|---|
    | Ratio and clipped surrogate in `compute_surrogate_loss`, lines 172 to 174 | [`reinforcement_learning/exercises/ex3_ppo.py`](../../reinforcement_learning/exercises/ex3_ppo.py) |
    | PPO paper: Schulman et al. (2017), arXiv 1707.06347 | [`research/ppo_1707.06347.pdf`](../../research/ppo_1707.06347.pdf) |
    | The paper's equations as reference functions | [`reinforcement_learning/rl/ppo_reference.py`](../../reinforcement_learning/rl/ppo_reference.py) |
    | Tests of the course code against the paper | [`reinforcement_learning/tests/test_ppo_paper.py`](../../reinforcement_learning/tests/test_ppo_paper.py) |
    | Where the advantage estimates come from | [`interactive_math/rl/07_gae.py`](07_gae.py) |
    | PPO on a new task, started from a narrowed policy and from scratch: section 6.2 | [`integrations/drone_mujoco/rl/README.md`](../../integrations/drone_mujoco/rl/README.md) |
    | That PPO: `target_kl`, the learned spread `log_std`, `ent_coef` | [`integrations/drone_mujoco/rl/ppo.py`](../../integrations/drone_mujoco/rl/ppo.py) |

    Notation: $\pi_\theta$ is the policy during the update, and $\pi_{\theta_{old}}$ is the policy that collected the batch.
    $\hat A_t$ is the advantage estimate of sample $t$. $\epsilon$ is the clip range, `clip_ratio` in the course code.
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
    ## 1. The ratio: how much more likely the action became

    A batch of simulated steps costs time, so PPO wants many gradient steps from one batch.
    After the first step, the policy differs from the old policy $\pi_{\theta_{old}}$ that collected the batch.
    The stored actions then come from the wrong policy. How can they still score the new one?
    An average weighs each action by its probability (T1).
    So give each stored action $a_t$ the weight of its new probability over its old one:

    $$r_t = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{old}}(a_t \mid s_t)}.$$

    Before the first gradient step, $r_t = 1$ for every sample. Above 1, the new policy prefers $a_t$ more.
    The code subtracts log probabilities: `torch.exp(logp_batch - old_logp_batch)` in `compute_surrogate_loss`.
    Here the policy is a Gaussian over one action, like `GaussianActor` in [`reinforcement_learning/rl/networks.py`](../../reinforcement_learning/rl/networks.py).
    The old policy is $\mathcal{N}(0, 1)$. Source: Schulman et al. (2017), Eq. (6) and section 3, page 3.

    Drag the colored numbers sideways. Click a number to type a value.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, STATE, TangleLatex, UNCERTAINTY, mo):
    _sliders = ratio_sliders()
    ratio_widget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"r_t = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{old}}(a_t \mid s_t)}"
                r" = \frac{\mathcal{N}\big(\tangle{a};\ \note{nm}{\tangle{mu}},\ \note{ns}{\tangle{sd}}^2\big)}"
                r"{\mathcal{N}\big(\note{na}{\tangle{a}};\ 0,\ 1\big)}"
            ),
            parameters={
                "a": {**_sliders["a"], "color": DATA},
                "mu": {**_sliders["mu"], "color": STATE},
                "sd": {**_sliders["sd"], "color": UNCERTAINTY},
            },
            notes={
                "nm": r"$\mu$: mean of the new policy",
                "ns": r"$\sigma$: spread of the new policy",
                "na": "the stored action $a_t$",
            },
            theme="light",
        )
    )
    return (ratio_widget,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, ratio_widget):
    _v, _v0 = ratio_widget.values, ratio_widget.committed_values
    _a = np.linspace(-4.0, 4.0, 321)
    _rows = []
    for _name, _mu, _sd in [("old policy", 0.0, 1.0), ("new policy", _v["mu"], _v["sd"])]:
        _rows += [{"a": float(_x), "p": float(_y), "curve": _name} for _x, _y in zip(_a, gaussian_pdf(_a, _mu, _sd))]
    _before = [{"a": float(_x), "p": float(_y)} for _x, _y in zip(_a, gaussian_pdf(_a, _v0["mu"], _v0["sd"]))]
    _p_new = float(gaussian_pdf(_v["a"], _v["mu"], _v["sd"]))
    _p_old = float(gaussian_pdf(_v["a"], 0.0, 1.0))
    _logp_new = float(gaussian_logpdf(_v["a"], _v["mu"], _v["sd"]))
    _logp_old = float(gaussian_logpdf(_v["a"], 0.0, 1.0))
    _log_r = float(log_ratio(_v["a"], _v["mu"], _v["sd"]))
    ratio_now = float(ratio(_v["a"], _v["mu"], _v["sd"]))
    _heights = [{"a": _v["a"], "p": _p_old, "curve": "old policy"}, {"a": _v["a"], "p": _p_new, "curve": "new policy"}]
    density_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            color: { legend: true, domain: ["old policy", "new policy"], range: ["#444444", "#246bce"] },
            x: { domain: [-4, 4], label: "action a" },
            y: { grid: true, label: "density" },
            marks: [
                Plot.ruleY([0]),
                Plot.ruleX([at], { stroke: "#147a68", strokeWidth: 2 }),
                Plot.line(before, { x: "a", y: "p", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(rows, { x: "a", y: "p", stroke: "curve", strokeWidth: 2 }),
                Plot.dot(heights, { x: "a", y: "p", fill: "curve", r: 5 }),
            ],
        })
        """,
        variables={"rows": _rows, "before": _before, "heights": _heights, "at": _v["a"]},
        width=380,
        height=280,
    )
    # The ratio plot shows r in [0.1, 10]. A ratio outside gets a hollow dot on the edge of the plot.
    _lo, _hi = 0.1, 10.0
    _off = "below" if ratio_now < _lo else ("above" if ratio_now > _hi else "")
    _clamp = lambda _r: [float(min(max(_x, 1e-3), 1e3)) for _x in _r]
    _ratio_rows = [{"a": float(_x), "r": _y} for _x, _y in zip(_a, _clamp(ratio(_a, _v["mu"], _v["sd"])))]
    _ratio_before = [{"a": float(_x), "r": _y} for _x, _y in zip(_a, _clamp(ratio(_a, _v0["mu"], _v0["sd"])))]
    ratio_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: [-4, 4], label: "action a" },
            y: { type: "log", domain: [lo, hi], ticks: [0.1, 0.2, 0.5, 1, 2, 5, 10],
                 tickFormat: d3.format("~g"), grid: true, label: "ratio r(a)" },
            marks: [
                Plot.ruleY([1], { stroke: "#444444" }),
                Plot.line(before, { x: "a", y: "r", stroke: "#888888", strokeDasharray: "4,4", clip: true }),
                Plot.line(rows, { x: "a", y: "r", stroke: "#a23b78", strokeWidth: 2, clip: true }),
                Plot.dot(point, { x: "a", y: "r", fill: dotfill, stroke: "#147a68", strokeWidth: 2, r: 5 }),
            ],
        })
        """,
        variables={"rows": _ratio_rows, "before": _ratio_before, "lo": _lo, "hi": _hi,
                   "point": [{"a": _v["a"], "r": min(max(ratio_now, _lo), _hi)}],
                   "dotfill": "white" if _off else "#147a68"},
        width=380,
        height=280,
    )
    _edge = f"Now $r_t$ lies {_off} the axis, so a hollow dot marks it at the edge." if _off else ""
    mo.vstack(
        [
            ratio_widget,
            mo.hstack([density_plot, ratio_plot], justify="start", align="end", gap=1),
            mo.md(
                rf"""
                $\log \pi_\theta(a_t) = {_logp_new:.3f}$ and $\log \pi_{{\theta_{{old}}}}(a_t) = {_logp_old:.3f}$.
                The code subtracts them: $\log r_t = {_log_r:.3f}$, so $r_t = e^{{{_log_r:.3f}}} = {tex_number(ratio_now, 4)}$.
                Left: old policy (dark gray), new policy (blue) and the stored action $a_t$ (teal line).
                The ratio is the blue height divided by the dark gray height at the teal line.
                Right: the ratio $r(a)$ of every action (magenta) on a log scale. The teal dot is $r_t$. {_edge}
                While you drag, the dashed gray curves keep the curves from before the drag.
                """
            ),
        ],
        gap=0.6,
    )
    return (ratio_now,)


@app.cell(hide_code=True)
def _(mo, ratio_now, ratio_widget):
    _v = ratio_widget.values
    _n = ratio_spread(_v["mu"], _v["sd"])
    _heavy = ""
    if _n["heavy"]:
        _heavy = (rf"Here $\sigma^2 = {_v['sd'] ** 2:.2f} > \tfrac{{4}}{{3}}$, so $\mathbb{{E}}_{{old}}[r^4]$ is infinite. "
                  rf"A real batch then usually shows a larger share: ${tex_number(_n['share'])}$ % is the large-$N$ limit.")
    mo.md(rf"""
    **Analogy.** A survey asked the customers of an old shop. A new shop attracts a different mix of the same customers.
    You reweight each old answer by how much more common that customer is now.
    Customers who were rare in the old shop but common now get large weights, so fewer answers count.

    **Do.** Predict first, then drag to check:

    1. Set $\mu = 0$ and $\sigma = 1$. What is $r_t$ for every $a_t$?
    2. Set $\mu = 0.5$ and $\sigma = 1$ again. Drag $a_t$ from 0 to 3. Does $r_t$ grow, shrink, or stay?
    3. Set $\mu = 0$ and shrink $\sigma$ to 0.5. Which actions get $r > 1$?

    **Observe.** Now $r_t = {tex_number(ratio_now, 4)}$. The old policy's average of the ratio is
    $\mathbb{{E}}_{{old}}[r] = {ratio_mean_under_old(_v["mu"], _v["sd"]):.4f}$, whatever you drag.
    The new probabilities still add up to 1 (T2), so the ratio only moves weight between actions. Its second moment grows fast: $\mathbb{{E}}_{{old}}[r^2] = {tex_number(_n["m2"], 4)}$.
    Its variance is $\mathbb{{E}}_{{old}}[r^2] - 1 = {tex_number(_n["variance"])}$.
    So $N$ old samples count like ${tex_number(_n["share"])}$ % of $N$ fresh samples from the new policy. {_heavy}
    The KL divergence from old to new is ${gaussian_kl(0.0, 1.0, _v["mu"], _v["sd"]):.4f}$: the number that `compute_kl_mean` averages.
    The ratio and the KL see $\mu$ and $\sigma$ only in units of the old spread, here $\sigma_{{old}} = 1$.
    So the course target $\mathrm{{KL}} = {kl_target()}$ allows a mean step of ${mean_step_for_kl(1.0, kl_target()):.3f}\,\sigma_{{old}}$ at an unchanged spread.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_ratio = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_ratio])
    return (check_ratio,)


@app.cell(hide_code=True)
def _(check_ratio, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_ratio.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. The clip: one sample, one advantage

    The ratio of section 1 turns old samples into a score for the new policy: $L^{CPI} = \mathbb{E}[r_t \hat A_t]$.
    The advantage $\hat A_t$ says if action $a_t$ did better ($\hat A_t > 0$) or worse ($\hat A_t < 0$) than average (T3).
    But $L^{CPI}$ rewards any growth of $r_t$ when $\hat A_t > 0$, without a limit.
    Far from the old policy, the old advantages no longer hold, and fewer samples count (section 1).
    So the score must stop paying beyond some ratio. A gradient step follows the slope (T4), so a flat term stops the push.
    PPO takes the minimum of the plain term and a clipped copy:

    $$L^{CLIP} = \mathbb{E}\big[\min\big(r_t \hat A_t,\ \operatorname{clip}(r_t, 1-\epsilon, 1+\epsilon)\,\hat A_t\big)\big].$$

    For $\hat A_t > 0$ the term stops growing at $r_t = 1 + \epsilon$. For $\hat A_t < 0$ it stops improving below $r_t = 1 - \epsilon$.
    A change that makes the term worse always counts in full.
    The course code computes this term in `compute_surrogate_loss`, with $\epsilon$ = `clip_ratio`.
    Source: Schulman et al. (2017), Eq. (7) and Figure 1, page 3.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, TangleLatex, WEIGHT, mo):
    _sliders = clip_sliders()
    clip_widget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"L_t = \min\big(& \note{nr}{\tangle{r}} \cdot \note{nA}{\tangle{A}}, \\"
                r"& \operatorname{clip}\big(\tangle{r},\ 1 - \note{ne}{\tangle{eps}},\ 1 + \tangle{eps}\big) \cdot \tangle{A}\big)"
                r"\end{aligned}"
            ),
            parameters={
                "r": {**_sliders["r"], "color": WEIGHT},
                "A": {**_sliders["A"], "color": DATA},
                "eps": {**_sliders["eps"], "color": MODEL},
            },
            notes={
                "nr": "probability ratio, new over old",
                "nA": "advantage: better or worse than average",
                "ne": "clip range around $r = 1$",
            },
            theme="light",
        )
    )
    return (clip_widget,)


@app.cell(hide_code=True)
def _(ObservablePlot, clip_widget, mo):
    _v, _v0 = clip_widget.values, clip_widget.committed_values
    _r = np.linspace(0.0, 2.5, 251)
    _rows = [{"r": float(_x), "v": float(_y), "curve": "clipped term L_t"} for _x, _y in zip(_r, clip_term(_r, _v["A"], _v["eps"]))]
    _rows += [{"r": float(_x), "v": float(_x * _v["A"]), "curve": "plain term r·Â"} for _x in _r]
    _before = [{"r": float(_x), "v": float(_y)} for _x, _y in zip(_r, clip_term(_r, _v0["A"], _v0["eps"]))]
    term_now = float(clip_term(_v["r"], _v["A"], _v["eps"]))
    plain_now = _v["r"] * _v["A"]
    _points = [{"r": _v["r"], "v": plain_now, "curve": "plain term r·Â"}, {"r": _v["r"], "v": term_now, "curve": "clipped term L_t"}]
    term_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            color: { legend: true, domain: ["clipped term L_t", "plain term r·Â"], range: ["#246bce", "#b45b1b"] },
            x: { domain: [0, 2.5], label: "ratio r" },
            y: { grid: true, label: "value of the term" },
            marks: [
                Plot.rect(band, { x1: "lo", x2: "hi", fill: "#6f5cbd", fillOpacity: 0.14 }),
                Plot.ruleY([0]),
                Plot.ruleX([1], { stroke: "#444444", strokeDasharray: "2,3" }),
                Plot.line(before, { x: "r", y: "v", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(rows.filter(d => d.curve === "clipped term L_t"), { x: "r", y: "v", stroke: "#246bce", strokeWidth: 5 }),
                Plot.line(rows.filter(d => d.curve === "plain term r·Â"), { x: "r", y: "v", stroke: "#b45b1b", strokeWidth: 1.5 }),
                Plot.ruleX(gap, { x: "r", y1: "lo", y2: "hi", stroke: "#b45b1b", strokeWidth: 3, strokeOpacity: 0.45 }),
                Plot.dot(points, { x: "r", y: "v", fill: "curve", r: 5 }),
            ],
        })
        """,
        variables={
            "rows": _rows,
            "before": _before,
            "points": _points,
            "band": [{"lo": 1.0 - _v["eps"], "hi": 1.0 + _v["eps"]}],
            "gap": [{"r": _v["r"], "lo": min(term_now, plain_now), "hi": max(term_now, plain_now)}],
        },
        width=640,
        height=300,
    )
    _copy = float(np.clip(_v["r"], 1.0 - _v["eps"], 1.0 + _v["eps"]) * _v["A"])
    mo.vstack(
        [
            clip_widget,
            term_plot,
            mo.md(
                rf"""
                $L_t = \min({plain_now:.3f},\ {_copy:.3f}) = {term_now:.3f}$.
                Thick blue: the clipped term $L_t(r)$. Thin orange: the plain term $r \hat A$.
                Where the orange line runs inside the blue line, the two terms agree.
                A faint orange bar at $r$ marks the part of the plain term that the clip ignores.
                The purple band is $[1-\epsilon,\ 1+\epsilon] = [{1.0 - _v["eps"]:.2f},\ {1.0 + _v["eps"]:.2f}]$.
                While you drag, the dashed gray curve keeps the blue curve from before the drag.
                """
            ),
        ],
        gap=0.6,
    )
    return plain_now, term_now


@app.cell(hide_code=True)
def _(clip_widget, mo, plain_now, term_now):
    _v = clip_widget.values
    _left, _right = clip_term_side_slopes(_v["r"], _v["A"], _v["eps"])
    if abs(_v["A"]) < 1e-9:
        _slope_text = (r"The slope is $\partial L_t / \partial r = 0$. "
                       r"With $\hat A = 0$ the term is zero for every $r$, so this sample does not move the policy.")
    elif _left != _right:
        _kink = 1.0 + _v["eps"] if _v["A"] > 0 else 1.0 - _v["eps"]
        _slope_text = (rf"Here $r$ sits on the kink at $r = {_kink:.2f}$: the plain and the clipped term are equal. "
                       rf"The slope is ${_left:.2f}$ on the left side and ${_right:.2f}$ on the right side.")
    elif _left == 0.0:
        _slope_text = (r"The slope is $\partial L_t / \partial r = 0$. "
                       "The clipped copy is the minimum, so this sample no longer moves the policy.")
    else:
        _slope_text = (rf"The slope is $\partial L_t / \partial r = {_left:.2f}$. "
                       "The plain term is the minimum, so this sample still moves the policy.")
    mo.md(rf"""
    **Analogy.** A coach credits your progress only up to a fixed share per session. Every setback counts in full.

    **Do.** Predict first, then drag to check:

    1. Keep $\hat A > 0$ and drag $r$ up slowly. At which $r$ does the slope drop to zero?
    2. Flip the sign of $\hat A$. Which side of the band turns flat now?
    3. Set $\hat A > 0$ and $r = 0.6$. Does the clip stop the optimizer from raising $r$ again?

    **Observe.** {_slope_text}
    The clip ignores ${plain_now - term_now:.3f}$ of the plain term here.
    The optimizer needs $\partial L_t/\partial\theta = (\partial L_t/\partial r)(\partial r/\partial\theta)$.
    A flat part gives zero, whatever $\theta$ does.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_clip = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_clip])
    return (check_clip,)


@app.cell(hide_code=True)
def _(check_clip, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_clip.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Many epochs on one batch: why the clip matters

    Section 2 stops the push of one sample. But PPO runs many gradient epochs on one batch (Algorithm 1, page 5).
    Does the clip also keep the whole update near the old policy? A toy task answers this exactly.
    Its expectations have closed forms, so no sampling noise hides the effect.
    A robot pushes a box towards a wall. One parameter $\theta$ sets the push probability $p$ in both phases.
    In phase 1 a push earns reward 1 and starts phase 2. A wait in phase 1 ends the episode without reward.
    Phase 2 is the last step. A push there hits the wall and costs $h$. A wait there costs nothing.
    The true return is $J(p) = p - h\,p^2$. The factor $p^2$ is the chance to reach phase 2 times the chance to push there.

    Where do many epochs on $L^{CPI}$ lead? Its shape decides. It sums over the four (state, action) pairs of the old policy.
    Each pair counts with its expected visits per episode, its old advantage (T3) and its ratio $r$ (section 1).
    It changes one factor $p$ at a time and keeps the other at $p_{old}$.
    So $L^{CPI}$ is a straight line: the tangent of $J$ at $p_{old}$. A sloped straight line has no top inside $(0, 1)$.
    At $p_{old} = p^*$ the line is flat, and the plain run does not move.

    The clip removes the gain of each term beyond its kink (section 2).
    If $h\,p_{old} < 1$, the top of $L^{CLIP}$ lies within $\epsilon \max(p_{old}, 1 - p_{old})$ of $p_{old}$.
    If $h\,p_{old} \ge 1$, a push is no better than a wait in either phase.
    Then every term gains when $p$ falls, until its clip makes it flat.
    So $L^{CLIP}$ never falls on the way down to $p = 0$.
    Nothing pulls a run back, so one large step can land far from $p_{old}$.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, TangleLatex, WEIGHT, mo):
    epoch_widget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"J(p) &= p - \note{nh}{\tangle{h}} \cdot p^2, \qquad p_{old} = \note{np}{\tangle{p0}} \\"
                r"L^{CLIP}(p) &= \textstyle\sum_{s,a} \rho_{old}\, \pi_{old} \min\big(r \hat A,\ \bar r\, \hat A\big) \\"
                r"\theta &\leftarrow \theta + \alpha\, \nabla_\theta L^{CLIP} \quad \text{once per epoch} \\"
                r"\bar r &= \operatorname{clip}\big(r,\ 1 - \note{ne}{\tangle{eps}},\ 1 + \tangle{eps}\big),"
                r"\quad \note{nk}{\tangle{K}} \text{ epochs}"
                r"\end{aligned}"
            ),
            parameters={
                "h": {"value": 1.5, "min_value": 0.1, "max_value": 3, "step": 0.05, "digits": 2, "color": DATA},
                "p0": {"value": 0.2, "min_value": 0.05, "max_value": 0.95, "step": 0.01, "digits": 2, "color": WEIGHT},
                "eps": {"value": 0.2, "min_value": 0.01, "max_value": 0.9, "step": 0.01, "digits": 2, "color": MODEL},
                "K": {"value": 30, "min_value": 1, "max_value": 100, "step": 1, "digits": 0, "color": MODEL},
            },
            notes={
                "nh": "cost of a push in phase 2",
                "np": "old push probability",
                "ne": "clip range",
                "nk": "gradient epochs on one batch",
            },
            theme="light",
        )
    )
    return (epoch_widget,)


@app.cell(hide_code=True)
def _(ObservablePlot, epoch_widget, mo):
    _v, _v0, _s = epoch_widget.values, epoch_widget.committed_values, epoch_settings()
    _K = int(round(_v["K"]))
    _p = np.linspace(0.0, 1.0, _s["grid"])[1:-1]
    _j0 = float(push_return(_v["p0"], _v["h"]))
    _plain, _clipped = push_surrogates(_p, _v["p0"], _v["h"], _v["eps"])
    _names = ["true change J(p) − J(p_old)", "plain surrogate L^CPI", "clipped surrogate L^CLIP"]
    _rows = []
    for _name, _curve in zip(_names, [push_return(_p, _v["h"]) - _j0, _plain, _clipped]):
        _rows += [{"p": float(_x), "v": float(_y), "curve": _name} for _x, _y in zip(_p, _curve)]
    _before = [{"p": float(_x), "v": float(_y)} for _x, _y in zip(_p, push_surrogates(_p, _v0["p0"], _v0["h"], _v0["eps"])[1])]
    epoch_runs = push_epochs(_v["p0"], _v["h"], _v["eps"], _K, _s["step"])
    _runs0 = push_epochs(_v0["p0"], _v0["h"], _v0["eps"], int(round(_v0["K"])), _s["step"])
    _steps = []
    for _name, _key, _index in [(_names[1], "plain", 0), (_names[2], "clipped", 1)]:
        _values = push_surrogates(epoch_runs[_key], _v["p0"], _v["h"], _v["eps"])[_index]
        _steps += [{"p": float(_x), "v": float(_y), "curve": _name} for _x, _y in zip(epoch_runs[_key], _values)]
    _best = best_push(_v["h"])
    _best_point = [{"p": _best, "v": float(push_return(_best, _v["h"])) - _j0}]
    _top = clip_top(_v["p0"], _v["h"], _v["eps"])
    curve_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            color: { legend: true, domain: names, range: ["#222222", "#b45b1b", "#246bce"] },
            x: { domain: [0, 1], label: "push probability p" },
            y: { grid: true, label: "change against p_old" },
            marks: [
                Plot.ruleY([0]),
                Plot.ruleX([p0], { stroke: "#a23b78", strokeDasharray: "2,3" }),
                Plot.line(before, { x: "p", y: "v", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(rows.filter(d => d.curve === names[0]), { x: "p", y: "v", stroke: "curve", strokeWidth: 2 }),
                Plot.line(rows.filter(d => d.curve === names[2]), { x: "p", y: "v", stroke: "curve", strokeWidth: 4 }),
                Plot.line(rows.filter(d => d.curve === names[1]), { x: "p", y: "v", stroke: "curve", strokeWidth: 1.5 }),
                Plot.dot(steps.filter(d => d.curve === names[2]), { x: "p", y: "v", fill: "curve", r: 3.5 }),
                Plot.dot(steps.filter(d => d.curve === names[1]), { x: "p", y: "v", fill: "curve", r: 2 }),
                Plot.dot(best, { x: "p", y: "v", stroke: "#147a68", strokeWidth: 2.5, r: 6 }),
            ],
        })
        """,
        variables={"rows": _rows, "before": _before, "steps": _steps, "best": _best_point, "p0": _v["p0"], "names": _names},
        width=460,
        height=320,
    )
    _paths = []
    for _name, _key in [(_names[1], "plain"), (_names[2], "clipped")]:
        _paths += [{"k": _k, "p": float(_x), "curve": _name} for _k, _x in enumerate(epoch_runs[_key])]
    path_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            color: { domain: [names[1], names[2]], range: ["#b45b1b", "#246bce"] },
            x: { label: "epoch k" },
            y: { domain: [0, 1], grid: true, label: "push probability p" },
            marks: [
                Plot.ruleY([best], { stroke: "#147a68", strokeWidth: 2, strokeDasharray: "2,3" }),
                Plot.ruleY(top, { stroke: "#246bce", strokeDasharray: "1,3" }),
                Plot.line(before, { x: "k", y: "p", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(paths.filter(d => d.curve === names[2]), { x: "k", y: "p", stroke: "curve", strokeWidth: 4 }),
                Plot.line(paths.filter(d => d.curve === names[1]), { x: "k", y: "p", stroke: "curve", strokeWidth: 1.5 }),
            ],
        })
        """,
        variables={"paths": _paths, "best": _best, "names": _names, "top": sorted({_top["lo"], _top["hi"]}),
                   "before": [{"k": _k, "p": float(_x)} for _k, _x in enumerate(_runs0["clipped"])]},
        width=360,
        height=320,
    )
    mo.vstack(
        [
            epoch_widget,
            mo.hstack([curve_plot, path_plot], justify="start", align="end", gap=1),
            mo.md(
                rf"""
                Left: true change $J(p) - J(p_{{old}})$ (black), plain surrogate $L^{{CPI}}$ (orange), clipped surrogate $L^{{CLIP}}$ (blue).
                The small dots are the policies after each epoch. The dotted magenta line marks $p_{{old}}$.
                The teal ring marks the best push probability $p^* = {_best:.3f}$.
                Right: the push probability after each epoch, thick blue for the clipped run and thin orange for the plain run.
                Where the two runs agree, the orange line runs inside the blue one.
                The dotted teal line is $p^*$. The dotted blue lines mark the ends of the top of $L^{{CLIP}}$.
                One epoch is one gradient step of size $\alpha = {_s["step"]:.1f}$ on $\theta = \log\frac{{p}}{{1-p}}$.
                While you drag, the dashed gray curves keep the blue results from before the drag.
                """
            ),
        ],
        gap=0.6,
    )
    return (epoch_runs,)


@app.cell(hide_code=True)
def _(epoch_runs, epoch_widget, mo):
    _v, _t = epoch_widget.values, paper_table1()
    _p0, _h, _eps = _v["p0"], _v["h"], _v["eps"]
    _j0 = float(push_return(_p0, _h))
    _plain_run, _clip_run = epoch_runs["plain"], epoch_runs["clipped"]
    _p_plain, _p_clip, _best = float(_plain_run[-1]), float(_clip_run[-1]), best_push(_h)
    _top = clip_top(_p0, _h, _eps)
    _K = int(round(_v["K"]))
    _epochs = f"{_K} epoch" if _K == 1 else f"{_K} epochs"
    _stops = "A run that lands on the flat part gets zero gradient and stops there."
    if _h * _p0 >= 1.0 - 1e-9:
        _shape = rf"Here $h\,p_{{old}} = {_h * _p0:.2f} \ge 1$, so $L^{{CLIP}}$ never falls on the way down to $p = 0$. "
        if _top["hi"] > 1e-9:
            _shape += rf"It is flat from $p = 0$ to $p = {_top['hi']:.3f}$. {_stops} "
        else:
            _shape += "It rises all the way to $p = 0$. "
        _shape += (rf"The blue run ends with the ratios ${_p_clip / _p0:.3f}$ for a push and "
                   rf"${(1.0 - _p_clip) / (1.0 - _p0):.3f}$ for a wait. "
                   rf"The band is $[{1.0 - _eps:.2f},\ {1.0 + _eps:.2f}]$.")
    elif _top["hi"] - _top["lo"] > 1e-9:
        _shape = rf"The top of $L^{{CLIP}}$ is flat from $p = {_top['lo']:.3f}$ to $p = {_top['hi']:.3f}$. {_stops}"
    elif _top["left"] is None or _top["right"] is None:
        _shape = rf"The top of $L^{{CLIP}}$ lies at the edge $p = {_top['lo']:.0f}$. The blue run keeps walking towards it."
    else:
        _shape = (rf"The top of $L^{{CLIP}}$ lies at the kink $p = {_top['lo']:.3f}$. "
                  rf"There its slope jumps from ${_top['left']:+.2f}$ to ${_top['right']:+.2f}$. "
                  "A fixed step overshoots such a kink, so the blue run hops around it once it gets there.")
    _same = ""
    if np.allclose(_plain_run, _clip_run, rtol=0.0, atol=1e-12):
        if abs(_p_plain - _p0) < 1e-9:
            _same = r"Neither run moves: at $p_{old} = p^*$ the slope $J'(p_{old})$ vanishes."
        else:
            _same = "Both runs take the same path: the clip never removed a gain on it."
            if (_p_plain - _best) * (_p0 - _best) < 0.0:
                _same += r" Both pass $p^*$, because $L^{CPI}$ keeps the slope $J'(p_{old})$. The clip does not know where $J$ has its top."
    mo.md(rf"""
    **Analogy.** A map drawn at your old position is good nearby. Far away it shows a straight road where the real road bends.
    You walk to the edge of the area you trust. Then you draw a new map.
    The clip removes the pull beyond that edge, but it does not shorten a long stride.

    **Do.** Predict first, then drag to check:

    1. Raise the number of epochs from 30 to 100. Which dots move further: orange or blue?
    2. Raise $\epsilon$ step by step. When does the top of $L^{{CLIP}}$ pass the best $p^*$?
    3. Drag $p_{{old}}$ close to the best $p^*$. What do both runs do?

    **Observe.** The orange line has the slope $J'(p_{{old}}) = {push_slopes(_p0, _p0, _h, _eps)[0]:.3f}$ everywhere.
    After {_epochs} the plain run sits at $p = {_p_plain:.3f}$.
    Its true change is ${float(push_return(_p_plain, _h)) - _j0:+.4f}$ at a KL divergence of ${float(bernoulli_kl(_p0, _p_plain)):.4f}$.
    The clipped run sits at $p = {_p_clip:.3f}$.
    Its true change is ${float(push_return(_p_clip, _h)) - _j0:+.4f}$ at a KL divergence of ${float(bernoulli_kl(_p0, _p_clip)):.4f}$.
    {" ".join(_x for _x in (_shape, _same) if _x)}
    The best $p^*$ would give ${float(push_return(_best, _h)) - _j0:+.4f}$.
    PPO then collects a new batch with the new policy and repeats.
    Table 1 of the paper scales each task: a random policy scores {_t["random"]:.0f}, the best result {_t["best"]:.0f}.
    No clipping or penalty scored ${_t["no_clip"]:.2f}$, because its HalfCheetah score was far below zero.
    Clipping with $\epsilon = {_t["eps"]:.1f}$ scored ${_t["clip"]:.2f}$ (Table 1, page 6).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_epochs = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_epochs])
    return (check_epochs,)


@app.cell(hide_code=True)
def _(check_epochs, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_epochs.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: the ratio reweights old samples": mo.md(r"""
            Why insert the ratio? The samples come from $\pi_{\theta_{old}}$, but we want averages under $\pi_\theta$.
            An average is an integral of probability times value (T1). Write it so and insert the ratio:

            $$\mathbb{E}_{old}[r\,f] = \int \pi_{\theta_{old}}(a)\,\frac{\pi_\theta(a)}{\pi_{\theta_{old}}(a)}\,f(a)\,da
              = \int \pi_\theta(a)\,f(a)\,da = \mathbb{E}_{new}[f].$$

            With $f = 1$ this gives $\mathbb{E}_{old}[r] = 1$. With $f = \hat A$ it gives $L^{CPI} = \mathbb{E}_{new}[\hat A]$ in one state.
            This is importance sampling: Sutton and Barto (2018), section 5.5.
            `test_ratio_averages_to_one_under_the_old_policy` checks the first result with a grid integral.
            `test_importance_weights_turn_old_averages_into_new_ones` checks the second with a seeded Monte Carlo run.
            """),
            "Derivation: how much of the batch still counts": mo.md(r"""
            Why count the useful samples? A few large weights make a weighted average noisy, even when it stays right on average.
            Kish's effective sample size of weights $w_i$ is $n_{\text{eff}} = (\sum_i w_i)^2 / \sum_i w_i^2$.
            Sources: Kish (1965), *Survey Sampling*, and Owen (2013), *Monte Carlo theory, methods and examples*, chapter 9.
            Divide by $N$: $n_{\text{eff}} / N = \bar w^2 / \overline{w^2}$, with the sample means $\bar w$ and $\overline{w^2}$.
            For many samples $\bar w \to \mathbb{E}_{old}[r] = 1$ and $\overline{w^2} \to \mathbb{E}_{old}[r^2]$.
            So $n_{\text{eff}} \to N / \mathbb{E}_{old}[r^2]$.
            For two Gaussians, complete the square in the exponent of $\pi_\theta^2 / \pi_{\theta_{old}}$:

            $$\mathbb{E}_{old}[r^2] = \frac{\sigma_{old}^2}{\sigma\sqrt{2\sigma_{old}^2 - \sigma^2}}
              \exp\!\Big(\frac{(\mu - \mu_{old})^2}{2\sigma_{old}^2 - \sigma^2}\Big), \qquad \sigma^2 < 2\sigma_{old}^2.$$

            For $\sigma^2 \ge 2\sigma_{old}^2$ the integral diverges. With $\sigma = \sigma_{old}$ it is $\exp\big((\mu - \mu_{old})^2/\sigma^2\big)$.
            So a shift of one standard deviation divides the useful batch by $e$.
            The same square gives every moment: $\mathbb{E}_{old}[r^k]$ is finite only for $\sigma^2 < \frac{k}{k-1}\,\sigma_{old}^2$.
            A finite moment can still be larger than the largest float, so the code computes its logarithm.
            The sample mean $\overline{w^2}$ has a finite variance only if $\mathbb{E}_{old}[r^4]$ is finite: $\sigma^2 < \frac{4}{3}\,\sigma_{old}^2$.
            For a wider new policy, a real batch usually shows a larger share than the large-$N$ limit of section 1.

            Why also the KL divergence? The course code adapts its learning rate to keep it near `target_kl`.
            The KL divergence of `compute_kl_mean` is $\mathbb{E}_{old}\big[\log \pi_{\theta_{old}}(a) - \log \pi_\theta(a)\big]$.
            Insert the two Gaussian log densities. Under the old policy, $\mathbb{E}_{old}[(a - \mu_{old})^2] = \sigma_{old}^2$.
            Also $\mathbb{E}_{old}[(a - \mu)^2] = \sigma_{old}^2 + (\mu_{old} - \mu)^2$. So
            $\mathrm{KL} = \log\frac{\sigma}{\sigma_{old}} + \frac{\sigma_{old}^2 + (\mu_{old} - \mu)^2}{2\sigma^2} - \frac{1}{2}$.

            Grid integrals check the closed forms: `test_second_moment_matches_a_grid_integral`, `test_ratio_moments_match_grid_integrals`.
            Seeded batches check the shares: `test_kish_size_matches_the_second_moment`, `test_kish_share_of_a_wide_new_policy_stays_high`.
            `test_gaussian_kl_matches_a_grid_integral` checks the KL divergence.
            `test_section_1_numbers_hold_on_the_slider_grid` computes the live numbers of section 1 at every slider setting.
            """),
            "Derivation: the slope of one clipped term": mo.md(r"""
            Why look at the slope? A gradient step moves $\theta$ only where the slope is not zero (T4).
            So the slope says which samples still move the policy.
            Take $\hat A > 0$ and $\epsilon > 0$. For $r \le 1 + \epsilon$ the plain term is the smaller one or equal, so $L_t = r\hat A$ with slope $\hat A$.
            For $r > 1 + \epsilon$ the clipped copy $(1+\epsilon)\hat A$ is smaller and constant, so the slope is 0.
            For $\hat A < 0$ the roles swap: $L_t = (1-\epsilon)\hat A$ is flat for $r < 1 - \epsilon$.
            On the kink itself both terms are equal, and the slopes on its two sides differ.
            The widget sends decimals, so in floats $1 \pm \epsilon$ can miss $r$ by a rounding error.
            The code counts an $r$ that close to the kink as on the kink.
            For $\epsilon > 0$ the kink lies away from $r = 1$, so near $r = 1$ the clip does nothing.
            There $L^{CLIP}$ and $L^{CPI}$ agree in value and slope (paper, page 3). For $\epsilon = 0$ the kink sits at $r = 1$.
            In every case $L_t \le r\hat A$. So $L^{CLIP}$ is a pessimistic bound of $L^{CPI}$ (paper, page 3).
            It is no bound of the true change $J(p) - J(p_{old})$. Near $p_{old}$, the blue curve of section 3 lies above the black one.
            Tests: `test_clip_term_slope_matches_finite_differences`, `test_side_slopes_match_one_sided_differences`,
            `test_side_slopes_hold_on_the_clip_slider_grid`, `test_clip_and_plain_agree_to_first_order_at_ratio_one`,
            `test_clip_term_is_a_lower_bound_of_the_plain_term`.
            """),
            "Derivation: the plain surrogate of the push task is a tangent": mo.md(r"""
            Why compute the surrogate exactly? Its shape decides where many epochs end.
            The surrogate needs the old advantages (T3), so start with the values of the old policy.
            The old policy pushes with probability $p_{old}$. Its values are
            $V(s_2) = -h\,p_{old}$, $Q(s_1, \text{push}) = 1 + V(s_2)$ and $V(s_1) = p_{old}\,Q(s_1, \text{push})$.
            Each advantage is $A = Q - V$. The old policy visits $s_1$ once and reaches $s_2$ with probability $p_{old}$.
            The weight of a pair is this visit chance times $\pi_{old}(a \mid s)$:

            | Pair | Weight $\rho_{old}(s)\,\pi_{old}(a \mid s)$ | Advantage $A_{old}(s, a)$ | Ratio $r$ |
            |---|---|---|---|
            | $(s_1, \text{push})$ | $p_{old}$ | $(1 - p_{old})(1 - h\,p_{old})$ | $p / p_{old}$ |
            | $(s_1, \text{wait})$ | $1 - p_{old}$ | $-p_{old}\,(1 - h\,p_{old})$ | $(1 - p)/(1 - p_{old})$ |
            | $(s_2, \text{push})$ | $p_{old}^2$ | $-h\,(1 - p_{old})$ | $p / p_{old}$ |
            | $(s_2, \text{wait})$ | $p_{old}\,(1 - p_{old})$ | $h\,p_{old}$ | $(1 - p)/(1 - p_{old})$ |

            The weights add up to $1 + p_{old}$: the expected number of decisions in one episode. So $L^{CPI}$ is a sum, not an average.
            Phase 1 gives $(1 - h\,p_{old})\big[(1 - p_{old})\,p - p_{old}\,(1 - p)\big] = (1 - h\,p_{old})(p - p_{old})$.
            Phase 2 gives $-h\,p_{old}\big[(1 - p_{old})\,p - p_{old}\,(1 - p)\big] = -h\,p_{old}\,(p - p_{old})$. Add the two:

            $$L^{CPI}(p) = (1 - 2h\,p_{old})(p - p_{old}).$$

            The slope $1 - 2h\,p_{old}$ equals $J'(p_{old})$. So $L^{CPI}$ is the tangent of $J$, and the gap is $-h\,(p - p_{old})^2$.
            From $J'(p) = 1 - 2hp = 0$, the best push probability is $p^* = 1/(2h)$, at most 1.
            If $h\,p_{old} \ge 1$, both advantages of a push are $\le 0$ and both advantages of a wait are $\ge 0$.
            A fall of $p$ lowers the push ratio and raises the wait ratio, so every term gains.
            Each term of $L^{CLIP}$ is concave in $r$, and each $r$ is linear in $p$. So $L^{CLIP}$ is concave in $p$.
            Gradient ascent with small steps climbs to its top, or to the near end of a flat top.
            The widget uses one fixed step $\alpha$. A step can jump over a kink, so a run can zigzag or land far out on a flat top.

            Why a KL divergence here? The Observe text uses it to measure how far each run moved from $p_{old}$.
            Both phases use one Bernoulli policy, so the mean KL divergence over the visited states is one Bernoulli KL.
            Write $p = p_{old} + \delta$ and expand each logarithm to second order:

            $$\mathrm{KL}(p_{old} \,\|\, p) = -p_{old}\log\Big(1 + \frac{\delta}{p_{old}}\Big) - (1 - p_{old})
              \log\Big(1 - \frac{\delta}{1 - p_{old}}\Big) \approx \frac{\delta^2}{2\,p_{old}(1 - p_{old})}.$$

            The first-order terms cancel. The curvature $1/\big(p_{old}(1 - p_{old})\big)$ is the Fisher information of one Bernoulli draw.
            Tests: `test_push_return_matches_an_enumeration_of_episodes`, `test_weights_and_advantages_match_an_enumeration_of_episodes`,
            `test_plain_surrogate_is_the_tangent_of_the_true_return`, `test_push_slopes_match_finite_differences`,
            `test_clip_top_matches_a_grid_search`, `test_the_top_stays_near_p_old_unless_h_p_old_is_at_least_one`,
            `test_epochs_on_the_clipped_objective_reach_its_top`, `test_best_push_matches_a_grid_search`,
            `test_bernoulli_kl_curvature_is_the_fisher_information`, `test_bernoulli_kl_is_the_mean_log_ratio_of_episodes`.
            """),
            "Derivation: a narrow policy takes short steps": mo.md(rf"""
            Why look at the spread? Both the KL target and the clip measure a step against the old policy.
            Keep the spread at $\sigma_{{old}}$ and move only the mean by $D$. The KL formula above gives $\mathrm{{KL}} = D^2 / (2\sigma_{{old}}^2)$.
            So a KL budget $\delta$ allows the mean step $D = \sigma_{{old}}\sqrt{{2\delta}}$, in the units of the action.
            The clip has the same scale. Take a sample $z$ old spreads from the old mean, and write $u = D / \sigma_{{old}}$.
            At an unchanged spread, $\log r = z u - u^2 / 2$.
            So the ratio of that sample reaches $1 + \epsilon$ at $u = z - \sqrt{{z^2 - 2\log(1 + \epsilon)}}$.
            Both limits measure the step of the mean in units of $\sigma_{{old}}$.
            The table uses $\delta = {kl_target()}$, $z = 1$ and $\epsilon = {paper_table1()["eps"]}$ for one action dimension.

            | $\sigma_{{old}}$ | mean step at the KL target | mean shift to the clip edge | updates to move the mean by 1 |
            |---|---|---|---|
            {(chr(10) + 12 * " ").join(f"| {_s} | {mean_step_for_kl(_s, kl_target()):.4f} | {clip_edge_step(_s, 1.0, paper_table1()['eps']):.4f} | {1.0 / mean_step_for_kl(_s, kl_target()):.1f} |" for _s in spread_examples())}

            Assume that each update uses the full budget. Then half the spread needs twice the updates for the same move.
            Without an entropy term, a concave return also pulls the spread down.
            For $R(a) = -c\,(a - a^\star)^2$, the mean return is $-c\,\big((\mu - a^\star)^2 + \sigma^2\big)$. Its slope in $\sigma$ is $-2c\sigma < 0$.
            The KL also limits how fast the spread can grow back.
            A change of the spread by the factor $\rho$ costs $\mathrm{{KL}} = \log\rho + 1/(2\rho^2) - 1/2 \approx (\rho - 1)^2$.
            So a policy that narrowed on one task starts a new task with short steps and less exploration.
            Schulman et al. (2017), Eq. (9), add an entropy bonus $c_2 S$ that pushes against this pull.
            Tests: `test_the_kl_step_scales_with_the_old_spread`, `test_clip_edge_step_matches_a_scan_of_the_ratio`,
            `test_a_concave_return_pulls_the_spread_down`.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _c = teach_back_case()
    _term = float(clip_term(_c["r"], _c["adv"], _c["eps"]))
    _slope = float(clip_term_slope(_c["r"], _c["adv"], _c["eps"]))
    mo.vstack(
        [
            mo.md(rf"""
            ## 4. Teach back

            **Teach back.** A sample has $\hat A_t = {_c["adv"]:.1f}$, and its ratio grew to $r_t = {_c["r"]:.1f}$ with $\epsilon = {_c["eps"]:.1f}$.
            Does this sample still push the policy? In which direction? Answer aloud before you open the answer.
            """),
            mo.accordion(
                {
                    "Answer": mo.md(rf"""
                    Yes. Here $\hat A_t < 0$ and $r_t > 1 + \epsilon$: the change made the term worse, so the minimum keeps the plain term.
                    Then $L_t = r_t \hat A_t = {_term:.2f}$, and the slope is $\hat A_t = {_slope:.1f}$.
                    Gradient ascent lowers $r_t$, so the bad action becomes less likely again.
                    """)
                }
            ),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread section 2 and the derivation of the slope.
            Then read section 3 of the PPO paper and its Figure 1, page 3: [`research/ppo_1707.06347.pdf`](../../research/ppo_1707.06347.pdf).
            `test_figure1_where_the_gradient_vanishes` in [`reinforcement_learning/tests/test_ppo_paper.py`](../../reinforcement_learning/tests/test_ppo_paper.py) checks the same four cases with autograd.
            Then read the derivation of short steps and section 6.2 of [`integrations/drone_mujoco/rl/README.md`](../../integrations/drone_mujoco/rl/README.md).
            There a drone policy trained on one fixed track, then on random tracks with wind.
            It did worse on the random tracks than a policy trained on them from scratch.
            That README names the smaller start spread as a possible reason. No run tests it yet.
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
