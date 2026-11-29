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
def kish_size(weights):
    """Kish's effective sample size (sum w)^2 / sum w^2 of importance weights."""
    w = np.asarray(weights, dtype=float)
    return float(w.sum() ** 2 / np.sum(w * w))


@app.function
def gaussian_kl(mu_old, sd_old, mu, sd):
    """KL(pi_old || pi_new) of two 1D Gaussians: the formula of compute_kl_mean in exercises/ex3_ppo.py."""
    return math.log(sd / sd_old) + (sd_old**2 + (mu_old - mu) ** 2) / (2.0 * sd**2) - 0.5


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
def push_return(p, h):
    """True return of the push task: J(p) = p - h p^2.

    Phase 1: a push (probability p) earns 1 and starts phase 2. Phase 2: a push (probability p) costs h.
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
    """Exact L^CPI(p) and L^CLIP(p) of the push task: sums over the four old (state, action) pairs."""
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
def epoch_settings():
    """Fixed numbers of section 3: the step size on theta and the number of grid points in p."""
    return {"step": 1.0, "grid": 201}


@app.function
def paper_table1():
    """Average normalized scores of Table 1, page 6, Schulman et al. (2017), arXiv 1707.06347."""
    return {"no_clip": -0.39, "clip": 0.82, "eps": 0.2}


@app.function
def teach_back_case():
    """The sample of the teach-back question: ratio, advantage and clip range."""
    return {"r": 1.5, "adv": -2.0, "eps": 0.2}


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("What is the probability ratio r_t, and what is its value before the first update step?",
         "r_t = pi_theta(a_t|s_t) / pi_theta_old(a_t|s_t). Before the first step theta = theta_old, so r_t = 1."),
        ("Why is the average of r_t under the old policy always 1?",
         "E_old[r] = integral of pi_old * pi_new / pi_old = integral of pi_new = 1. The ratio only moves weight between actions."),
        ("For an advantage A > 0, where is the clipped term flat, and what is its gradient there?",
         "For r > 1 + eps. The term equals (1 + eps) A, so its gradient is 0. Pushing r further earns nothing."),
        ("Which changes of r does PPO never clip away?",
         "Changes that make the term worse: A > 0 with r < 1 - eps, and A < 0 with r > 1 + eps. The min keeps r A."),
        ("Why can many epochs of gradient ascent on L^CPI hurt?",
         "L^CPI keeps the old advantages and the old state visits: a first-order model. Far from theta_old it promises false gains."),
        ("Does the clip set a hard limit on the KL divergence of one PPO update?",
         "No. It removes the gradient of clipped samples only. The course code also adapts the learning rate to target_kl."),
    ]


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
def test_second_moment_matches_a_grid_integral():
    a = np.linspace(-30.0, 30.0, 600_001)
    for mu, sd in [(0.0, 1.0), (0.8, 1.0), (-1.0, 0.6), (0.5, 1.3), (1.5, 0.3)]:
        # pi_old(a) r(a)^2, written in log space so that no factor overflows.
        integrand = np.exp(2.0 * log_ratio(a, mu, sd) - 0.5 * a * a - 0.5 * math.log(2.0 * math.pi))
        assert abs(float(np.trapezoid(integrand, a)) / ratio_second_moment(mu, sd) - 1.0) < 1e-9
    assert ratio_second_moment(0.0, 1.5) == math.inf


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
def test_gaussian_kl_matches_a_grid_integral():
    a = np.linspace(-20.0, 20.0, 400_001)
    for mu, sd in [(0.5, 1.0), (-1.2, 0.6), (0.3, 1.4)]:
        grid = float(np.trapezoid(gaussian_pdf(a, 0.0, 1.0) * -log_ratio(a, mu, sd), a))
        assert abs(grid - gaussian_kl(0.0, 1.0, mu, sd)) < 1e-9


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
def test_plain_surrogate_is_the_tangent_of_the_true_return():
    d = 1e-6
    p = np.linspace(0.01, 0.99, 50)
    for p_old, h in [(0.2, 1.5), (0.6, 0.5), (0.35, 2.5)]:
        slope = (float(push_return(p_old + d, h)) - float(push_return(p_old - d, h))) / (2.0 * d)
        plain, _ = push_surrogates(p, p_old, h, 0.2)
        assert np.allclose(plain, slope * (p - p_old), atol=1e-8)


@app.function
def test_epochs_on_the_clipped_objective_reach_its_top():
    # Brute force: the highest value of L^CLIP on a fine grid. Small steps climb to it and stay near it.
    grid = np.linspace(0.0005, 0.9995, 19_991)
    for p_old, h, eps in [(0.2, 1.5, 0.2), (0.5, 3.0, 0.2), (0.6, 0.5, 0.1), (0.3, 1.0, 0.3)]:
        top = float(np.max(push_surrogates(grid, p_old, h, eps)[1]))
        late = push_epochs(p_old, h, eps, 1500, 0.1)["clipped"][-100:]
        assert float(np.max(push_surrogates(late, p_old, h, eps)[1])) > top - 1e-4


@app.function
def test_bernoulli_kl_curvature_is_the_fisher_information():
    # Near p_old, KL(p_old || p) = (p - p_old)^2 / (2 p_old (1 - p_old)) + O((p - p_old)^3).
    d = 1e-4
    for p_old in (0.1, 0.2, 0.5, 0.8):
        kl = [float(bernoulli_kl(p_old, p_old + k * d)) for k in (-1, 0, 1)]
        fisher = 1.0 / (p_old * (1.0 - p_old))
        assert abs((kl[0] - 2.0 * kl[1] + kl[2]) / d**2 - fisher) < 1e-4 * fisher


@app.function
def test_best_push_matches_a_grid_search():
    p = np.linspace(0.0, 1.0, 100_001)
    for h in (0.3, 0.5, 1.5, 3.0):
        assert abs(float(p[np.argmax(push_return(p, h))]) - best_push(h)) < 1e-4


@app.cell
def _():
    import marimo as mo
    from wigglystuff import ObservablePlot, TangleLatex

    # Role palette of interactive_math/curriculum.json: one color for each role, in every notebook.
    STATE = {"light": "#246bce", "dark": "#75a7ff"}
    UNCERTAINTY = {"light": "#b45b1b", "dark": "#ffad66"}
    DATA = {"light": "#147a68", "dark": "#5ed5bd"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    return DATA, MODEL, ObservablePlot, STATE, TangleLatex, UNCERTAINTY, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # PPO: the clipped objective

    Exercise 3 of the course trains PPO on the SO-100 arm: its end effector tracks a target.
    Each batch of simulated steps costs time, so PPO reuses one batch for many gradient epochs.
    The clip on the probability ratio keeps these epochs close to the policy that collected the batch.

    | Where this idea lives in the repository | File |
    |---|---|
    | Ratio and clipped surrogate in `compute_surrogate_loss`, lines 172 to 174 | [`reinforcement_learning/exercises/ex3_ppo.py`](../../reinforcement_learning/exercises/ex3_ppo.py) |
    | PPO digest: paper, Stable-Baselines3 and course code | [`third_party/_digests/ppo.md`](../../third_party/_digests/ppo.md) |
    | The paper's equations as reference functions | [`reinforcement_learning/rl/ppo_reference.py`](../../reinforcement_learning/rl/ppo_reference.py) |
    | Tests of the course code against the paper | [`reinforcement_learning/tests/test_ppo_paper.py`](../../reinforcement_learning/tests/test_ppo_paper.py) |
    | Where the advantage estimates come from | [`interactive_math/rl/07_gae.py`](07_gae.py) |

    Notation: $\pi_\theta$ is the policy during the update, and $\pi_{\theta_{old}}$ is the policy that collected the batch.
    $\hat A_t$ is the advantage estimate of sample $t$. $\epsilon$ is the clip range, `clip_ratio` in the course code.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. The ratio: how much more likely the action became

    The old policy $\pi_{\theta_{old}}$ collected the batch. Then the optimizer changes the parameters $\theta$.
    For each stored action $a_t$, the ratio compares the new probability with the old one:

    $$r_t = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{old}}(a_t \mid s_t)}.$$

    Before the first gradient step, $r_t = 1$ for every sample. Above 1, the new policy prefers $a_t$ more.
    The code subtracts log probabilities: `torch.exp(logp_batch - old_logp_batch)` in `compute_surrogate_loss`.
    Here the policy is a Gaussian over one action, like `GaussianActor` in `rl/networks.py`.
    The old policy is $\mathcal{N}(0, 1)$. Source: Schulman et al. (2017), Eq. (6) and section 3, page 3.

    Drag the colored numbers sideways. Click a number to type a value.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, STATE, TangleLatex, UNCERTAINTY, mo):
    ratio_widget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"r_t = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{old}}(a_t \mid s_t)}"
                r" = \frac{\mathcal{N}\big(\tangle{a};\ \note{nm}{\tangle{mu}},\ \note{ns}{\tangle{sd}}^2\big)}"
                r"{\mathcal{N}\big(\note{na}{\tangle{a}};\ 0,\ 1\big)}"
            ),
            parameters={
                "a": {"value": 1.5, "min_value": -3, "max_value": 3, "step": 0.1, "digits": 1, "color": DATA},
                "mu": {"value": 0.5, "min_value": -2, "max_value": 2, "step": 0.05, "digits": 2, "color": STATE},
                "sd": {"value": 1.0, "min_value": 0.3, "max_value": 1.4, "step": 0.05, "digits": 2, "color": UNCERTAINTY},
            },
            notes={
                "nm": "mean of the new policy",
                "ns": "spread of the new policy",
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
    ratio_now = float(ratio(_v["a"], _v["mu"], _v["sd"]))
    _heights = [{"a": _v["a"], "p": _p_old, "curve": "old policy"}, {"a": _v["a"], "p": _p_new, "curve": "new policy"}]
    density_plot = ObservablePlot(
        """
        Plot.plot({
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
        width=340,
        height=270,
    )
    _clamp = lambda _r: [float(min(max(_x, 1e-3), 1e3)) for _x in _r]
    _ratio_rows = [{"a": float(_x), "r": _y} for _x, _y in zip(_a, _clamp(ratio(_a, _v["mu"], _v["sd"])))]
    _ratio_before = [{"a": float(_x), "r": _y} for _x, _y in zip(_a, _clamp(ratio(_a, _v0["mu"], _v0["sd"])))]
    ratio_plot = ObservablePlot(
        """
        Plot.plot({
            x: { domain: [-4, 4], label: "action a" },
            y: { type: "log", domain: [0.05, 20], grid: true, label: "ratio r(a)" },
            marks: [
                Plot.ruleY([1], { stroke: "#444444" }),
                Plot.line(before, { x: "a", y: "r", stroke: "#888888", strokeDasharray: "4,4", clip: true }),
                Plot.line(rows, { x: "a", y: "r", stroke: "#246bce", strokeWidth: 2, clip: true }),
                Plot.dot(point, { x: "a", y: "r", fill: "#147a68", r: 5, clip: true }),
            ],
        })
        """,
        variables={"rows": _ratio_rows, "before": _ratio_before,
                   "point": [{"a": _v["a"], "r": min(max(ratio_now, 1e-3), 1e3)}]},
        width=340,
        height=270,
    )
    mo.vstack(
        [
            ratio_widget,
            mo.hstack([density_plot, ratio_plot], justify="start", gap=1),
            mo.md(
                rf"""
                $\pi_\theta(a_t) = {_p_new:.3f}$ and $\pi_{{\theta_{{old}}}}(a_t) = {_p_old:.3f}$,
                so $r_t = {_p_new:.3f} / {_p_old:.3f} = {ratio_now:.3f}$ and $\log r_t = {float(log_ratio(_v["a"], _v["mu"], _v["sd"])):.3f}$.
                Left: old policy (gray), new policy (blue) and the stored action $a_t$ (teal line).
                The ratio is the height of blue over gray at the teal line.
                Right: the ratio $r(a)$ of every action on a log scale; the teal dot is $r_t$.
                The dashed gray curves show the new policy before your last drag.
                """
            ),
        ],
        gap=0.6,
    )
    return (ratio_now,)


@app.cell(hide_code=True)
def _(mo, ratio_now, ratio_widget):
    _v = ratio_widget.values
    _m2 = ratio_second_moment(_v["mu"], _v["sd"])
    _share = 100.0 / _m2
    mo.md(rf"""
    **Analogy.** A survey asked the customers of an old shop. A new shop attracts other customers.
    You reweight each old answer by how much more common that customer is now.

    **Do.** Predict first, then drag to check:

    1. Set $\mu = 0$ and $\sigma = 1$. What is $r_t$ for every $a_t$?
    2. Keep $\mu = 0.5$ and $\sigma = 1$. Drag $a_t$ from 0 to 3. Does $r_t$ grow, shrink, or stay?
    3. Set $\mu = 0$ and shrink $\sigma$ to 0.5. Which actions get $r > 1$?

    **Observe.** Now $r_t = {ratio_now:.3f}$. The old policy's average of the ratio is
    $\mathbb{{E}}_{{old}}[r] = {ratio_mean_under_old(_v["mu"], _v["sd"]):.4f}$, whatever you drag.
    The ratio only moves weight between actions. Its spread grows fast: $\mathbb{{E}}_{{old}}[r^2] = {_m2:.3g}$.
    So $N$ old samples count like {_share:.1f} % of $N$ fresh samples from the new policy.
    The KL divergence from old to new is ${gaussian_kl(0.0, 1.0, _v["mu"], _v["sd"]):.4f}$: the number that `compute_kl_mean` averages.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. The clip: one sample, one advantage

    The advantage $\hat A_t$ says if action $a_t$ did better ($\hat A_t > 0$) or worse ($\hat A_t < 0$) than average.
    The plain surrogate $L^{CPI} = \mathbb{E}[r_t \hat A_t]$ rewards any growth of $r_t$ when $\hat A_t > 0$.
    PPO takes the minimum of this term and a clipped copy:

    $$L^{CLIP} = \mathbb{E}\big[\min\big(r_t \hat A_t,\ \operatorname{clip}(r_t, 1-\epsilon, 1+\epsilon)\,\hat A_t\big)\big].$$

    For $\hat A_t > 0$ the term stops growing at $r_t = 1 + \epsilon$. For $\hat A_t < 0$ it stops improving below $r_t = 1 - \epsilon$.
    A change that makes the term worse always counts in full.
    The course code computes this term in `compute_surrogate_loss`, with $\epsilon$ = `clip_ratio`.
    Source: Schulman et al. (2017), Eq. (7) and Figure 1, page 3.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, STATE, TangleLatex, mo):
    clip_widget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"L_t = \min\big(& \note{nr}{\tangle{r}} \cdot \note{nA}{\tangle{A}}, \\"
                r"& \operatorname{clip}\big(\tangle{r},\ 1 - \note{ne}{\tangle{eps}},\ 1 + \tangle{eps}\big) \cdot \tangle{A}\big)"
                r"\end{aligned}"
            ),
            parameters={
                "r": {"value": 1.3, "min_value": 0, "max_value": 2.5, "step": 0.01, "digits": 2, "color": STATE},
                "A": {"value": 1.0, "min_value": -2, "max_value": 2, "step": 0.1, "digits": 1, "color": DATA},
                "eps": {"value": 0.2, "min_value": 0, "max_value": 0.9, "step": 0.01, "digits": 2, "color": MODEL},
            },
            notes={
                "nr": "probability ratio from section 1",
                "nA": "advantage: better or worse than average",
                "ne": "clip range: the trusted change of $r$",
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
            color: { legend: true, domain: ["clipped term L_t", "plain term r·Â"], range: ["#246bce", "#d1495b"] },
            x: { domain: [0, 2.5], label: "ratio r" },
            y: { grid: true, label: "value of the term" },
            marks: [
                Plot.rect(band, { x1: "lo", x2: "hi", fill: "#6f5cbd", fillOpacity: 0.14 }),
                Plot.ruleY([0]),
                Plot.ruleX([1], { stroke: "#444444", strokeDasharray: "2,3" }),
                Plot.line(before, { x: "r", y: "v", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(rows.filter(d => d.curve === "clipped term L_t"), { x: "r", y: "v", stroke: "#246bce", strokeWidth: 5 }),
                Plot.line(rows.filter(d => d.curve === "plain term r·Â"), { x: "r", y: "v", stroke: "#d1495b", strokeWidth: 1.5 }),
                Plot.ruleX(gap, { x: "r", y1: "lo", y2: "hi", stroke: "#d1495b", strokeWidth: 3, strokeOpacity: 0.45 }),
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
                Blue: the clipped term $L_t(r)$. Red: the plain term $r \hat A$. Where only blue shows, the two agree.
                The purple band is $[1-\epsilon,\ 1+\epsilon] = [{1.0 - _v["eps"]:.2f},\ {1.0 + _v["eps"]:.2f}]$.
                The dashed gray curve is the blue curve before your last drag.
                """
            ),
        ],
        gap=0.6,
    )
    return plain_now, term_now


@app.cell(hide_code=True)
def _(clip_widget, mo, plain_now, term_now):
    _v = clip_widget.values
    _slope = float(clip_term_slope(_v["r"], _v["A"], _v["eps"]))
    _verdict = (
        "The clipped copy is the minimum, so this sample no longer moves the policy."
        if _slope == 0.0 and _v["A"] != 0.0
        else "The plain term is the minimum, so this sample still moves the policy."
    )
    mo.md(rf"""
    **Analogy.** A coach credits your progress only up to a fixed share per session. Every setback counts in full.

    **Do.** Predict first, then drag to check:

    1. Keep $\hat A > 0$ and drag $r$ to 1.5. Is the slope of the blue curve zero there?
    2. Flip the sign of $\hat A$. Which side of the band turns flat now?
    3. Set $\hat A > 0$ and $r = 0.6$. Does the clip stop the optimizer from raising $r$ again?

    **Observe.** The slope is $\partial L_t / \partial r = {_slope:.2f}$. {_verdict}
    The clip ignores ${plain_now - term_now:.3f}$ of the plain term here.
    The optimizer needs $\partial L_t/\partial\theta = (\partial L_t/\partial r)(\partial r/\partial\theta)$.
    A flat part gives zero, whatever $\theta$ does.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Many epochs on one batch: why the clip matters

    PPO runs many gradient epochs on one batch (Algorithm 1, page 5). This toy task has exact expectations, so no noise hides the effect.
    A robot pushes a box towards a wall. One parameter $\theta$ sets the push probability $p$ in both phases.
    In phase 1 a push earns reward 1 and starts phase 2. In phase 2 a push hits the wall and costs $h$.
    The true return is $J(p) = p - h\,p^2$. The factor $p^2$ is the chance to reach phase 2 times the chance to push there.

    The surrogate uses the advantages and the state visits of the old policy.
    It changes one factor $p$ at a time and keeps the other at $p_{old}$.
    So $L^{CPI}$ is a straight line: the tangent of $J$ at $p_{old}$. A straight line has no top inside $(0, 1)$.
    The clipped objective $L^{CLIP}$ stops rising after a short step. Its top lies close to $p_{old}$ when $\epsilon$ is small.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, STATE, TangleLatex, mo):
    epoch_widget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"J(p) &= p - \note{nh}{\tangle{h}} \cdot p^2, \qquad p_{old} = \note{np}{\tangle{p0}} \\"
                r"L^{CLIP}(p) &= \mathbb{E}_{old}\big[\min\big(r \hat A,\ \bar r\, \hat A\big)\big] \\"
                r"\bar r &= \operatorname{clip}\big(r,\ 1 - \note{ne}{\tangle{eps}},\ 1 + \tangle{eps}\big) \\"
                r"\theta &\leftarrow \theta + \alpha\, \nabla_\theta L^{CLIP} \quad \text{for } \note{nk}{\tangle{K}} \text{ epochs}"
                r"\end{aligned}"
            ),
            parameters={
                "h": {"value": 1.5, "min_value": 0.1, "max_value": 3, "step": 0.05, "digits": 2, "color": DATA},
                "p0": {"value": 0.2, "min_value": 0.05, "max_value": 0.95, "step": 0.01, "digits": 2, "color": STATE},
                "eps": {"value": 0.2, "min_value": 0.01, "max_value": 0.9, "step": 0.01, "digits": 2, "color": MODEL},
                "K": {"value": 30, "min_value": 1, "max_value": 100, "step": 1, "digits": 0, "color": MODEL},
            },
            notes={
                "nh": "cost of a push in phase 2",
                "np": "push probability of the old policy",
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
    _rows = []
    for _name, _curve in [("true change J(p) − J(p_old)", push_return(_p, _v["h"]) - _j0),
                          ("plain surrogate L^CPI", _plain), ("clipped surrogate L^CLIP", _clipped)]:
        _rows += [{"p": float(_x), "v": float(_y), "curve": _name} for _x, _y in zip(_p, _curve)]
    _before = [{"p": float(_x), "v": float(_y)} for _x, _y in zip(_p, push_surrogates(_p, _v0["p0"], _v0["h"], _v0["eps"])[1])]
    epoch_runs = push_epochs(_v["p0"], _v["h"], _v["eps"], _K, _s["step"])
    _runs0 = push_epochs(_v0["p0"], _v0["h"], _v0["eps"], int(round(_v0["K"])), _s["step"])
    _steps = []
    for _name, _key, _index in [("plain surrogate L^CPI", "plain", 0), ("clipped surrogate L^CLIP", "clipped", 1)]:
        _values = push_surrogates(epoch_runs[_key], _v["p0"], _v["h"], _v["eps"])[_index]
        _steps += [{"p": float(_x), "v": float(_y), "curve": _name} for _x, _y in zip(epoch_runs[_key], _values)]
    _best = best_push(_v["h"])
    _best_point = [{"p": _best, "v": float(push_return(_best, _v["h"])) - _j0}]
    curve_plot = ObservablePlot(
        """
        Plot.plot({
            color: { legend: true, domain: ["true change J(p) − J(p_old)", "plain surrogate L^CPI", "clipped surrogate L^CLIP"],
                     range: ["#222222", "#d1495b", "#246bce"] },
            x: { domain: [0, 1], label: "push probability p" },
            y: { grid: true, label: "change against p_old" },
            marks: [
                Plot.ruleY([0]),
                Plot.ruleX([p0], { stroke: "#444444", strokeDasharray: "2,3" }),
                Plot.line(before, { x: "p", y: "v", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(rows, { x: "p", y: "v", stroke: "curve", strokeWidth: 2 }),
                Plot.dot(steps, { x: "p", y: "v", fill: "curve", r: 2.5 }),
                Plot.dot(best, { x: "p", y: "v", stroke: "#147a68", strokeWidth: 2.5, r: 6 }),
            ],
        })
        """,
        variables={"rows": _rows, "before": _before, "steps": _steps, "best": _best_point, "p0": _v["p0"]},
        width=400,
        height=300,
    )
    _paths = []
    for _name, _key in [("plain surrogate L^CPI", "plain"), ("clipped surrogate L^CLIP", "clipped")]:
        _paths += [{"k": _k, "p": float(_x), "curve": _name} for _k, _x in enumerate(epoch_runs[_key])]
    path_plot = ObservablePlot(
        """
        Plot.plot({
            color: { domain: ["plain surrogate L^CPI", "clipped surrogate L^CLIP"], range: ["#d1495b", "#246bce"] },
            x: { label: "epoch k" },
            y: { domain: [0, 1], grid: true, label: "push probability p" },
            marks: [
                Plot.ruleY([best], { stroke: "#147a68", strokeWidth: 2, strokeDasharray: "2,3" }),
                Plot.line(before, { x: "k", y: "p", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(paths, { x: "k", y: "p", stroke: "curve", strokeWidth: 2 }),
            ],
        })
        """,
        variables={"paths": _paths, "best": _best,
                   "before": [{"k": _k, "p": float(_x)} for _k, _x in enumerate(_runs0["clipped"])]},
        width=300,
        height=300,
    )
    mo.vstack(
        [
            epoch_widget,
            mo.hstack([curve_plot, path_plot], justify="start", gap=1),
            mo.md(
                rf"""
                Left: true change $J(p) - J(p_{{old}})$ (black), plain surrogate $L^{{CPI}}$ (red), clipped surrogate $L^{{CLIP}}$ (blue).
                The small dots are the policies after each epoch. The teal ring marks the best push probability $p^* = {_best:.3f}$.
                Right: the push probability after each epoch. One epoch is one gradient step of size $\alpha = {_s["step"]:.1f}$ on $\theta = \log\frac{{p}}{{1-p}}$.
                The red run climbs $L^{{CPI}}$, the blue run climbs $L^{{CLIP}}$. The dashed gray curves show the blue results before your last drag.
                """
            ),
        ],
        gap=0.6,
    )
    return (epoch_runs,)


@app.cell(hide_code=True)
def _(epoch_runs, epoch_widget, mo):
    _v, _t = epoch_widget.values, paper_table1()
    _j0 = float(push_return(_v["p0"], _v["h"]))
    _p_plain, _p_clip, _best = float(epoch_runs["plain"][-1]), float(epoch_runs["clipped"][-1]), best_push(_v["h"])
    mo.md(rf"""
    **Analogy.** A map drawn at your old position is good nearby. Far away it shows a straight road where the real road bends.
    You walk to the edge of the area you trust. Then you draw a new map.

    **Do.** Predict first, then drag to check:

    1. Raise $K$ from 30 to 100. Which dots move further: red or blue?
    2. Raise $\epsilon$ step by step. When does the blue run pass the best $p^*$?
    3. Drag $p_{{old}}$ close to the best $p^*$. What do both runs do?

    **Observe.** The red line has the slope $J'(p_{{old}}) = {push_slopes(_v["p0"], _v["p0"], _v["h"], _v["eps"])[0]:.3f}$ everywhere.
    After {int(round(_v["K"]))} epochs the plain run sits at $p = {_p_plain:.3f}$.
    Its true change is ${float(push_return(_p_plain, _v["h"])) - _j0:+.4f}$ at a KL divergence of ${float(bernoulli_kl(_v["p0"], _p_plain)):.4f}$.
    The clipped run sits at $p = {_p_clip:.3f}$.
    Its true change is ${float(push_return(_p_clip, _v["h"])) - _j0:+.4f}$ at a KL divergence of ${float(bernoulli_kl(_v["p0"], _p_clip)):.4f}$.
    The best $p^*$ would give ${float(push_return(_best, _v["h"])) - _j0:+.4f}$.
    PPO then collects a new batch with the new policy and repeats.
    In the paper's benchmark, no clipping scored ${_t["no_clip"]:.2f}$ and clipping with $\epsilon = {_t["eps"]:.1f}$ scored ${_t["clip"]:.2f}$ (Table 1, page 6).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: the ratio reweights old samples": mo.md(r"""
            Write the average under the old policy as an integral and insert the ratio:

            $$\mathbb{E}_{old}[r\,f] = \int \pi_{\theta_{old}}(a)\,\frac{\pi_\theta(a)}{\pi_{\theta_{old}}(a)}\,f(a)\,da
              = \int \pi_\theta(a)\,f(a)\,da = \mathbb{E}_{new}[f].$$

            With $f = 1$ this gives $\mathbb{E}_{old}[r] = 1$. With $f = \hat A$ it gives $L^{CPI} = \mathbb{E}_{new}[\hat A]$ in one state.
            This is importance sampling: Sutton and Barto (2018), section 5.5.
            `test_ratio_averages_to_one_under_the_old_policy` checks the first result with a grid integral.
            `test_importance_weights_turn_old_averages_into_new_ones` checks the second with a seeded Monte Carlo run.
            """),
            "Derivation: how much of the batch still counts": mo.md(r"""
            Kish's effective sample size of weights $w_i$ is $n_{\text{eff}} = (\sum_i w_i)^2 / \sum_i w_i^2$.
            For many samples it tends to $N / \mathbb{E}_{old}[r^2]$, because $\mathbb{E}_{old}[r] = 1$.
            For two Gaussians, complete the square in the exponent of $\pi_\theta^2 / \pi_{\theta_{old}}$:

            $$\mathbb{E}_{old}[r^2] = \frac{\sigma_{old}^2}{\sigma\sqrt{2\sigma_{old}^2 - \sigma^2}}
              \exp\!\Big(\frac{(\mu - \mu_{old})^2}{2\sigma_{old}^2 - \sigma^2}\Big), \qquad \sigma^2 < 2\sigma_{old}^2.$$

            For $\sigma^2 \ge 2\sigma_{old}^2$ the integral diverges. With $\sigma = \sigma_{old}$ it is $\exp\big((\mu - \mu_{old})^2/\sigma^2\big)$.
            So a shift of one standard deviation divides the useful batch by $e$.
            The same algebra gives the KL divergence of `compute_kl_mean`:
            $\mathrm{KL} = \log\frac{\sigma}{\sigma_{old}} + \frac{\sigma_{old}^2 + (\mu_{old} - \mu)^2}{2\sigma^2} - \frac{1}{2}$.
            Tests: `test_second_moment_matches_a_grid_integral`, `test_kish_size_matches_the_second_moment`, `test_gaussian_kl_matches_a_grid_integral`.
            """),
            "Derivation: the slope of one clipped term": mo.md(r"""
            Take $\hat A > 0$. For $r \le 1 + \epsilon$ the plain term is the smaller one or equal, so $L_t = r\hat A$ with slope $\hat A$.
            For $r > 1 + \epsilon$ the clipped copy $(1+\epsilon)\hat A$ is smaller and constant, so the slope is 0.
            For $\hat A < 0$ the roles swap: $L_t = (1-\epsilon)\hat A$ is flat for $r < 1 - \epsilon$.
            Near $r = 1$ the clip does nothing, so $L^{CLIP}$ and $L^{CPI}$ agree in value and slope (paper, page 3).
            In every case $L_t \le r\hat A$, so the clipped objective is a pessimistic bound.
            Tests: `test_clip_term_slope_matches_finite_differences`, `test_clip_and_plain_agree_to_first_order_at_ratio_one`,
            `test_clip_term_is_a_lower_bound_of_the_plain_term`.
            """),
            "Derivation: the plain surrogate of the push task is a tangent": mo.md(r"""
            The old policy pushes with probability $p_{old}$. Its values are
            $V(s_2) = -h\,p_{old}$, $Q(s_1, \text{push}) = 1 + V(s_2)$ and $V(s_1) = p_{old}\,Q(s_1, \text{push})$.
            Each advantage is $A = Q - V$. The old policy reaches phase 2 with probability $p_{old}$.
            Sum the four old (state, action) pairs with weight $\rho_{old}(s)\,\pi_{old}(a \mid s)$ and ratio $r$:

            $$L^{CPI}(p) = (1 - h\,p_{old})(p - p_{old}) - h\,p_{old}\,(p - p_{old}) = (1 - 2h\,p_{old})(p - p_{old}).$$

            The slope $1 - 2h\,p_{old}$ equals $J'(p_{old})$. So $L^{CPI}$ is the tangent of $J$, and the gap is $-h\,(p - p_{old})^2$.
            Each term of $L^{CLIP}$ is concave in $r$, and each $r$ is linear in $p$. So $L^{CLIP}$ is concave in $p$.
            Small gradient steps climb to its top. From $J'(p) = 1 - 2hp = 0$, the best push probability is $p^* = 1/(2h)$, at most 1.
            Both phases use one Bernoulli policy, so the mean KL divergence is one Bernoulli KL.
            Near $p_{old}$ it grows like $(p - p_{old})^2 / \big(2p_{old}(1 - p_{old})\big)$.
            Tests: `test_push_return_matches_an_enumeration_of_episodes`, `test_plain_surrogate_is_the_tangent_of_the_true_return`,
            `test_epochs_on_the_clipped_objective_reach_its_top`, `test_best_push_matches_a_grid_search`,
            `test_bernoulli_kl_curvature_is_the_fisher_information`.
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
            Then read section 3 and Figure 1 of the PPO paper, page 3.
            `test_figure1_where_the_gradient_vanishes` in `reinforcement_learning/tests/test_ppo_paper.py` checks the same four cases with autograd.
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
