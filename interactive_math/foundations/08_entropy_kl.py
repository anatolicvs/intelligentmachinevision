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
def normalize(weights):
    """Probabilities p_i = w_i / sum_j w_j of non-negative weights with a positive sum."""
    w = np.asarray(weights, dtype=float)
    return w / w.sum()


@app.function
def entropy(p, base=2.0):
    """H(p) = -sum_i p_i log p_i with the rule 0 log 0 = 0. Base 2 gives bits, base e gives nats."""
    p = np.asarray(p, dtype=float)
    p = p[p > 0]
    return float(np.sum(p * np.log(1.0 / p)) / math.log(base))


@app.function
def cross_entropy(p, q, base=2.0):
    """H(p, q) = -sum_i p_i log q_i: the average surprise when you expect q and p is true."""
    p, q = np.asarray(p, dtype=float), np.asarray(q, dtype=float)
    seen = p > 0
    if np.any(q[seen] <= 0):
        return math.inf
    return float(np.sum(p[seen] * np.log(1.0 / q[seen])) / math.log(base))


@app.function
def kl_divergence(p, q, base=math.e):
    """D_KL(p || q) = sum_i p_i log(p_i / q_i). Terms with p_i = 0 count 0; q_i = 0 < p_i gives infinity."""
    p, q = np.asarray(p, dtype=float), np.asarray(q, dtype=float)
    seen = p > 0
    if np.any(q[seen] <= 0):
        return math.inf
    return float(np.sum(p[seen] * np.log(p[seen] / q[seen])) / math.log(base))


@app.function
def surprise_bars(p, names):
    """One bar per outcome with p_i > 0: width p_i, height -log2 p_i. The bar areas add up to H(p) in bits."""
    bars, left = [], 0.0
    for name, pi in zip(names, np.asarray(p, dtype=float)):
        if pi > 0:
            bars.append({"name": name, "x1": left, "x2": left + float(pi), "s": float(-math.log2(pi))})
        left += float(pi)
    return bars


@app.function
def huffman_lengths(p):
    """Code word lengths of a Huffman code for p: the yes/no questions that find each outcome.

    Merge the two least likely groups until one group is left. Each merge adds one question to every member.
    Cover and Thomas, Elements of Information Theory, section 5.6.
    """
    groups = [(float(pi), [i]) for i, pi in enumerate(p) if pi > 0]
    lengths = np.zeros(len(p), dtype=int)
    while len(groups) > 1:
        groups.sort(key=lambda group: group[0])
        (pa, a), (pb, b) = groups[0], groups[1]
        for i in a + b:
            lengths[i] += 1
        groups = groups[2:] + [(pa + pb, a + b)]
    return lengths


@app.function
def expected_questions(p):
    """Average number of yes/no questions of the Huffman tree: L = sum_i p_i l_i. Shannon: H <= L < H + 1."""
    p = np.asarray(p, dtype=float)
    return float(np.dot(p, huffman_lengths(p)))


@app.function
def gaussian_pdf(x, mu, sigma):
    """Density of N(mu, sigma^2) at x (x can be an array)."""
    x = np.asarray(x, dtype=float)
    return np.exp(-0.5 * ((x - mu) / sigma) ** 2) / (sigma * math.sqrt(2.0 * math.pi))


@app.function
def gaussian_logpdf(x, mu, sigma):
    """Log-density of N(mu, sigma^2) at x. It never underflows, unlike log(gaussian_pdf)."""
    x = np.asarray(x, dtype=float)
    return -0.5 * ((x - mu) / sigma) ** 2 - math.log(sigma * math.sqrt(2.0 * math.pi))


@app.function
def kl_gauss(mu1, s1, mu2, s2):
    """D_KL(N(mu1, s1^2) || N(mu2, s2^2)) in nats.

    log(s2/s1) + (s1^2 + (mu1 - mu2)^2) / (2 s2^2) - 1/2. Bishop, PRML, exercise 1.30.
    The same formula as compute_kl_mean in reinforcement_learning/exercises/ex3_ppo.py, for one action dimension.
    """
    return math.log(s2 / s1) + (s1 ** 2 + (mu1 - mu2) ** 2) / (2.0 * s2 ** 2) - 0.5


@app.function
def entropy_gauss(sigma):
    """Differential entropy h of N(mu, sigma^2) in nats: 1/2 ln(2 pi e sigma^2). Cover and Thomas, example 8.1.2.

    It is not a count of yes/no questions, and it is negative for sigma < sigma_of_zero_entropy().
    """
    return 0.5 * math.log(2.0 * math.pi * math.e * sigma ** 2)


@app.function
def sigma_of_zero_entropy():
    """The spread sigma = 1 / sqrt(2 pi e) at which the differential entropy of N(mu, sigma^2) is 0 nats."""
    return 1.0 / math.sqrt(2.0 * math.pi * math.e)


@app.function
def cross_entropy_gauss(mu1, s1, mu2, s2):
    """H(N1, N2) = -E_{x ~ N1}[log N2(x)] = 1/2 log(2 pi s2^2) + (s1^2 + (mu1 - mu2)^2) / (2 s2^2), in nats.

    It equals entropy_gauss(s1) + kl_gauss(mu1, s1, mu2, s2).
    """
    return 0.5 * math.log(2.0 * math.pi * s2 ** 2) + (s1 ** 2 + (mu1 - mu2) ** 2) / (2.0 * s2 ** 2)


@app.function
def kl_on_grid(mu1, s1, mu2, s2, cells=4001):
    """A Riemann sum of the KL integral on a fine grid over N1, in nats: sum_i p_i ln(p_i / q_i).

    p_i = N1(x_i) dx and q_i = N2(x_i) dx. The dx cancels inside the log, so ln(p_i / q_i) is a difference
    of log-densities. The q_i need not add up to 1 on this grid: they are not a distribution on the cells.
    The grid spans 12 standard deviations of N1 on each side.
    """
    x = np.linspace(mu1 - 12.0 * s1, mu1 + 12.0 * s1, cells)
    log_p, log_q = gaussian_logpdf(x, mu1, s1), gaussian_logpdf(x, mu2, s2)
    p_i = np.exp(log_p) * (x[1] - x[0])
    return float(np.sum(p_i * (log_p - log_q)))


@app.function
def kl_from_samples(mu1, s1, mu2, s2, n, seed):
    """Monte Carlo estimate of D_KL(N1 || N2) and its standard error, in nats.

    The estimate is the mean of ln(p(x)/q(x)) over n seeded samples x ~ N1. The standard error is std / sqrt(n).
    """
    x = np.random.default_rng(seed).normal(mu1, s1, n)
    terms = gaussian_logpdf(x, mu1, s1) - gaussian_logpdf(x, mu2, s2)
    return float(np.mean(terms)), float(np.std(terms) / math.sqrt(n))


@app.function
def kl_sb3_from_samples(mu1, s1, mu2, s2, n, seed):
    """The Stable-Baselines3 estimate of D_KL(N1 || N2): the mean of (r - 1) - ln r, r = q(x)/p(x), x ~ N1.

    Estimator k3 of J. Schulman, "Approximating KL Divergence" (2020), http://joschu.net/blog/kl-approx.html.
    SB3 2.9.0 uses it in stable_baselines3/ppo/ppo.py:257-263; reinforcement_learning/rl/ppo_reference.py,
    sb3_approx_kl, copies it. Each term is >= 0 and E[r] = 1.
    """
    x = np.random.default_rng(seed).normal(mu1, s1, n)
    log_r = gaussian_logpdf(x, mu2, s2) - gaussian_logpdf(x, mu1, s1)
    return float(np.mean(np.expm1(log_r) - log_r))


@app.function
def ppo_course_kl_brake(target_kl=0.01, factor=2.0):
    """KL at which the course PPO cuts its learning rate.

    target_kl = 0.01 is the value of reinforcement_learning/exercises/ex3_ppo_config.py, and
    reinforcement_learning/scripts/train_ppo.py passes it to PPOAgent. PPOAgent's own default is target_kl = 0.05
    (exercises/ex3_ppo.py:41), which would give a brake of 0.1.
    adjust_learning_rate in exercises/ex3_ppo.py:142-147 acts when the KL passes factor * target_kl.
    """
    return factor * target_kl


@app.function
def expert_params():
    """Mean and standard deviation of the expert's action distribution p = N(mu*, sigma*^2)."""
    return 1.0, 0.4


@app.function
def expert_actions(n, seed=1433, n_max=400):
    """The first n of n_max seeded expert actions from p. The first n stay the same when n grows.

    With seed 1433 the first 20 actions have the mean 1.10 and the spread 0.30, clearly off the expert's 1.0 and 0.4.
    So the drag tasks of section 3 can show the difference. All 400 actions give back 1.00 and 0.40 on the sliders.
    test_slider_minimum_is_the_fit_not_the_expert checks both facts.
    """
    mu_star, sigma_star = expert_params()
    return np.random.default_rng(seed).normal(mu_star, sigma_star, n_max)[:n]


@app.function
def model_sliders():
    """Slider settings of the section 3 formula: start value, range, step. The widget and the tests use them."""
    return {
        "mu": {"value": 0.0, "min_value": -1, "max_value": 3, "step": 0.05, "digits": 2},
        "sigma": {"value": 1.0, "min_value": 0.1, "max_value": 2, "step": 0.05, "digits": 2},
        "n": {"value": 20, "min_value": 5, "max_value": 400, "step": 5, "digits": 0, "pixels_per_step": 4},
    }


@app.function
def average_nll(x, mu, sigma):
    """Average negative log-likelihood -1/n sum_i log N(x_i; mu, sigma^2) in nats: the cross-entropy H(p_hat, q)."""
    return float(-np.mean(gaussian_logpdf(x, mu, sigma)))


@app.function
def gaussian_ml_fit(x):
    """Maximum-likelihood Gaussian for samples x: the sample mean and the 1/n standard deviation."""
    x = np.asarray(x, dtype=float)
    mu = float(np.mean(x))
    return mu, float(math.sqrt(np.mean((x - mu) ** 2)))


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("What does the entropy H(p) measure, and when is it largest?",
         "The average surprise -log p of the outcomes. In bits it is the floor for the average number of "
         "yes/no questions. Equal probabilities give the maximum, log m for m outcomes. "
         f"1 bit = ln 2 nats, about {math.log(2.0):.3f} nats."),
        ("Write $D_{\\mathrm{KL}}$(p || q). When is it zero?",
         "$D_{\\mathrm{KL}}$(p || q) = sum p log(p/q) = H(p, q) - H(p). It is never negative, and it is zero only for q = p. "
         "The order of p and q matters."),
        ("Give $D_{\\mathrm{KL}}$(N(mu1, ${s_{1}}^{2}$) || N(mu2, ${s_{2}}^{2}$)).",
         "ln(s2/s1) + (${s_{1}}^{2}$ + (mu1 - mu2)${}^{2}$) / (2 ${s_{2}}^{2}$) - 1/2 nats. "
         "PPO's compute_kl_mean sums it over the action dimensions."),
        ("Why is maximum likelihood the same as minimum cross-entropy?",
         "The average NLL -1/n sum ln q($x_{i}$) equals H($p_{\\mathrm{hat}}$, q). For large n it tends to h(p) + $D_{\\mathrm{KL}}$(p || q). "
         "The differential entropy h(p) does not depend on q."),
        ("SB3's PPO estimates its KL from samples. From which policy do the samples come?",
         "From the old policy, so SB3 estimates $D_{\\mathrm{KL}}$($\\pi_{\\mathrm{old}}$ || $\\pi_{\\mathrm{new}}$). "
         "It averages (r - 1) - ln r with r = $\\pi_{\\mathrm{new}}$ / $\\pi_{\\mathrm{old}}$. The course PPO uses the closed form instead."),
        ("Can the entropy of a Gaussian policy be negative?",
         "Yes. Its differential entropy h = 1/2 ln(2 pi e $\\sigma^{2}$) nats is negative for "
         f"sigma < {sigma_of_zero_entropy():.3f}. It counts no yes/no questions. The KL keeps its meaning."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Logarithm turns products into sums",
         r"For all positive $a$ and $b$, $\log(a b) = \log a + \log b$."),
        ("T2", "Expectation: probability-weighted average",
         r"The expected value of $f$ under $p$ is $E_p[f] = \sum_i p_i\, f(x_i)$, the sum over all outcomes $i$."),
        ("T3", "Logarithm is concave",
         "The natural logarithm is concave: its graph never rises above any of its tangent lines."),
        ("T4", "Probabilities add up to 1",
         "Every probability distribution gives each outcome a probability of at least 0, and these add up to 1."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("S", "Surprise: minus log probability", ["T1"]),
        ("H", "Entropy: the average surprise", ["S", "T2"]),
        ("K", "KL: extra surprise, never negative", ["H", "T3", "T4"]),
        ("M", "Max likelihood equals min cross-entropy", ["K", "T1"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "What is log2(4 · 8)?",
         "5", ["6", "12"],
         r"$\log_2(4 \cdot 8) = \log_2 4 + \log_2 8 = 2 + 3 = 5$ (T1). The answer 6 multiplies the two logs. "
         "If this was new, read the section 'Inverse Functions and Logarithms' "
         "of Stewart, *Calculus: Early Transcendentals*."),
        ("footing", "An action pays 2, 4 or 8, with the probabilities 0.5, 0.25 and 0.25. What is the expected payoff?",
         "4", ["4.67", "8", "2"],
         r"The expected value weights each payoff by its probability (T2): $0.5 \cdot 2 + 0.25 \cdot 4 + 0.25 \cdot 8 = 4$. "
         "The answer 4.67 is the plain mean: it treats the three payoffs as equally likely. "
         "If this was new, read Bishop, *Pattern Recognition and Machine Learning*, section 1.2.2."),
        ("footing", "A policy is N(1, $0.4^{2}$). What is its variance?",
         "0.16", ["0.40", "0.80", "1.00"],
         r"The second number of $\mathcal{N}(\mu, \sigma^2)$ is the variance: $0.4^2 = 0.16$. "
         r"The answer 0.40 is the standard deviation $\sigma$. "
         "If this was new, read [Gaussians](05_gaussians.py), section 1."),
        (1, "Four actions are equally likely. What is the entropy H?",
         "2 bits", ["4 bits", "1 bit", "0.25 bits"],
         r"$H = -4 \cdot 0.25 \log_2 0.25 = 2$ bits $= \log_2 4$, the maximum for four outcomes. "
         "The answer 4 bits counts the outcomes. Two yes/no questions find one of four."),
        (1, "Weights 6, 3, 2 and 0. The push weight goes from 0 to 0.01, and its bar grows tall. How much does H grow?",
         "By about 0.01 bits", ["By about 10 bits", "By about 2 bits"],
         r"The new bar is about 10 bits tall, but only 0.0009 wide. Its area adds almost nothing. "
         r"$H$ grows from 1.435 to 1.445 bits. The answer 10 bits reads the bar height, not its area."),
        (2, "Both spreads are 0.5. How far can μ2 move from μ1 before the KL passes the PPO brake of 0.02 nats?",
         "0.10", ["0.14", "0.07", "0.02"],
         r"With equal spreads the KL keeps only $(\mu_1 - \mu_2)^2 / (2\sigma^2)$. "
         r"$(\mu_1 - \mu_2)^2 / 0.5 = 0.02$ gives $|\mu_1 - \mu_2| = 0.1$. "
         r"The answer 0.14 drops the $2\sigma^2$. The answer 0.07 drops only the 2."),
        (2, "Old policy N1: σ1 = 3. New policy N2: σ2 = 0.1. The means are 0 and 0.5. Which KL is larger?",
         "D_KL(N1 || N2)", ["D_KL(N2 || N1)", "Both are equal"],
         r"$D_{KL}(\mathcal{N}_1 \Vert \mathcal{N}_2)$ averages over the wide $\mathcal{N}_1$. "
         r"There the narrow $\mathcal{N}_2$ has almost no mass, so $\ln(p/q)$ is huge. "
         "Here it is 459 nats against 2.9 nats. The two orders agree only for equal spreads."),
        (3, "You fit q = N(μ, $\\sigma^{2}$) to the 20 expert actions by the lowest NLL. Where does μ land?",
         "At 1.10, the sample mean", ["At 1.00, the expert mean", "At 1.12, the sample median"],
         r"The NLL sees only the data, so its minimum is the sample mean $\hat\mu$ (last derivation). "
         "The expert mean 1.00 is the limit for endless data, not the best fit to 20 actions."),
        (3, "On its 20 training actions, the fit has an NLL below the expert's h(p). What does that mean?",
         "It describes the samples, not the expert",
         ["It describes the expert better than p does", "Its KL to the expert is negative"],
         r"On endless data $H(p, q) = h(p) + D_{KL}(p \Vert q) \ge h(p)$, and the KL is never negative. "
         r"These 20 actions lie closer together than the expert's: $\hat\sigma = 0.30 < 0.4$. "
         "The fit describes them, not the expert."),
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
def test_entropy_textbook_values():
    # Cover and Thomas, example 2.1.1: a fair coin has 1 bit, and a sure outcome has 0 bits.
    # Theorem 2.6.4: m equal outcomes give the maximum, log2 m bits.
    assert abs(entropy([0.5, 0.5]) - 1.0) < 1e-12
    assert abs(entropy(np.full(4, 0.25)) - 2.0) < 1e-12
    assert abs(entropy(np.full(8, 0.125)) - 3.0) < 1e-12
    assert entropy([1.0, 0.0, 0.0, 0.0]) == 0.0
    p = normalize([6.0, 3.0, 2.0, 1.0])
    assert abs(entropy(p, math.e) - entropy(p, 2.0) * math.log(2.0)) < 1e-12  # 1 bit = ln 2 nats


@app.function
def test_bar_areas_add_up_to_the_entropy():
    for w in ([6.0, 3.0, 2.0, 1.0], [1.0, 1.0, 1.0, 1.0], [10.0, 0.0, 0.5, 0.0], [0.5, 10.0, 10.0, 10.0]):
        p = normalize(w)
        bars = surprise_bars(p, ["top", "side", "pinch", "push"])
        area = sum((bar["x2"] - bar["x1"]) * bar["s"] for bar in bars)
        assert abs(area - entropy(p)) < 1e-12
        assert abs(bars[-1]["x2"] - 1.0) < 1e-12


@app.function
def test_huffman_questions_bound_the_entropy():
    # Source coding theorem (Cover and Thomas, theorems 5.4.1 and 5.8.1): H <= L < H + 1 for the Huffman code,
    # and L = H when every p_i is a power of 1/2. Huffman uses no logarithm, so this check is independent.
    # The bound holds for every p, so the random p cannot make a correct code fail: false-failure probability 0.
    dyadic = [0.5, 0.25, 0.125, 0.125]
    assert list(huffman_lengths(dyadic)) == [1, 2, 3, 3]
    assert abs(expected_questions(dyadic) - entropy(dyadic)) < 1e-12
    rng = np.random.default_rng(0)
    for m in range(2, 9):
        for _ in range(50):
            p = rng.dirichlet(np.ones(m))
            h, length = entropy(p), expected_questions(p)
            assert h - 1e-12 <= length < h + 1.0


@app.function
def test_huffman_is_the_best_question_tree():
    # Cover and Thomas, example 5.6.1: p = (0.25, 0.25, 0.2, 0.15, 0.15) gives the lengths (2, 2, 2, 3, 3)
    # and L = 2.3 bits. The Shannon code ceil(-log2 p) needs 2.5 bits, so this value catches a non-optimal code.
    textbook = [0.25, 0.25, 0.2, 0.15, 0.15]
    assert sorted(huffman_lengths(textbook)) == [2, 2, 2, 3, 3]
    assert abs(expected_questions(textbook) - 2.3) < 1e-12
    # Exhaustive search: a question tree with depths l_i exists if and only if sum_i 2^-l_i <= 1
    # (Kraft inequality, theorem 5.2.1). Depths 1 ... m cover every optimal tree of m outcomes.
    # The search is exact for every p, so the random p cannot make a correct code fail: false-failure probability 0.
    rng = np.random.default_rng(2)
    for m in range(2, 6):
        depths = np.stack(np.meshgrid(*[np.arange(1, m + 1)] * m, indexing="ij"), axis=-1).reshape(-1, m)
        trees = depths[np.sum(2.0 ** -depths, axis=1) <= 1.0 + 1e-12]
        cases = [rng.dirichlet(np.ones(m)) for _ in range(100)]
        if m == 4:
            cases.append(normalize([6.0, 3.0, 2.0, 1.0]))  # the start weights of section 1
        for p in cases:
            assert abs(expected_questions(p) - float(np.min(trees @ p))) < 1e-12


@app.function
def test_entropy_is_at_most_log_m():
    # H(p) <= log2 m and D_KL(p || u) = log2 m - H(p) hold for every p: false-failure probability 0.
    rng = np.random.default_rng(1)
    for m in (2, 3, 4, 7):
        u = np.full(m, 1.0 / m)
        assert abs(entropy(u) - math.log2(m)) < 1e-12
        for _ in range(200):
            p = rng.dirichlet(np.full(m, 0.5))
            assert entropy(p) <= math.log2(m) + 1e-12
            assert abs(kl_divergence(p, u, 2.0) - (math.log2(m) - entropy(p))) < 1e-9


@app.function
def test_cross_entropy_is_smallest_at_q_equal_p():
    # Gibbs' inequality by brute force: every q on a grid of step 0.01 in the simplex of three outcomes.
    p = np.array([0.5, 0.3, 0.2])
    best, best_q = math.inf, None
    for a in range(1, 99):
        for b in range(1, 100 - a):
            q = np.array([a, b, 100 - a - b]) / 100.0
            assert kl_divergence(p, q) >= 0.0
            h = cross_entropy(p, q)
            if h < best:
                best, best_q = h, q
    assert np.allclose(best_q, p)
    assert abs(best - entropy(p)) < 1e-12


@app.function
def test_categorical_fit_is_the_histogram():
    # Ten logged actions: the average NLL equals the cross-entropy of the histogram,
    # and a brute-force search over q finds the largest likelihood at the histogram.
    actions = np.array([0, 0, 0, 0, 0, 1, 1, 1, 2, 2])
    histogram = np.bincount(actions, minlength=3) / len(actions)
    for q in ([0.2, 0.3, 0.5], [0.5, 0.3, 0.2], [1 / 3, 1 / 3, 1 / 3]):
        nll_bits = -np.mean(np.log2(np.asarray(q)[actions]))
        assert abs(nll_bits - cross_entropy(histogram, q)) < 1e-12
    grid = [(a / 100, b / 100, (100 - a - b) / 100) for a in range(1, 99) for b in range(1, 100 - a)]
    best = max(grid, key=lambda q: float(np.sum(np.log(np.asarray(q)[actions]))))
    assert np.allclose(best, histogram)


@app.function
def test_gaussian_kl_matches_the_grid_integral():
    # Trapezoid integral of p log(p/q) on a wide, fine grid, with the log-densities written out here.
    x = np.linspace(-40.0, 40.0, 800_001)
    for mu1, s1, mu2, s2 in [(0.0, 0.6, 0.5, 0.4), (0.0, 0.5, 0.5, 1.0), (1.0, 2.0, -1.0, 0.7), (0.0, 0.5, 0.1, 0.5)]:
        log_p = -0.5 * ((x - mu1) / s1) ** 2 - np.log(s1 * np.sqrt(2.0 * np.pi))
        log_q = -0.5 * ((x - mu2) / s2) ** 2 - np.log(s2 * np.sqrt(2.0 * np.pi))
        integral = np.trapezoid(np.exp(log_p) * (log_p - log_q), x)
        assert abs(np.trapezoid(gaussian_pdf(x, mu1, s1), x) - 1.0) < 1e-9
        assert abs(integral - kl_gauss(mu1, s1, mu2, s2)) < 1e-8
        assert abs(kl_on_grid(mu1, s1, mu2, s2) - kl_gauss(mu1, s1, mu2, s2)) < 1e-8


@app.function
def test_gaussian_kl_matches_monte_carlo():
    # The mean of ln(p/q) over n samples of N1 has a standard error se. A bound of 5 se fails a correct
    # formula with a probability below 1e-6 per case (normal tail). The seeds make the runs repeatable.
    # The last case is the page itself: 10,000 samples with seed 1 at the start values of section 2.
    for mu1, s1, mu2, s2, n, seed in [(0.0, 0.6, 0.5, 0.4, 400_000, 5), (1.0, 2.0, -1.0, 0.7, 400_000, 5),
                                      (0.0, 0.6, 0.5, 0.4, 10_000, 1)]:
        x = np.random.default_rng(seed).normal(mu1, s1, n)
        terms = (-0.5 * ((x - mu1) / s1) ** 2 - math.log(s1)) - (-0.5 * ((x - mu2) / s2) ** 2 - math.log(s2))
        se = terms.std() / math.sqrt(len(x))
        assert abs(terms.mean() - kl_gauss(mu1, s1, mu2, s2)) < 5.0 * se
        estimate, standard_error = kl_from_samples(mu1, s1, mu2, s2, n, seed=seed)
        assert abs(estimate - terms.mean()) < 1e-9 and abs(standard_error - se) < 1e-9


@app.function
def test_kl_orders_agree_only_for_equal_spreads():
    # With u = (s2 / s1)^2 and a = (mu1 - mu2)^2 / (2 s1^2), D_KL(N1 || N2) - D_KL(N2 || N1) = ln u + (1/2 + a) / u - u/2 - a.
    # Its derivative in u is -((u - 1)^2 + 2a) / (2 u^2), so it is strictly decreasing and 0 only at u = 1.
    # Slider values, including the closest pair 2.95 and 3. A deterministic check: false-failure probability 0.
    for gap in (0.0, 0.1, 3.0, 6.0):
        for s1 in (0.1, 0.15, 0.5, 2.95, 3.0):
            for s2 in (0.1, 0.15, 0.5, 2.95, 3.0):
                difference = abs(kl_gauss(0.0, s1, gap, s2) - kl_gauss(gap, s2, 0.0, s1))
                assert difference < 1e-12 if s1 == s2 else difference > 1e-9


@app.function
def test_sb3_estimate_has_the_same_mean():
    # A small policy change with s2 < sqrt(2) s1, so r has a finite variance. 400,000 samples and a bound
    # of 5 standard errors: a false failure has a probability below 1e-6.
    mu1, s1, mu2, s2 = 0.0, 0.5, 0.1, 0.45
    x = np.random.default_rng(6).normal(mu1, s1, 400_000)
    log_r = (-0.5 * ((x - mu2) / s2) ** 2 - math.log(s2)) - (-0.5 * ((x - mu1) / s1) ** 2 - math.log(s1))
    terms = np.expm1(log_r) - log_r
    assert np.all(terms >= 0.0)
    se = terms.std() / math.sqrt(len(x))
    assert abs(terms.mean() - kl_gauss(mu1, s1, mu2, s2)) < 5.0 * se
    assert abs(kl_sb3_from_samples(mu1, s1, mu2, s2, 400_000, seed=6) - terms.mean()) < 1e-9


@app.function
def test_gaussian_entropy_and_cross_entropy_match_grid_integrals():
    x = np.linspace(-30.0, 30.0, 600_001)
    mu1, s1, mu2, s2 = 1.0, 0.4, 0.3, 0.9
    log_p = -0.5 * ((x - mu1) / s1) ** 2 - np.log(s1 * np.sqrt(2.0 * np.pi))
    log_q = -0.5 * ((x - mu2) / s2) ** 2 - np.log(s2 * np.sqrt(2.0 * np.pi))
    p = np.exp(log_p)
    assert abs(-np.trapezoid(p * log_p, x) - entropy_gauss(s1)) < 1e-8
    assert abs(-np.trapezoid(p * log_q, x) - cross_entropy_gauss(mu1, s1, mu2, s2)) < 1e-8
    assert abs(cross_entropy_gauss(mu1, s1, mu2, s2) - entropy_gauss(s1) - kl_gauss(mu1, s1, mu2, s2)) < 1e-12


@app.function
def test_differential_entropy_is_no_count_of_questions():
    # The grid integral -int p ln p is negative for sigma < 1/sqrt(2 pi e) (Cover and Thomas, example 8.1.2).
    s0 = sigma_of_zero_entropy()
    assert abs(entropy_gauss(s0)) < 1e-12
    x = np.linspace(-3.0, 3.0, 600_001)
    for sigma in (0.1, 0.2, 0.3, 0.4):
        log_p = -0.5 * (x / sigma) ** 2 - np.log(sigma * np.sqrt(2.0 * np.pi))
        h = -np.trapezoid(np.exp(log_p) * log_p, x)
        assert abs(h - entropy_gauss(sigma)) < 1e-8
        assert (h < 0.0) == (sigma < s0)
    # Cover and Thomas, theorem 8.3.1: bins of width d give a discrete entropy H_d with H_d + ln d -> h.
    # So H_d grows without bound as d shrinks, while the discrete KL of the bins tends to the KL.
    # The bin probabilities come from math.erf, independent of the helpers. Deterministic: false-failure probability 0.
    def bin_probabilities(mu, sigma, edges):
        cdf = np.array([0.5 * (1.0 + math.erf((e - mu) / (sigma * math.sqrt(2.0)))) for e in edges])
        return np.diff(cdf)

    previous = -math.inf
    for d in (0.1, 0.01, 0.001):
        edges = 1.0 + d * np.arange(-round(2.4 / d), round(2.4 / d) + 1)  # 6 standard deviations of p on each side
        p_bins, q_bins = bin_probabilities(1.0, 0.4, edges), bin_probabilities(1.2, 0.5, edges)
        h_d = float(-np.sum(p_bins * np.log(p_bins)))
        kl_d = float(np.sum(p_bins * np.log(p_bins / q_bins)))
        assert abs(h_d + math.log(d) - entropy_gauss(0.4)) < d ** 2
        assert abs(kl_d - kl_gauss(1.0, 0.4, 1.2, 0.5)) < d ** 2
        assert h_d > previous + 2.0
        previous = h_d


@app.function
def test_ml_fit_is_the_grid_minimum_of_the_nll():
    x = expert_actions(20)
    assert np.array_equal(x, expert_actions(400)[:20])
    mus = np.linspace(0.5, 1.5, 201)  # step 0.005
    sigmas = np.linspace(0.2, 0.8, 241)  # step 0.0025
    m, s = mus[:, None, None], sigmas[None, :, None]
    nll = np.mean(0.5 * np.log(2.0 * np.pi * s ** 2) + (x[None, None, :] - m) ** 2 / (2.0 * s ** 2), axis=2)
    i, j = np.unravel_index(np.argmin(nll), nll.shape)
    mu_hat, sigma_hat = gaussian_ml_fit(x)
    assert abs(mus[i] - mu_hat) <= 0.005 and abs(sigmas[j] - sigma_hat) <= 0.0025
    assert average_nll(x, mu_hat, sigma_hat) <= nll.min() + 1e-12


@app.function
def test_slider_minimum_is_the_fit_not_the_expert():
    # The drag tasks of section 3 need data whose lowest NLL on the slider grid is off the expert.
    # At the start value of n, the slider minimum must lie two steps or more from (mu*, sigma*) in both numbers.
    # At the largest n, it must be (mu*, sigma*), and its NLL must be closer to h(p) than at the start value of n.
    # Seeded data on a fixed grid: false-failure probability 0.
    sliders, (mu_star, sigma_star) = model_sliders(), expert_params()
    axes = []
    for key in ("mu", "sigma"):
        spec = sliders[key]
        steps = round((spec["max_value"] - spec["min_value"]) / spec["step"])
        axes.append(spec["min_value"] + spec["step"] * np.arange(steps + 1))
    m, s = axes[0][:, None, None], axes[1][None, :, None]
    lowest = {}
    for n in (int(sliders["n"]["value"]), int(sliders["n"]["max_value"])):
        x = expert_actions(n)
        nll = np.mean(0.5 * np.log(2.0 * np.pi * s ** 2) + (x[None, None, :] - m) ** 2 / (2.0 * s ** 2), axis=2)
        i, j = np.unravel_index(np.argmin(nll), nll.shape)
        lowest[n] = (axes[0][i], axes[1][j], float(nll[i, j]))
    mu_a, sigma_a, nll_a = lowest[int(sliders["n"]["value"])]
    mu_b, sigma_b, nll_b = lowest[int(sliders["n"]["max_value"])]
    assert abs(mu_a - mu_star) >= 2 * sliders["mu"]["step"] - 1e-9
    assert abs(sigma_a - sigma_star) >= 2 * sliders["sigma"]["step"] - 1e-9
    assert abs(mu_b - mu_star) < 1e-9 and abs(sigma_b - sigma_star) < 1e-9
    h_p = 0.5 * math.log(2.0 * math.pi * math.e * sigma_star ** 2)
    assert abs(nll_b - h_p) < abs(nll_a - h_p)


@app.function
def test_nll_of_the_fit_is_its_entropy():
    for n in (5, 20, 400):
        x = expert_actions(n)
        mu_hat, sigma_hat = gaussian_ml_fit(x)
        assert abs(average_nll(x, mu_hat, sigma_hat) - entropy_gauss(sigma_hat)) < 1e-12


@app.function
def test_nll_approaches_the_cross_entropy():
    # 200,000 expert actions: the NLL is a sample mean with standard error se. A bound of 5 se fails
    # a correct formula with a probability below 1e-6 per case.
    mu_star, sigma_star = expert_params()
    x = np.random.default_rng(8).normal(mu_star, sigma_star, 200_000)
    for mu, sigma in [(0.0, 1.0), (1.2, 0.5), (1.0, 0.4)]:
        terms = 0.5 * math.log(2.0 * math.pi * sigma ** 2) + (x - mu) ** 2 / (2.0 * sigma ** 2)
        se = terms.std() / math.sqrt(len(x))
        assert abs(average_nll(x, mu, sigma) - cross_entropy_gauss(mu_star, sigma_star, mu, sigma)) < 5.0 * se


@app.function
def test_quiz_answers():
    # The numbers of quiz_cards(). All deterministic (expert_actions is seeded).
    # Footing: log2(4 * 8) = 5, not 2 * 3; the expected payoff 4, not the plain mean 4.67; the variance 0.4^2.
    assert abs(math.log2(4.0 * 8.0) - 5.0) < 1e-12 and math.log2(4.0) * math.log2(8.0) == 6.0
    payoff, probs = np.array([2.0, 4.0, 8.0]), np.array([0.5, 0.25, 0.25])
    assert abs(payoff @ probs - 4.0) < 1e-12 and f"{payoff.mean():.2f}" == "4.67"
    assert abs(0.4 ** 2 - 0.16) < 1e-12
    # Section 1: four equal actions give 2 bits; a push weight of 0.01 adds a 10-bit bar of width 0.0009.
    assert abs(entropy(np.full(4, 0.25)) - 2.0) < 1e-12
    h0, h1 = entropy(normalize([6.0, 3.0, 2.0, 0.0])), entropy(normalize([6.0, 3.0, 2.0, 0.01]))
    assert (f"{h0:.3f}", f"{h1:.3f}", f"{h1 - h0:.2f}") == ("1.435", "1.445", "0.01")
    push = surprise_bars(normalize([6.0, 3.0, 2.0, 0.01]), ["top", "side", "pinch", "push"])[-1]
    assert round(push["s"]) == 10 and f"{push['x2'] - push['x1']:.4f}" == "0.0009"
    # Section 2: equal spreads 0.5 and a mean gap of 0.1 reach the brake 0.02; the wrong gaps miss it.
    brake = ppo_course_kl_brake()
    assert abs(kl_gauss(0.0, 0.5, 0.1, 0.5) - brake) < 1e-12 and abs(brake - 0.02) < 1e-12
    assert abs(math.sqrt(brake) - 0.14) < 0.005 and abs(0.5 * math.sqrt(brake) - 0.07) < 0.005
    assert kl_gauss(0.0, 0.5, 0.14, 0.5) > brake > kl_gauss(0.0, 0.5, 0.07, 0.5)
    # sigma1 = 3, sigma2 = 0.1, means 0 and 0.5: 459 nats against 2.9 nats.
    assert f"{kl_gauss(0.0, 3.0, 0.5, 0.1):.0f}" == "459" and f"{kl_gauss(0.5, 0.1, 0.0, 3.0):.1f}" == "2.9"
    # Section 3: the fit to 20 actions has mean 1.10 (median 1.12) and spread 0.30; its NLL lies below h(p).
    x = expert_actions(20)
    mu_hat, sigma_hat = gaussian_ml_fit(x)
    assert (f"{mu_hat:.2f}", f"{float(np.median(x)):.2f}", f"{sigma_hat:.2f}") == ("1.10", "1.12", "0.30")
    assert expert_params() == (1.0, 0.4)
    assert average_nll(x, mu_hat, sigma_hat) < entropy_gauss(expert_params()[1])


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
    return DATA, ObservablePlot, STATE, TangleLatex, UNCERTAINTY, WEIGHT, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Entropy, cross-entropy and KL divergence

    A robot policy is a probability distribution over actions.
    The course PPO brakes when the KL divergence of an update grows too large, and it pays an entropy bonus.
    Behavior cloning fits a policy to demonstrations by minimizing a cross-entropy.
    This notebook lets you move every number of these three measures.

    | Where this idea lives in the repository | File |
    |---|---|
    | PPO exercise: `compute_kl_mean` and `compute_entropy_loss` | [`reinforcement_learning/exercises/ex3_ppo.py`](../../reinforcement_learning/exercises/ex3_ppo.py) |
    | RL lesson, stage 3: the clip range and the KL brake | [`reinforcement_learning/README.md`](../../reinforcement_learning/README.md) |
    | PPO paper and SB3 as code: `sb3_approx_kl` | [`reinforcement_learning/rl/ppo_reference.py`](../../reinforcement_learning/rl/ppo_reference.py) |
    | Behavior cloning lab: `train_bc` copies the most frequent expert action | [`imitation_learning/tutorials/icml2018_il/compounding_error_lab.py`](../../imitation_learning/tutorials/icml2018_il/compounding_error_lab.py) |
    | Cross-entropy loss on action tokens: `ar_loss` | [`vla/vla_lab/discrete_diffusion.py`](../../vla/vla_lab/discrete_diffusion.py) |

    Notation: $\log_2$ gives bits and $\ln$ gives nats. A $\log$ without a base means any fixed base.
    The unit then follows the base. $p$ is the true distribution, and $q$ is the model.
    In section 2, $p$ is the old policy and $q$ the new one.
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
    _dyadic = [0.5, 0.25, 0.125, 0.125]
    _p_text = ", ".join(f"{_v:g}" for _v in _dyadic)
    _questions = int(huffman_lengths(_dyadic)[-1])
    mo.md(rf"""
    ## 1. Entropy: the average surprise

    A grasp policy can be sure of its action, or torn between several. How can one number measure that doubt?
    Start with the surprise of one outcome. A rare outcome should surprise you more than a common one.
    Two independent outcomes should add their surprises, but their probabilities multiply.
    The logarithm turns products into sums (T1). So an outcome with probability $p$ surprises you by $-\log_2 p$ bits.
    A sure outcome gives 0 bits, a fair coin 1 bit.
    Two independent outcomes give $-\log_2(p_a p_b) = -\log_2 p_a - \log_2 p_b$.
    Entropy is the average surprise over all outcomes (T2): $H(p) = -\sum_i p_i \log_2 p_i$, with $0 \cdot \log 0 = 0$.
    In bits it is a floor: no strategy of yes/no questions finds the outcome with fewer questions on average.
    For $p = ({_p_text})$ the best strategy finds an action with $p = {_dyadic[-1]:g}$ in {_questions} questions.
    Its surprise is $-\log_2 {_dyadic[-1]:g} = {-math.log2(_dyadic[-1]):g}$ bits, the same number.
    So when each $p_i$ is a power of 1/2, the bar heights in the plot below count questions.

    Sources: Shannon (1948); Cover and Thomas, *Elements of Information Theory*, 2nd ed., sections 2.1, 5.4, 5.6 and 5.8.

    A grasp policy picks one of four actions. The probability of an action is its weight over the sum of all weights.
    Drag the colored weights sideways. Click a number to type a value.
    """)
    return


@app.cell(hide_code=True)
def _(TangleLatex, WEIGHT, mo):
    _weight = {"min_value": 0.0, "max_value": 10, "step": 0.5, "digits": 1, "color": WEIGHT}
    grasp = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{gathered}"
                r"H(p) = -\sum_{i=1}^{4} p_i \log_2 p_i, \qquad p_i = \frac{w_i}{\sum_j w_j} \\"
                r"w = \big(\note{ntop}{\tangle{w1}},\ \note{nside}{\tangle{w2}},\ "
                r"\note{npinch}{\tangle{w3}},\ \note{npush}{\tangle{w4}}\big)"
                r"\end{gathered}"
            ),
            parameters={
                # The top grasp keeps a weight of at least 0.5, so the sum of the weights never reaches 0.
                "w1": {**_weight, "value": 6.0, "min_value": 0.5},
                "w2": {**_weight, "value": 3.0},
                "w3": {**_weight, "value": 2.0},
                "w4": {**_weight, "value": 1.0},
            },
            notes={
                "ntop": "weight: top grasp",
                "nside": "weight: side grasp",
                "npinch": "weight: pinch",
                "npush": "weight: push",
            },
            theme="light",
        )
    )
    return (grasp,)


@app.cell(hide_code=True)
def _(ObservablePlot, grasp, mo):
    _names, _keys = ["top", "side", "pinch", "push"], ["w1", "w2", "w3", "w4"]
    p_now = normalize([grasp.values[_k] for _k in _keys])
    _p_before = normalize([grasp.committed_values[_k] for _k in _keys])
    h_bits = entropy(p_now, 2.0)
    _h_max = entropy(np.full(4, 0.25), 2.0)
    mosaic_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginTop: 30, marginLeft: 48, marginBottom: 42, style: { fontSize: "12px" },
            x: { domain: [0, 1], label: "probability p: bar width →", labelOffset: 36 },
            y: { domain: [0, 6], grid: true, label: "↑ surprise −log₂ p in bits: bar height" },
            marks: [
                Plot.rect(bars, { x1: "x1", x2: "x2", y1: 0, y2: "s", fill: "#a23b78", fillOpacity: 0.22,
                                  stroke: "#a23b78", strokeWidth: 1.5 }),
                Plot.rect(before, { x1: "x1", x2: "x2", y1: 0, y2: "s", fill: "none", stroke: "#888888",
                                    strokeDasharray: "4,4" }),
                Plot.ruleY([hmax], { stroke: "#888888", strokeDasharray: "2,3" }),
                Plot.ruleY([h], { stroke: "#222222", strokeWidth: 2, strokeDasharray: "6,3" }),
                Plot.text(bars, { x: (d) => (d.x1 + d.x2) / 2, y: "s", text: "name", dy: -8,
                                  fill: "#a23b78", fontSize: 12, stroke: "white", strokeWidth: 4, paintOrder: "stroke" }),
                Plot.text([h], { x: 0, y: (d) => d, text: (d) => `H = ${d.toFixed(2)} bits`, textAnchor: "start",
                                 dx: 4, dy: -9, fill: "#222222", fontSize: 12, stroke: "white", strokeWidth: 4,
                                 paintOrder: "stroke" }),
            ],
        })
        """,
        variables={"bars": surprise_bars(p_now, _names), "before": surprise_bars(_p_before, _names),
                   "h": h_bits, "hmax": _h_max},
        width=620,
        height=300,
    )
    mo.vstack(
        [
            grasp,
            mosaic_plot,
            mo.md(
                rf"""
                $p = ({p_now[0]:.3f},\ {p_now[1]:.3f},\ {p_now[2]:.3f},\ {p_now[3]:.3f})$,
                so $H(p) = {h_bits:.3f}$ bits $= {entropy(p_now, math.e):.3f}$ nats.
                Each bar is one action: its width is $p_i$, and its height is the surprise $-\log_2 p_i$.
                So the magenta area is $H(p)$. The dashed black line marks $H$, the average height.
                The dotted gray line marks the maximum, $\log_2 4 = {_h_max:.0f}$ bits.
                Dashed gray outlines show the bars before your last drag.
                """
            ),
        ],
        gap=0.6,
    )
    return h_bits, p_now


@app.cell(hide_code=True)
def _(h_bits, mo, p_now):
    _uniform = np.full(4, 0.25)
    mo.md(rf"""
    **Analogy.** Twenty questions: a friend hides one action, and you find it with yes/no questions.
    A good player asks about the likely actions first. Entropy is the floor for the average number of questions.

    **Do.** Predict first, then drag to check:

    1. Make all four weights equal. What is $H$?
    2. Drag the side, pinch and push weights to 0. What is $H$ now?
    3. Make one weight small, but not 0. Its bar grows tall. Does the magenta area grow much?

    **Observe.** The best question tree, a Huffman code, needs {expected_questions(p_now):.3f} questions per game on average.
    That is never below $H = {h_bits:.3f}$ and always less than one question above it.
    A tree built for equal weights asks {expected_questions(_uniform):.0f} questions every game.
    Its cost is the cross-entropy $H(p, u) = {cross_entropy(p_now, _uniform):.3f}$ bits, with $u$ the uniform distribution.
    The waste, $H(p, u) - H(p) = {kl_divergence(p_now, _uniform, 2.0):.3f}$ bits, is the KL divergence $D_{{KL}}(p \Vert u)$ of section 2.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_entropy = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_entropy])
    return (check_entropy,)


@app.cell(hide_code=True)
def _(check_entropy, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_entropy.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. KL divergence: the cost of the wrong distribution

    You expect $q$, but the world follows $p$. What does the wrong model cost you?
    Your average surprise is now the cross-entropy $H(p, q) = -\sum_i p_i \log q_i$: the surprise of $q$, averaged over $p$ (T2).
    Can a wrong model surprise you less on average than the true one? No.
    Gibbs' inequality says $H(p, q) \ge H(p)$. It rests on a concave logarithm (T3) and on probabilities that add up to 1 (T4).
    The extra surprise is the Kullback-Leibler divergence:

    $$D_{KL}(p \Vert q) = \sum_i p_i \log \frac{p_i}{q_i} = H(p, q) - H(p) \ \ge\ 0.$$

    It is 0 only for $q = p$. In general $D_{KL}(p \Vert q) \neq D_{KL}(q \Vert p)$: the order matters.
    For densities the KL sum becomes an integral, and two Gaussians give a closed form in nats.
    The entropy alone needs more care for densities: section 3 shows why.
    In `compute_kl_mean`, the PPO exercise uses the closed form for the old policy $\mathcal{N}_1$ and the new policy $\mathcal{N}_2$.

    Sources: Kullback and Leibler (1951); Cover and Thomas, sections 2.3 and 2.6; Bishop, *PRML*, exercise 1.30.
    """)
    return


@app.cell(hide_code=True)
def _(STATE, TangleLatex, UNCERTAINTY, mo):
    _mean = {"min_value": -3, "max_value": 3, "step": 0.1, "digits": 1, "color": STATE}
    _spread = {"min_value": 0.1, "max_value": 3, "step": 0.05, "digits": 2, "color": UNCERTAINTY}
    policies = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{gathered}"
                r"\mathcal{N}_1 = \mathcal{N}\big(\note{m1}{\tangle{mu1}},\ \note{v1}{\tangle{s1}}^2\big), \qquad "
                r"\mathcal{N}_2 = \mathcal{N}\big(\note{m2}{\tangle{mu2}},\ \note{v2}{\tangle{s2}}^2\big) \\"
                r"D_{KL}(\mathcal{N}_1 \Vert \mathcal{N}_2) = \ln\frac{\sigma_2}{\sigma_1}"
                r" + \frac{\sigma_1^2 + (\mu_1 - \mu_2)^2}{2\sigma_2^2} - \frac{1}{2}"
                r"\end{gathered}"
            ),
            parameters={
                "mu1": {**_mean, "value": 0.0},
                "s1": {**_spread, "value": 0.6},
                "mu2": {**_mean, "value": 0.5},
                "s2": {**_spread, "value": 0.4},
            },
            notes={
                "m1": "old policy: mean",
                "v1": "old policy: spread",
                "m2": "new policy: mean",
                "v2": "new policy: spread",
            },
            theme="light",
        )
    )
    return (policies,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, policies):
    _v, _v0 = policies.values, policies.committed_values
    kl_12 = kl_gauss(_v["mu1"], _v["s1"], _v["mu2"], _v["s2"])
    _kl_21 = kl_gauss(_v["mu2"], _v["s2"], _v["mu1"], _v["s1"])
    _cells = 4001
    _grid = kl_on_grid(_v["mu1"], _v["s1"], _v["mu2"], _v["s2"], _cells)
    _gap = abs(_grid - kl_12)
    _gap_text = f"{_gap:.0e}" if _gap > 0 else "0"
    _lo = min(_v["mu1"] - 4 * _v["s1"], _v["mu2"] - 4 * _v["s2"])
    _hi = max(_v["mu1"] + 4 * _v["s1"], _v["mu2"] + 4 * _v["s2"])
    _xs = np.linspace(_lo, _hi, 241)
    _rows, _before = [], []
    for _name, _mk, _sk in [("N₁, old policy", "mu1", "s1"), ("N₂, new policy", "mu2", "s2")]:
        _rows += [{"x": float(_a), "y": float(_b), "curve": _name}
                  for _a, _b in zip(_xs, gaussian_pdf(_xs, _v[_mk], _v[_sk]))]
        _before += [{"x": float(_a), "y": float(_b), "curve": _name}
                    for _a, _b in zip(_xs, gaussian_pdf(_xs, _v0[_mk], _v0[_sk]))]
    # The integrand p ln(p/q) of the KL, now and before the last drag.
    _f_rows, _f_before = [], []
    for _out, _w in [(_f_rows, _v), (_f_before, _v0)]:
        _lp = gaussian_logpdf(_xs, _w["mu1"], _w["s1"])
        _lq = gaussian_logpdf(_xs, _w["mu2"], _w["s2"])
        _out += [{"x": float(_a), "f": float(_b)} for _a, _b in zip(_xs, np.exp(_lp) * (_lp - _lq))]
    density_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginTop: 30, marginLeft: 48, marginBottom: 42, style: { fontSize: "12px" },
            color: { legend: true, style: { fontSize: "12px" }, domain: ["N₁, old policy", "N₂, new policy"], range: ["#444444", "#246bce"] },
            x: { label: "action x →", labelOffset: 36 },
            y: { grid: true, label: "↑ density" },
            marks: [
                Plot.ruleY([0]),
                Plot.areaY(rows.filter((d) => d.curve.startsWith("N₁")), { x: "x", y: "y", fill: "#444444", fillOpacity: 0.1 }),
                Plot.line(before, { x: "x", y: "y", z: "curve", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(rows, { x: "x", y: "y", stroke: "curve", strokeWidth: 2 }),
            ],
        })
        """,
        variables={"rows": _rows, "before": _before},
        width=500,
        height=280,
    )
    integrand_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginTop: 30, marginLeft: 48, marginBottom: 42, style: { fontSize: "12px" },
            color: { legend: true, style: { fontSize: "12px" }, domain: ["p ln(p/q), p = N₁, q = N₂"], range: ["#b45b1b"] },
            x: { label: "action x →", labelOffset: 36 },
            y: { grid: true, label: "↑ p ln(p/q): its signed area is the KL" },
            marks: [
                Plot.ruleY([0]),
                Plot.areaY(rows, { x: "x", y: "f", fill: "#b45b1b", fillOpacity: 0.25 }),
                Plot.line(before, { x: "x", y: "f", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(rows, { x: "x", y: "f", stroke: "#b45b1b", strokeWidth: 2 }),
            ],
        })
        """,
        variables={"rows": _f_rows, "before": _f_before},
        width=500,
        height=280,
    )
    mo.vstack(
        [
            policies,
            mo.hstack([density_plot, integrand_plot], justify="start", align="end", gap=1, wrap=True),
            mo.md(
                rf"""
                $D_{{KL}}(\mathcal{{N}}_1 \Vert \mathcal{{N}}_2) = {kl_12:.4f}$ nats,
                and $D_{{KL}}(\mathcal{{N}}_2 \Vert \mathcal{{N}}_1) = {_kl_21:.4f}$ nats.
                The two orders agree only when $\sigma_1 = \sigma_2$.
                A Riemann sum of the integral over {_cells:,} grid cells gives {_grid:.4f} nats, {_gap_text} nats from the closed form.
                It adds up $p_i \ln(p_i/q_i)$ with $p_i = \mathcal{{N}}_1(x_i)\,dx$ and $q_i = \mathcal{{N}}_2(x_i)\,dx$.
                The $dx$ cancels in the log, and the $q_i$ need not add up to 1 on this grid.
                Left: $\mathcal{{N}}_1$ (gray) and $\mathcal{{N}}_2$ (blue). Right: the integrand $p \ln(p/q)$ with $p = \mathcal{{N}}_1$ and $q = \mathcal{{N}}_2$.
                Its signed area is the KL. Dashed gray curves show both plots before your last drag.
                """
            ),
        ],
        gap=0.6,
    )
    return (kl_12,)


@app.cell(hide_code=True)
def _(kl_12, mo, policies):
    _v = policies.values
    _n_mc = 10_000
    _brake = ppo_course_kl_brake()
    _estimate, _se = kl_from_samples(_v["mu1"], _v["s1"], _v["mu2"], _v["s2"], _n_mc, seed=1)
    _sb3 = kl_sb3_from_samples(_v["mu1"], _v["s1"], _v["mu2"], _v["s2"], _n_mc, seed=1)
    _z = abs(_estimate - kl_12) / _se if _se > 0 else 0.0
    mo.md(rf"""
    **Analogy.** Your weather app says that rain is rare, but you live in a rainy town.
    Showers surprise you more than they should, and dry days a little less.
    On average you still lose: that net extra surprise per day is the KL.
    A dry-town resident whose app expects a rainy town loses a different amount.

    **Do.** Predict first, then drag to check:

    1. Make $\mathcal{{N}}_2$ equal to $\mathcal{{N}}_1$. What is the KL?
    2. Make $\sigma_2$ small and $\sigma_1$ large. Which order of the KL grows faster?
    3. Set both spreads to 0.5. How far can $\mu_2$ move from $\mu_1$ before the KL passes the PPO brake below?

    **Observe.** The course PPO evaluates this closed form at each state of a minibatch.
    Of the old policy, Stable-Baselines3 keeps only the sampled actions and their log-probabilities, so it estimates the KL.
    Take {_n_mc:,} samples of the old policy $\mathcal{{N}}_1$.
    The plain mean of $\ln(p/q)$ gives {_estimate:.4f} nats, with a standard error of {_se:.4f} nats.
    So the closed form, {kl_12:.4f} nats, lies {_z:.1f} standard errors away.
    SB3's mean of $(r - 1) - \ln r$ with $r = q/p$ gives {_sb3:.4f} nats on the same samples.
    The course PPO cuts its learning rate when the KL passes {_brake:.2f} (`adjust_learning_rate`).
    Now the KL is {kl_12 / _brake:.1f} times that brake.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_kl = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_kl])
    return (check_kl,)


@app.cell(hide_code=True)
def _(check_kl, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_kl.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(rf"""
    ## 3. Maximum likelihood is minimum cross-entropy

    Behavior cloning fits a Gaussian policy $q = \mathcal{{N}}(\mu, \sigma^2)$ to $n$ expert actions $x_1, \dots, x_n$.
    It never sees the expert's distribution $p$, only these samples. Which $q$ should it pick?
    Maximum likelihood picks the $q$ with the largest product $\prod_i q(x_i)$.
    A product of many small numbers is hard to handle, but its logarithm is a sum (T1).
    Take the logarithm of that product and divide it by $-n$. You get the average surprise of the data under $q$ (T2).
    This negative log-likelihood (NLL) equals the cross-entropy $H(\hat p, q)$. Here $\hat p$ puts mass $1/n$ on each action.
    So maximum likelihood is minimum cross-entropy: $\arg\max_q \prod_i q(x_i) = \arg\min_q H(\hat p, q)$.
    For large $n$, $H(\hat p, q)$ approaches $h(p) + D_{{KL}}(p \Vert q)$, and only the KL of section 2 depends on $q$.

    For a density, $h(p) = -\int p \ln p \, dx$ is the differential entropy, in nats.
    It counts no yes/no questions, because an exact real number needs endless questions.
    A Gaussian has $h = \tfrac12 \ln(2\pi e \sigma^2)$, which is negative for $\sigma < {sigma_of_zero_entropy():.3f}$.
    The NLL uses the density $q$, so it can be negative too.
    $H(p, q) = h(p) + D_{{KL}}(p \Vert q)$ and $D_{{KL}} \ge 0$ still hold.

    Sources: Goodfellow, Bengio and Courville, *Deep Learning*, section 5.5.
    Cover and Thomas, sections 8.1 and 8.3, and example 8.1.2 for the Gaussian.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, STATE, TangleLatex, UNCERTAINTY, mo):
    _sliders = model_sliders()
    model = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{gathered}"
                r"q = \mathcal{N}\big(\note{nm}{\tangle{mu}},\ \note{ns}{\tangle{sigma}}^2\big), \qquad "
                r"n = \note{nn}{\tangle{n}} \\"
                r"-\frac{1}{n}\sum_{i=1}^{n} \ln q(x_i) = H(\hat p, q) \approx h(p) + D_{KL}(p \Vert q)"
                r"\end{gathered}"
            ),
            parameters={
                "mu": {**_sliders["mu"], "color": STATE},
                "sigma": {**_sliders["sigma"], "color": UNCERTAINTY},
                "n": {**_sliders["n"], "color": DATA},
            },
            notes={
                "nm": "model mean: drag it to the data",
                "ns": "model spread",
                "nn": "number of expert actions",
            },
            theme="light",
        )
    )
    return (model,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, model):
    _v, _v0 = model.values, model.committed_values
    n_now = int(round(_v["n"]))
    _x = expert_actions(n_now)
    mu_star, sigma_star = expert_params()
    h_expert = entropy_gauss(sigma_star)
    _kl = kl_gauss(mu_star, sigma_star, _v["mu"], _v["sigma"])
    _edges = np.linspace(-1.0, 3.0, 21)
    _density, _ = np.histogram(_x, bins=_edges, density=True)
    _hist = [{"x1": float(_a), "x2": float(_b), "y": float(_d)} for _a, _b, _d in zip(_edges[:-1], _edges[1:], _density)]
    _xs = np.linspace(-1.0, 3.0, 241)
    _curves = [{"x": float(_a), "y": float(_b), "curve": "expert p"}
               for _a, _b in zip(_xs, gaussian_pdf(_xs, mu_star, sigma_star))]
    _curves += [{"x": float(_a), "y": float(_b), "curve": "model q"}
                for _a, _b in zip(_xs, gaussian_pdf(_xs, _v["mu"], _v["sigma"]))]
    _before = [{"x": float(_a), "y": float(_b)} for _a, _b in zip(_xs, gaussian_pdf(_xs, _v0["mu"], _v0["sigma"]))]
    data_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginTop: 30, marginLeft: 48, marginBottom: 42, style: { fontSize: "12px" },
            color: { legend: true, style: { fontSize: "12px" }, domain: ["expert actions", "expert p", "model q"],
                     range: ["#147a68", "#444444", "#246bce"] },
            x: { domain: [-1, 3], label: "action x →", labelOffset: 36 },
            y: { grid: true, label: "↑ density" },
            marks: [
                Plot.rectY(hist, { x1: "x1", x2: "x2", y: "y", fill: "#147a68", fillOpacity: 0.35, inset: 0.5 }),
                Plot.ruleY([0]),
                Plot.line(before, { x: "x", y: "y", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(curves, { x: "x", y: "y", stroke: "curve", strokeWidth: 2 }),
            ],
        })
        """,
        variables={"hist": _hist, "curves": _curves, "before": _before},
        width=500,
        height=280,
    )
    _mus = np.linspace(-1.0, 3.0, 161)
    _nll_rows = [{"mu": float(_m), "y": average_nll(_x, _m, _v["sigma"])} for _m in _mus]
    _ce_rows = [{"mu": float(_m), "y": cross_entropy_gauss(mu_star, sigma_star, _m, _v["sigma"])} for _m in _mus]
    # The y range follows the bottom of the NLL bowl, so a narrow model keeps its curve in view.
    _bottom = min(_row["y"] for _row in _nll_rows)
    _y_range = [min(h_expert, _bottom) - 0.3, max(h_expert, _bottom) + 4.0]
    # Round the two terms first, so that the sum in the text adds up at 3 decimals.
    _h_shown, _kl_shown = round(h_expert, 3), round(_kl, 3)
    nll_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginTop: 30, marginLeft: 48, marginBottom: 42, style: { fontSize: "12px" },
            color: { legend: true, style: { fontSize: "12px" }, domain: ["NLL of the n actions", "H(p, q) on endless data"],
                     range: ["#246bce", "#444444"] },
            x: { domain: [-1, 3], label: "model mean μ →", labelOffset: 36 },
            y: { domain: yrange, grid: true, label: "↑ nats" },
            marks: [
                Plot.ruleY([floor], { stroke: "#888888", strokeDasharray: "2,3" }),
                Plot.ruleX([xbar], { stroke: "#147a68", strokeWidth: 1.5 }),
                Plot.line(ce, { x: "mu", y: "y", stroke: "#444444", strokeWidth: 1.5, strokeDasharray: "6,4", clip: true }),
                Plot.line(nll, { x: "mu", y: "y", stroke: "#246bce", strokeWidth: 2, clip: true }),
                Plot.dot([now], { x: "mu", y: "y", fill: "#246bce", r: 5, clip: true }),
            ],
        })
        """,
        variables={"nll": _nll_rows, "ce": _ce_rows, "floor": h_expert, "xbar": float(np.mean(_x)),
                   "now": {"mu": _v["mu"], "y": average_nll(_x, _v["mu"], _v["sigma"])}, "yrange": _y_range},
        width=500,
        height=280,
    )
    mo.vstack(
        [
            model,
            mo.hstack([data_plot, nll_plot], justify="start", align="end", gap=1, wrap=True),
            mo.md(
                rf"""
                The NLL of the {n_now} expert actions under $q$ is {average_nll(_x, _v["mu"], _v["sigma"]):.3f} nats.
                With endless data it becomes
                $H(p, q) = h(p) + D_{{KL}}(p \Vert q) = {_h_shown:.3f} + {_kl_shown:.3f} = {_h_shown + _kl_shown:.3f}$ nats.
                Left: histogram of the expert actions (teal), expert $p$ (gray), model $q$ (blue), $q$ before your last drag (dashed).
                Right: the NLL (blue) and $H(p, q)$ (dashed) against $\mu$, at your $\sigma$.
                The teal line marks the sample mean, and the dotted line marks $h(p)$.
                """
            ),
        ],
        gap=0.6,
    )
    return h_expert, mu_star, n_now, sigma_star


@app.cell(hide_code=True)
def _(h_expert, mo, model, mu_star, n_now, sigma_star):
    _mu_hat, _sigma_hat = gaussian_ml_fit(expert_actions(n_now))
    _sigma_q = model.values["sigma"]
    _n_max = model_sliders()["n"]["max_value"]
    mo.md(rf"""
    **Analogy.** A tailor picks one coat size from the measurements of a few workers. That size fits those workers best on average.
    With more workers, it approaches the best size for the whole factory.

    **Do.** Predict first, then drag to check:

    1. Drag $\mu$ to the lowest NLL. Does it land on the expert mean or on the sample mean?
    2. Then drag $\sigma$ to the lowest NLL. Is the best $\sigma$ the expert's, or the spread of the samples?
    3. Raise $n$ to {_n_max}, then drag $\sigma$ to the lowest NLL again. Does the lowest NLL move towards $h(p)$?

    **Observe.** For these {n_now} actions the best model is $\hat\mu = {_mu_hat:.3f}$ and $\hat\sigma = {_sigma_hat:.3f}$.
    Its NLL is {average_nll(expert_actions(n_now), _mu_hat, _sigma_hat):.3f} nats.
    That is the differential entropy $\tfrac12 \ln(2\pi e \hat\sigma^2)$ of the fit.
    The expert has $\mu^* = {mu_star:.1f}$, $\sigma^* = {sigma_star:.1f}$ and $h(p) = {h_expert:.3f}$ nats.
    On its own samples a fit can even beat $h(p)$. It then describes the samples, not the expert.
    Your model has $h(q) = {entropy_gauss(_sigma_q):.3f}$ nats. Below $\sigma = {sigma_of_zero_entropy():.3f}$ it is negative.
    The PPO entropy bonus uses the same differential entropy. A wider policy earns a larger bonus, even where $h$ is negative.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_likelihood = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_likelihood])
    return (check_likelihood,)


@app.cell(hide_code=True)
def _(check_likelihood, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_likelihood.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: entropy is largest for equal probabilities": mo.md(r"""
            Why compare with equal probabilities? They look like the most doubt, and the KL measures the gap to them.
            Compare $p$ with the uniform distribution $u_i = 1/m$ on $m$ outcomes:

            $$D_{KL}(p \Vert u) = \sum_i p_i \log_2 (m\, p_i) = \log_2 m - H(p) \ \ge\ 0.$$

            So $H(p) \le \log_2 m$, with equality only for $p = u$ (Cover and Thomas, theorem 2.6.4). Four actions give at most 2 bits.
            The tests `test_entropy_textbook_values` and `test_entropy_is_at_most_log_m` check this.
            """),
            "Derivation: the KL divergence is never negative": mo.md(r"""
            Why can no model beat the truth? The average of a concave function never exceeds the function of the average.
            The logarithm is concave (T3), so Jensen's inequality moves it outside the average:

            $$-D_{KL}(p \Vert q) = \sum_i p_i \log \frac{q_i}{p_i} \le \log \sum_i p_i \frac{q_i}{p_i} = \log \sum_{i:\,p_i>0} q_i \le \log 1 = 0.$$

            The last step holds because the $q_i$ with $p_i > 0$ add up to at most 1 (T4).
            When is the bound reached? Equality needs $q_i / p_i = c$ for all $i$ with $p_i > 0$, and $\sum_{i:\,p_i>0} q_i = 1$. Then $c = 1$, so $q = p$.
            This is theorem 2.6.3 of Cover and Thomas.
            The test `test_cross_entropy_is_smallest_at_q_equal_p` searches a fine grid of $q$ and finds the minimum at $q = p$.
            """),
            "Derivation: the KL divergence of two Gaussians": mo.md(r"""
            Why subtract? The KL averages $\ln(p/q)$, and the log of a ratio is a difference of logs (T1).
            Subtract the two log-densities:

            $$\ln \frac{\mathcal{N}_1(x)}{\mathcal{N}_2(x)} = \ln\frac{\sigma_2}{\sigma_1} - \frac{(x-\mu_1)^2}{2\sigma_1^2} + \frac{(x-\mu_2)^2}{2\sigma_2^2}.$$

            Why average over $\mathcal{N}_1$? The KL is an expected value under $p = \mathcal{N}_1$ (T2).
            Average over $x \sim \mathcal{N}_1$. There $E[(x-\mu_1)^2] = \sigma_1^2$ and $E[(x-\mu_2)^2] = \sigma_1^2 + (\mu_1-\mu_2)^2$.
            The middle term becomes $-\tfrac12$, and the formula of section 2 follows.
            With $\sigma_1 = \sigma_2 = \sigma$ only $(\mu_1 - \mu_2)^2 / (2\sigma^2)$ is left, so both orders agree.
            The tests `test_gaussian_kl_matches_the_grid_integral` and `test_gaussian_kl_matches_monte_carlo` check the formula.
            The test `test_kl_orders_agree_only_for_equal_spreads` checks that the orders differ for $\sigma_1 \neq \sigma_2$.

            Why estimate at all? Of the old policy, SB3 keeps only the sampled actions and their log-probabilities.
            Stable-Baselines3 estimates the same KL from samples with $(r - 1) - \ln r$, where $r = q(x)/p(x)$.
            The estimator comes from J. Schulman, "Approximating KL Divergence" (2020).
            Each term is at least 0, and $E_p[r] = 1$, so the mean is again the KL.
            The test `test_sb3_estimate_has_the_same_mean` checks this for a small policy change.
            """),
            "Derivation: maximum likelihood is minimum cross-entropy": mo.md(r"""
            Why take the log? It turns the product into a sum (T1), and a sum divided by $n$ is an average (T2).
            Write the log-likelihood as an average over the empirical distribution $\hat p$:

            $$\frac{1}{n} \ln \prod_{i=1}^{n} q(x_i) = \frac{1}{n}\sum_{i=1}^{n} \ln q(x_i) = -H(\hat p, q).$$

            The largest likelihood is therefore the smallest cross-entropy.
            Where is the smallest NLL? At the bottom every slope is zero.
            For a Gaussian $q$, set both derivatives of the NLL to 0:

            $$\hat\mu = \frac{1}{n}\sum_i x_i, \qquad \hat\sigma^2 = \frac{1}{n}\sum_i (x_i - \hat\mu)^2, \qquad \text{NLL} = \tfrac12 \ln(2\pi e\, \hat\sigma^2).$$

            The tests `test_ml_fit_is_the_grid_minimum_of_the_nll`, `test_nll_of_the_fit_is_its_entropy` and
            `test_nll_approaches_the_cross_entropy` check these steps.
            For discrete actions the fit is the histogram itself: `test_categorical_fit_is_the_histogram`.
            The test `test_slider_minimum_is_the_fit_not_the_expert` checks that the sliders of section 3 show the fit.
            """),
            "Derivation: the entropy of a density": mo.md(r"""
            Why does a density need care? A density value is no probability. So turn the density into probabilities first.
            Cut the line into bins of width $d$. Bin $k$ has the probability $p_k \approx p(x_k)\, d$.
            The discrete entropy of the bins is

            $$H_d = -\sum_k p_k \ln p_k \approx -\sum_k p(x_k)\, d\, \ln p(x_k) - \ln d \approx h(p) - \ln d.$$

            As $d \to 0$, $H_d + \ln d \to h(p)$. So $H_d$ grows without bound: an exact real number needs endless questions.
            So $h(p)$ is no count of questions, and it can be negative.
            In the KL the $d$ cancels, because $p_k / q_k \to p(x) / q(x)$. The discrete KL of the bins tends to $D_{KL}(p \Vert q)$.
            This is theorem 8.3.1 of Cover and Thomas.
            The test `test_differential_entropy_is_no_count_of_questions` checks both limits and the sign of $h$.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _mu_p, _s_p = expert_params()
    _mu_q, _s_q = 1.2, 0.5
    # Round the two terms first, so that the difference in the answer adds up at 3 decimals.
    _ce = round(cross_entropy_gauss(_mu_p, _s_p, _mu_q, _s_q), 3)
    _h = round(entropy_gauss(_s_p), 3)
    mo.vstack(
        [
            mo.md(rf"""
            ## 4. Teach back

            **Teach back.** A cloned policy $q$ has the cross-entropy $H(p, q) = {_ce:.3f}$ nats on endless expert data.
            The expert's actions have the differential entropy $h(p) = {_h:.3f}$ nats. How far is $q$ from $p$ in KL?
            Can any policy reach a cross-entropy below {_h:.3f} nats? Answer aloud before you open the answer.
            """),
            mo.accordion(
                {
                    "Answer": mo.md(rf"""
                    $D_{{KL}}(p \Vert q) = H(p, q) - h(p) = {_ce:.3f} - {_h:.3f} = {_ce - _h:.3f}$ nats.
                    No policy goes below $h(p)$, because $D_{{KL}} \ge 0$, with 0 only for $q = p$.
                    A check: here $p = \mathcal{{N}}({_mu_p}, {_s_p}^2)$ and $q = \mathcal{{N}}({_mu_q}, {_s_q}^2)$.
                    The formula of section 2 gives the same KL, {kl_gauss(_mu_p, _s_p, _mu_q, _s_q):.3f} nats.
                    On a small training set the NLL can dip below $h(p)$: that is overfitting, as in section 3.
                    """)
                }
            ),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread sections 2 and 3.
            Then reread the derivations "the KL divergence is never negative" and "maximum likelihood is minimum cross-entropy".
            Then read Cover and Thomas, chapters 2 and 8, and Goodfellow et al., *Deep Learning*, section 5.5.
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
