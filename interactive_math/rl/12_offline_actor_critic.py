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
def push_task():
    """The toy: one state, one action a in [-1, 1], the side offset at which a gripper pushes a cube past a post.

    Demonstrations pass on the left (-d) or on the right (+d), each with a small spread. Q(a) is the chance that the cube
    arrives. The hole is a place that no demonstration shows; there the critic can promise a value that is not real.
    """
    return {"d": 0.5, "spread": 0.08, "width": 0.2, "q_left": 0.6, "q_right": 1.0, "hole": 1.0, "hole_width": 0.12,
            "post": 0.25}


@app.function
def lesson_constants():
    """Values of the lesson: gamma and the clip of the IQL weights (src/configs, src/agents/iql_agent.py), tau = 0.9 (README)."""
    return {"gamma": 0.99, "tau": 0.9, "weight_cap": 100.0}


@app.function
def bump(x, center, width, noise=0.0):
    """Mean of exp(-(a - center)^2 / (2 width^2)) for a ~ N(x, noise^2). With noise = 0 it is the bump itself."""
    total = width**2 + noise**2
    return width / math.sqrt(total) * np.exp(-((np.asarray(x, dtype=float) - center) ** 2) / (2.0 * total))


@app.function
def true_value(x, noise=0.0):
    """Q(a): the chance that the cube arrives, averaged over a ~ N(x, noise^2)."""
    k = push_task()
    return k["q_left"] * bump(x, -k["d"], k["width"], noise) + k["q_right"] * bump(x, k["d"], k["width"], noise)


@app.function
def critic_value(x, b, noise=0.0):
    """The learned critic: exact near the data, plus a false bump of height b in the hole."""
    k = push_task()
    return true_value(x, noise) + b * bump(x, k["hole"], k["hole_width"], noise)


@app.function
def normal_cdf(x):
    """Phi(x), the CDF of N(0, 1), elementwise."""
    return 0.5 * (1.0 + np.vectorize(math.erf, otypes=[float])(np.asarray(x, dtype=float) / math.sqrt(2.0)))


@app.function
def demo_density(x, p):
    """Density of the demonstrated actions: share p on the right, 1 - p on the left."""
    k = push_task()
    z = lambda c: np.exp(-0.5 * ((np.asarray(x, dtype=float) - c) / k["spread"]) ** 2) / (k["spread"] * math.sqrt(2.0 * math.pi))
    return (1.0 - p) * z(-k["d"]) + p * z(k["d"])


@app.function
def demo_moments(p):
    """Mean and variance of the demonstrated actions."""
    k = push_task()
    return (2.0 * p - 1.0) * k["d"], 4.0 * p * (1.0 - p) * k["d"] ** 2 + k["spread"] ** 2


@app.function
def entropy_spread():
    """The spread of a 1-D Gaussian with the entropy -1/2, the target -|A|/2 of the lesson: e^-1 / sqrt(2 pi)."""
    return math.exp(-1.0) / math.sqrt(2.0 * math.pi)


@app.function
def action_grid(n=401):
    """The allowed actions."""
    return np.linspace(-1.0, 1.0, n)


@app.function
def gaussian_policy(alpha, b, p):
    """The mean mu of the best Gaussian policy N(mu, sigma^2): argmax of E[critic(a_pi)] - alpha E[(a_pi - a)^2].

    a is a demonstration and independent of a_pi, so the penalty is (mu - mean)^2 plus a constant. alpha can be an array.
    """
    grid = action_grid()
    value = critic_value(grid, b, entropy_spread())
    penalty = (grid - demo_moments(p)[0]) ** 2
    return grid[np.argmax(value - np.asarray(alpha, dtype=float)[..., None] * penalty, axis=-1)]


@app.function
def leave_hole_weight(b, p):
    """Estimate of the weight at which the Gaussian policy leaves the hole for the right side.

    Compare the two places with the penalty: value gap / gap of the squared distances to the mean demonstration.
    """
    k, mean, noise = push_task(), demo_moments(p)[0], entropy_spread()
    gap = float(critic_value(k["hole"], b, noise) - critic_value(k["d"], b, noise))
    return max(0.0, gap / ((k["hole"] - mean) ** 2 - (k["d"] - mean) ** 2))


@app.function
def loop_error(step_error, gamma):
    """Sum of a critic error that each Bellman target repeats: step_error (1 + gamma + gamma^2 + ...)."""
    return step_error / (1.0 - gamma)


@app.function
def expectile(values, weights, tau):
    """argmin_v E[|tau - 1(x < v)| (x - v)^2] for the values x with the given weights, by bisection on the slope."""
    x, w = np.asarray(values, dtype=float), np.asarray(weights, dtype=float)
    lo, hi = float(x.min()), float(x.max())
    for _ in range(60):
        v = 0.5 * (lo + hi)
        slope = float(np.sum(w * np.where(x < v, 1.0 - tau, tau) * (v - x)))
        lo, hi = (lo, v) if slope > 0.0 else (v, hi)
    return 0.5 * (lo + hi)


@app.function
def two_level_expectile(low, high, share, tau):
    """The expectile if the data holds only two values: `high` with the probability `share`, else `low`."""
    up, down = tau * share, (1.0 - tau) * (1.0 - share)
    return (up * high + down * low) / (up + down)


@app.function
def extraction(p, tau, alpha, b):
    """IQL on the toy: the value V, the weights of the demonstrations and the two policies that they give."""
    x = np.linspace(-1.0, 1.0, 801)
    mass = demo_density(x, p)
    mass = mass / mass.sum()
    q = critic_value(x, b)
    v = expectile(q, mass, tau)
    weight = np.minimum(np.exp(alpha * (q - v)), lesson_constants()["weight_cap"])
    new = mass * weight / float(np.sum(mass * weight))
    mean = float(new @ x)
    return {"x": x, "mass": mass, "new": new, "v": v, "weight": weight, "mean": mean,
            "copy": float(mass @ true_value(x)), "flexible": float(new @ true_value(x)), "gaussian": float(true_value(mean)),
            "right": float(new[x > 0.0].sum())}


@app.function
def even_noise(n=400):
    """The middle quantiles of N(0, 1) in n slices of equal probability, by bisection on Phi."""
    u = (np.arange(n) + 0.5) / n
    lo, hi = np.full(n, -8.0), np.full(n, 8.0)
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        below = normal_cdf(mid) < u
        lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
    return 0.5 * (lo + hi)


@app.function
def flow_action(z, p):
    """The exact flow policy in one dimension: the noise z goes to the action with the same quantile in the demonstrations."""
    k = push_task()
    x = np.linspace(-1.2, 1.2, 4801)
    cdf = (1.0 - p) * normal_cdf((x + k["d"]) / k["spread"]) + p * normal_cdf((x - k["d"]) / k["spread"])
    return np.interp(normal_cdf(z), cdf, x)


@app.function
def one_step_policy(copied, alpha, b):
    """FQL: for each noise draw, the action with the best critic(a) - alpha (a - copied action)^2.

    The one-step policy may map each noise draw to its own action, so the objective splits into one problem for each draw.
    """
    grid = action_grid()
    score = critic_value(grid, b)[None, :] - alpha * (grid[None, :] - np.asarray(copied, dtype=float)[:, None]) ** 2
    return grid[np.argmax(score, axis=1)]


@app.function
def shares(actions):
    """Where a set of actions goes: share at the post, share in the hole, mean true value."""
    k, a = push_task(), np.asarray(actions, dtype=float)
    return {"post": float(np.mean(np.abs(a) < k["post"])), "hole": float(np.mean(a > 0.5 * (k["d"] + k["hole"]))),
            "value": float(np.mean(true_value(a)))}


@app.function
def weight_axis():
    """The weights alpha of the two sweeps."""
    return np.concatenate([[0.0], np.geomspace(0.05, 20.0, 44)])


@app.function
def measured_sweep():
    """Final success in percent for each weight alpha, 8 seeds of 50 episodes: (alpha, mean, low, high) with 95 % intervals.

    Source: the block "sweep" of reinforcement_learning/offline_actor_critic/results/summary.json.
    """
    return {
        ("SAC+BC", "cube-single"): [(30, 66.75, 56.25, 77.5), (100, 92.25, 87.5, 96.5), (300, 94.25, 91.5, 96.5), (1000, 75.75, 64.5, 86.25)],
        ("IQL", "cube-single"): [(1, 91.5, 87.5, 94.5), (3, 80.75, 77.5, 84.0), (10, 84.0, 78.5, 89.5)],
        ("FQL", "cube-single"): [(30, 52.25, 40.75, 63.75), (100, 95.25, 92.0, 98.0), (300, 97.75, 95.25, 99.5), (1000, 94.25, 91.75, 96.5)],
        ("SAC+BC", "antsoccer"): [(1, 1.0, 0.0, 2.5), (3, 13.75, 9.25, 18.25), (10, 17.0, 11.0, 23.75), (30, 2.25, 1.0, 3.75)],
        ("IQL", "antsoccer"): [(1, 10.0, 4.5, 16.0), (3, 13.5, 9.25, 18.0), (10, 19.75, 13.5, 25.75)],
        ("FQL", "antsoccer"): [(1, 0.5, 0.0, 1.0), (3, 17.25, 10.5, 23.5), (10, 44.5, 36.5, 52.5), (30, 5.75, 3.25, 8.75)],
    }


@app.function
def measured_final():
    """Selected weight, final success in percent with its 95 % interval on 6 held-out seeds, and the logged squared distance.

    Source: the block "final" of reinforcement_learning/offline_actor_critic/results/summary.json. The distance is the mean
    squared difference between a policy action and the data action of the same state, at the last training step.
    """
    return {
        "cube-single": {"FQL": (100, 94.67, 90.67, 98.0, 0.0257), "SAC+BC": (300, 93.33, 90.33, 95.33, 0.0394), "IQL": (1, 90.33, 85.67, 93.67, 0.0177)},
        "antsoccer": {"FQL": (10, 41.0, 33.0, 51.0, 0.1836), "SAC+BC": (10, 14.67, 9.67, 20.33, 0.1218), "IQL": (10, 20.33, 13.67, 27.33, 0.1448)},
    }


@app.function
def teach_back_case():
    """The log of the teach-back question: share of right passes and the spread of the Gaussian policy."""
    return {"p": 0.5, "distance": 0.5}


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("What can a critic say about an action that the data never shows?",
         "Nothing reliable. No training target corrects it there, so the error can be large and positive. "
         "A policy that maximizes the critic looks for exactly these errors."),
        ("SAC+BC adds alpha E[($a_{\\pi}$ - a)${}^{2}$]. What does this penalty know about the demonstrations?",
         "Only their mean. The penalty equals (mu - mean)${}^{2}$ plus terms that do not depend on mu. "
         "With two ways to act, a large alpha puts the policy between them."),
        ("How does IQL avoid the critic outside the data?",
         "Its target uses V(s'), an expectile of Q over the actions of the data. No policy action enters a target. "
         "With tau = 0.5, V is the mean. With tau near 1, V comes close to the best value in the data."),
        ("IQL weights the demonstrations with exp(alpha A). Where can it still go wrong with a Gaussian actor?",
         "The actor fits one Gaussian to the weighted data, so its mean is a weighted mean of the actions. "
         "It lies between two ways to act until the weights remove one of them."),
        ("FQL also uses a squared distance. Why does it not average two ways to act?",
         "It compares the two policies at the same noise draw: ||$\\pi_{\\omega}$(s, z) - $\\pi_{v}$(s, z)||${}^{2}$. "
         "Each draw stays near its own copied action, not near the mean of all actions."),
        ("What happens to FQL when alpha grows without limit?",
         "It becomes the copy of the data, with both ways to act and their average value. It loses the improvement, but it is no bad average."),
        ("Your log shows a larger squared distance to the data for FQL than for SAC+BC. Is FQL further from the data?",
         "Not necessarily. A perfect copy with its own noise scores 2 Var(a). A policy at the mean scores about Var(a). "
         "So the mean, which no demonstration shows, gets the better score."),
        ("A Bellman target repeats a critic error of size e at each step. How large does it get?",
         "e / (1 - gamma). With gamma = 0.99 this is 100 e."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Offline data is fixed",
         "In offline RL, every reward and every next state that training sees comes from one fixed data set."),
        ("T2", "Squared distance: offset plus variance",
         "For every number c and random number X, the mean of (X - c)${}^{2}$ is (E[X] - c)${}^{2}$ + Var(X)."),
        ("T3", "Expectile: asymmetric squared loss",
         "The tau-expectile of X is the v that minimizes the mean of w (X - v)${}^{2}$. The weight w is tau above v, 1 - tau below."),
        ("T4", "Free terms: maximize each alone",
         "If each term of a sum has its own free choice, the sum is largest when each term is largest."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("H", "Critic guesses where data lacks", ["T1"]),
        ("P", "Penalty sees only the data mean", ["H", "T2"]),
        ("V", "IQL value stays inside data", ["H", "T3"]),
        ("F", "FQL: one problem per draw", ["P", "T4"]),
        ("G", "Near the data, both modes kept", ["V", "F"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "A critic learned only from logged actions. A policy maximizes it over all actions. Where does it end?",
         "Where the critic's error is largest", ["At the best logged action", "At the mean of the logged actions"],
         "The maximum picks the largest score, and the largest positive error sits where no data corrects it. "
         "In the toy below, the critic is highest near a = 1, in the hole. The best pass is at a = 0.5. "
         "If this was new, read [Offline RL](10_offline_rl.py), section 1."),
        ("footing", "X and X' are independent draws of one distribution with variance 0.01. What is the mean of (X - X')${}^{2}$?",
         "0.02", ["0", "0.01"],
         "X - X' has the mean 0, and the variances of independent terms add: 0.01 + 0.01 = 0.02. "
         "The answer 0 forgets that two draws of one distribution still differ. "
         "If this was new, read [Gaussians](../foundations/05_gaussians.py), section 3."),
        ("footing", "A flow policy copies demonstrations that pass left or right. Where do its actions land?",
         "On both passes", ["At the mean of the passes", "On the more common pass only"],
         "A flow turns each noise draw into an action of the data distribution, so it keeps both passes. "
         "A single Gaussian fit would sit at the mean instead. "
         "If this was new, read [Diffusion and flow matching](../learning/03_diffusion_flow.py), section 3."),
        (1, "Two passes at -0.5 and +0.5, or one narrow cloud at 0: same mean. How does the penalty pull mu?",
         "The same for both", ["Harder for the two passes", "Harder for the narrow cloud"],
         r"$\mathbb E[(a_\pi - a)^2] = (\mu - \mathbb E[a])^2 + \sigma^2 + \operatorname{Var}(a)$ (T2). "
         r"Only the first term depends on $\mu$, and it sees only the mean of the data. "
         "The tempting answer assumes that the penalty sees the shape of the data."),
        (1, "Half the demonstrations pass left, half right, and alpha = 20. Where does the SAC+BC policy stand?",
         "At the post, near a = 0", ["On the right pass, at a = 0.5", "In the hole, at a = 1"],
         r"A large $\alpha$ pulls $\mu$ to the mean of the data, here 0. That is the post, with a true value near 0.07. "
         "The answer 0.5 assumes that the penalty pulls towards the better pass."),
        (2, "tau = 0.9, and the data holds the values 0.6 and 1.0, half each. What is V?",
         "0.96", ["0.80", "1.00"],
         r"$V = \dfrac{0.9 \cdot 0.5 \cdot 1.0 + 0.1 \cdot 0.5 \cdot 0.6}{0.9 \cdot 0.5 + 0.1 \cdot 0.5} = 0.96$ (T3). "
         "0.80 is the mean, the expectile for tau = 0.5. 1.00 is the limit for tau near 1."),
        (2, "p = 0.3, tau = 0.9, alpha = 3: the weights put 57 % of the mass on the right pass. Where is the Gaussian mean?",
         "Near a = 0.07, at the post", ["Near a = 0.5, on the right pass", "Near a = -0.5, on the left pass"],
         "A Gaussian actor fits the weighted mean of all actions. Both passes still carry weight, so the mean lands between them. "
         "The answer 0.5 confuses the weighted demonstrations with the Gaussian fit to them."),
        (3, "Half and half, false promise 1.4, alpha = 20. Where do the one-step actions of FQL go?",
         "Close to their copied actions", ["Close to the mean of the data", "Into the hole at the edge"],
         r"Each draw solves its own problem (T4). A large $\alpha$ keeps it near its own copied action, on its own pass. "
         "The answer at the mean applies the SAC+BC partner, a random demonstration, to FQL."),
        (3, "A perfect copy of the data or the exact mean: which has the smaller squared distance to the data?",
         "The mean of the data", ["The perfect copy", "Both have the same"],
         r"The copy scores $2\operatorname{Var}(a)$, the mean scores $\operatorname{Var}(a)$ (T2). "
         "The tempting answer assumes that a smaller distance means a better copy."),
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
def test_the_penalty_sees_only_the_mean_of_the_data():
    # A double sum over a policy grid and a data grid, against (mu - mean)^2 + sigma^2 + Var(a).
    x = np.linspace(-2.0, 2.0, 2001)
    sigma = entropy_spread()
    for p in (0.2, 0.5, 0.85):
        data = demo_density(x, p)
        data = data / data.sum()
        mean, var = demo_moments(p)
        for mu in (-0.6, 0.0, 0.7):
            policy = np.exp(-0.5 * ((x - mu) / sigma) ** 2)
            policy = policy / policy.sum()
            cost = float(policy @ (x[:, None] - x[None, :]) ** 2 @ data)
            assert abs(cost - ((mu - mean) ** 2 + sigma**2 + var)) < 1e-9
        # One wide Gaussian with the same mean and variance costs the same at every mu: the penalty cannot see two modes.
        wide = np.exp(-0.5 * (x - mean) ** 2 / var)
        wide = wide / wide.sum()
        extra = [float((mu - x) ** 2 @ data - (mu - x) ** 2 @ wide) for mu in (-0.6, 0.0, 0.7)]
        assert max(extra) - min(extra) < 1e-2


@app.function
def test_the_spread_has_the_entropy_of_the_lesson():
    # Integrate -p log p on a grid. The target of the lesson for one action number is -1/2.
    sigma = entropy_spread()
    x = np.linspace(-12.0 * sigma, 12.0 * sigma, 40_001)
    p = np.exp(-0.5 * (x / sigma) ** 2) / (sigma * math.sqrt(2.0 * math.pi))
    assert abs(float(np.sum(-p * np.log(p)) * (x[1] - x[0])) + 0.5) < 1e-6


@app.function
def test_the_gaussian_policy_matches_a_sampled_objective():
    # Independent objective: average the critic and the squared distance over fixed policy and data samples, then take the
    # best mean. 20,000 even noise quantiles leave no sampling noise. The objective is flat at its top, so compare values.
    z = even_noise(20_000)
    grid = np.linspace(-1.0, 1.0, 81)
    for alpha, b, p in [(0.0, 1.4, 0.5), (0.2, 1.4, 0.5), (1.0, 1.4, 0.5), (5.0, 1.4, 0.5), (2.0, 0.0, 0.8)]:
        a = flow_action(z, p)
        rng = np.random.default_rng(0)
        pairs = rng.permutation(a)  # an independent demonstration for each policy sample
        score = [float(np.mean(critic_value(m + entropy_spread() * z, b) - alpha * (m + entropy_spread() * z - pairs) ** 2)) for m in grid]
        mine = float(gaussian_policy(alpha, b, p))
        # 0.05 is two grid steps. The one seeded pairing has a correlation below 0.005, so it moves the best mean by far less.
        assert abs(grid[int(np.argmax(score))] - mine) <= 0.05 + 1e-9


@app.function
def test_the_leave_hole_weight_matches_a_scan():
    scan = np.linspace(0.0, 6.0, 1201)
    for b in (1.0, 1.4, 2.0):
        for p in (0.3, 0.5, 0.7):
            in_hole = scan[gaussian_policy(scan, b, p) > 0.75]
            last = float(in_hole.max()) if in_hole.size else 0.0
            assert abs(last - leave_hole_weight(b, p)) < 0.1 + 0.15 * last


@app.function
def test_the_bellman_loop_sums_the_error():
    # A chain with zero reward: the true value is 0. Each target takes the critic of the next state, which is too high by e.
    for gamma, e in [(0.9, 0.2), (0.99, 0.05)]:
        q = 0.0
        for _ in range(int(40 / (1.0 - gamma))):
            q = gamma * q + e
        assert abs(q - loop_error(e, gamma)) < 1e-9


@app.function
def test_the_expectile_minimizes_its_loss():
    rng = np.random.default_rng(3)  # the test holds for every data set, so no false failure is possible
    x, w = rng.normal(size=60), rng.random(60)
    grid = np.linspace(x.min(), x.max(), 40_001)
    for tau in (0.5, 0.7, 0.9, 0.99):
        loss = sum(wi * np.abs(tau - (xi < grid)) * (xi - grid) ** 2 for xi, wi in zip(x, w))
        assert abs(grid[int(np.argmin(loss))] - expectile(x, w, tau)) < 2e-4
    assert abs(expectile(x, w, 0.5) - float(w @ x / w.sum())) < 1e-9
    # Two values: the closed form against the same search, and the limit tau -> 1.
    for share in (0.1, 0.5):
        for tau in (0.5, 0.9, 0.99):
            grid = np.linspace(0.6, 1.0, 40_001)
            loss = share * np.abs(tau - (1.0 < grid)) * (1.0 - grid) ** 2 + (1.0 - share) * np.abs(tau - (0.6 < grid)) * (0.6 - grid) ** 2
            assert abs(grid[int(np.argmin(loss))] - two_level_expectile(0.6, 1.0, share, tau)) < 2e-5
    assert two_level_expectile(0.6, 1.0, 0.1, 0.99999) > 0.999


@app.function
def test_the_hole_moves_the_maximum_but_not_the_expectile():
    x = np.linspace(-1.0, 1.0, 801)
    for p in (0.3, 0.5, 0.9):
        mass = demo_density(x, p)
        values = [expectile(critic_value(x, b), mass, 0.9) for b in (0.0, 2.0)]
        peaks = [float(critic_value(x, b).max()) for b in (0.0, 2.0)]
        assert abs(values[1] - values[0]) < 0.02 and peaks[1] - peaks[0] > 0.9


@app.function
def test_the_weights_solve_the_constrained_problem():
    # max_pi E_pi[Q] - KL(pi || data) / alpha over all distributions on 5 actions. Gradient ascent on the logits is the
    # independent solution. The cap is not active here.
    data, q, alpha = np.array([0.1, 0.3, 0.2, 0.25, 0.15]), np.array([0.2, 0.9, 0.1, 0.6, 1.0]), 3.0
    closed = data * np.exp(alpha * (q - 0.7))
    closed = closed / closed.sum()
    logits = np.zeros(5)
    for _ in range(20_000):
        pi = np.exp(logits - logits.max())
        pi = pi / pi.sum()
        slope = q - (np.log(pi / data) + 1.0) / alpha
        logits += 0.5 * pi * (slope - pi @ slope)
    assert np.allclose(pi, closed, atol=1e-6)


@app.function
def test_the_gaussian_actor_fits_the_weighted_mean():
    # Search the mean and the spread with the lowest weighted negative log-likelihood.
    r = extraction(0.5, 0.9, 3.0, 1.4)
    best = (np.inf, 0.0)
    for mu in np.linspace(-0.6, 0.6, 241):
        second = float(r["new"] @ (r["x"] - mu) ** 2)
        for sigma in np.linspace(0.1, 0.8, 141):
            best = min(best, (math.log(sigma) + second / (2.0 * sigma**2), mu))
    assert abs(best[1] - r["mean"]) <= 0.005


@app.function
def test_the_flow_action_solves_the_flow_equation():
    # Runge-Kutta on da/dt = E[action - noise | a_t] from t = 0 (noise) to t = 0.999, the convention of the lesson. The field
    # comes from Bayes' rule for two Gaussians. flow_action never uses it.
    k, p, z = push_task(), 0.35, np.linspace(-2.2, 2.2, 23)

    def field(x, t):
        var = (t * k["spread"]) ** 2 + (1.0 - t) ** 2
        logs = np.stack([np.log(w) - (x - t * c) ** 2 / (2.0 * var) for c, w in ((-k["d"], 1.0 - p), (k["d"], p))])
        post = np.exp(logs - logs.max(axis=0))
        post = post / post.sum(axis=0)
        means = np.stack([c + t * k["spread"] ** 2 / var * (x - t * c) for c in (-k["d"], k["d"])])
        action = np.sum(post * means, axis=0)
        return (action - x) / (1.0 - t)

    x, steps, end = z.copy(), 4000, 0.999
    h = end / steps
    for i in range(steps):
        t = i * h
        k1 = field(x, t)
        k2 = field(x + 0.5 * h * k1, t + 0.5 * h)
        k3 = field(x + 0.5 * h * k2, t + 0.5 * h)
        k4 = field(x + h * k3, t + h)
        x = x + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0
    assert np.max(np.abs(x - flow_action(z, p))) < 5e-3


@app.function
def test_each_noise_draw_solves_its_own_problem():
    # Gradient ascent from 41 starts for each draw. It never finds a better score than the closed search on the grid.
    copied = flow_action(np.array([-1.5, -0.3, 0.2, 1.0, 2.0]), 0.5)
    for alpha, b in [(0.5, 1.4), (3.0, 1.4), (10.0, 0.5)]:
        mine = one_step_policy(copied, alpha, b)
        score = lambda a, c: critic_value(a, b) - alpha * (a - c) ** 2  # noqa: B023
        for c, a_star in zip(copied, mine):
            a = np.linspace(-1.0, 1.0, 41)
            for _ in range(3000):
                a = np.clip(a + 2e-3 * (score(a + 1e-5, c) - score(a - 1e-5, c)) / 2e-5, -1.0, 1.0)
            assert abs(float(np.max(score(a, c))) - float(score(a_star, c))) < 2e-3


@app.function
def test_the_distillation_loss_bounds_the_wasserstein_distance():
    # In one dimension, sorting both samples gives the cheapest pairing. Equation (8) of the FQL paper: loss >= W2^2.
    z = np.random.default_rng(1).permutation(even_noise(400))  # sorted or not, the bound holds: no false failure
    copied = flow_action(z, 0.5)
    for alpha, b in [(0.3, 1.4), (1.0, 1.4), (8.0, 1.4)]:
        new = one_step_policy(copied, alpha, b)
        paired = float(np.mean((new - copied) ** 2))
        cheapest = float(np.mean((np.sort(new) - np.sort(copied)) ** 2))
        assert paired >= cheapest - 1e-12
    # The random pairing of SAC+BC: a perfect copy has the distance 0 to the data, but this pairing costs about 2 Var(a).
    shuffled = float(np.mean((np.random.default_rng(2).permutation(copied) - copied) ** 2))
    assert 0.8 < shuffled / (2.0 * demo_moments(0.5)[1]) < 1.2


@app.function
def test_a_perfect_copy_scores_twice_the_variance():
    # 200,000 seeded pairs of independent draws. The standard error of the mean squared distance is below 0.0013.
    # The tolerance 0.01 is over 7 standard errors: a false failure has a probability below 1e-12 for each p.
    rng = np.random.default_rng(4)
    for p in (0.3, 0.5):
        a, other = flow_action(rng.normal(size=200_000), p), flow_action(rng.normal(size=200_000), p)
        mean, var = demo_moments(p)
        assert abs(float(np.mean((a - other) ** 2)) - 2.0 * var) < 0.01
        assert abs(float(np.mean((a - mean) ** 2)) - var) < 0.01


@app.function
def test_quiz_answers():
    k, grid = push_task(), action_grid()
    # Footing: the critic with the false promise 1.4 is highest near a = 1, in the hole; the true value peaks at a = 0.5.
    assert float(grid[np.argmax(critic_value(grid, 1.4))]) > 0.9 and float(grid[np.argmax(true_value(grid))]) == k["d"]
    # Footing: two independent draws with variance 0.01 from 400,000 seeded pairs. (X - X')^2 / 0.02 is chi-square with
    # one degree of freedom, so the relative standard error is sqrt(2 / 400,000) = 0.22 %; a 2 % tolerance fails a
    # correct claim with a probability below 1e-12.
    rng = np.random.default_rng(5)
    gap = rng.normal(0.0, 0.1, 400_000) - rng.normal(0.0, 0.1, 400_000)
    assert abs(float(np.mean(gap**2)) / 0.02 - 1.0) < 0.02
    # Footing: the copied flow actions sit on both passes and never at the post.
    copied = flow_action(even_noise(400), 0.5)
    assert shares(copied)["post"] == 0.0 and np.mean(copied > 0.0) == 0.5
    # Section 1: the pull on mu, d/dmu E[(mu - a)^2] = 2 (mu - E[a]), is the same for two passes and a narrow cloud at 0.
    x = np.linspace(-2.0, 2.0, 2001)
    passes, cloud = demo_density(x, 0.5), np.exp(-0.5 * (x / k["spread"]) ** 2)
    pulls = []
    for data in (passes / passes.sum(), cloud / cloud.sum()):
        cost = lambda mu: float(data @ (mu - x) ** 2)  # noqa: B023
        pulls.append([(cost(mu + 1e-5) - cost(mu - 1e-5)) / 2e-5 for mu in (-0.6, 0.3, 0.9)])
    assert np.allclose(pulls[0], pulls[1], atol=1e-6)
    # Section 1: half and half, alpha = 20: mu at the post near 0, true value near 0.07.
    mu = float(gaussian_policy(20.0, 1.4, 0.5))
    assert abs(mu) < k["post"] and f"{mu:.0f}" in ("0", "-0") and f"{float(true_value(mu)):.2f}" == "0.07"
    # Section 2: tau = 0.9 on 0.6 and 1.0, half each, gives 0.96; tau = 0.5 gives the mean 0.80; tau -> 1 gives 1.00.
    assert f"{two_level_expectile(0.6, 1.0, 0.5, 0.9):.2f}" == "0.96"
    assert f"{two_level_expectile(0.6, 1.0, 0.5, 0.5):.2f}" == "0.80" and f"{two_level_expectile(0.6, 1.0, 0.5, 0.99999):.2f}" == "1.00"
    # Section 2: p = 0.3, tau = 0.9, alpha = 3: 57 % of the weighted mass on the right, the Gaussian mean near 0.07.
    r = extraction(0.3, 0.9, 3.0, 1.4)
    assert f"{100 * r['right']:.0f}" == "57" and f"{r['mean']:.2f}" == "0.07" and abs(r["mean"]) < k["post"]
    # Section 3: alpha = 20 keeps each one-step action near its copied action: no draw at the post or in the hole.
    draws = flow_action(even_noise(200), 0.5)
    moved = one_step_policy(draws, 20.0, 1.4)
    assert float(np.sqrt(np.mean((moved - draws) ** 2))) < 0.05 and shares(moved)["post"] == shares(moved)["hole"] == 0.0
    # Section 3: over all pairs of the even copy, the mean squared distance is 2 Var(a); the mean of the data scores Var(a).
    var = float(np.var(copied))
    assert abs(float(np.mean((copied[:, None] - copied[None, :]) ** 2)) - 2.0 * var) < 1e-12
    assert abs(float(np.mean((copied - copied.mean()) ** 2)) - var) < 1e-12 and var > 0.0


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
    # Plots: teal is the data, orange the error of the critic, dark gray the truth. Each method keeps one color:
    # SAC+BC blue, IQL magenta, FQL purple.
    UNCERTAINTY = {"light": "#b45b1b", "dark": "#ffad66"}
    DATA = {"light": "#147a68", "dark": "#5ed5bd"}
    WEIGHT = {"light": "#a23b78", "dark": "#f08bc2"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    return DATA, MODEL, ObservablePlot, TangleLatex, UNCERTAINTY, WEIGHT, mo


@app.cell(hide_code=True)
def _(mo):
    _d = push_task()["d"]
    mo.md(rf"""
    # Offline actor-critic: three answers to actions that the data never shows

    A robot learns from a fixed set of demonstrations and cannot try anything during training.
    Its critic scores actions, and its actor looks for the action with the best score.
    For an action that no demonstration shows, the score is a guess, and nothing corrects it.
    SAC+BC, IQL and FQL keep the actor away from such guesses in three different ways.

    | Where this idea lives in the repository | File |
    |:---|:---|
    | The lesson: three agents, two robot tasks, 176 training runs | [`reinforcement_learning/offline_actor_critic/README.md`](../../reinforcement_learning/offline_actor_critic/README.md) |
    | SAC+BC: `update_actor` with the penalty | [`sacbc_agent.py`](../../reinforcement_learning/offline_actor_critic/src/agents/sacbc_agent.py) |
    | IQL: `iql_expectile_loss` and the weighted actor | [`iql_agent.py`](../../reinforcement_learning/offline_actor_critic/src/agents/iql_agent.py) |
    | FQL: `get_bc_action` and `update_onestep_actor` | [`fql_agent.py`](../../reinforcement_learning/offline_actor_critic/src/agents/fql_agent.py) |
    | Why the maximum finds the errors, and CQL | [`interactive_math/rl/10_offline_rl.py`](10_offline_rl.py) |
    | How a flow turns noise into actions | [`interactive_math/learning/03_diffusion_flow.py`](../learning/03_diffusion_flow.py) |

    | Term | Meaning |
    |:---|:---|
    | actor, or policy $\pi$ | The network that chooses the action |
    | critic $\hat Q(a)$ | The network that predicts the return of an action |
    | behavior cloning (BC) | Training that copies the demonstrated actions |
    | hole | A range of actions that no demonstration shows |

    The toy of this notebook has one state and one action $a$. A gripper pushes a cube past a post.
    The number $a$ is the side offset of the push. Demonstrations pass on the left at ${-_d}$ or on the right at ${_d:+}$.
    $Q(a)$ is the true chance that the cube arrives.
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
    _k, _c = push_task(), lesson_constants()
    mo.md(rf"""
    ## 1. SAC+BC: a penalty on the distance to the data

    The right pass works with probability {_k["q_right"]:.1f}, the left pass with {_k["q_left"]:.1f}, and a push near 0 hits the post.
    No demonstration pushes at the edge $a = 1$, so no reward there corrects the critic (T1).
    The critic is right where the data is. At the edge it promises a value that is not real.
    An actor that maximizes the critic walks into this hole. How can it stay near the data?
    SAC+BC maximizes the critic and pays for the distance to a demonstrated action $a$ of the same state:

    $$\max_\pi\ \mathbb E[\hat Q(a_\pi)] - \alpha\, \mathbb E\big[(a_\pi - a)^2\big], \qquad a_\pi \sim \mathcal N(\mu, \sigma^2).$$

    The actor is one Gaussian. The entropy target of the lesson, $-\lvert A\rvert/2$, fixes its spread to $\sigma = {entropy_spread():.3f}$ here.
    The toy leaves out the $\tanh$ of the lesson and takes the best $\mu$ of the whole range.
    The lesson evaluates the policy at the center of its Gaussian, so the true value below is $Q(\mu)$.

    Why does one false score matter so much? In training, it does not stay alone. The next Bellman target contains it again.
    An error $e$ at every step adds up to $e/(1-\gamma)$, which is ${loop_error(1.0, _c["gamma"]):.0f}\,e$ for the $\gamma = {_c["gamma"]}$ of the lesson.

    Sources: the actor loss in the lesson, and the BC term of [Fujimoto and Gu (2021)](https://arxiv.org/abs/2106.06860), Eq. 2.
    Drag the colored numbers sideways. Click a number to type a value.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, TangleLatex, UNCERTAINTY, WEIGHT, mo):
    penalty_widget = mo.ui.anywidget(TangleLatex(
        latex=(
            r"\begin{aligned}"
            r"\mu &= \arg\max_{\mu}\ \mathbb E[\hat Q(a_\pi)] - \note{na}{\tangle{alpha}} \cdot \mathbb E[(a_\pi - a)^2] \\"
            r"\hat Q(a) &= Q(a) + \note{nb}{\tangle{b}} \cdot e^{-(a - 1)^2 / (2 \cdot 0.12^2)}, \quad P(\text{right}) = \note{np}{\tangle{p}}"
            r"\end{aligned}"
        ),
        parameters={
            "alpha": {"value": 5.0, "min_value": 0.0, "max_value": 20.0, "step": 0.1, "digits": 1, "color": WEIGHT},
            "b": {"value": 1.4, "min_value": 0.0, "max_value": 3.0, "step": 0.1, "digits": 1, "color": UNCERTAINTY},
            "p": {"value": 0.5, "min_value": 0.05, "max_value": 0.95, "step": 0.05, "digits": 2, "color": DATA},
        },
        notes={"na": "weight of the BC penalty", "nb": "false promise at the edge", "np": "share of right passes"},
        theme="light",
    ))
    return (penalty_widget,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, penalty_widget):
    _v, _v0, _k = penalty_widget.values, penalty_widget.committed_values, push_task()
    _alpha, _b, _p = float(_v["alpha"]), float(_v["b"]), float(_v["p"])
    _mu = float(gaussian_policy(_alpha, _b, _p))
    _mu0 = float(gaussian_policy(float(_v0["alpha"]), float(_v0["b"]), float(_v0["p"])))
    _x = np.linspace(-1.1, 1.1, 221)
    _line = lambda _ys, _name: [{"a": float(_q), "y": float(_y), "curve": _name} for _q, _y in zip(_x, _ys)]
    _pol = lambda _m: np.exp(-0.5 * ((_x - _m) / entropy_spread()) ** 2)
    _names = ["demonstrations", "SAC+BC policy", "true value Q", "critic"]
    toy_plot = ObservablePlot("""
        Plot.plot({
            width, height, marginTop: 28, marginBottom: 40, marginLeft: 40,
            color: { legend: true, domain: names, range: ["#147a68", "#246bce", "#222222", "#b45b1b"] },
            x: { domain: [-1.1, 1.1], label: "action a: side offset of the push" },
            y: { domain: [0, top], grid: true, label: "value (densities are scaled)" },
            marks: [
                Plot.rect([0], { x1: -post, x2: post, y1: 0, y2: top, fill: "#444444", fillOpacity: 0.08 }),
                Plot.text([0], { x: 0, y: top, text: () => "post", dy: 10, fill: "#444444" }),
                Plot.areaY(data, { x: "a", y: "y", fill: "#147a68", fillOpacity: 0.3 }),
                Plot.areaY(policy, { x: "a", y: "y", fill: "#246bce", fillOpacity: 0.3 }),
                Plot.line(critic, { x: "a", y: "y", stroke: "#b45b1b", strokeWidth: 2.4 }),
                Plot.line(truth, { x: "a", y: "y", stroke: "#222222", strokeWidth: 2.4 }),
                Plot.ruleX([before], { stroke: "#888888", strokeDasharray: "4,4", strokeWidth: 2 }),
                Plot.ruleX([mu], { stroke: "#246bce", strokeWidth: 3 }), Plot.ruleY([0]),
            ],
        })""",
        variables={"names": _names, "post": _k["post"], "top": float(max(1.25, critic_value(_x, _b).max() + 0.1)),
                   "data": _line(0.8 * demo_density(_x, _p) / demo_density(_k["d"], 1.0), _names[0]),
                   "policy": _line(0.5 * _pol(_mu), _names[1]), "truth": _line(true_value(_x), _names[2]),
                   "critic": _line(critic_value(_x, _b), _names[3]), "mu": _mu, "before": _mu0},
        width=530, height=320,
    )
    _alphas = weight_axis()
    _sweep = lambda _bb, _pp: [{"alpha": float(_a), "y": float(_q)} for _a, _q in zip(_alphas, true_value(gaussian_policy(_alphas, _bb, _pp)))]
    _copy = extraction(_p, 0.5, 0.0, _b)["copy"]
    sweep_plot = ObservablePlot("""
        Plot.plot({
            width, height, marginTop: 28, marginBottom: 40, marginLeft: 46,
            x: { type: "symlog", constant: 0.1, domain: [0, 20], ticks: [0, 0.1, 0.3, 1, 3, 10], tickFormat: "~g", label: "weight α of the penalty" },
            y: { domain: [0, 1.05], grid: true, label: "true value of the SAC+BC policy" },
            marks: [
                Plot.ruleY([copy], { stroke: "#147a68", strokeDasharray: "6,4", strokeWidth: 2 }),
                Plot.text([copy], { y: d => d, text: () => "mean of the data", frameAnchor: "right", dx: -4, dy: -8, fill: "#147a68" }),
                Plot.line(before, { x: "alpha", y: "y", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(rows, { x: "alpha", y: "y", stroke: "#246bce", strokeWidth: 2.8 }),
                Plot.dot(now, { x: "alpha", y: "y", fill: "#246bce", stroke: "white", r: 6.5 }), Plot.ruleY([0]),
            ],
        })""",
        variables={"rows": _sweep(_b, _p), "before": _sweep(float(_v0["b"]), float(_v0["p"])), "copy": _copy,
                   "now": [{"alpha": _alpha, "y": float(true_value(_mu))}]},
        width=480, height=320,
    )
    mo.vstack([
        penalty_widget,
        mo.hstack([toy_plot, sweep_plot], justify="start", align="end", gap=1),
        mo.md(r"""
        Left: the critic (orange) equals the truth (dark) on the data (teal) and not at the edge. The blue line is $\mu$.
        Right: the true value $Q(\mu)$ for every weight $\alpha$. The dot marks your $\alpha$.
        While you drag, the dashed gray lines keep the state from before the drag.
        """),
    ], gap=0.6)
    return


@app.cell(hide_code=True)
def _(mo, penalty_widget):
    _v, _k = penalty_widget.values, push_task()
    _alpha, _b, _p = float(_v["alpha"]), float(_v["b"]), float(_v["p"])
    _mu, (_mean, _var) = float(gaussian_policy(_alpha, _b, _p)), demo_moments(_p)
    _scan = weight_axis()
    _good = _scan[true_value(gaussian_policy(_scan, _b, _p)) > 0.9]
    _range = (rf"A true value above 0.9 needs $\alpha$ between about {_good.min():.2f} and {_good.max():.1f}." + (" Below this range the false promise wins." if _good.min() > 0 else "")
              if _good.size else "No weight gives a true value above 0.9.")
    _place = ("in the hole at the edge" if _mu > 0.75 else "at the post, between the two passes" if abs(_mu) < _k["post"]
              else "on the right pass" if _mu > 0 else "on the left pass")
    mo.md(rf"""
    **Analogy.** Half of your guides walk around the lake on the left, half on the right.
    The advice "stay close to the average guide" leads into the water.

    **Do.** Predict first, then drag to check:

    1. Drag $\alpha$ from 20 down to 0. Name the three places where the blue line stops.
    2. Set $\alpha = 5$ and raise $p$ to 0.95. Why does the same penalty now do no harm?
    3. Set $\alpha = 0.5$ and raise the false promise. When does the policy jump to the edge?

    **Observe.** The policy stands at $\mu = {_mu:+.2f}$, {_place}. The critic says ${float(critic_value(_mu, _b)):.2f}$, the truth is ${float(true_value(_mu)):.2f}$.
    {_range}
    The estimate of the first derivation for this edge is $\alpha \approx {leave_hole_weight(_b, _p):.2f}$.

    The penalty has a simple form (T2), because the policy draws $a_\pi$ without a look at the demonstration $a$:

    $$\mathbb E\big[(a_\pi - a)^2\big] = (\mu - \mathbb E[a])^2 + \sigma^2 + \operatorname{{Var}}(a) = (\mu - ({_mean:+.2f}))^2 + {entropy_spread() ** 2:.3f} + {_var:.3f}.$$

    Only the first term depends on $\mu$. So the penalty knows the mean of the demonstrations and nothing else about them.
    It cannot tell two separate passes from one wide cloud with the same mean.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_penalty = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_penalty])
    return (check_penalty,)


@app.cell(hide_code=True)
def _(check_penalty, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_penalty.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    _c = lesson_constants()
    mo.md(rf"""
    ## 2. IQL: learn the best value that the data shows

    Section 1 sits between two failures. Too little penalty lets the hole win. With two passes, too much ends at the post.
    The false promise enters through the Bellman target. Can the target avoid the actions of the policy?
    IQL never asks the critic about an action of the policy. It learns a value $V$ from the demonstrated actions alone.
    $V$ is an *expectile* of $\hat Q$ (T3). It minimizes a squared loss with the weight $\tau$ above and $1 - \tau$ below.
    For $\tau = 0.5$ it is the mean. For $\tau \to 1$ it goes to the best value in the data.
    The critic target is $r + \gamma V(s')$, so no false promise enters it.

    The actor must still improve on the data without leaving it. So it copies the demonstrations with weights.
    A better action counts more:

    $$w(a) = \min\big(e^{{\alpha\,(\hat Q(a) - V)}},\ {_c["weight_cap"]:.0f}\big), \qquad \max_\pi\ \mathbb E_{{a \sim \mathcal D}}\big[w(a)\,\log \pi(a)\big].$$

    Here $\alpha$ is an inverse temperature: 0 gives plain copying, and a large value keeps only the best actions.
    It has another meaning than the penalty weight of section 1. The lesson uses $\tau = {_c["tau"]}$.
    Sources: [Kostrikov et al. (2021)](https://arxiv.org/abs/2110.06169), Eqs. 5 to 7, and
    [Peng et al. (2019)](https://arxiv.org/abs/1910.00177), Eq. 8, for the weights.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, TangleLatex, WEIGHT, mo):
    iql_widget = mo.ui.anywidget(TangleLatex(
        latex=(
            r"\begin{aligned}"
            r"V &= \arg\min_v\ \mathbb E_{a \sim \mathcal D}\big[\,\lvert \note{nt}{\tangle{tau}} - \mathbf 1(\hat Q(a) < v)\rvert\,(\hat Q(a) - v)^2\big] \\"
            r"w(a) &= \min\big(e^{\,\note{na}{\tangle{alpha}} \,\cdot\, (\hat Q(a) - V)},\ 100\big), \quad P(\text{right}) = \note{np}{\tangle{p}}"
            r"\end{aligned}"
        ),
        parameters={
            "tau": {"value": 0.9, "min_value": 0.5, "max_value": 0.99, "step": 0.01, "digits": 2, "color": MODEL},
            "alpha": {"value": 3.0, "min_value": 0.0, "max_value": 30.0, "step": 0.5, "digits": 1, "color": WEIGHT},
            "p": {"value": 0.3, "min_value": 0.05, "max_value": 0.95, "step": 0.05, "digits": 2, "color": DATA},
        },
        notes={"nt": r"expectile $\tau$: 0.5 is the mean", "na": "inverse temperature of the weights",
               "np": "share of right passes"},
        theme="light",
    ))
    return (iql_widget,)


@app.cell(hide_code=True)
def _(ObservablePlot, iql_widget, mo):
    _v, _v0, _k = iql_widget.values, iql_widget.committed_values, push_task()
    _hole = 1.4
    _r = extraction(float(_v["p"]), float(_v["tau"]), float(_v["alpha"]), _hole)
    _r0 = extraction(float(_v0["p"]), float(_v0["tau"]), float(_v0["alpha"]), _hole)
    _taus = np.linspace(0.5, 0.99, 50)
    _q = critic_value(_r["x"], _hole)
    _curve = lambda _res: [{"tau": float(_t), "v": expectile(_q, _res["mass"], float(_t))} for _t in _taus]
    _best = float(critic_value(_k["d"], _hole))
    value_plot = ObservablePlot("""
        Plot.plot({
            width, height, marginTop: 28, marginBottom: 40, marginLeft: 46,
            x: { domain: [0.5, 1.0], label: "expectile τ" },
            y: { domain: [0.5, 1.55], grid: true, label: "value for the Bellman target" },
            marks: [
                Plot.ruleY([promise], { stroke: "#b45b1b", strokeWidth: 2 }),
                Plot.text([promise], { y: d => d, text: () => "maximum of the critic over all actions: the hole", frameAnchor: "left", dx: 6, dy: -8, fill: "#b45b1b" }),
                Plot.ruleY([best], { stroke: "#222222", strokeDasharray: "6,4", strokeWidth: 2 }),
                Plot.text([best], { y: d => d, text: () => "value of the right pass", frameAnchor: "left", dx: 6, dy: -8, fill: "#222222" }),
                Plot.line(before, { x: "tau", y: "v", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(rows, { x: "tau", y: "v", stroke: "#a23b78", strokeWidth: 2.8 }),
                Plot.dot(now, { x: "tau", y: "v", fill: "#a23b78", stroke: "white", r: 6.5 }),
            ],
        })""",
        variables={"rows": _curve(_r), "before": _curve(_r0), "now": [{"tau": float(_v["tau"]), "v": _r["v"]}],
                   "best": _best, "promise": float(_q.max())},
        width=430, height=310,
    )
    _density = lambda _m: _m / (_r["x"][1] - _r["x"][0])
    _rows = lambda _m: [{"a": float(_a), "y": float(_y)} for _a, _y in zip(_r["x"][::4], _density(_m)[::4])]
    _names = ["demonstrations", "weighted demonstrations", "mean of the Gaussian actor"]
    weight_plot = ObservablePlot("""
        Plot.plot({
            width, height, marginTop: 28, marginBottom: 40, marginLeft: 40,
            color: { legend: true, domain: names, range: ["#147a68", "#a23b78", "#246bce"] },
            x: { domain: [-1.1, 1.1], label: "action a: side offset of the push" },
            y: { domain: [0, 5.2], grid: true, label: "density" },
            marks: [
                Plot.rect([0], { x1: -post, x2: post, y1: 0, y2: 5.2, fill: "#444444", fillOpacity: 0.08 }),
                Plot.text([0], { x: 0, y: 5.2, text: () => "post", dy: 10, fill: "#444444" }),
                Plot.areaY(data, { x: "a", y: "y", fill: "#147a68", fillOpacity: 0.3 }),
                Plot.line(before, { x: "a", y: "y", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(weighted, { x: "a", y: "y", stroke: "#a23b78", strokeWidth: 2.6 }),
                Plot.ruleX([mean], { stroke: "#246bce", strokeWidth: 3 }), Plot.ruleY([0]),
            ],
        })""",
        variables={"names": _names, "data": _rows(_r["mass"]), "weighted": _rows(_r["new"]), "before": _rows(_r0["new"]),
                   "mean": _r["mean"], "post": _k["post"]},
        width=570, height=310,
    )
    mo.vstack([
        iql_widget,
        mo.hstack([value_plot, weight_plot], justify="start", align="end", gap=1),
        mo.md(rf"""
        Left: $V$ (magenta) for every $\tau$. The orange line is what a free maximum would put into the target.
        Right: the weights turn the teal density into the magenta one. The blue line is the mean of a Gaussian actor.
        The false promise is fixed at {_hole}. While you drag, the dashed gray lines keep the state from before the drag.
        """),
    ], gap=0.6)
    return


@app.cell(hide_code=True)
def _(iql_widget, mo):
    _v, _k = iql_widget.values, push_task()
    _p, _tau, _alpha = float(_v["p"]), float(_v["tau"]), float(_v["alpha"])
    _r = extraction(_p, _tau, _alpha, 1.4)
    _two = two_level_expectile(_k["q_left"], _k["q_right"], _p, _tau)
    _ratio = math.exp(_alpha * (_k["q_right"] - _k["q_left"]))
    _verdict = ("That is at the post." if abs(_r["mean"]) < _k["post"] else "That is a pass from the demonstrations."
                if abs(abs(_r["mean"]) - _k["d"]) < 0.1 else "That is between a pass and the post.")
    mo.md(rf"""
    **Analogy.** A coach who may not test new moves ranks the moves on tape and shows the best ones more often.
    The coach never invents a move. But a student who imitates the average of two moves does.

    **Do.** Predict first, then drag to check:

    1. Drag $\tau$ to 0.5. Which number is $V$ now, and is it a good estimate of the best pass?
    2. Set $p = 0.05$. Which $\tau$ brings $V$ above 0.8, although only one demonstration in twenty passes on the right?
    3. Raise $\alpha$ until the blue line leaves the post. What happened to the left peak?

    **Observe.** $V = {_r["v"]:.3f}$. The mean value of the demonstrations is ${_r["copy"]:.3f}$.
    If the data held only the two values {_k["q_left"]} and {_k["q_right"]}, the closed form would give ${_two:.3f}$.
    It is $V = \dfrac{{\tau p\, q_R + (1-\tau)(1-p)\, q_L}}{{\tau p + (1-\tau)(1-p)}}$, with $q_L = {_k["q_left"]}$ and $q_R = {_k["q_right"]}$.
    Near the peaks, a right pass gets ${_ratio:.1f}$ times the weight of a left pass. The cap can lower this factor.

    | Policy | Right passes | True value |
    |:---|---:|---:|
    | copy of the demonstrations | {100 * _p:.0f} % | {_r["copy"]:.2f} |
    | weighted demonstrations, with any shape | {100 * _r["right"]:.0f} % | {_r["flexible"]:.2f} |
    | one Gaussian at $\mu = {_r["mean"]:+.2f}$ | | {_r["gaussian"]:.2f} |

    {_verdict} The value $V$ is safe for every $\tau$. The Gaussian actor is not: its mean is the weighted mean of all passes.
    The lesson uses such an actor. So IQL solves the problem of the critic, and the problem of the two modes stays.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_iql = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_iql])
    return (check_iql,)


@app.cell(hide_code=True)
def _(check_iql, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_iql.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. FQL: compare with your own copy, not with the mean

    Section 2 keeps the critic safe, but its Gaussian actor still lands between two passes.
    The cause sits in section 1: a squared distance to all demonstrations sees only their mean (T2).
    Can each action keep its own pass? FQL trains two policies. A *flow policy* $\pi_v$ copies the demonstrations. It turns a noise draw $z$ into an action, with both passes.
    [Notebook 03 on flows](../learning/03_diffusion_flow.py) shows how. No critic touches this policy.
    A *one-step policy* $\pi_\omega$ gets the same noise. It maximizes the critic and stays close to the copied action:

    $$\max_{\pi_\omega}\ \mathbb E_z\Big[\hat Q\big(\pi_\omega(z)\big) - \alpha\,\big(\pi_\omega(z) - \pi_v(z)\big)^2\Big].$$

    The penalty is again a squared distance. The difference is the partner.
    SAC+BC compares its action with a random demonstration. FQL compares it with the copied action of the same $z$.
    So each noise draw solves its own small problem (T4), and a left draw never pays for the right pass.

    The toy uses the exact flow: in one dimension, $z$ goes to the action with the same quantile.
    Source: [Park et al. (2025)](https://arxiv.org/abs/2502.02538), Eqs. 7 to 9. The lesson uses 10 Euler steps for $\pi_v$.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, TangleLatex, UNCERTAINTY, WEIGHT, mo):
    fql_widget = mo.ui.anywidget(TangleLatex(
        latex=(
            r"\begin{aligned}"
            r"\pi_\omega(z) &= \arg\max_a\ \hat Q(a) - \note{na}{\tangle{alpha}} \cdot \big(a - \pi_v(z)\big)^2 \\"
            r"\hat Q(a) &= Q(a) + \note{nb}{\tangle{b}} \cdot e^{-(a - 1)^2 / (2 \cdot 0.12^2)}, \quad P(\text{right}) = \note{np}{\tangle{p}}"
            r"\end{aligned}"
        ),
        parameters={
            "alpha": {"value": 5.0, "min_value": 0.0, "max_value": 20.0, "step": 0.1, "digits": 1, "color": WEIGHT},
            "b": {"value": 1.4, "min_value": 0.0, "max_value": 3.0, "step": 0.1, "digits": 1, "color": UNCERTAINTY},
            "p": {"value": 0.5, "min_value": 0.05, "max_value": 0.95, "step": 0.05, "digits": 2, "color": DATA},
        },
        notes={"na": "weight of the distillation penalty", "nb": "false promise at the edge", "np": "share of right passes"},
        theme="light",
    ))
    return (fql_widget,)


@app.cell(hide_code=True)
def _():
    noise_draws = even_noise(200)
    return (noise_draws,)


@app.cell(hide_code=True)
def _(ObservablePlot, fql_widget, mo, noise_draws):
    _v, _v0, _k = fql_widget.values, fql_widget.committed_values, push_task()
    _alpha, _b, _p = float(_v["alpha"]), float(_v["b"]), float(_v["p"])
    _copied = flow_action(noise_draws, _p)
    fql_actions = one_step_policy(_copied, _alpha, _b)
    _old = one_step_policy(flow_action(noise_draws, float(_v0["p"])), float(_v0["alpha"]), float(_v0["b"]))
    fql_mu = float(gaussian_policy(_alpha, _b, _p))
    _gauss = np.clip(fql_mu + entropy_spread() * noise_draws, -1.0, 1.0)
    _names = ["copied action π_v", "one-step action π_ω", "SAC+BC action"]
    _rows = lambda _ys, _n: [{"z": float(_z), "a": float(_y), "kind": _n} for _z, _y in zip(noise_draws, _ys)]
    map_plot = ObservablePlot("""
        Plot.plot({
            width, height, marginTop: 28, marginBottom: 40, marginLeft: 44,
            color: { legend: true, domain: names, range: ["#147a68", "#6f5cbd", "#246bce"] },
            x: { domain: [-2.9, 2.9], label: "noise draw z" },
            y: { domain: [-1.08, 1.08], grid: true, label: "action a" },
            marks: [
                Plot.rect([0], { x1: -2.9, x2: 2.9, y1: -post, y2: post, fill: "#444444", fillOpacity: 0.10 }),
                Plot.text([0], { x: -2.85, y: 0, text: () => "post", textAnchor: "start", fill: "#444444" }),
                Plot.dot(before, { x: "z", y: "a", r: 1.6, fill: "#aaaaaa" }),
                Plot.dot(gauss, { x: "z", y: "a", r: 2, fill: "#246bce" }),
                Plot.dot(copied, { x: "z", y: "a", r: 3.2, stroke: "#147a68", strokeOpacity: 0.7 }),
                Plot.dot(mine, { x: "z", y: "a", r: 2.4, fill: "#6f5cbd" }),
            ],
        })""",
        variables={"names": _names, "copied": _rows(_copied, _names[0]), "mine": _rows(fql_actions, _names[1]),
                   "gauss": _rows(_gauss, _names[2]), "before": _rows(_old, _names[1]), "post": _k["post"]},
        width=520, height=320,
    )
    _alphas = weight_axis()
    _ends = ["FQL", "SAC+BC"]
    _fql = lambda _bb, _pp: [shares(one_step_policy(flow_action(noise_draws, _pp), float(_a), _bb))["value"] for _a in _alphas]
    _curve = lambda _ys, _n: [{"alpha": float(_a), "y": float(_y), "kind": _n} for _a, _y in zip(_alphas, _ys)]
    compare_plot = ObservablePlot("""
        Plot.plot({
            width, height, marginTop: 28, marginBottom: 40, marginLeft: 46,
            color: { legend: true, domain: names, range: ["#6f5cbd", "#246bce"] },
            x: { type: "symlog", constant: 0.1, domain: [0, 20], ticks: [0, 0.1, 0.3, 1, 3, 10], tickFormat: "~g", label: "weight α of the penalty" },
            y: { domain: [0, 1.05], grid: true, label: "true value of the policy" },
            marks: [
                Plot.ruleY([copy], { stroke: "#147a68", strokeDasharray: "6,4", strokeWidth: 2 }),
                Plot.ruleX([now], { stroke: "#a23b78", strokeWidth: 1.5 }),
                Plot.line(before, { x: "alpha", y: "y", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(rows, { x: "alpha", y: "y", z: "kind", stroke: "kind", strokeWidth: 2.8 }),
                Plot.dot(points, { x: "alpha", y: "y", fill: "kind", stroke: "white", r: 6.5 }), Plot.ruleY([0]),
            ],
        })""",
        variables={
            "names": _ends, "now": _alpha, "copy": shares(_copied)["value"],
            "rows": _curve(_fql(_b, _p), _ends[0]) + _curve(true_value(gaussian_policy(_alphas, _b, _p)), _ends[1]),
            "before": _curve(_fql(float(_v0["b"]), float(_v0["p"])), _ends[0]),
            "points": [{"alpha": _alpha, "y": shares(fql_actions)["value"], "kind": _ends[0]},
                       {"alpha": _alpha, "y": float(true_value(fql_mu)), "kind": _ends[1]}],
        },
        width=480, height=320,
    )
    mo.vstack([
        fql_widget,
        mo.hstack([map_plot, compare_plot], justify="start", align="end", gap=1),
        mo.md(r"""
        Left: each dot is one noise draw. Teal circles are the copied actions, purple dots the one-step actions.
        The blue line is the Gaussian policy of section 1 with the same $\alpha$, including its spread.
        Right: the true value of both policies for every $\alpha$. The dashed teal line is the value of the copy.
        While you drag, the gray marks keep the one-step policy from before the drag.
        """),
    ], gap=0.6)
    return fql_actions, fql_mu


@app.cell(hide_code=True)
def _(fql_actions, fql_mu, fql_widget, mo, noise_draws):
    _v = fql_widget.values
    _alpha, _b, _p = float(_v["alpha"]), float(_v["b"]), float(_v["p"])
    _copied = flow_action(noise_draws, _p)
    _f, _c = shares(fql_actions), shares(_copied)
    _moved = float(np.sqrt(np.mean((fql_actions - _copied) ** 2)))
    _crossed = float(np.mean((fql_actions > 0.0) & (_copied < 0.0)))
    _mean, _var = demo_moments(_p)
    _scan = weight_axis()
    _values = np.array([shares(one_step_policy(_copied, float(_a), _b))["value"] for _a in _scan])
    _gaussian = true_value(gaussian_policy(_scan, _b, _p))
    _text = lambda _ys: rf"{_ys.max():.2f}, at $\alpha = {_scan[int(np.argmax(_ys))]:.2f}$,"
    mo.md(rf"""
    **Analogy.** Each guide keeps their own way around the lake and may improve it by a few steps.
    Nobody has to walk where the average guide would stand.

    **Do.** Predict first, then drag to check:

    1. Drag $\alpha$ to 20. Where do the purple dots go, and where does the blue line go?
    2. Lower $\alpha$ slowly from 5. Which purple dots jump to the edge first, and why those?
    3. Set the false promise to 0 and $\alpha$ to 0.3. What do the left draws do now?

    **Observe.** The one-step policy moves the copied actions by ${_moved:.3f}$ (root mean square). {100 * _crossed:.0f} % of all draws change from left to right.

    | With $\alpha = {_alpha:.1f}$ | At the post | In the hole | True value |
    |:---|---:|---:|---:|
    | copy of the data, $\pi_v$ | {100 * _c["post"]:.0f} % | {100 * _c["hole"]:.0f} % | {_c["value"]:.2f} |
    | FQL, $\pi_\omega$ | {100 * _f["post"]:.0f} % | {100 * _f["hole"]:.0f} % | {_f["value"]:.2f} |
    | SAC+BC, evaluated at $\mu = {fql_mu:+.2f}$ | | | {float(true_value(fql_mu)):.2f} |

    The best true value over all weights is {_text(_values)} for FQL and {_text(_gaussian)} for SAC+BC.
    At $\alpha = 20$ they are {_values[-1]:.2f} and {float(_gaussian[-1]):.2f}.
    So the flow does not buy a higher peak in this toy. It buys safety: too much penalty ends at the copy, not at the post.
    Too little penalty hurts both, because both maximize the same critic.

    A log can hide this. A perfect copy with its own noise has the mean squared distance $2\operatorname{{Var}}(a) = {2 * _var:.3f}$ to the data.
    The exact mean of the data has $\operatorname{{Var}}(a) = {_var:.3f}$. The useless action gets the better score.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_fql = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_fql])
    return (check_fql,)


@app.cell(hide_code=True)
def _(check_fql, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_fql.value)})
    return


@app.cell(hide_code=True)
def _(ObservablePlot, mo):
    _sweep, _final = measured_sweep(), measured_final()
    _agents, _tasks = ["SAC+BC", "IQL", "FQL"], ["cube-single", "antsoccer"]
    _plots = []
    for _task in _tasks:
        _rows = [{"agent": _a, "alpha": _w, "y": _m, "lo": _lo, "hi": _hi} for _a in _agents for _w, _m, _lo, _hi in _sweep[(_a, _task)]]
        _plots.append(ObservablePlot("""
            Plot.plot({
                width, height, marginTop: 30, marginBottom: 40, marginLeft: 46,
                color: { legend: true, domain: agents, range: ["#246bce", "#a23b78", "#6f5cbd"] },
                x: { type: "log", domain: range, ticks: [1, 3, 10, 30, 100, 300, 1000], tickFormat: "d", label: task + ": weight α" },
                y: { domain: [0, 100], grid: true, label: "final success in %" },
                marks: [
                    Plot.ruleX(rows, { x: "alpha", y1: "lo", y2: "hi", stroke: "agent", strokeWidth: 2, strokeOpacity: 0.6 }),
                    Plot.line(rows, { x: "alpha", y: "y", z: "agent", stroke: "agent", strokeWidth: 2.4 }),
                    Plot.dot(rows, { x: "alpha", y: "y", fill: "agent", r: 4.5 }), Plot.ruleY([0]),
                ],
            })""",
            variables={"rows": _rows, "agents": _agents, "task": _task, "range": [0.8, 1250] if _task == _tasks[0] else [0.8, 38]},
            width=500, height=300,
        ))
    _table = "\n    ".join(
        f"| {_task} | {_agent} | {_w} | {_m:.1f} % [{_lo:.1f}, {_hi:.1f}] | {_d:.3f} |"
        for _task in _tasks for _agent, (_w, _m, _lo, _hi, _d) in _final[_task].items())
    _pct = lambda _y: f"{_y + 1e-6:.1f}"  # 94.25 prints as 94.3, as in the tables of the lesson
    _cube = lambda _a: _sweep[(_a, "cube-single")][-1]
    _ant = lambda _a: _sweep[(_a, "antsoccer")][-1]
    mo.vstack([
        mo.md(r"""
        ## 4. What the lesson measured, and what the toy does not show

        The lesson trained the three agents on two simulated robot tasks, with several weights $\alpha$.
        `cube-single` moves a cube with an arm. In `antsoccer`, a walking robot brings a ball to a goal.
        Both tasks come from OGBench ([Park et al. (2024)](https://arxiv.org/abs/2410.20092)).
        Each point is the mean of 8 training runs with its 95 % interval.
        The $\alpha$ of IQL is an inverse temperature, so compare its curve only with itself.
        """),
        mo.hstack(_plots, justify="start", align="end", gap=1),
        mo.md(rf"""
    The table uses the selected weight and the 6 seeds that took no part in its selection. The last column is the mean squared distance to the data action.

    | Task | Agent | $\alpha$ | Final success [95 % interval] | Distance to the data |
    |:---|:---|---:|---:|---:|
    {_table}

    Source: [`results/summary.json`](../../reinforcement_learning/offline_actor_critic/results/summary.json) of the lesson.

    | Prediction of the toy | Measurement |
    |:---|:---|
    | Too little and too much penalty both hurt SAC+BC. | Yes, on both tasks. |
    | Too much penalty hurts FQL less. | On `cube-single` at $\alpha = 1000$: FQL {_pct(_cube("FQL")[1])} %, SAC+BC {_pct(_cube("SAC+BC")[1])} %. On `antsoccer` at $\alpha = 30$ both fail: {_pct(_ant("FQL")[1])} % and {_pct(_ant("SAC+BC")[1])} %. |
    | A policy with a larger distance to the data can be the better one. | On `antsoccer`, FQL has the largest distance and the highest success. |

    The toy has limits:

    - Its critic is given. In training, the actor also shapes the targets of the critic.
    - A network maps nearby noise draws to nearby actions. So the real $\pi_\omega$ cannot jump from one pass to the other, and some draws land between them.
    - Its data is good enough to copy. On `antsoccer`, FQL reaches only {_pct(_ant("FQL")[1])} % at $\alpha = 30$, its largest weight.
    - The scale of $\alpha$ depends on the scale of $Q$. The toy has values from 0 to 1. The returns of the lesson lie between -100 and 0.
    - The lesson did not measure how many modes its data has. So the lead of FQL on `antsoccer` agrees with the toy, but does not prove the cause.
        """),
    ], gap=0.6)
    return


@app.cell(hide_code=True)
def _(mo):
    _k = push_task()
    mo.accordion({
        "Derivation: the penalty knows only the mean, and the weight that leaves the hole": mo.md(rf"""
        Why expand the penalty? Its pull on $\mu$ shows what the actor learns from the data.
        The policy action is $a_\pi = \mu + \sigma\varepsilon$, with $\varepsilon \sim \mathcal N(0, 1)$. The demonstration $a$ is independent of it.
        Apply T2 twice: first with $c = a_\pi$ over the demonstration, then over the policy draw. Equivalently, add and subtract the means, then square. The mixed terms have the mean 0:

        $$\mathbb E[(a_\pi - a)^2] = (\mu - \mathbb E[a])^2 + \sigma^2 + \operatorname{{Var}}(a).$$

        Two data sets with the same mean give the same pull on $\mu$, whatever their shape is.

        Why compare two places? The policy jumps from one to the other at some weight.
        Compare the hole at $h = {_k["hole"]:.0f}$ and the right pass at $d = {_k["d"]}$.
        Write $\bar Q$ for the critic, averaged over the spread $\sigma$. The policy leaves the hole when

        $$\bar Q(h) - \alpha (h - \mathbb E[a])^2 < \bar Q(d) - \alpha (d - \mathbb E[a])^2
          \quad\Longleftrightarrow\quad \alpha > \frac{{\bar Q(h) - \bar Q(d)}}{{(h - \mathbb E[a])^2 - (d - \mathbb E[a])^2}}.$$

        The best $\mu$ moves a little away from $h$ and $d$, so this is an estimate. The average over the spread has a closed form.
        A bump of width $w$ becomes a bump of width $\sqrt{{w^2 + \sigma^2}}$ with the height factor $w/\sqrt{{w^2+\sigma^2}}$.
        Tests: `test_the_penalty_sees_only_the_mean_of_the_data`, `test_the_gaussian_policy_matches_a_sampled_objective`,
        `test_the_leave_hole_weight_matches_a_scan`.
        """),
        "Derivation: the spread from the entropy target, and the error in the Bellman loop": mo.md(r"""
        Why fix the spread? The toy needs the $\sigma$ that the actor of the lesson ends with.
        A Gaussian in one dimension has the entropy $\frac12 \ln(2\pi e\,\sigma^2)$.
        The lesson tunes the entropy to $-\lvert A\rvert/2$, so each action number gets $-\frac12$ if all of them share it equally:

        $$\ln(2\pi e\,\sigma^2) = -1 \quad\Longrightarrow\quad \sigma = \frac{e^{-1}}{\sqrt{2\pi}}.$$

        The lesson squeezes the action with $\tanh$, which changes the entropy. The toy ignores this.

        Why does a small error grow? Each target reuses the critic. Let it use an action whose score is too high by $e$ at every step.
        The error of the critic then follows $E \leftarrow \gamma E + e$. Its fixed point is $E = e/(1-\gamma)$.
        Tests: `test_the_spread_has_the_entropy_of_the_lesson`, `test_the_bellman_loop_sums_the_error`.
        """),
        "Derivation: the expectile between the mean and the best value": mo.md(r"""
        Why set a slope to 0? The expectile is the minimum of a loss (T3).
        The loss $\mathbb E\big[\lvert\tau - \mathbf 1(x < v)\rvert (x - v)^2\big]$ is convex in $v$. Set its slope to 0:

        $$\tau\, \mathbb E\big[(x - v)_+\big] = (1-\tau)\, \mathbb E\big[(v - x)_+\big].$$

        So $v$ balances the weighted excess above with the weighted gap below. For $\tau = \frac12$ this is the mean.
        Let $x$ be $q_R$ with the probability $p$ and $q_L < q_R$ otherwise. Then $\tau p\,(q_R - v) = (1-\tau)(1-p)(v - q_L)$, thus

        $$v = \frac{\tau p\, q_R + (1-\tau)(1-p)\, q_L}{\tau p + (1-\tau)(1-p)}.$$

        For $\tau \to 1$ it goes to $q_R$ for every $p > 0$. It never exceeds the best value in the data.

        Transitions can be random, and a lucky one also gives a high target.
        So IQL applies the expectile only to $V$. The critic uses the plain mean over the next states.
        The authors give this reason before their Eq. 5.
        Tests: `test_the_expectile_minimizes_its_loss`, `test_the_hole_moves_the_maximum_but_not_the_expectile`.
        """),
        "Derivation: exponential weights, and what a Gaussian makes of them": mo.md(r"""
        Why exponential weights? They come from a clear goal: the best policy that stays near the data.
        Measure "near" with the KL divergence:

        $$\max_\pi\ \mathbb E_{a\sim\pi}[\hat Q(a)] - \tfrac1\alpha D_{KL}(\pi\,\Vert\,\mathcal D).$$

        The slope for each action must be equal: $\hat Q(a) - \frac1\alpha\big(\ln\frac{\pi(a)}{\mathcal D(a)} + 1\big) = \text{const}$. Solve for $\pi$:

        $$\pi^*(a) \propto \mathcal D(a)\, e^{\alpha \hat Q(a)} \propto \mathcal D(a)\, e^{\alpha(\hat Q(a) - V)}.$$

        An action without data has $\mathcal D(a) = 0$ and stays at 0. No false promise can change that.

        Why does the Gaussian still fail? The actor must now fit $\pi^*$. The weighted log-likelihood of a Gaussian, $-\sum_i w_i \frac{(a_i - \mu)^2}{2\sigma^2} - \dots$, has its maximum at

        $$\mu = \frac{\sum_i w_i a_i}{\sum_i w_i}.$$

        This is a mean of actions, so two modes pull it between them.
        Tests: `test_the_weights_solve_the_constrained_problem`, `test_the_gaussian_actor_fits_the_weighted_mean`.
        """),
        "Derivation: one problem for each noise draw, and the Wasserstein distance": mo.md(r"""
        Why one problem for each draw? The FQL objective is a mean over $z$. If $\pi_\omega$ can give each $z$ its own action, the mean is largest when each term is largest:

        $$\pi_\omega(z) = \arg\max_a\ \hat Q(a) - \alpha\,(a - \pi_v(z))^2.$$

        For $\alpha \to \infty$ the answer is $\pi_v(z)$: the copy, with both modes. For $\alpha = 0$ all draws go to the maximum of the critic.
        A left draw changes to the right pass only if the gain in $\hat Q$ beats the penalty. The way is 1, so the penalty is about $\alpha$.

        Why does the log of the distance mislead? It depends on the pairing.
        The squared Wasserstein distance $W_2^2$ is the cheapest mean squared way that turns one distribution into another.
        The pairing by the same $z$ is one possible way, so the distillation loss is an upper bound on $W_2^2$.
        This is Eq. 8 of the paper. The pairing of SAC+BC is the random one. It costs $2\operatorname{Var}(a)$ even for a perfect copy:
        $\mathbb E[(a' - a)^2] = \operatorname{Var}(a') + \operatorname{Var}(a)$ for independent draws with the same mean.

        The exact flow in one dimension keeps the order of the points. So $z$ and $\pi_v(z)$ have the same quantile.
        Tests: `test_each_noise_draw_solves_its_own_problem`, `test_the_distillation_loss_bounds_the_wasserstein_distance`,
        `test_a_perfect_copy_scores_twice_the_variance`, `test_the_flow_action_solves_the_flow_equation`.
        """),
    })
    return


@app.cell(hide_code=True)
def _(mo):
    _mean, _var = demo_moments(teach_back_case()["p"])
    _sigma2 = entropy_spread() ** 2
    mo.vstack([
        mo.md(rf"""
        ## 5. Teach back

        **Teach back.** Your demonstrations pass the post left and right, half and half, at $\pm {teach_back_case()["distance"]}$.
        A colleague trains SAC+BC and FQL with the same large $\alpha$ and reads the log.
        SAC+BC has the smaller squared distance to the data, so the colleague wants to ship it.
        Which two distances does the log show, and what does each robot do? Answer aloud before you open the answer.
        """),
        mo.accordion({"Answer": mo.md(rf"""
            With a large $\alpha$, SAC+BC stands at the mean ${abs(_mean):.0f}$ with its spread. Its distance is $\operatorname{{Var}}(a) + \sigma^2 = {_var + _sigma2:.3f}$.
            FQL is the copy of the data, with its own noise. Its distance is $2\operatorname{{Var}}(a) = {2 * _var:.3f}$.
            SAC+BC pushes the cube into the post: its true value is {float(true_value(_mean)):.2f}. FQL passes on both sides, with the value {shares(flow_action(even_noise(400), 0.5))["value"]:.2f}.
            The distance rewards the mean, not the copy. Compare the success in the task, or look at the actions.
            """)}),
        mo.md(r"""
        **Gap check.** If the numbers did not come, reread the penalty formula at the end of section 1.
        If the action of FQL was not clear, set $\alpha = 20$ in section 3 and look at the purple dots.
        Then read `update_onestep_actor` in [`fql_agent.py`](../../reinforcement_learning/offline_actor_critic/src/agents/fql_agent.py).
        The next notebook asks what happens when such an agent may act again: [`13_offline_to_online.py`](13_offline_to_online.py).
        """),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.vstack([
        mo.md("## 6. Recall\n\nAnswer each question from memory, then open it. The recall deck repeats these questions on later days."),
        mo.accordion({q: mo.md(a) for q, a in recall_cards()}),
    ])
    return


if __name__ == "__main__":
    app.run()
