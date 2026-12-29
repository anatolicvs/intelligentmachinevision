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
def numbers():
    """The fixed numbers of this notebook.

    Section 1: one input. The tries are the first K of k_max_1 seeded draws from N(0, sigma_1^2), so a larger K
    adds tries and keeps the old ones. The cost is a (v - goal_1)^2.
    Section 2: the double integrator of Stage 3 of the lesson (fundamentals/mppi/tests/test_mppi.py, _double_integrator):
    dt 0.1 s, horizon 10 steps, start (1, 0), 4 rounds, alpha = 0. The plots show the first shown_2 tries.
    Section 3: our own scene. A point robot with a velocity input drives from (0, 0) towards (goal_3, 0).
    A circle with the center center_3 and the radius radius_3 lies on the straight line.
    """
    return {
        "goal_1": 1.5, "sigma_1": 1.0, "k_max_1": 400, "seed_1": 19,
        "dt_2": 0.1, "horizon_2": 10, "x0_2": (1.0, 0.0), "rounds_2": 4, "seed_2": 0, "shown_2": 40,
        "goal_3": 4.0, "horizon_3": 20, "dt_3": 0.1, "center_3": (2.0, 0.0), "radius_3": 0.5, "penalty_3": 20.0,
        "samples_3": 100, "rounds_3": 10, "seed_3": 19, "shown_3": 60,
    }


@app.function
def information_weights(costs, temperature):
    """w_k = exp(-(S_k - rho) / lambda) / eta, with rho = min_j S_j and eta the sum of the exponentials.

    Paper (Williams et al., arXiv 1707.02342 v1), Algorithm 2. Lesson: information_weights in fundamentals/mppi/core.py.
    The lowest cost comes off first, so the best try gets exp(0) = 1 and eta >= 1 for costs of every size.
    """
    costs = np.asarray(costs, dtype=float)
    weights = np.exp(-(costs - costs.min()) / temperature)
    return weights / weights.sum()


@app.function
def effective_samples(weights):
    """N_eff = 1 / sum_k w_k^2: K for equal weights, 1 when one try has all the weight. Lesson core.py, effective_samples."""
    return float(1.0 / np.sum(np.square(weights)))


@app.function
def half_weight_count(weights):
    """The fewest tries that together carry half of the weight. Experiment E1 of the lesson lists the same count."""
    ordered = np.sort(np.asarray(weights, dtype=float))[::-1]
    return int(np.searchsorted(np.cumsum(ordered), 0.5 - 1e-12) + 1)


@app.function
def scalar_tries(count):
    """Section 1: the first `count` of k_max_1 seeded draws from N(0, sigma_1^2). One input, no time axis."""
    s = numbers()
    return s["sigma_1"] * np.random.default_rng(s["seed_1"]).standard_normal(s["k_max_1"])[:count]


@app.function
def scalar_costs(tries, scale):
    """S_k = a (v_k - g)^2: the cost of each try in section 1. The cost is lowest at the goal g."""
    return scale * (np.asarray(tries, dtype=float) - numbers()["goal_1"]) ** 2


@app.function
def scalar_limits(scale, temperature):
    """Section 1 for many tries from N(0, sigma^2): the limits of the weighted mean and of N_eff / K.

    With s^2 = lambda / (2 a) the weight exp(-a (v - g)^2 / lambda) is the Gaussian bump exp(-(v - g)^2 / (2 s^2)).
    The product of two Gaussians gives E[w] = sqrt(s^2 / (sigma^2 + s^2)) exp(-g^2 / (2 (sigma^2 + s^2))).
    E[w^2] is the same with s^2 / 2. N_eff / K tends to E[w]^2 / E[w^2].
    The weighted mean E[w v] / E[w] is the mean of the product: g sigma^2 / (sigma^2 + s^2).
    """
    s = numbers()
    g, var, s2 = s["goal_1"], s["sigma_1"] ** 2, temperature / (2.0 * scale)

    def moment(width2):
        return math.sqrt(width2 / (var + width2)) * math.exp(-g * g / (2.0 * (var + width2)))

    return {"mean": g * var / (var + s2), "neff_ratio": moment(s2) ** 2 / moment(s2 / 2.0)}


@app.function
def double_integrator():
    """Section 2: the system of Stage 3 of the lesson. State (position, speed), input = acceleration, dt = 0.1 s.

    Returns A, B, Q, Qf. The cost is x'Qx at the steps 1 to T-1 plus x'Qf x at step T, with no input term,
    as in _double_integrator of fundamentals/mppi/tests/test_mppi.py.
    """
    dt = numbers()["dt_2"]
    A = np.array([[1.0, dt], [0.0, 1.0]])
    B = np.array([[0.0], [dt]])
    return A, B, np.diag([1.0, 0.1]), np.diag([5.0, 1.0])


@app.function
def prediction(horizon):
    """x_t = F_t x_0 + G_t v for t = 0 ... T. Returns F (T+1, 2, 2) and G (T+1, 2, T).

    One matrix product then drives all tries at once. Row t of G holds the effect of each input on x_t.
    """
    A, B, _, _ = double_integrator()
    F, G = np.zeros((horizon + 1, 2, 2)), np.zeros((horizon + 1, 2, horizon))
    F[0] = np.eye(2)
    for t in range(1, horizon + 1):
        F[t] = A @ F[t - 1]
        G[t] = A @ G[t - 1]
        G[t][:, t - 1] = B[:, 0]
    return F, G


@app.function
def lq_states(tries):
    """The states (K, T+1, 2) of the double integrator from x0_2 for the input sequences `tries` (K, T)."""
    tries = np.atleast_2d(np.asarray(tries, dtype=float))
    F, G = prediction(tries.shape[1])
    x0 = np.array(numbers()["x0_2"])
    return (F @ x0)[None] + np.einsum("tij,kj->kti", G, tries)


@app.function
def lq_costs(states):
    """S of each rollout (K,): x'Qx at the steps 1 to T-1 plus x'Qf x at step T."""
    _, _, Q, Qf = double_integrator()
    middle, last = states[:, 1:-1], states[:, -1]
    return np.einsum("kti,ij,ktj->k", middle, Q, middle) + np.einsum("ki,ij,kj->k", last, Qf, last)


@app.function
def lqr_inputs(price, horizon=None):
    """The exact best inputs for the cost S + price * sum_t u_t^2, from x0_2.

    Finite-horizon Riccati recursion backward, then one pass forward. The lesson computes the same reference
    with lqr_discrete_finite of fundamentals/closed_loop/lqr.py.
    """
    horizon = horizon or numbers()["horizon_2"]
    A, B, Q, Qf = double_integrator()
    P, gains = Qf, []
    for _ in range(horizon):
        K = np.linalg.solve(price + B.T @ P @ B, B.T @ P @ A)
        P = Q + A.T @ P @ (A - B @ K)
        gains.append(K)
    x, inputs = np.array(numbers()["x0_2"]), []
    for K in reversed(gains):
        u = float(-(K @ x)[0])
        inputs.append(u)
        x = A @ x + B[:, 0] * u
    return np.array(inputs)


@app.function
def mppi_update(plan, noise, temperature, sigma):
    """One MPPI update of section 2 with alpha = 0, so gamma = lambda (paper, section III-D; lesson core.py).

    Each try v^k = u + eps^k pays S(v^k) + gamma sum_t u_t v^k_t / sigma^2. The new plan is u + sum_k w_k eps^k.
    Returns the new plan, the weights and the states of the tries.
    """
    tries = plan[None] + noise
    states = lq_states(tries)
    costs = lq_costs(states) + temperature * (tries @ plan) / sigma**2
    weights = information_weights(costs, temperature)
    return plan + weights @ noise, weights, states


@app.function
def mppi_rounds(samples, temperature, sigma, seed=None, rounds=None, start=None, _cache={}):
    """Section 2: `rounds` MPPI updates at the start state. The state stays, so the plan does not shift.

    The noise comes as in experiment E2 of the lesson: default_rng(seed).standard_normal((K, T)) * sigma,
    one draw for each round. The plan starts at 0 unless `start` is given.
    Returns the plans after each round (rounds + 1, T), the weights and the states of the last round.
    The results of the UI stay in a small cache, so the run before a drag costs nothing. Treat them as read-only.
    """
    s = numbers()
    seed = s["seed_2"] if seed is None else seed
    rounds = s["rounds_2"] if rounds is None else rounds
    key = (int(samples), float(temperature), float(sigma), int(seed), int(rounds))
    if start is None and key in _cache:
        return _cache[key]
    rng = np.random.default_rng(seed)
    plan = np.zeros(s["horizon_2"]) if start is None else np.asarray(start, dtype=float)
    plans = [plan]
    for _ in range(rounds):
        noise = rng.standard_normal((int(samples), plan.size)) * sigma
        plan, weights, states = mppi_update(plan, noise, temperature, sigma)
        plans.append(plan)
    result = (np.array(plans), weights, states)
    if start is None:
        if len(_cache) > 64:
            _cache.clear()
        _cache[key] = result
    return result


@app.function
def scene_reference():
    """Section 3: the points r_1 ... r_T of the straight line from (0, 0) to (goal_3, 0) at constant speed."""
    s = numbers()
    t = np.arange(1, s["horizon_3"] + 1) / s["horizon_3"]
    return np.stack([s["goal_3"] * t, np.zeros_like(t)], axis=-1)


@app.function
def straight_plan():
    """The start plan of section 3: the constant velocity that drives the straight line. It meets each r_t exactly."""
    s = numbers()
    return np.tile([s["goal_3"] / (s["horizon_3"] * s["dt_3"]), 0.0], (s["horizon_3"], 1))


@app.function
def scene_points(tries):
    """The points p_1 ... p_T of a point robot with a velocity input, p_{t+1} = p_t + dt v_t, from (0, 0)."""
    return numbers()["dt_3"] * np.cumsum(np.asarray(tries, dtype=float), axis=-2)


@app.function
def scene_costs(points):
    """S = sum_t |p_t - r_t|^2 + P n, with n the number of points inside the circle. Returns (S, n).

    The collision term counts points. The upstream repository python_simple_mppi charges an indicator of a
    collision in the same way (scripts/mppi_pathtracking_obav.py, line 183).
    """
    s = numbers()
    track = np.sum((points - scene_reference()) ** 2, axis=(-1, -2))
    inside = np.sum(np.sum((points - np.array(s["center_3"])) ** 2, axis=-1) < s["radius_3"] ** 2, axis=-1)
    return track + s["penalty_3"] * inside, inside


@app.function
def avoid_rounds(sigma, temperature, noise=None, _cache={}):
    """Section 3: rounds_3 MPPI updates at the start, from the straight plan, with alpha = 1 (gamma = 0, as for the car).

    Give `noise` (rounds, K, T, 2) to use your own random numbers. The tests do this.
    Returns a dict: the plans after each round, the points inside after each round, N_eff of each round,
    and the points and weights of the tries of round 1. The UI results stay in a small cache. Treat them as read-only.
    """
    key, own = (float(sigma), float(temperature)), noise is None
    if own and key in _cache:
        return _cache[key]
    s = numbers()
    if own:
        rng = np.random.default_rng(s["seed_3"])
        noise = rng.standard_normal((s["rounds_3"], s["samples_3"], s["horizon_3"], 2)) * sigma
    plan = straight_plan()
    plans, inside, neff, first = [plan], [int(scene_costs(scene_points(plan))[1])], [], None
    for eps in noise:
        points = scene_points(plan[None] + eps)
        weights = information_weights(scene_costs(points)[0], temperature)
        if first is None:
            first = (points, weights)
        plan = plan + np.einsum("k,ktm->tm", weights, eps)
        plans.append(plan)
        inside.append(int(scene_costs(scene_points(plan))[1]))
        neff.append(effective_samples(weights))
    result = {"plans": np.array(plans), "inside": inside, "neff": neff, "tries": first[0], "weights": first[1],
              "cost": float(scene_costs(scene_points(plan))[0])}
    if own:
        if len(_cache) > 64:
            _cache.clear()
        _cache[key] = result
    return result


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("What does MPPI do in one cycle?",
         "It adds noise to the plan K times, drives each try through the model and gives each rollout a cost. "
         "It turns the costs into weights and moves the plan by the weighted mean of the noise. Then it shifts the plan."),
        ("Why does MPPI subtract the lowest cost before the exponential?",
         "The best try then gets exp(0) = 1. So the sum of the exponentials is at least 1, also for huge costs."),
        ("What does the temperature lambda do at its two ends?",
         "Near 0, the best try gets all the weight: $N_{\\mathrm{eff}}$ = 1. Very large, all tries count the same: "
         "$N_{\\mathrm{eff}}$ = K, and the plan hardly moves."),
        ("What is the effective sample size, and what are its bounds?",
         "$N_{\\mathrm{eff}}$ = 1 / $\\sum_{k}$ $w_{k}^{2}$. It lies between 1 (one try has all the weight) and K (equal weights)."),
        ("Linear model, quadratic cost, alpha = 0: where does MPPI go with many tries?",
         "To the LQR plan with the input price R = lambda / (2 $\\sigma^{2}$). Temperature and noise set this price."),
        ("Why can MPPI use a collision cost that counts points, and where can it fail?",
         "It needs only the cost of each try, no slope. A weighted mean of a left pass and a right pass "
         "can go through the middle. A high temperature brings the update close to that mean."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Exponential: sums become products",
         r"For all numbers $a$ and $b$: $e^{a + b} = e^a\,e^b$, and $e^a > 0$."),
        ("T2", "Importance weights correct the sampler",
         r"For samples $x$ from a density $q > 0$ and a density $p$: "
         r"$E_q\big[f(x)\,p(x)/q(x)\big] = E_p\big[f(x)\big]$."),
        ("T3", "Gaussian: log quadratic, peak at mean",
         "A density is a Gaussian exactly when its logarithm is a quadratic with one peak. That peak is its mean."),
        ("T4", "Gradient step: step size times slope",
         r"Every gradient step moves the plan against the slope, by the step size times the slope: "
         r"$u \leftarrow u - \alpha\,\nabla S(u)$."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("W", "Weight ratio: exp of cost gap", ["T1"]),
        ("U", "Update: weighted mean of the noise", ["W", "T2"]),
        ("L", "Many tries reach the LQR plan", ["U", "T3"]),
        ("G", "Flat cost stops a gradient", ["T4"]),
        ("O", "MPPI steers past a cost jump", ["U", "L", "G"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "Samples x come from q, but you want the mean under p. Which weight does each sample get?",
         "p(x) / q(x)", ["q(x) / p(x)", "p(x) · q(x)"],
         r"The ratio cancels the sampler: $E_q[f\,p/q] = \int f\,(p/q)\,q\,dx = E_p[f]$ (T2). "
         "A sample that q draws too rarely must count more, not less. The ratio q/p turns this around. "
         "If this was new, read [Sampling and Monte Carlo](../foundations/06_sampling_monte_carlo.py), section 3."),
        ("footing", "The logarithm of a density is −(v − 2)² + 7. Where does the density peak?",
         "At v = 2", ["At v = 7", "At v = 0", "At v = −2"],
         r"The exponential rises with its argument, so the density peaks where $-(v - 2)^2$ is largest: at $v = 2$. "
         "The constant 7 sets only the height, not the place. The density is a Gaussian with mean 2 (T3). "
         "If this was new, read [Gaussians](../foundations/05_gaussians.py), section 1."),
        ("footing", "An LQR cost charges R·u² for each input. You raise the price R. What does the best plan do?",
         "Its total effort shrinks", ["Its total effort grows", "Its total effort stays the same"],
         "Effort now costs more, and the price of the state error stays. So the best plan buys less effort. "
         "The answer that it stays the same forgets that R prices only the inputs, not the whole cost. "
         "If this was new, read [LQR](15_lqr.py), section 1."),
        (1, "Two tries differ in cost by 2, and λ = 1. How many times larger is the weight of the cheaper try?",
         "About 7.4", ["2", "About 0.14"],
         r"The ratio of two weights is $e^{-(S_j - S_k)/\lambda} = e^{2} \approx 7.39$ (T1). "
         "The answer 2 reads the weight ratio as the cost gap itself. The exponential turns the gap into a ratio. "
         r"The answer 0.14 is $e^{-2}$: it gives the cheaper try the smaller weight."),
        (1, "λ is huge, so each of K = 50 tries gets the weight 1/50. What is the effective sample size?",
         "50", ["1", "0.02", "2500"],
         r"$\sum_k w_k^2 = 50 \cdot (1/50)^2 = 0.02$, so $N_{\mathrm{eff}} = 1 / 0.02 = 50$: every try counts. "
         r"The answer 0.02 stops at $\sum_k w_k^2$ and forgets to invert it. "
         "The answer 1 is the other end, where one try carries all the weight."),
        (2, "λ = 1 and σ = 1. With many tries, which input price R does the MPPI plan settle on?",
         "0.5", ["1", "0.25", "2"],
         r"$R = \lambda / (2\sigma^2) = 1/2$ (second derivation). "
         r"The answer 1 drops the 2 of the Gaussian exponent $\lVert V \rVert^2 / (2\sigma^2)$. "
         r"The answer 0.25 squares the 2 along with $\sigma$. The answer 2 turns the ratio upside down."),
        (2, "You double σ and keep λ. What happens to the input price R?",
         "It falls to a quarter", ["It falls to half", "It stays the same", "It doubles"],
         r"$R = \lambda / (2\sigma^2)$, and $\sigma^2$ grows four times. The answer half forgets the square. "
         r"The trap is to read $\sigma$ as a search width only. "
         r"The base distribution $\mathcal{N}(0, \sigma^2 I)$ is part of $q^*$, so $\sigma$ also sets the target."),
        (3, "The plan runs straight through the circle. What does one gradient step on the cost S do?",
         "It leaves the plan where it is",
         ["It pushes the plan out of the circle", "It shortens the plan before the circle"],
         r"On the straight plan each $p_t = r_t$, so the tracking slope is 0. The count $n$ is flat off the edge. "
         "A gradient step is the step size times the slope (T4), so the step is 0. "
         "The penalty P does not push: a count has no slope."),
        (3, "Each try has a mirror twin: the same path, flipped left to right. Where does one update move the plan?",
         "It stays on the straight line",
         ["It follows the best try to one side", "It splits into a left and a right plan"],
         "A twin has the same cost, so the same weight (section 1). The sideways noise of each pair cancels in the mean. "
         "The best try has a twin with its weight, so no side wins. A plan is one mean, so it cannot split."),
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
def test_weights_match_the_pairwise_form_and_survive_huge_costs():
    # Independent form: w_k = 1 / sum_j exp(-(S_j - S_k) / lambda). Seeded costs, so the test cannot fail by chance.
    costs = np.random.default_rng(1).uniform(0.0, 40.0, 300)
    for temperature in (0.3, 2.0, 50.0):
        pairwise = np.array([1.0 / np.sum(np.exp(-(costs - c) / temperature)) for c in costs])
        assert np.max(np.abs(information_weights(costs, temperature) - pairwise)) < 1e-12
    # A collision penalty of 1e10: the form without the shift gives 0 / 0, the shifted form stays finite.
    huge = np.array([3.0e10, 1.0e10 + 2.0, 1.0e10, 5.0e10])
    weights = information_weights(huge, 1.0)
    assert np.all(np.isfinite(weights)) and abs(weights.sum() - 1.0) < 1e-12 and int(np.argmax(weights)) == 2
    assert np.exp(-huge).sum() == 0.0


@app.function
def test_temperature_ends_give_the_best_try_and_the_plain_mean():
    tries = scalar_tries(50)
    costs = scalar_costs(tries, 1.0)
    cold = information_weights(costs, 1e-6)
    assert abs(float(cold @ tries) - tries[np.argmin(costs)]) < 1e-12 and abs(effective_samples(cold) - 1.0) < 1e-9
    hot = information_weights(costs, 1e9)
    assert abs(float(hot @ tries) - float(np.mean(tries))) < 1e-7 and abs(effective_samples(hot) - 50.0) < 1e-6
    assert half_weight_count(cold) == 1 and half_weight_count(hot) == 25


@app.function
def test_cost_scale_trades_with_the_temperature():
    # Only S / lambda enters the weights: a times c and lambda times c give the same weights.
    tries = scalar_tries(200)
    for scale, temperature, c in [(1.0, 0.5, 10.0), (0.3, 4.0, 0.1), (5.0, 1.0, 7.0)]:
        one = information_weights(scalar_costs(tries, scale), temperature)
        two = information_weights(scalar_costs(tries, c * scale), c * temperature)
        assert np.max(np.abs(one - two)) < 1e-12


@app.function
def test_section_1_limits_match_a_grid_and_monte_carlo():
    # Closed form against a fine grid integral, then against 2,000,000 seeded draws.
    # Over 20 seeds the weighted mean had a standard deviation of about 6e-4, and N_eff / K one below 0.1 %.
    # The tolerances 4e-3 and 1 % lie more than 6 standard deviations away: a false failure has a probability
    # below 1e-8. With the seed fixed, the test is deterministic.
    g, var = numbers()["goal_1"], numbers()["sigma_1"] ** 2
    v = np.linspace(-12.0, 12.0, 400_001)
    prior = np.exp(-v * v / (2.0 * var))
    for scale, temperature in [(1.0, 1.0), (0.5, 0.2), (3.0, 10.0)]:
        lim = scalar_limits(scale, temperature)
        w = np.exp(-scale * (v - g) ** 2 / temperature)
        m0, m1, m2 = (np.trapezoid(prior * f, v) for f in (w, w * v, w * w))
        z = np.trapezoid(prior, v)
        assert abs(m1 / m0 - lim["mean"]) < 1e-9
        assert abs((m0 / z) ** 2 / (m2 / z) - lim["neff_ratio"]) < 1e-9
        draws = np.random.default_rng(23).normal(0.0, math.sqrt(var), 2_000_000)
        weights = information_weights(scale * (draws - g) ** 2, temperature)
        assert abs(float(weights @ draws) - lim["mean"]) < 4e-3
        assert abs(effective_samples(weights) / draws.size / lim["neff_ratio"] - 1.0) < 0.01


@app.function
def test_lqr_inputs_equal_batch_least_squares():
    # Riccati recursion against the normal equations of the stacked problem: two independent solvers.
    _, _, Q, Qf = double_integrator()
    T = numbers()["horizon_2"]
    F, G = prediction(T)
    x0 = np.array(numbers()["x0_2"])
    weights = [np.zeros((2, 2))] + [Q] * (T - 1) + [Qf]
    for price in (0.05, 0.5, 4.0):
        H = price * np.eye(T) + sum(G[t].T @ weights[t] @ G[t] for t in range(T + 1))
        b = -sum(G[t].T @ weights[t] @ F[t] @ x0 for t in range(T + 1))
        assert np.max(np.abs(np.linalg.solve(H, b) - lqr_inputs(price))) < 1e-10


@app.function
def test_mppi_reproduces_the_lesson_e2_table():
    # Experiment E2 of the lesson (fundamentals/mppi/README.md, Stage 3): lambda = 1, sigma = 1, 4 rounds, seeds 0 to 4.
    # Its table lists the median of the largest input error: 0.1980, 0.0663 and 0.0174 for 100, 1000 and 10000 tries.
    # The same seeds give the same noise here, so the test is deterministic.
    exact = lqr_inputs(0.5)
    assert abs(exact[0] - (-1.10738)) < 5e-6
    for samples, median in [(100, 0.1980), (1000, 0.0663), (10000, 0.0174)]:
        errors = [np.max(np.abs(mppi_rounds(samples, 1.0, 1.0, seed=seed)[0][-1] - exact)) for seed in range(5)]
        assert abs(float(np.median(errors)) - median) < 5e-5


@app.function
def test_temperature_and_noise_set_the_input_price():
    # 4 rounds with 100,000 tries land on the LQR plan of R = lambda / (2 sigma^2), not on the plan of 2 R.
    # Seeded, so the test is deterministic. Over 10 seeds the largest error stayed below 0.013 (spread about 0.003).
    # The bound 0.04 lies about 9 spreads above the mean error: a false failure is far below 1e-6 for a new seed.
    for temperature, sigma in [(0.5, 1.0), (2.0, 1.5), (1.0, 0.5)]:
        price = temperature / (2.0 * sigma**2)
        plan = mppi_rounds(100_000, temperature, sigma, seed=11)[0][-1]
        assert np.max(np.abs(plan - lqr_inputs(price))) < 0.04
        assert np.max(np.abs(plan - lqr_inputs(2.0 * price))) > 0.15


@app.function
def test_straight_plan_is_a_flat_point_for_a_gradient():
    # Central differences of the full cost at the straight plan: every slope is 0, yet points lie inside the circle.
    plan = straight_plan()
    cost, inside = scene_costs(scene_points(plan))
    assert inside > 0 and abs(cost - numbers()["penalty_3"] * inside) < 1e-12
    h = 1e-6
    for t in range(plan.shape[0]):
        for m in range(2):
            e = np.zeros_like(plan)
            e[t, m] = h
            up, down = scene_costs(scene_points(plan + e))[0], scene_costs(scene_points(plan - e))[0]
            assert abs((up - down) / (2.0 * h)) < 1e-6


@app.function
def test_mirror_tries_give_no_sideways_update():
    # Tries in mirror pairs (y and -y) have equal costs, so equal weights: one update does not move the plan sideways.
    # The plan then keeps points inside the circle, at each temperature. Seeded, so the test cannot fail by chance.
    s = numbers()
    half = np.random.default_rng(5).standard_normal((1, s["samples_3"] // 2, s["horizon_3"], 2))
    noise = np.concatenate([half, half * np.array([1.0, -1.0])], axis=1)
    for temperature in (0.1, 1.0, 30.0):
        run = avoid_rounds(1.0, temperature, noise=noise)
        assert np.max(np.abs(run["plans"][:, :, 1])) < 1e-12
        assert run["inside"][-1] > 0


@app.function
def test_section_3_defaults_leave_the_circle_and_a_hot_plan_does_not():
    # The values that section 3 starts with leave the circle. At lambda = 200 the plan keeps points inside.
    # Seeded runs, so the test cannot fail by chance. The UI stays below 20,000 simulated points for each drag.
    s = numbers()
    assert avoid_rounds(1.0, 1.0)["inside"][-1] == 0
    assert avoid_rounds(1.0, 200.0)["inside"][-1] > 0
    assert s["samples_3"] * s["rounds_3"] * s["horizon_3"] <= 20_000


@app.function
def test_quiz_answers():
    # Footing: draws from q = N(0, 1) for the mean under p = N(1, 1). The ratio p/q is proportional to exp(x),
    # the MPPI weight of the cost -x at lambda = 1. 400,000 seeded draws keep about 149,000 effective samples,
    # so the weighted mean has a standard error of about 0.0026; over 10 seeds it stayed within 0.005 of 1.
    # The tolerance 0.02 (7 standard errors) fails a correct claim with p < 1e-11. q/p gives -1, p * q gives 1/3.
    x = np.random.default_rng(7).normal(0.0, 1.0, 400_000)
    assert abs(float(information_weights(-x, 1.0) @ x) - 1.0) < 0.02
    assert abs(float(information_weights(x, 1.0) @ x) + 1.0) < 0.02
    assert abs(float(information_weights(x * x - x, 1.0) @ x) - 1.0 / 3.0) < 0.02
    # Footing: the density with the logarithm -(v - 2)^2 + 7 peaks at its mean 2 (a grid, deterministic).
    v = np.linspace(-10.0, 10.0, 200_001)
    density = np.exp(-((v - 2.0) ** 2) + 7.0)
    assert abs(v[np.argmax(density)] - 2.0) < 1e-9
    assert abs(np.trapezoid(v * density, v) / np.trapezoid(density, v) - 2.0) < 1e-9
    # Footing: a higher input price R gives the LQR plan a smaller total effort sum_t u_t^2.
    effort = [float(np.sum(lqr_inputs(price) ** 2)) for price in np.geomspace(0.01, 100.0, 50)]
    assert np.all(np.diff(effort) < 0.0)
    # Section 1: the cost gap 2 at lambda = 1 gives the weight ratio e^2 = 7.39; equal weights 1/50 give N_eff = 50.
    w = information_weights([0.0, 2.0], 1.0)
    assert abs(w[0] / w[1] - math.exp(2.0)) < 1e-9 and abs(w[0] / w[1] - 7.4) < 0.05
    assert abs(effective_samples(np.full(50, 1.0 / 50.0)) - 50.0) < 1e-9
    # Section 2: lambda = 1 lands on R = 0.5 for sigma = 1 and on R = 0.125, a quarter, for sigma = 2.
    # 100,000 seeded tries, 4 rounds. Over 10 seeds the largest error had the mean 0.006 (spread 0.002) for
    # sigma = 1 and 0.012 (spread 0.004) for sigma = 2. The bound 0.04 lies at least 7 spreads above the mean:
    # a false failure for a new seed has a probability far below 1e-6. Each wrong price lies 0.45 or more away.
    for sigma, right, wrongs in [(1.0, 0.5, (1.0, 0.25, 2.0)), (2.0, 0.125, (0.25, 0.5, 1.0))]:
        plan = mppi_rounds(100_000, 1.0, sigma, seed=11)[0][-1]
        assert abs(1.0 / (2.0 * sigma**2) - right) < 1e-12
        assert np.max(np.abs(plan - lqr_inputs(right))) < 0.04
        assert all(np.max(np.abs(plan - lqr_inputs(p))) > 0.15 for p in wrongs)
    # Section 3: at the straight plan every slope of the cost is 0, with points inside the circle.
    plan = straight_plan()
    assert scene_costs(scene_points(plan))[1] > 0
    for t in range(plan.shape[0]):
        for axis in range(2):
            e = np.zeros_like(plan)
            e[t, axis] = 1e-6
            up, down = scene_costs(scene_points(plan + e))[0], scene_costs(scene_points(plan - e))[0]
            assert abs((up - down) / 2e-6) < 1e-6
    # Section 3: tries in mirror twins keep the plan on the straight line after one update. Seeded.
    s = numbers()
    half = np.random.default_rng(3).standard_normal((1, s["samples_3"] // 2, s["horizon_3"], 2))
    run = avoid_rounds(1.0, 1.0, noise=np.concatenate([half, half * np.array([1.0, -1.0])], axis=1))
    assert np.max(np.abs(run["plans"][-1][:, 1])) < 1e-12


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
    UNCERTAINTY = {"light": "#b45b1b", "dark": "#ffad66"}
    WEIGHT = {"light": "#a23b78", "dark": "#f08bc2"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    return MODEL, ObservablePlot, TangleLatex, UNCERTAINTY, WEIGHT, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # MPPI: control by weighted random rollouts

    A robot must choose its inputs for the next steps, and its cost can jump, for example at a collision.
    Model predictive path integral control (MPPI) does not solve for the best input sequence.
    It drives many random input sequences through a model and gives each one a cost.
    The new plan is their mean, and a sequence with a low cost counts more.

    | Where this idea lives in the repository | File |
    |---|---|
    | MPPI lesson: stages 1 to 8, the car, the experiments | [`fundamentals/mppi/README.md`](../../fundamentals/mppi/README.md) |
    | One cycle in NumPy: `information_weights`, `effective_samples`, `weighted_update` | [`fundamentals/mppi/core.py`](../../fundamentals/mppi/core.py) |
    | Car model, cost and obstacle circles | [`fundamentals/mppi/car.py`](../../fundamentals/mppi/car.py) |
    | The car controller and its numbers | [`fundamentals/mppi/controller.py`](../../fundamentals/mppi/controller.py) |
    | Tests of the lesson, with the LQR test of Stage 3 | [`fundamentals/mppi/tests/test_mppi.py`](../../fundamentals/mppi/tests/test_mppi.py) |
    | MPC with a solver on a cart | [`16_mpc.py`](16_mpc.py) |
    | The same effective sample size in the particle filter | [`08_particle_filter.py`](08_particle_filter.py) |

    Paper: Williams et al., "Information Theoretic Model Predictive Control: Theory and Applications to
    Autonomous Driving", [arXiv 1707.02342 v1](https://arxiv.org/abs/1707.02342v1).
    Teaching form: the repository `MizuhoAOKI/python_simple_mppi` (MIT license) at commit
    [`ee3e3bf`](https://github.com/MizuhoAOKI/python_simple_mppi/tree/ee3e3bf97f6098ddb3fe00cbe0eb3698bc2c1326).

    Notation: the plan $u$ holds one input for each of the next $T$ steps.
    Try $k$ adds the noise $\epsilon^k$ to the plan: $v^k = u + \epsilon^k$, for $k = 1, \dots, K$.
    The model drives each try, and $S_k$ is the cost of that rollout. The temperature is $\lambda$.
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
    mo.md(rf"""
    ## 1. The weights: from costs to votes

    The robot has $K$ tries and a cost for each. How does it turn them into one new plan?
    The best try alone ignores what the other tries found. A plain mean ignores the costs.
    So MPPI gives each try a weight that falls with its cost, and the $K$ weights sum to 1.
    The exponential turns a gap in cost into a ratio of weights (T1): $w_j / w_k = e^{{-(S_j - S_k) / \lambda}}$.
    The temperature $\lambda$ sets how strongly the best tries dominate:

    $$w_k = \frac{{1}}{{\eta}} \exp\Big(-\frac{{S_k - \rho}}{{\lambda}}\Big), \qquad \rho = \min_j S_j,
    \qquad \eta = \sum_{{j=1}}^{{K}} \exp\Big(-\frac{{S_j - \rho}}{{\lambda}}\Big).$$

    The effective sample size $N_{{\mathrm{{eff}}}} = 1 / \sum_k w_k^2$ counts the tries that carry the update.
    Source: Algorithm 2 of the paper (page 8) and `information_weights` in the lesson file `core.py`.
    The upstream repository computes the same weights in
    [`_compute_weights`](https://github.com/MizuhoAOKI/python_simple_mppi/blob/ee3e3bf97f6098ddb3fe00cbe0eb3698bc2c1326/scripts/mppi_pendulum.py#L160).

    Here the input is one number and the plan is $u = 0$. The tries $v_k$ come from $\mathcal{{N}}(0, {numbers()["sigma_1"]:g})$.
    The cost $S_k = a\,(v_k - g)^2$ is lowest at the goal $g = {numbers()["goal_1"]:g}$.

    Drag the colored numbers sideways. Click a number to type a value.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, WEIGHT, mo):
    weights_formula = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"S_k &= \note{sc}{\tangle{a}} \cdot (v_k - g)^2, \qquad k = 1, \dots, \note{kk}{\tangle{K}} \\[4pt]"
                r"w_k &= \frac{1}{\eta}\, \exp\Big(-\frac{S_k - \rho}{\note{lam}{\tangle{lam}}}\Big) \\[4pt]"
                r"N_{\mathrm{eff}} &= 1 \Big/ \textstyle\sum_k w_k^2"
                r"\end{aligned}"
            ),
            parameters={
                "a": {"value": 1.0, "min_value": 0.1, "max_value": 10.0, "step": 0.1, "digits": 1, "color": MODEL},
                "K": {"value": 50, "min_value": 5, "max_value": 400, "step": 5, "digits": 0, "color": MODEL},
                "lam": {"value": 1.0, "min_value": 0.05, "max_value": 50.0, "step": 0.05, "digits": 2,
                        "pixels_per_step": 3, "color": WEIGHT},
            },
            notes={
                "sc": "cost scale",
                "kk": "number of tries",
                "lam": "temperature: how strict the judge is",
            },
            theme="light",
        )
    )
    return (weights_formula,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, weights_formula):
    _v, _v0 = weights_formula.values, weights_formula.committed_values
    _k, _a, _lam = int(round(_v["K"])), _v["a"], _v["lam"]
    tries1 = scalar_tries(_k)
    costs1 = scalar_costs(tries1, _a)
    w1 = information_weights(costs1, _lam)
    _t0 = scalar_tries(int(round(_v0["K"])))
    _mean0 = float(information_weights(scalar_costs(_t0, _v0["a"]), _v0["lam"]) @ _t0)
    _best = int(np.argmin(costs1))
    _rules = [{"x": float(w1 @ tries1), "name": "new plan: weighted mean"},
              {"x": float(np.mean(tries1)), "name": "plain mean"},
              {"x": numbers()["goal_1"], "name": "goal g"}]
    weight_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            color: { legend: true, domain: ["new plan: weighted mean", "plain mean", "goal g", "before the drag"],
                     range: ["#246bce", "#444444", "#147a68", "#888888"] },
            x: { label: "try v", domain: [-3.2, 3.2] },
            y: { label: "weight w", grid: true, domain: [0, ytop] },
            marks: [
                Plot.ruleY([0]),
                Plot.ruleX([before], { stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.ruleX(rules, { x: "x", stroke: "name", strokeWidth: 2 }),
                Plot.ruleX(tries, { x: "v", y1: 0, y2: "w", stroke: "#a23b78", strokeWidth: 1.5 }),
                Plot.dot(tries, { x: "v", y: 0, fill: "#147a68", r: 2.5 }),
                Plot.dot([best], { x: "v", y: "w", r: 7, stroke: "#a23b78", strokeWidth: 2 }),
            ],
        })
        """,
        variables={
            "tries": [{"v": float(t), "w": float(w)} for t, w in zip(tries1, w1)],
            "best": {"v": float(tries1[_best]), "w": float(w1[_best])},
            "rules": _rules,
            "before": _mean0,
            "ytop": 1.15 * float(w1.max()),
        },
        width=560,
        height=320,
    )
    _curve = [{"lam": float(l), "neff": effective_samples(information_weights(costs1, l))}
              for l in np.geomspace(0.01, 1000.0, 81)]
    neff_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            marginTop: 30,
            x: { type: "log", label: "temperature λ", domain: [0.01, 1000] },
            y: { label: "effective sample size", domain: [0, 1.12 * kk], grid: true },
            marks: [
                Plot.ruleY([kk], { stroke: "#222222" }),
                Plot.text([{ lam: 0.012, neff: kk }], { x: "lam", y: "neff", text: () => "K: all tries count the same",
                                                         dy: -8, textAnchor: "start", fill: "#222222" }),
                Plot.line(curve, { x: "lam", y: "neff", stroke: "#444444", strokeWidth: 2 }),
                Plot.dot([current], { x: "lam", y: "neff", r: 7, stroke: "#a23b78", strokeWidth: 3 }),
            ],
        })
        """,
        variables={"curve": _curve, "current": {"lam": _lam, "neff": effective_samples(w1)}, "kk": _k},
        width=400,
        height=320,
    )
    mo.vstack(
        [
            weights_formula,
            mo.hstack([weight_plot, neff_plot], justify="start", gap=1),
            mo.md(
                rf"""
                Left: the {_k} tries (teal dots) and their weights (magenta stems). The magenta ring marks the best try.
                Blue: the new plan, the weighted mean of the tries. Dark gray: the plain mean. Teal: the goal $g$.
                While you drag, the dashed gray line keeps the new plan from before the drag.
                Right: $N_{{\mathrm{{eff}}}}$ of these {_k} costs for each temperature. The ring marks your $\lambda$.
                """
            ),
        ],
        gap=0.6,
    )
    return costs1, tries1, w1


@app.cell(hide_code=True)
def _(costs1, mo, tries1, w1, weights_formula):
    _v = weights_formula.values
    _k = len(tries1)
    _lim = scalar_limits(_v["a"], _v["lam"])
    _neff = effective_samples(w1)
    mo.md(rf"""
    **Analogy.** A judge scores the darts of a player. A strict judge counts only the best dart.
    A mild judge counts each dart the same. The temperature sets how strict the judge is.

    **Do.** Predict first, then drag to check:

    1. Drag $\lambda$ down to 0.05. Which try gets almost all of the weight?
    2. Drag $\lambda$ up to 50. Where does the blue line go?
    3. Multiply $a$ by 10. Which $\lambda$ gives the old weights back?

    **Observe.** Now $N_{{\mathrm{{eff}}}} = {_neff:.1f}$ of $K = {_k}$ tries.
    The largest weight is ${float(w1.max()):.3f}$, and {half_weight_count(w1)} tries carry half of the weight.
    The new plan is ${float(w1 @ tries1):.3f}$. The best try is ${float(tries1[np.argmin(costs1)]):.3f}$.
    The plain mean of the tries is ${float(np.mean(tries1)):.3f}$.
    Only $(S_k - \rho) / \lambda$ enters the weights. Here it runs from 0 to ${float((costs1.max() - costs1.min()) / _v["lam"]):.1f}$.
    For many tries the new plan tends to ${_lim["mean"]:.3f}$, and $N_{{\mathrm{{eff}}}} / K$ tends to ${_lim["neff_ratio"]:.3f}$.
    These {_k} tries give $N_{{\mathrm{{eff}}}} / K = {_neff / _k:.3f}$.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_weights = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_weights])
    return (check_weights,)


@app.cell(hide_code=True)
def _(check_weights, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_weights.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    _s = numbers()
    mo.md(rf"""
    ## 2. One update, checked against an exact answer

    Section 1 moved one number. A real plan holds one input for each of the next steps.
    Now the plan has $T = {_s["horizon_2"]}$ inputs. Each try adds noise to every input: $\epsilon^k_t \sim \mathcal{{N}}(0, \sigma^2)$.
    How should the plan move? The tries come from $\mathcal{{N}}(u, \sigma^2)$, not from the best distribution.
    The weights correct for that (T2). Their weighted mean then estimates the mean of the best distribution (first derivation).
    So the update moves the plan by the weighted mean of the noise:

    $$u_t \leftarrow u_t + \sum_{{k=1}}^{{K}} w_k\, \epsilon^k_t.$$

    Source: Algorithm 1 of the paper (page 8) and `weighted_update` in `core.py`.
    The upstream repository has the same update, followed by a moving average, in
    [lines 91 to 100 of `mppi_pendulum.py`](https://github.com/MizuhoAOKI/python_simple_mppi/blob/ee3e3bf97f6098ddb3fe00cbe0eb3698bc2c1326/scripts/mppi_pendulum.py#L91).

    How do you know that the code is right? Use a problem with an exact answer, as Stage 3 of the lesson does.
    The model is a double integrator: position and speed, with the acceleration as the input. The time step is {_s["dt_2"]:g} s.
    The cost $S$ is quadratic in the states and has no input term. The start is $x_0 = ({_s["x0_2"][0]:g}, {_s["x0_2"][1]:g})$.
    With $\alpha = 0$ each try also pays $\gamma \sum_t u_t v^k_t / \sigma^2$, with $\gamma = \lambda$ (paper, section III-D).
    Call the sum $\tilde S_k$. With many tries, the plan then goes to the LQR plan with the input price $R = \lambda / (2\sigma^2)$.
    The derivations below show why (T2, T3).
    MPPI repeats its update {_s["rounds_2"]} times at the start state. The state does not move, so the plan does not shift.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, UNCERTAINTY, WEIGHT, mo):
    update_formula = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\epsilon^k_t &\sim \mathcal{N}(0,\ \sigma^2), \quad \sigma = \note{sig}{\tangle{sigma}}, \quad K = \note{kk}{\tangle{K}} \\[4pt]"
                r"u_t &\leftarrow u_t + \textstyle\sum_k w_k\, \epsilon^k_t, \qquad R = \lambda / (2 \sigma^2) \\[4pt]"
                r"w_k &\propto \exp\big(-\tilde S_k / \note{lam}{\tangle{lam}}\big)"
                r"\end{aligned}"
            ),
            parameters={
                "sigma": {"value": 1.0, "min_value": 0.2, "max_value": 3.0, "step": 0.05, "digits": 2, "color": UNCERTAINTY},
                "K": {"value": 1000, "min_value": 10, "max_value": 2000, "step": 10, "digits": 0, "color": MODEL},
                "lam": {"value": 1.0, "min_value": 0.1, "max_value": 5.0, "step": 0.05, "digits": 2, "color": WEIGHT},
            },
            notes={
                "sig": "noise: how wide the search is",
                "kk": "tries in each round",
                "lam": "temperature",
            },
            theme="light",
        )
    )
    return (update_formula,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, update_formula):
    _v, _v0 = update_formula.values, update_formula.committed_values
    _k, _sig, _lam = int(round(_v["K"])), _v["sigma"], _v["lam"]
    plans2, w2, _states = mppi_rounds(_k, _lam, _sig)
    price2 = _lam / (2.0 * _sig**2)
    exact2 = lqr_inputs(price2)
    _before = mppi_rounds(int(round(_v0["K"])), _v0["lam"], _v0["sigma"])[0][-1]
    _shown = min(numbers()["shown_2"], _k)
    _top = float(w2.max())

    def _path(inputs, name):
        return [{"t": t, "p": float(x[0]), "s": name} for t, x in enumerate(lq_states(inputs)[0])]

    def _steps(inputs, name):
        _u = [float(u) for u in inputs]
        return [{"t": t, "u": u, "s": name} for t, u in enumerate(_u + [_u[-1]])]

    _fan = [{"t": t, "p": float(_states[k, t, 0]), "k": k, "o": 0.06 + 0.9 * float(w2[k]) / _top}
            for k in range(_shown) for t in range(_states.shape[1])]
    path_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            color: { legend: true, domain: ["MPPI plan", "exact LQR plan", "before the drag"],
                     range: ["#246bce", "#222222", "#888888"] },
            x: { label: "plan step t", domain: [0, steps] },
            y: { label: "position p", grid: true },
            marks: [
                Plot.ruleY([0], { stroke: "#147a68", strokeWidth: 1.5 }),
                Plot.line(fan, { x: "t", y: "p", z: "k", stroke: "#a23b78", strokeOpacity: "o", strokeWidth: 1 }),
                Plot.line(before, { x: "t", y: "p", stroke: "s", strokeDasharray: "4,4" }),
                Plot.line(plan, { x: "t", y: "p", stroke: "s", strokeWidth: 4 }),
                Plot.dot(plan, { x: "t", y: "p", fill: "s", r: 3.5 }),
                Plot.line(exact, { x: "t", y: "p", stroke: "s", strokeWidth: 1.5 }),
            ],
        })
        """,
        variables={
            "fan": _fan,
            "plan": _path(plans2[-1], "MPPI plan"),
            "exact": _path(exact2, "exact LQR plan"),
            "before": _path(_before, "before the drag"),
            "steps": numbers()["horizon_2"],
        },
        width=540,
        height=330,
    )
    input_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { label: "plan step t", domain: [0, steps] },
            y: { label: "input u (acceleration)", grid: true },
            marks: [
                Plot.ruleY([0]),
                Plot.line(before, { x: "t", y: "u", stroke: "#888888", strokeDasharray: "4,4", curve: "step-after" }),
                Plot.line(plan, { x: "t", y: "u", stroke: "#246bce", strokeWidth: 4, curve: "step-after" }),
                Plot.line(exact, { x: "t", y: "u", stroke: "#222222", strokeWidth: 1.5, curve: "step-after" }),
            ],
        })
        """,
        variables={
            "plan": _steps(plans2[-1], "MPPI plan"),
            "exact": _steps(exact2, "exact LQR plan"),
            "before": _steps(_before, "before the drag"),
            "steps": numbers()["horizon_2"],
        },
        width=420,
        height=330,
    )
    mo.vstack(
        [
            update_formula,
            mo.hstack([path_plot, input_plot], justify="start", gap=1),
            mo.md(
                rf"""
                Left: the position over the plan steps. Magenta: {_shown} of the {_k} tries of the last round.
                A darker magenta line has a larger weight. Thick blue: the MPPI plan after {numbers()["rounds_2"]} rounds.
                Thin black: the exact LQR plan with $R = \lambda / (2\sigma^2) = {price2:.3f}$. Teal line: the target position.
                Right: the inputs of the same plans. The dashed gray lines keep the MPPI plan from before the drag.
                """
            ),
        ],
        gap=0.6,
    )
    return exact2, plans2, price2, w2


@app.cell(hide_code=True)
def _(exact2, mo, plans2, price2, update_formula, w2):
    _v = update_formula.values
    _errors = [float(np.max(np.abs(p - exact2))) for p in plans2]
    _rounds = ", ".join(f"{e:.3f}" for e in _errors[1:])
    mo.md(rf"""
    **Analogy.** A new scale gets a test with a known weight before it weighs anything else.
    The LQR plan is the known weight of this lesson.

    **Do.** Predict first, then drag to check:

    1. Drag $K$ down to 50. How far does the blue line move from the black line?
    2. Halve $\lambda$. Does the black line change? Why?
    3. Drag $\sigma$ up to 2. Does $R$ go up or down? How does the black line change?

    **Observe.** Now $R = {_v["lam"]:.2f} / (2 \cdot {_v["sigma"]:.2f}^2) = {price2:.3f}$.
    The zero plan starts with the largest input error ${_errors[0]:.3f}$. After each round it is {_rounds}.
    The first input of MPPI is ${float(plans2[-1][0]):.3f}$, and the LQR plan starts with ${float(exact2[0]):.3f}$.
    In the last round $N_{{\mathrm{{eff}}}} = {effective_samples(w2):.1f}$ of $K = {int(round(_v["K"]))}$ tries.
    A small $R$ asks for large inputs. Few tries reach them, so $N_{{\mathrm{{eff}}}}$ drops.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_update = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_update])
    return (check_update,)


@app.cell(hide_code=True)
def _(check_update, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_update.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    _s = numbers()
    mo.md(rf"""
    ## 3. Obstacles: a cost without a slope

    Section 2 had a smooth cost. A collision cost jumps: a point is inside an obstacle or not.
    Does a method that follows the slope still find a way out? And does MPPI?
    A point robot starts at the origin, and its input is its velocity. The plan has $T = {_s["horizon_3"]}$ steps of {_s["dt_3"]:g} s.
    The reference $r_t$ runs on the straight line to $({_s["goal_3"]:g}, 0)$ at a constant speed.
    A circle with the radius {_s["radius_3"]:g} sits on that line, at $({_s["center_3"][0]:g}, {_s["center_3"][1]:g})$.
    The cost charges $P = {_s["penalty_3"]:g}$ for each plan point $p_t$ inside the circle:

    $$S = \sum_{{t=1}}^{{T}} \lVert p_t - r_t \rVert^2 + P\, n, \qquad n = \text{{number of points inside the circle}}.$$

    The upstream repository charges a collision in the same way. The charge is an indicator times a huge constant:
    [line 183 of `mppi_pathtracking_obav.py`](https://github.com/MizuhoAOKI/python_simple_mppi/blob/ee3e3bf97f6098ddb3fe00cbe0eb3698bc2c1326/scripts/mppi_pathtracking_obav.py#L183).
    The count $n$ jumps at the edge of the circle and stays flat everywhere else.
    The plan starts on the straight line, and there the tracking term is flat too.
    A gradient step is the step size times the slope (T4).
    So a gradient method sees a slope of 0 and stays on the line, through the circle.
    MPPI needs only the cost of each try. A try with fewer points inside costs less, so it pulls the plan out.
    Each point fewer multiplies the weight of a try by $e^{{P / \lambda}}$ (T1).
    The robot waits at the start while MPPI repeats its update {_s["rounds_3"]} times, with {_s["samples_3"]} tries each.
    Here $\alpha = 1$, so $\gamma = 0$, as for the car of the lesson. Stage 6 of the lesson drives the car past moving obstacles.
    """)
    return


@app.cell(hide_code=True)
def _(TangleLatex, UNCERTAINTY, WEIGHT, mo):
    avoid_formula = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\epsilon^k_t &\sim \mathcal{N}\big(0,\ \note{sig}{\tangle{sigma}}^2 I\big) \\[4pt]"
                r"S_k &= \textstyle\sum_t \lVert p^k_t - r_t \rVert^2 + P\, n_k \\[4pt]"
                r"w_k &\propto \exp\big(-S_k / \note{lam}{\tangle{lam}}\big)"
                r"\end{aligned}"
            ),
            parameters={
                "sigma": {"value": 1.0, "min_value": 0.1, "max_value": 4.0, "step": 0.1, "digits": 1, "color": UNCERTAINTY},
                "lam": {"value": 1.0, "min_value": 0.1, "max_value": 300.0, "step": 0.1, "digits": 1,
                        "pixels_per_step": 3, "color": WEIGHT},
            },
            notes={"sig": "noise of each velocity, in m/s", "lam": "temperature"},
            theme="light",
        )
    )
    return (avoid_formula,)


@app.cell(hide_code=True)
def _(ObservablePlot, avoid_formula, mo):
    _v, _v0 = avoid_formula.values, avoid_formula.committed_values
    run3 = avoid_rounds(_v["sigma"], _v["lam"])
    _before = avoid_rounds(_v0["sigma"], _v0["lam"])["plans"][-1]
    _s = numbers()
    _cx, _cy, _rad = _s["center_3"][0], _s["center_3"][1], _s["radius_3"]
    _xs = _cx + _rad * np.cos(np.linspace(0.0, math.pi, 61))
    _disk = [{"x": float(x), "lo": float(_cy - math.sqrt(max(_rad**2 - (x - _cx) ** 2, 0.0))),
              "hi": float(_cy + math.sqrt(max(_rad**2 - (x - _cx) ** 2, 0.0)))} for x in _xs]

    def _line(plan, name, extra=None):
        _p = np.vstack([[0.0, 0.0], scene_points(plan)])
        return [{"x": float(a), "y": float(b), "s": name, **(extra or {})} for a, b in _p]

    _shown = min(_s["shown_3"], _s["samples_3"])
    _top = float(run3["weights"].max())
    _fan = []
    for _k in range(_shown):
        _pts = np.vstack([[0.0, 0.0], run3["tries"][_k]])
        _o = 0.06 + 0.9 * float(run3["weights"][_k]) / _top
        _fan += [{"x": float(a), "y": float(b), "k": _k, "o": _o} for a, b in _pts]
    _rounds = []
    for _i, _plan in enumerate(run3["plans"][1:-1]):
        _rounds += _line(_plan, "plan after each round", {"r": _i})
    plane_plot = ObservablePlot(
        """
        Plot.plot({
            width,
            aspectRatio: 1,
            color: { legend: true, domain: ["plan after the last round", "plan after each round", "straight start plan",
                                            "before the drag"],
                     range: ["#246bce", "#8fb3e8", "#444444", "#888888"] },
            x: { label: "x [m]", domain: [-0.3, 4.4], grid: true },
            y: { label: "y [m]", domain: [-1.5, 1.5], grid: true },
            marks: [
                Plot.areaY(disk, { x: "x", y1: "lo", y2: "hi", fill: "#6f5cbd", fillOpacity: 0.3, stroke: "#6f5cbd" }),
                Plot.line(fan, { x: "x", y: "y", z: "k", stroke: "#a23b78", strokeOpacity: "o", strokeWidth: 1, clip: true }),
                Plot.line(straight, { x: "x", y: "y", stroke: "s", strokeWidth: 2 }),
                Plot.line(before, { x: "x", y: "y", stroke: "s", strokeDasharray: "4,4", clip: true }),
                Plot.line(rounds, { x: "x", y: "y", z: "r", stroke: "s", strokeWidth: 1, clip: true }),
                Plot.line(plan, { x: "x", y: "y", stroke: "s", strokeWidth: 3, clip: true }),
                Plot.dot(plan, { x: "x", y: "y", fill: "s", r: 2.5, clip: true }),
                Plot.dot([{ x: 0, y: 0 }], { x: "x", y: "y", r: 6, fill: "#222222" }),
                Plot.dot([{ x: goal, y: 0 }], { x: "x", y: "y", r: 6, fill: "#147a68" }),
            ],
        })
        """,
        variables={
            "disk": _disk,
            "fan": _fan,
            "straight": _line(straight_plan(), "straight start plan"),
            "before": _line(_before, "before the drag"),
            "rounds": _rounds,
            "plan": _line(run3["plans"][-1], "plan after the last round"),
            "goal": _s["goal_3"],
        },
        width=600,
        height=440,
    )
    inside_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { label: "round (0: the straight plan)", type: "band" },
            y: { label: "plan points inside", domain: [0, ytop], grid: true },
            marks: [
                Plot.barY(rows, { x: "round", y: "n", fill: "#6f5cbd" }),
                Plot.ruleY([0]),
            ],
        })
        """,
        variables={"rows": [{"round": i, "n": n} for i, n in enumerate(run3["inside"])],
                   "ytop": max(8, max(run3["inside"]) + 1)},
        width=340,
        height=300,
    )
    mo.vstack(
        [
            avoid_formula,
            mo.hstack([plane_plot, inside_plot], justify="start", gap=1),
            mo.md(
                rf"""
                Left: the plane, in meters. Purple: the circle. Black dot: the start. Teal dot: the goal.
                Dark gray: the straight start plan, where a gradient method stays.
                Magenta: {_shown} of the {_s["samples_3"]} tries of round 1. A darker magenta line has a larger weight.
                Light blue: the plan after each round. Blue: the plan after round {_s["rounds_3"]}.
                The dashed gray line keeps the final plan from before the drag.
                Right: the number of plan points inside the circle after each round.
                """
            ),
        ],
        gap=0.6,
    )
    return (run3,)


@app.cell(hide_code=True)
def _(avoid_formula, mo, run3):
    _s = numbers()
    _v = avoid_formula.values
    _points, _weights = run3["tries"], run3["weights"]
    _free = scene_costs(_points)[1] == 0
    _left = float(np.sum(_weights[_free & (_points[:, :, 1].mean(axis=1) > 0)]))
    _right = float(np.sum(_weights[_free & (_points[:, :, 1].mean(axis=1) < 0)]))
    _out = next((i for i, n in enumerate(run3["inside"]) if n == 0), None)
    _leave = f"The plan first leaves the circle after round {_out}." if _out is not None else "No round leaves the circle."
    _side = float(np.max(np.abs(run3["plans"][-1][:, 1])))
    mo.md(rf"""
    **Analogy.** In fog, you throw stones to find the way around a pond. A splash scores badly, a dry landing scores well.
    You walk towards the dry landings. You never need the slope of the shore.

    **Do.** Predict first, then drag to check:

    1. Click $\lambda$ and type 200. Does the plan still leave the circle?
    2. Set $\lambda$ back to 1 and drag $\sigma$ up to 3. How smooth is the plan now?
    3. Drag $\sigma$ down to 0.3. How many rounds does the plan need to leave the circle?

    **Observe.** Points inside the circle, round by round: {", ".join(str(n) for n in run3["inside"])}. {_leave}
    The final plan costs ${run3["cost"]:.2f}$. The straight plan costs ${scene_costs(scene_points(straight_plan()))[0]:.2f}$.
    In round 1, $N_{{\mathrm{{eff}}}} = {run3["neff"][0]:.1f}$ of {_s["samples_3"]} tries.
    The tries that miss the circle on the left carry the weight share ${_left:.2f}$, those on the right ${_right:.2f}$.
    The rest of the weight sits on tries that hit the circle.
    The largest sideways velocity of the final plan is ${_side:.2f}$ m/s.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_obstacle = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_obstacle])
    return (check_obstacle,)


@app.cell(hide_code=True)
def _(check_obstacle, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_obstacle.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: the weights come from the best distribution": mo.md(r"""
            Why a distribution? MPPI draws random tries, so it needs to know where good tries come from.
            The paper derives the best distribution of the input sequences (section III, pages 3 to 5).
            It is the base distribution $p$ times $\exp(-S/\lambda)$:

            $$q^*(V) = \frac{1}{\eta}\, p(V)\, \exp\Big(-\frac{S(V)}{\lambda}\Big).$$

            From here on, the derivation is our own. Why weights? MPPI cannot draw from $q^*$.
            It draws the tries from $\mathcal{N}(u, \Sigma)$ and gives each try the ratio
            $q^*(v) / \mathcal{N}(v; u, \Sigma)$ as its weight. This is importance sampling (T2).
            With $\alpha = 0$ the base distribution is $p = \mathcal{N}(0, \Sigma)$. Then the ratio is

            $$\exp\Big(-\frac{S(v)}{\lambda} - \tfrac{1}{2} v^\top \Sigma^{-1} v + \tfrac{1}{2} (v - u)^\top \Sigma^{-1} (v - u)\Big)
            = \exp\Big(-\frac{1}{\lambda}\big(S(v) + \lambda\, u^\top \Sigma^{-1} v\big)\Big)\, e^{u^\top \Sigma^{-1} u / 2}.$$

            Why split the exponential? A sum in the exponent becomes a product of factors (T1).
            The last factor is the same for each try, so the normalization removes it.
            The rest is the term $\gamma\, u^\top \Sigma^{-1} v$ of Algorithm 1 with $\gamma = \lambda$.
            The paper writes $\gamma = \lambda (1 - \alpha)$ (section III-D). The car of the lesson uses $\alpha = 1$, so $\gamma = 0$.
            The weighted mean of the tries estimates the mean of $q^*$. The weights sum to 1, so
            $\sum_k w_k v^k = u + \sum_k w_k \epsilon^k$. This is the update.
            Why subtract $\rho = \min_j S_j$? The best try then gets $\exp(0) = 1$, so $\eta \ge 1$ also for huge costs.
            The shift multiplies each exponential by the same factor (T1), so the weights stay.
            Tests: `test_weights_match_the_pairwise_form_and_survive_huge_costs`, `test_cost_scale_trades_with_the_temperature`,
            `test_temperature_ends_give_the_best_try_and_the_plain_mean`.
            """),
            "Derivation: temperature and noise set the input price": mo.md(r"""
            Why a linear model and a quadratic cost? Then the answer has a closed form to test the code against.
            Take a linear model and a quadratic cost $S(V)$. With $p = \mathcal{N}(0, \sigma^2 I)$:

            $$\log q^*(V) = -\frac{S(V)}{\lambda} - \frac{\lVert V \rVert^2}{2\sigma^2} + \text{const}.$$

            This is quadratic in $V$, so $q^*$ is a Gaussian (T3). The mean of a Gaussian is its point of largest density:

            $$U^* = \arg\min_V \Big(S(V) + \frac{\lambda}{2\sigma^2} \lVert V \rVert^2\Big).$$

            This is an LQR problem with the input price $R = \lambda / (2\sigma^2)$. Many tries bring the weighted mean to $U^*$ (T2).
            The lesson takes this step in Stage 3 and marks it as its own.
            The function `lqr_inputs` solves the LQR problem with the Riccati recursion.
            Section 1 is the same problem in one dimension, with the plan $u = 0$.
            There the new plan tends to $2 a \sigma^2 g / (2 a \sigma^2 + \lambda)$,
            the minimizer of $a (v - g)^2 + \lambda v^2 / (2 \sigma^2)$.
            Tests: `test_lqr_inputs_equal_batch_least_squares`, `test_mppi_reproduces_the_lesson_e2_table`,
            `test_temperature_and_noise_set_the_input_price`.
            The second test reproduces the error table of experiment E2 of the lesson with this code.
            """),
            "Derivation: the effective sample size for many tries": mo.md(r"""
            Why look at $N_{\mathrm{eff}} / K$? $N_{\mathrm{eff}}$ grows with $K$, but this share settles for many tries.
            Let $\tilde w_k$ be the weights before the normalization. Then
            $N_{\mathrm{eff}} = (\sum_k \tilde w_k)^2 / \sum_k \tilde w_k^2$, and for many tries
            $N_{\mathrm{eff}} / K \to E[\tilde w]^2 / E[\tilde w^2]$.
            In section 1, put $s^2 = \lambda / (2a)$. The weight $\exp(-a (v - g)^2 / \lambda)$ is the Gaussian bump
            $\exp(-(v - g)^2 / (2 s^2))$. The product of two Gaussians gives

            $$E[\tilde w] = \sqrt{\frac{s^2}{\sigma^2 + s^2}}\, \exp\Big(-\frac{g^2}{2(\sigma^2 + s^2)}\Big),$$

            and $E[\tilde w^2]$ is the same with $s^2 / 2$ in place of $s^2$.
            The particle filter notebook uses the same ratio for its likelihood weights.
            Test: `test_section_1_limits_match_a_grid_and_monte_carlo` checks it against a grid integral and many draws.
            """),
            "Derivation: why a gradient method stays on the straight line": mo.md(r"""
            Why look at the slope? A gradient step is the step size times the slope (T4).
            The count $n$ changes only when a point crosses the edge of the circle. Between two crossings it is constant.
            So its slope is 0 wherever the slope exists.
            On the straight plan each point $p_t$ equals $r_t$. The slope of the tracking term, $2 (p_t - r_t)$, is 0 too.
            A gradient step of any size thus leaves the plan where it is, with points inside the circle.
            Why can MPPI move? It compares cost values. One point less inside multiplies the weight of a try by $\exp(P/\lambda)$ (T1).
            Why can a high temperature fail? Let the tries come in mirror pairs, with the sideways noise $+\epsilon$ and $-\epsilon$.
            The two tries of a pair have the same cost, so the same weight. Their sideways noise cancels in the mean.
            Then the plan stays on the line. The mean of a left pass and a right pass goes through the middle.
            A high temperature makes all weights nearly equal, so the update comes close to this mean.
            Tests: `test_straight_plan_is_a_flat_point_for_a_gradient`, `test_mirror_tries_give_no_sideways_update`,
            `test_section_3_defaults_leave_the_circle_and_a_hot_plan_does_not`.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _sig, _hot, _cool = 1.0, 200.0, 1.0
    _n_hot = avoid_rounds(_sig, _hot)["inside"][-1]
    _n_cool = avoid_rounds(_sig, _cool)["inside"][-1]
    _rounds = numbers()["rounds_3"]
    mo.vstack(
        [
            mo.md(r"""
            ## 4. Teach back

            **Teach back.** A colleague sets a high temperature, so that every try counts.
            The robot faces an obstacle with free space on both sides. What does the plan do, and why?
            Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(rf"""
            All weights become almost equal, so the update is close to the plain mean of the noise.
            That mean is close to 0, so the plan hardly moves.
            Tries that pass left and tries that pass right also cancel, so the plan stays in the middle.
            In section 3 with $\sigma = {_sig:g}$ and $\lambda = {_hot:g}$, the plan keeps {_n_hot} points inside after {_rounds} rounds.
            With $\lambda = {_cool:g}$ it keeps {_n_cool}. A low temperature follows the best tries and picks one side.
            """)}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread sections 1 and 3 and the first derivation.
            Then read Stage 2 (the temperature) and Stage 6 (obstacles) of the lesson, and Algorithm 2 of the paper.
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
