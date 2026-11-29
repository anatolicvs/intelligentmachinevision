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
def scenario():
    """Constants of the robot run that all sections share. Lengths in m."""
    return {
        "steps_per_side": 4,      # measured moves along each side of the square
        "side": 4.0,              # side length of the square
        "noise": 0.03,            # standard deviation of the true noise of each measurement, per axis
        "seed": 4,                # seed of that noise
        "sigma_odo": 0.10,        # start value of sigma_odo
        "sigma_loop": 0.10,       # start value of sigma_loop
        "drift": 0.05,            # start value of the drift: (drift, -drift) adds to each measured move
        "false_edge": (2, 10),    # the two poses that the false loop closure ties together
        "kernel_quantile": 0.95,  # delta^2 is this quantile of chi^2 with 2 degrees of freedom
        "delta_min": 1.5,         # smallest delta of the widget: above it the Huber minimum is unique (tests)
    }


@app.function
def square_path(steps_per_side, side):
    """True positions of a robot that drives once around a square, counterclockwise. Shape (4 * steps + 1, 2)."""
    h = side / steps_per_side
    headings = np.repeat(np.arange(4) * (math.pi / 2.0), steps_per_side)
    moves = h * np.stack([np.cos(headings), np.sin(headings)], axis=1)
    return np.vstack([np.zeros((1, 2)), np.cumsum(moves, axis=0)])


@app.function
def loop_graph(drift, steps_per_side=4, side=4.0, noise=0.03, seed=4):
    """A pose graph of one loop: odometry edges (k, k+1) and one loop closure (0, N).

    Each measured move z_{k,k+1} is the true move plus (drift, -drift) plus Gaussian noise. The loop closure
    measures x_N - x_0, which is zero: the robot ends where it started. The noise does not depend on the drift.
    Returns a dict with truth (N+1, 2), edges (N+1, 2), z (N+1, 2) and n_odo = N.
    """
    truth = square_path(steps_per_side, side)
    n = len(truth) - 1
    rng = np.random.default_rng(seed)
    z_odo = np.diff(truth, axis=0) + np.array([drift, -drift]) + rng.normal(0.0, noise, (n, 2))
    z_loop = truth[n] - truth[0] + rng.normal(0.0, noise, 2)
    edges = np.vstack([np.stack([np.arange(n), np.arange(1, n + 1)], axis=1), [[0, n]]])
    return {"truth": truth, "edges": edges, "z": np.vstack([z_odo, z_loop]), "n_odo": n}


@app.function
def odometry_chain(z_odo):
    """The start guess: chain the measured moves from x_0 = (0, 0)."""
    return np.vstack([np.zeros((1, 2)), np.cumsum(np.asarray(z_odo, dtype=float), axis=0)])


@app.function
def edge_errors(x, edges, z):
    """e_ij = z_ij - (x_j - x_i) of every edge, shape (m, 2) (deck 16-graph-slam p21 and p26)."""
    x = np.asarray(x, dtype=float)
    return np.asarray(z, dtype=float) - (x[edges[:, 1]] - x[edges[:, 0]])


@app.function
def cost(x, edges, z, omega):
    """F(x) = sum e_ij^T Omega_ij e_ij with Omega_ij = omega_ij I: one number omega per edge."""
    e = edge_errors(x, edges, z)
    return float(np.sum(np.asarray(omega, dtype=float) * np.sum(e * e, axis=1)))


@app.function
def build_system(x, edges, z, omega, prior=0.0):
    """H (2n x 2n) and b (2n,) of the cost linearized at x. Pose k owns rows 2k and 2k + 1.

    J_i = de/dx_i = +I and J_j = de/dx_j = -I. So edge (i, j) adds J_i^T Omega J_i = omega I to block ii,
    omega I to block jj, J_i^T Omega J_j = -omega I to the blocks ij and ji, omega e to b_i and -omega e to b_j.
    Every block is a multiple of I. The incidence matrix A (one row per edge: -1 at i, +1 at j) adds all
    edges at once: the multiples form A^T diag(omega) A, and b = -A^T (omega e). The x rows and the y rows
    of H then get the same multiples.
    prior > 0 adds one more edge on x_0 alone, (0 - x_0)^T (prior I) (0 - x_0): it holds x_0 at the origin.
    """
    x = np.asarray(x, dtype=float)
    omega = np.asarray(omega, dtype=float)
    m, n = len(edges), len(x)
    incidence = np.zeros((m, n))
    incidence[np.arange(m), edges[:, 0]] -= 1.0
    incidence[np.arange(m), edges[:, 1]] += 1.0
    e = edge_errors(x, edges, z)
    table = incidence.T @ (omega[:, None] * incidence)
    g = -incidence.T @ (omega[:, None] * e)
    table[0, 0] += prior
    g[0] += prior * x[0]
    H = np.zeros((2 * n, 2 * n))
    H[0::2, 0::2] = table
    H[1::2, 1::2] = table
    return H, g.ravel()


@app.function
def solve_step(H, b, anchor=True):
    """Delta x, shape (n, 2), from H Delta x = -b.

    anchor=True fixes x_0: it deletes the two rows and columns of x_0 (Grisetti et al. 2010).
    anchor=False solves with the full H, which needs a prior on x_0.
    """
    if not anchor:
        return np.linalg.solve(H, -b).reshape(-1, 2)
    dx = np.zeros_like(b)
    dx[2:] = np.linalg.solve(H[2:, 2:], -b[2:])
    return dx.reshape(-1, 2)


@app.function
def gauss_newton(x0, edges, z, omega, alpha=1.0, steps=8, prior=0.0):
    """Repeat x <- x + alpha Delta x with H Delta x = -b. prior > 0: full H with the prior; prior = 0: x_0 fixed.

    Returns (costs, x): the cost F (prior term included) before the first step and after each step, and the last x.
    """
    x = np.array(x0, dtype=float)
    costs = [cost(x, edges, z, omega) + prior * float(x[0] @ x[0])]
    for _ in range(steps):
        H, b = build_system(x, edges, z, omega, prior)
        x = x + alpha * solve_step(H, b, anchor=prior == 0.0)
        costs.append(cost(x, edges, z, omega) + prior * float(x[0] @ x[0]))
    return np.array(costs), x


@app.function
def optimum(edges, z, omega, x0):
    """The minimum of F with x_0 fixed: one full step from x0. It is exact, because e is linear in x."""
    H, b = build_system(x0, edges, z, omega)
    return np.asarray(x0, dtype=float) + solve_step(H, b)


@app.function
def loop_shares(sigmas):
    """Share of the loop gap that each edge of one loop keeps at the optimum: sigma_k^2 / sum sigma^2."""
    v = np.asarray(sigmas, dtype=float) ** 2
    return v / v.sum()


@app.function
def loop_min_cost(gap, sigmas):
    """The minimum F* = |d|^2 / sum sigma^2 of one loop with the gap d."""
    d = np.asarray(gap, dtype=float)
    return float(d @ d) / float(np.sum(np.asarray(sigmas, dtype=float) ** 2))


@app.function
def rms_error(x, truth):
    """Root mean square distance between estimated and true positions, in m."""
    d = np.asarray(x, dtype=float) - np.asarray(truth, dtype=float)
    return math.sqrt(float(np.mean(np.sum(d * d, axis=1))))


@app.function
def solve_loop(sigma_odo, sigma_loop, drift):
    """Section 1: the loop graph, its odometry guess x0 and its optimum, with the numbers that the text needs."""
    sc = scenario()
    g = loop_graph(drift, sc["steps_per_side"], sc["side"], sc["noise"], sc["seed"])
    n = g["n_odo"]
    sigmas = np.r_[np.full(n, sigma_odo), sigma_loop]
    omega = sigmas ** -2.0
    x0 = odometry_chain(g["z"][:n])
    x_opt = optimum(g["edges"], g["z"], omega, x0)
    return {
        **g, "sigmas": sigmas, "omega": omega, "x0": x0, "x_opt": x_opt,
        "gap": edge_errors(x0, g["edges"], g["z"])[-1],      # d = z_loop - sum of the measured moves
        "F0": cost(x0, g["edges"], g["z"], omega),
        "F_opt": cost(x_opt, g["edges"], g["z"], omega),
        "residuals": np.linalg.norm(edge_errors(x_opt, g["edges"], g["z"]), axis=1),
        "shares": loop_shares(sigmas),
    }


@app.function
def anchor_information(log10_sigma0):
    """The number in Omega_0 = I / sigma_0^2 of the prior on x_0, for sigma_0 = 10^log10_sigma0 m."""
    return 10.0 ** (-2.0 * log10_sigma0)


@app.function
def step_gap_ratio(alpha):
    """(F(x + alpha Delta x) - F*) / (F(x) - F*) on an exact quadratic: (1 - alpha)^2."""
    return (1.0 - alpha) ** 2


@app.function
def nonzero_blocks(n, edges):
    """Nonzero 2x2 blocks of H: one per pose on the diagonal, two per pair of poses that an edge ties."""
    pairs = {(min(i, j), max(i, j)) for i, j in np.asarray(edges).tolist() if i != j}
    return n + 2 * len(pairs)


@app.function
def chi2_quantile_2dof(p):
    """The p-quantile of chi^2 with 2 degrees of freedom: P(s > c) = exp(-c / 2), so c = -2 ln(1 - p)."""
    return -2.0 * math.log(1.0 - p)


@app.function
def huber_rho(e, delta):
    """rho(e) = e^2 for |e| <= delta, else 2 delta |e| - delta^2. e is the whitened error length sqrt(s).

    On s = e^2 this is the g2o form rho(s) = s or 2 delta sqrt(s) - delta^2 (robust_kernel_impl.cpp; Huber 1964).
    """
    a = np.abs(np.asarray(e, dtype=float))
    return np.where(a <= delta, a * a, 2.0 * delta * a - delta * delta)


@app.function
def huber_weight(e, delta):
    """The IRLS weight w = d rho / d s with s = e^2: 1 inside delta, delta / |e| outside."""
    a = np.abs(np.asarray(e, dtype=float))
    return np.where(a <= delta, 1.0, delta / np.maximum(a, delta))


@app.function
def huber_pull(e, delta):
    """The pull |d rho / d e| = 2 min(|e|, delta) of one edge. It never exceeds 2 delta."""
    return 2.0 * np.minimum(np.abs(np.asarray(e, dtype=float)), delta)


@app.function
def whitened_lengths(x, edges, z, omega):
    """sqrt(e^T Omega e) of each edge: the length of its error in units of its sigma."""
    e = edge_errors(x, edges, z)
    return np.sqrt(np.asarray(omega, dtype=float) * np.sum(e * e, axis=1))


@app.function
def robust_cost(x, edges, z, omega, delta):
    """The Huber cost sum_k rho(sqrt(e_k^T Omega_k e_k))."""
    return float(np.sum(huber_rho(whitened_lengths(x, edges, z, omega), delta)))


@app.function
def irls_huber(x0, edges, z, omega, delta, rounds=600, tol=1e-11):
    """Iteratively reweighted least squares for the Huber cost, with x_0 fixed.

    Each round freezes the weights w_k at the current poses and solves the weighted problem exactly with one full
    step (e is linear). It stops when no pose moves more than tol. Returns (poses, final weights, rounds used).
    """
    x = np.array(x0, dtype=float)
    omega = np.asarray(omega, dtype=float)
    used = 0
    for used in range(1, rounds + 1):
        w = huber_weight(whitened_lengths(x, edges, z, omega), delta)
        H, b = build_system(x, edges, z, omega * w)
        step = solve_step(H, b)
        x = x + step
        if float(np.max(np.abs(step))) < tol:
            break
    return x, huber_weight(whitened_lengths(x, edges, z, omega), delta), used


@app.function
def false_loop_case(delta, claim):
    """Section 3: the loop of section 1 at its start values plus one false loop closure.

    The false edge ties the poses scenario()["false_edge"] = (a, b) and claims x_b - x_a = (0, claim), with the
    sigma of the true loop closure. Returns the clean map, the L2 map, the Huber map and their numbers.
    """
    sc = scenario()
    base = solve_loop(sc["sigma_odo"], sc["sigma_loop"], sc["drift"])
    a, b = sc["false_edge"]
    edges = np.vstack([base["edges"], [[a, b]]])
    z = np.vstack([base["z"], [[0.0, claim]]])
    omega = np.r_[base["omega"], sc["sigma_loop"] ** -2.0]
    x_l2 = optimum(edges, z, omega, base["x0"])
    x_h, w, used = irls_huber(base["x0"], edges, z, omega, delta)
    return {
        "truth": base["truth"], "x0": base["x0"], "x_clean": base["x_opt"], "x_l2": x_l2, "x_huber": x_h,
        "edges": edges, "z": z, "omega": omega, "pair": (a, b), "weights": w, "rounds": used,
        "e_false_l2": float(whitened_lengths(x_l2, edges, z, omega)[-1]),
        "e_false_huber": float(whitened_lengths(x_h, edges, z, omega)[-1]),
        "rms_odo": rms_error(base["x0"], base["truth"]), "rms_clean": rms_error(base["x_opt"], base["truth"]),
        "rms_l2": rms_error(x_l2, base["truth"]), "rms_huber": rms_error(x_h, base["truth"]),
    }


@app.function
def tex_sci(value, digits=2):
    """A positive number in LaTeX scientific notation, for example 5.80 \\times 10^{-2}."""
    exponent = int(math.floor(math.log10(abs(value))))
    mantissa = round(value / 10.0 ** exponent, digits)
    if abs(mantissa) >= 10.0:
        mantissa, exponent = mantissa / 10.0, exponent + 1
    return rf"{mantissa:.{digits}f} \times 10^{{{exponent}}}"


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("What is the error of one edge in a pose graph without headings?",
         "e_ij = z_ij - (x_j - x_i): the measured move minus the move that the poses predict. It is linear in x."),
        ("One loop has edges with the variances sigma_k^2. Which share of the gap does edge k keep at the optimum?",
         "sigma_k^2 / sum sigma^2. The edges act like springs in series: the softest spring stretches most. "
         "The minimum cost is F* = |d|^2 / sum sigma^2."),
        ("Why is H singular without an anchor?",
         "A common shift of all poses changes no error. In the plane the shifts along x and y give two zero "
         "eigenvalues. A fixed x_0 or a prior on x_0 removes them."),
        ("Why does one Gauss-Newton step solve a pose graph without headings?",
         "J_i = I and J_j = -I do not depend on x, so F is an exact quadratic. H dx = -b jumps to its bottom. "
         "Headings make e nonlinear, and then the steps repeat."),
        ("How does the Huber kernel limit the damage of a false loop closure?",
         "Beyond delta, rho grows only linearly, so the pull of one edge stays at 2 delta. "
         "IRLS gives that edge the weight delta / |e|."),
        ("What does a step size alpha do on an exact quadratic?",
         "Each step multiplies F - F* by (1 - alpha)^2. alpha = 1 lands at once, alpha = 2 bounces, alpha > 2 diverges."),
    ]


@app.function
def test_b_and_H_are_half_the_gradient_and_the_hessian():
    # F = sum e^T Omega e has the gradient 2 b and the Hessian 2 H. F is quadratic, so central
    # differences have no truncation error; only round-off remains.
    g = loop_graph(0.07)
    n = g["n_odo"]
    omega = np.r_[np.full(n, 50.0), 400.0]
    x = odometry_chain(g["z"][:n]) + np.random.default_rng(1).normal(0.0, 0.3, (n + 1, 2))
    H, b = build_system(x, g["edges"], g["z"], omega)
    flat, h, dim = x.ravel(), 1e-3, 2 * (n + 1)
    unit = np.eye(dim)

    def f(v):
        return cost(v.reshape(-1, 2), g["edges"], g["z"], omega)

    grad = np.array([(f(flat + h * u) - f(flat - h * u)) / (2.0 * h) for u in unit])
    assert np.max(np.abs(grad - 2.0 * b)) < 1e-6 * np.max(np.abs(grad))
    hess = np.array([[(f(flat + h * u + h * v) - f(flat + h * u - h * v) - f(flat - h * u + h * v)
                       + f(flat - h * u - h * v)) / (4.0 * h * h) for v in unit] for u in unit])
    assert np.max(np.abs(hess - 2.0 * H)) < 1e-5 * np.max(np.abs(hess))


@app.function
def test_one_full_step_lands_on_the_least_squares_solution():
    # e is linear in x, so one step from any start must give the solution of np.linalg.lstsq on the
    # whitened system (x_j - x_i) / sigma = z / sigma with x_0 = 0.
    g = loop_graph(0.12)
    n = g["n_odo"]
    sigmas = np.r_[np.full(n, 0.2), 0.05]
    start = np.random.default_rng(2).normal(0.0, 5.0, (n + 1, 2))
    start[0] = 0.0
    H, b = build_system(start, g["edges"], g["z"], sigmas ** -2.0)
    x_step = start + solve_step(H, b)
    A = np.zeros((len(g["edges"]), n))          # the columns hold x_1 ... x_N
    for k, (i, j) in enumerate(g["edges"]):
        if j > 0:
            A[k, j - 1] += 1.0 / sigmas[k]
        if i > 0:
            A[k, i - 1] -= 1.0 / sigmas[k]
    solution = np.linalg.lstsq(A, g["z"] / sigmas[:, None], rcond=None)[0]
    assert np.max(np.abs(x_step[1:] - solution)) < 1e-9


@app.function
def test_loop_shares_match_a_direct_solve():
    # One loop: at the optimum edge k keeps sigma_k^2 / sum sigma^2 of the gap, and F* = |d|^2 / sum sigma^2.
    for sigma_odo, sigma_loop, drift in [(0.1, 0.1, 0.05), (0.05, 0.5, -0.1), (0.3, 0.02, 0.15)]:
        run = solve_loop(sigma_odo, sigma_loop, drift)
        assert np.allclose(run["residuals"] / np.linalg.norm(run["gap"]), run["shares"], rtol=0.0, atol=1e-10)
        assert abs(run["F_opt"] - loop_min_cost(run["gap"], run["sigmas"])) < 1e-9 * run["F_opt"]


@app.function
def test_step_size_shrinks_the_gap_by_one_minus_alpha_squared():
    # On an exact quadratic F(x + alpha dx) - F* = (1 - alpha)^2 (F(x) - F*). The costs come from direct evaluation.
    run = solve_loop(0.1, 0.2, 0.08)
    for alpha in (0.3, 1.0, 1.7, 2.0, 2.4):
        costs, _ = gauss_newton(run["x0"], run["edges"], run["z"], run["omega"], alpha=alpha, steps=3)
        for k in range(1, 4):
            predicted = step_gap_ratio(alpha) ** k * (costs[0] - run["F_opt"])
            assert abs((costs[k] - run["F_opt"]) - predicted) < 1e-9 * max(costs)


@app.function
def test_a_common_shift_is_a_null_direction_of_H():
    # Shifting all poses by t changes no error: F stays, H (t, t, ..., t) = 0, and H has exactly 2 zero eigenvalues.
    run = solve_loop(0.1, 0.1, 0.05)
    n = len(run["x0"])
    H, _ = build_system(run["x0"], run["edges"], run["z"], run["omega"])
    for t in ([1.0, 0.0], [0.0, 1.0], [0.3, -2.0]):
        assert abs(cost(run["x0"] + np.array(t), run["edges"], run["z"], run["omega"]) - run["F0"]) < 1e-9 * run["F0"]
        assert np.max(np.abs(H @ np.tile(t, n))) < 1e-9
    eig = np.linalg.eigvalsh(H)
    assert int(np.sum(eig < 1e-9 * eig[-1])) == 2


@app.function
def test_the_prior_anchor_gives_the_same_map():
    # A prior on x_0 of any strength gives the map of the fixed x_0, which lstsq checks above.
    run = solve_loop(0.1, 0.3, -0.06)
    for sigma0 in (0.01, 1.0, 100.0):
        _, x = gauss_newton(run["x0"], run["edges"], run["z"], run["omega"], alpha=1.0, steps=1, prior=sigma0 ** -2.0)
        assert np.max(np.abs(x - run["x_opt"])) < 1e-6


@app.function
def test_nonzero_blocks_match_the_assembled_H():
    # Count the nonzero 2x2 blocks of the assembled H, with and without the false loop closure.
    run = solve_loop(0.1, 0.1, 0.05)
    n = len(run["x0"])
    for edges in (run["edges"], np.vstack([run["edges"], [[2, 10]]])):
        H, _ = build_system(run["x0"], edges, np.zeros((len(edges), 2)), np.ones(len(edges)))
        blocks = sum(bool(np.any(H[2 * p:2 * p + 2, 2 * q:2 * q + 2])) for p in range(n) for q in range(n))
        assert blocks == nonzero_blocks(n, edges)


@app.function
def test_huber_weight_is_the_derivative_of_rho():
    # w = d rho / d s with s = e^2: central differences in s. The pull d rho / d e stays below 2 delta on a grid.
    delta = 1.7
    for e in (0.2, 1.0, 1.69, 1.71, 3.0, 25.0):
        s, h = e * e, 1e-6
        slope = (huber_rho(math.sqrt(s + h), delta) - huber_rho(math.sqrt(s - h), delta)) / (2.0 * h)
        assert abs(slope - huber_weight(e, delta)) < 1e-6
    grid = np.linspace(0.0, 50.0, 50_001)
    pull = np.diff(huber_rho(grid, delta)) / np.diff(grid)
    assert pull.max() <= 2.0 * delta + 1e-9
    assert np.max(np.abs(pull - huber_pull(0.5 * (grid[1:] + grid[:-1]), delta))) < 1e-3


@app.function
def test_irls_stops_at_a_stationary_point_of_the_huber_cost():
    # The Huber cost is convex in x and has a continuous gradient. Its central differences (no weights involved)
    # must vanish at the IRLS result, so that result is the global minimum. Random moves must not lower the cost.
    for delta, claim in ((2.45, 0.0), (1.5, 3.5)):
        case = false_loop_case(delta, claim)
        edges, z, omega = case["edges"], case["z"], case["omega"]

        def f(v):
            return robust_cost(np.vstack([np.zeros((1, 2)), v.reshape(-1, 2)]), edges, z, omega, delta)

        h = 1e-7
        start, best = case["x0"][1:].ravel(), case["x_huber"][1:].ravel()
        unit = np.eye(best.size)
        grad0 = np.array([(f(start + h * u) - f(start - h * u)) / (2.0 * h) for u in unit])
        grad = np.array([(f(best + h * u) - f(best - h * u)) / (2.0 * h) for u in unit])
        assert np.max(np.abs(grad)) < 1e-6 * np.max(np.abs(grad0))
        rng = np.random.default_rng(3)
        assert all(f(best + rng.normal(0.0, 0.05, best.size)) > f(best) for _ in range(200))


@app.function
def test_the_huber_minimum_is_unique_on_the_widget_range():
    # On the range of the widget all true edges end within delta, so the cost is strictly convex near the
    # minimum, and IRLS from the odometry guess and from the L2 map must reach the same map.
    for delta in (scenario()["delta_min"], 2.45, 6.0):
        for claim in (0.0, 3.5, 6.0):
            case = false_loop_case(delta, claim)
            other, _, _ = irls_huber(case["x_l2"], case["edges"], case["z"], case["omega"], delta)
            assert np.max(np.abs(other - case["x_huber"])) < 1e-7
            assert np.all(whitened_lengths(case["x_huber"], case["edges"], case["z"], case["omega"])[:-1] < delta)


@app.function
def test_a_small_delta_gives_a_flat_valley_of_minima():
    # Below the widget range two starts end at two different maps with the same Huber cost. The midpoint has
    # that cost too: the minima form a flat valley, as a convex cost allows.
    delta, claim = 0.5, 3.5
    case = false_loop_case(delta, claim)
    args = (case["edges"], case["z"], case["omega"], delta)
    xa, _, _ = irls_huber(case["x0"], *args, rounds=5000, tol=1e-12)
    xb, _, _ = irls_huber(case["x_l2"], *args, rounds=5000, tol=1e-12)
    fa, fb, fm = (robust_cost(x, *args) for x in (xa, xb, 0.5 * (xa + xb)))
    assert np.max(np.abs(xa - xb)) > 0.1
    assert abs(fa - fb) < 1e-9 * fa and abs(fm - fa) < 1e-9 * fa


@app.function
def test_chi2_quantile_by_monte_carlo():
    # The sum of two squared standard normals exceeds the 95 % quantile in 5 % of the draws.
    # 400,000 draws: the standard error of that fraction is 3.4e-4. The tolerance 0.003 is 8.7 standard
    # errors, so a correct quantile fails with a probability below 1e-15.
    s = np.sum(np.random.default_rng(5).normal(size=(400_000, 2)) ** 2, axis=1)
    assert abs(float(np.mean(s > chi2_quantile_2dof(0.95))) - 0.05) < 0.003


@app.cell
def _():
    import marimo as mo
    from wigglystuff import ObservablePlot, TangleLatex

    # Role palette of interactive_math/curriculum.json: one color for each role, in every notebook.
    UNCERTAINTY = {"light": "#b45b1b", "dark": "#ffad66"}
    DATA = {"light": "#147a68", "dark": "#5ed5bd"}
    WEIGHT = {"light": "#a23b78", "dark": "#f08bc2"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    return DATA, MODEL, ObservablePlot, TangleLatex, UNCERTAINTY, WEIGHT, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Pose-graph SLAM as least squares

    A robot drives a loop and measures each move. Small errors add up, so the measured path misses its own start.
    When the robot recognizes the start, a pose graph pulls the path shut. This notebook lets you move every number of that pull.

    | Where this idea lives in the repository | File |
    |---|---|
    | Graph-SLAM lesson: edge error, sparse system, Gauss-Newton, robust kernels | [`mobile_robotics/lecture16_graph_slam/`](../../mobile_robotics/lecture16_graph_slam/README.md) |
    | Your tasks in that lesson | [`exercise.py`](../../mobile_robotics/lecture16_graph_slam/exercise.py) |
    | Our solver: `build_system`, `solve_step`, `robust_weight` | [`solution.py`](../../mobile_robotics/lecture16_graph_slam/solution.py) |
    | PoRA pose-graph notebook | [`pora_solutions/ch14/pose_graph_slam.ipynb`](../../pora_solutions/ch14/pose_graph_slam.ipynb) |
    | Gauss-Newton on small problems | [`interactive_math/foundations/07_least_squares.py`](../foundations/07_least_squares.py) |

    | Formula | Source |
    |---|---|
    | $e_{ij}$ and $F(x)$ | Deck `16-graph-slam` of the Freiburg course (private copy), pages 21 and 26; Grisetti et al. 2010, "A Tutorial on Graph-Based SLAM" |
    | $H\,\Delta x = -b$ and the anchor | Deck `16-graph-slam`, page 27; Grisetti et al. 2010 |
    | $\rho_{\text{Huber}}$ | Huber 1964, "Robust Estimation of a Location Parameter"; g2o `robust_kernel_impl.cpp` |
    | Shares of a loop, step size, gauge | Our derivations below; a test checks each one |

    Notation: $x_i$ is the position of pose $i$ in the plane, in m. $z_{ij}$ is the measured move from pose $i$ to pose $j$.
    The poses carry no heading here, so every error is linear in $x$. Lecture 16 adds the heading.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    _sc = scenario()
    _n = 4 * _sc["steps_per_side"]
    mo.md(rf"""
    ## 1. One edge is a spring: error and cost

    Each measurement ties two poses together. The edge error $e_{{ij}} = z_{{ij}} - (x_j - x_i)$ compares the measured move with the predicted move.
    The cost $F(x) = \sum e_{{ij}}^\top \Omega_{{ij}}\, e_{{ij}}$ adds up all squared errors.
    The information matrix $\Omega_{{ij}} = I/\sigma_{{ij}}^2$ weights each edge: a precise edge counts more.

    The robot drives {_n} moves around a square with sides of {_sc["side"]:.0f} m. A drift adds the same error to each measured move.
    At the end the robot recognizes the start, so one loop closure ties $x_{{{_n}}}$ to $x_0$.
    The solver fixes $x_0$ and moves all other poses to the minimum of $F$.

    Drag the colored numbers sideways. Click a number to type a value.
    """)
    return


@app.cell(hide_code=True)
def _(TangleLatex, UNCERTAINTY, mo):
    _sc = scenario()
    springs = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"z_{k,k+1} &= \text{true move} + (\note{dr}{\tangle{drift}},\ -\tangle{drift}) + \text{noise} \\"
                r"e_{ij} &= z_{ij} - (x_j - x_i) \\"
                r"F(x) &= \textstyle\sum e_{ij}^\top\, \Omega_{ij}\, e_{ij}, \quad \Omega_{ij} = I/\sigma_{ij}^2 \\"
                r"\sigma_{\text{odo}} &= \note{so}{\tangle{so}}\ \text{m}, \quad \sigma_{\text{loop}} = \note{sl}{\tangle{sl}}\ \text{m}"
                r"\end{aligned}"
            ),
            parameters={
                "drift": {"value": _sc["drift"], "min_value": -0.2, "max_value": 0.2, "step": 0.01, "digits": 2, "color": UNCERTAINTY},
                "so": {"value": _sc["sigma_odo"], "min_value": 0.02, "max_value": 1.0, "step": 0.01, "digits": 2, "color": UNCERTAINTY},
                "sl": {"value": _sc["sigma_loop"], "min_value": 0.01, "max_value": 2.0, "step": 0.01, "digits": 2, "color": UNCERTAINTY},
            },
            notes={
                "dr": {"text": "drift added to each move", "side": "top"},
                "so": {"text": "odometry noise per move", "side": "bottom"},
                "sl": {"text": "loop closure noise", "side": "bottom"},
            },
            theme="light",
        )
    )
    return (springs,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, springs):
    _v, _v0 = springs.values, springs.committed_values
    loop_run = solve_loop(_v["so"], _v["sl"], _v["drift"])
    _before = solve_loop(_v0["so"], _v0["sl"], _v0["drift"])["x_opt"]
    _n = loop_run["n_odo"]
    _all = np.vstack([loop_run["truth"], loop_run["x0"], loop_run["x_opt"], _before])
    _mid = 0.5 * (_all.min(axis=0) + _all.max(axis=0))
    _half = 0.5 * float(np.max(_all.max(axis=0) - _all.min(axis=0))) + 0.6
    _end, _seen = loop_run["x0"][-1], loop_run["x0"][0] + loop_run["z"][-1]
    map_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 45, marginBottom: 40,
            x: { domain: dx, label: "x (m)" },
            y: { domain: dy, label: "y (m)", grid: true },
            marks: [
                Plot.line(truth, { x: "x", y: "y", stroke: "#444444", strokeWidth: 1.5 }),
                Plot.line(odo, { x: "x", y: "y", stroke: "#147a68", strokeWidth: 1.5 }),
                Plot.dot(odo, { x: "x", y: "y", fill: "#147a68", r: 2.5 }),
                Plot.link(gap, { x1: "x1", y1: "y1", x2: "x2", y2: "y2", stroke: "#b45b1b", strokeWidth: 2.5, strokeDasharray: "5,4" }),
                Plot.line(before, { x: "x", y: "y", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(opt, { x: "x", y: "y", stroke: "#246bce", strokeWidth: 2.5 }),
                Plot.dot(opt, { x: "x", y: "y", fill: "#246bce", r: 3.5 }),
                Plot.text(tags, { x: "x", y: "y", text: "text", dx: -10, textAnchor: "end", fill: "#222222", fontSize: 12, stroke: "white", strokeWidth: 4, paintOrder: "stroke" }),
            ],
        })
        """,
        variables={
            "dx": [float(_mid[0] - _half), float(_mid[0] + _half)],
            "dy": [float(_mid[1] - _half), float(_mid[1] + _half)],
            "truth": [{"x": float(a), "y": float(b)} for a, b in loop_run["truth"]],
            "odo": [{"x": float(a), "y": float(b)} for a, b in loop_run["x0"]],
            "opt": [{"x": float(a), "y": float(b)} for a, b in loop_run["x_opt"]],
            "before": [{"x": float(a), "y": float(b)} for a, b in _before],
            "gap": [{"x1": float(_end[0]), "y1": float(_end[1]), "x2": float(_seen[0]), "y2": float(_seen[1])}],
            "tags": [{"x": 0.0, "y": 0.0, "text": "start"}],
        },
        width=420,
        height=420,
    )
    _labels = [str(k + 1) for k in range(_n)] + ["loop"]
    bar_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 50, marginBottom: 40,
            x: { domain: names, label: "edge", ticks: shown },
            y: { grid: true, label: "|e| at the optimum (m)" },
            marks: [
                Plot.barY(rows, { x: "edge", y: "r", fill: "#b45b1b" }),
                Plot.ruleY([0]),
            ],
        })
        """,
        variables={
            "names": _labels,
            "shown": [_labels[0], _labels[_n // 4 - 1], _labels[_n // 2 - 1], _labels[3 * _n // 4 - 1], "loop"],
            "rows": [{"edge": name, "r": float(r)} for name, r in zip(_labels, loop_run["residuals"])],
        },
        width=380,
        height=420,
    )
    mo.vstack(
        [
            springs,
            mo.hstack([map_plot, bar_plot], justify="start", gap=1),
            mo.md(
                rf"""
                Teal: the odometry chain, the start guess. Orange dashed: its gap to the loop closure, $|d| = {np.linalg.norm(loop_run["gap"]):.3f}$ m.
                Blue: the optimum. Gray: the true path. The dashed gray line is the optimum before your last drag.
                Right: the error $|e_{{ij}}|$ of each edge at the optimum. The cost falls from $F = {loop_run["F0"]:.2f}$ to $F^* = {loop_run["F_opt"]:.3f}$.
                """
            ),
        ],
        gap=0.6,
    )
    return (loop_run,)


@app.cell(hide_code=True)
def _(loop_run, mo):
    _sh = loop_run["shares"]
    mo.md(rf"""
    **Analogy.** Picture the edges as springs in a closed ring. Pull the ring open by the gap, and every spring stretches.
    A soft spring, one with a large $\sigma$, stretches most. The deck uses masses and springs too (page 8).

    **Do.** Predict first, then drag to check:

    1. Drag $\sigma_{{\text{{loop}}}}$ far below $\sigma_{{\text{{odo}}}}$. Which edges absorb the gap now?
    2. Double the drift. What happens to $F^*$, and to the shares?
    3. Drag $\sigma_{{\text{{loop}}}}$ to its largest value. Does the blue path still close?

    **Observe.** The loop closure keeps {100 * _sh[-1]:.1f} % of the gap. Each odometry edge keeps {100 * _sh[0]:.1f} %.
    These shares equal $\sigma_k^2 / \sum \sigma^2$, so the drift cannot change them.
    The minimum cost is $F^* = |d|^2 / \sum \sigma^2 = {loop_min_cost(loop_run["gap"], loop_run["sigmas"]):.3f}$, the same value as the solver gives.
    The map error against the truth falls from {rms_error(loop_run["x0"], loop_run["truth"]):.3f} m for the odometry to {rms_error(loop_run["x_opt"], loop_run["truth"]):.3f} m for the optimum.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. One linear solve: $H\,\Delta x = -b$

    Linearize each error at the current poses: $e_{ij}(x + \Delta x) \approx e_{ij} + J_{ij}\,\Delta x$. The cost becomes a bowl in $\Delta x$.
    Its bottom solves $H\,\Delta x = -b$ with $H = \sum J^\top \Omega J$ and $b = \sum J^\top \Omega\, e$.
    Here $J_i = I$ and $J_j = -I$ do not depend on $x$, so the bowl is exact. One full step lands on the minimum.

    No edge knows where the whole map lies. A common shift of all poses changes no error, so $H$ alone is singular.
    A prior $\Omega_0 = I/\sigma_0^2$ on $x_0$ anchors the map. Section 1 fixed $x_0$ outright: that is the limit $\sigma_0 \to 0$.
    The prior holds $x_0$ at the origin, where it starts, so it adds nothing to $b$.
    """)
    return


@app.cell(hide_code=True)
def _(TangleLatex, UNCERTAINTY, WEIGHT, mo):
    steps = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\sigma_0 &= 10^{\note{s0}{\tangle{lg}}}\ \text{m}, \quad \Omega_0 = I/\sigma_0^2 \\"
                r"H &= \textstyle\sum J^\top \Omega\, J + \Omega_0, \quad b = \textstyle\sum J^\top \Omega\, e \\"
                r"H\,\Delta x &= -b \\"
                r"x &\leftarrow x + \note{al}{\tangle{alpha}} \cdot \Delta x"
                r"\end{aligned}"
            ),
            parameters={
                "lg": {"value": 0.0, "min_value": -2.0, "max_value": 2.0, "step": 0.1, "digits": 1, "color": UNCERTAINTY},
                "alpha": {"value": 1.0, "min_value": 0.05, "max_value": 2.5, "step": 0.05, "digits": 2, "color": WEIGHT},
            },
            notes={
                "s0": {"text": "anchor noise, power of ten", "side": "top"},
                "al": {"text": r"step size along $\Delta x$", "side": "bottom"},
            },
            theme="light",
        )
    )
    return (steps,)


@app.cell(hide_code=True)
def _(ObservablePlot, loop_run, mo, steps):
    _a, _a0 = steps.values["alpha"], steps.committed_values["alpha"]
    _p, _p0 = anchor_information(steps.values["lg"]), anchor_information(steps.committed_values["lg"])
    _args = (loop_run["x0"], loop_run["edges"], loop_run["z"], loop_run["omega"])
    _n = len(loop_run["x0"])
    gn_costs, _ = gauss_newton(*_args, alpha=_a, steps=8, prior=_p)
    _costs0, _ = gauss_newton(*_args, alpha=_a0, steps=8, prior=_p0)
    _, gn_one = gauss_newton(*_args, alpha=1.0, steps=1, prior=_p)
    _H, _ = build_system(*_args, prior=_p)
    eig = np.linalg.eigvalsh(_H)
    _eig0 = np.linalg.eigvalsh(build_system(*_args, prior=_p0)[0])
    _table = _H[0::2, 0::2]
    _mags = np.log10(np.abs(_table[_table != 0.0]))
    _lo, _span = float(_mags.min()), max(float(_mags.max() - _mags.min()), 1e-9)
    _cells = [{"i": int(i), "j": int(j), "op": 0.25 + 0.75 * (math.log10(abs(_table[i, j])) - _lo) / _span}
              for i in range(_n) for j in range(_n) if _table[i, j] != 0.0]
    _ticks = list(range(0, _n, 4))
    h_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 40, marginTop: 40, marginBottom: 20,
            x: { domain: idx, label: "pose j", ticks: tk, axis: "top" },
            y: { domain: idx, label: "pose i", ticks: tk },
            marks: [
                Plot.frame({ stroke: "#cccccc" }),
                Plot.cell(cells, { x: "j", y: "i", fill: "#6f5cbd", fillOpacity: "op", inset: 0.5 }),
            ],
        })
        """,
        variables={"idx": list(range(_n)), "tk": _ticks, "cells": _cells},
        width=300,
        height=300,
    )
    eig_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 55, marginBottom: 40,
            color: { domain: ["two smallest", "the others"], range: ["#b45b1b", "#6f5cbd"], legend: true },
            x: { label: "eigenvalue number" },
            y: { type: "log", grid: true, label: "eigenvalue of H", ticks: 6, tickFormat: "~g" },
            marks: [
                Plot.dot(before, { x: "k", y: "lam", stroke: "#888888", r: 4 }),
                Plot.dot(rows, { x: "k", y: "lam", fill: "kind", r: 3 }),
            ],
        })
        """,
        variables={
            "rows": [{"k": k + 1, "lam": float(v), "kind": "two smallest" if k < 2 else "the others"} for k, v in enumerate(eig)],
            "before": [{"k": k + 1, "lam": float(v)} for k, v in enumerate(_eig0)],
        },
        width=300,
        height=300,
    )
    cost_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 55, marginBottom: 40,
            x: { label: "step k", ticks: 8 },
            y: { type: "log", grid: true, label: "cost F", ticks: 6, tickFormat: "~g" },
            marks: [
                Plot.ruleY([fstar], { stroke: "#444444", strokeWidth: 1.5 }),
                Plot.line(before, { x: "k", y: "F", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(rows, { x: "k", y: "F", stroke: "#a23b78", strokeWidth: 2 }),
                Plot.dot(rows, { x: "k", y: "F", fill: "#a23b78", r: 3.5 }),
            ],
        })
        """,
        variables={
            "rows": [{"k": k, "F": float(c)} for k, c in enumerate(gn_costs)],
            "before": [{"k": k, "F": float(c)} for k, c in enumerate(_costs0)],
            "fstar": float(loop_run["F_opt"]),
        },
        width=340,
        height=300,
    )
    mo.vstack(
        [
            steps,
            mo.hstack([h_plot, eig_plot, cost_plot], justify="start", gap=0.5),
            mo.md(
                rf"""
                Left: the nonzero blocks of $H$, {nonzero_blocks(_n, loop_run["edges"])} of {_n * _n}. A darker cell holds a larger number.
                The odometry edges fill the band, and the loop closure fills the two corner cells.
                Middle: the eigenvalues of $H$; orange marks the two smallest. Right: the cost after each step, in magenta like $\alpha$.
                The gray line is $F^* = {loop_run["F_opt"]:.3f}$. Gray rings and the dashed gray line show the state before your last drag.
                """
            ),
        ],
        gap=0.6,
    )
    return eig, gn_costs, gn_one


@app.cell(hide_code=True)
def _(eig, gn_costs, gn_one, loop_run, mo, steps):
    _a = steps.values["alpha"]
    _measured = (gn_costs[1] - loop_run["F_opt"]) / (gn_costs[0] - loop_run["F_opt"])
    _measured = 0.0 if abs(_measured) < 1e-9 else _measured    # round-off of the full step: about 1e-16
    _shift = float(np.max(np.abs(gn_one - loop_run["x_opt"])))
    _where = "exactly on" if _shift == 0.0 else rf"${tex_sci(_shift, 1)}$ m from"
    _H_free, _ = build_system(loop_run["x0"], loop_run["edges"], loop_run["z"], loop_run["omega"])
    _free = np.linalg.eigvalsh(_H_free)
    _zeros = int(np.sum(_free < 1e-9 * _free[-1]))
    mo.md(rf"""
    **Analogy.** You know the bowl exactly, so you jump to its bottom in one move.
    A shorter step walks there in many moves. With $\alpha = 2$ you land at the same height on the far side.

    **Do.** Predict first, then drag to check:

    1. Set $\alpha$ to $1$. How many steps does $F$ need to reach $F^*$?
    2. Set $\alpha$ to $2$. Predict $F$ after each step.
    3. Drag $\sigma_0$ to its largest value. Does the map move? What happens to the two smallest eigenvalues?

    **Observe.** With $\alpha = {_a:.2f}$ each step multiplies $F - F^*$ by $(1-\alpha)^2 = {step_gap_ratio(_a):.4f}$.
    The first step of the run gives ${_measured:.4f}$.
    Without the prior, $H$ has {_zeros} zero eigenvalues: the shifts along $x$ and $y$.
    With $\sigma_0 = {10.0 ** steps.values["lg"]:.3g}$ m the smallest eigenvalue is ${tex_sci(eig[0])}$, and $\lambda_{{\max}}/\lambda_{{\min}} = {tex_sci(eig[-1] / eig[0])}$.
    One full step with the prior lands {_where} the map of section 1.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    _sc = scenario()
    _a, _b = _sc["false_edge"]
    _c = chi2_quantile_2dof(_sc["kernel_quantile"])
    mo.md(rf"""
    ## 3. A false loop closure and the Huber kernel

    Place recognition sometimes matches two places that only look alike. A false loop closure is a spring on the wrong hook.
    With squared errors its pull grows with its stretch, so one false edge bends the whole map.
    A robust kernel $\rho$ replaces the square of the whitened error $e = \sqrt{{e_{{ij}}^\top \Omega_{{ij}}\, e_{{ij}}}}$.
    Huber keeps $e^2$ up to $\delta$ and grows only linearly beyond. So the pull of one edge never exceeds $2\delta$.

    Iteratively reweighted least squares (IRLS) finds the minimum. Each round gives edge $k$ the weight $w_k = \min(1,\ \delta/e_k)$.
    Then it solves $H\,\Delta x = -b$ with $w_k\,\Omega_k$ in place of $\Omega_k$, and repeats.
    The start value $\delta = {math.sqrt(_c):.2f}$ comes from $\delta^2 = {_c:.2f}$, the {100 * _sc["kernel_quantile"]:.0f} % quantile of $\chi^2$ with 2 degrees of freedom.

    This section uses the loop of section 1 at its start values: $\sigma_{{\text{{odo}}}} = {_sc["sigma_odo"]:.2f}$ m, $\sigma_{{\text{{loop}}}} = {_sc["sigma_loop"]:.2f}$ m, drift $({_sc["drift"]:.2f}, {-_sc["drift"]:.2f})$ m.
    The false loop closure claims that $x_{{{_b}}}$ lies the distance $z_f$ straight above $x_{{{_a}}}$. The true distance is {_sc["side"]:.0f} m.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, TangleLatex, mo):
    _sc = scenario()
    _a, _b = _sc["false_edge"]
    robust = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\rho_{\text{Huber}}(e) &= \begin{cases} e^2 & |e| \le \delta \\ 2\,\delta\,|e| - \delta^2 & |e| > \delta \end{cases} \\"
                r"\delta &= \note{dl}{\tangle{delta}}, \qquad z_f = \note{zf}{\tangle{zf}}\ \text{m}"
                r"\end{aligned}"
            ),
            parameters={
                "delta": {"value": round(math.sqrt(chi2_quantile_2dof(_sc["kernel_quantile"])), 2), "min_value": _sc["delta_min"],
                          "max_value": 12.0, "step": 0.05, "digits": 2, "color": MODEL},
                "zf": {"value": 0.0, "min_value": 0.0, "max_value": 6.0, "step": 0.1, "digits": 1, "color": DATA},
            },
            notes={
                "dl": {"text": "kernel width: square inside, line outside", "side": "bottom"},
                "zf": {"text": f"false claim: $x_{{{_b}}}$ above $x_{{{_a}}}$, in m", "side": "bottom"},
            },
            theme="light",
        )
    )
    return (robust,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, robust):
    _v, _v0 = robust.values, robust.committed_values
    case = false_loop_case(_v["delta"], _v["zf"])
    _prev = case if _v0 == _v else false_loop_case(_v0["delta"], _v0["zf"])
    _a, _b = case["pair"]

    def _rows(points, kernel):
        return [{"x": float(p), "y": float(q), "kernel": kernel} for p, q in points]

    _truth = _rows(case["truth"], "L2") + _rows(case["truth"], "Huber")
    _est = _rows(case["x_l2"], "L2") + _rows(case["x_huber"], "Huber")
    _before = _rows(_prev["x_l2"], "L2") + _rows(_prev["x_huber"], "Huber")
    _links = [{"x1": float(x[_a, 0]), "y1": float(x[_a, 1]), "x2": float(x[_b, 0]), "y2": float(x[_b, 1]), "kernel": k}
              for x, k in ((case["x_l2"], "L2"), (case["x_huber"], "Huber"))]
    _all = np.vstack([case["truth"], case["x_l2"], case["x_huber"], _prev["x_l2"], _prev["x_huber"]])
    _mid = 0.5 * (_all.min(axis=0) + _all.max(axis=0))
    _half = 0.5 * float(np.max(_all.max(axis=0) - _all.min(axis=0))) + 0.5
    maps_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 45, marginBottom: 40,
            fx: { domain: ["L2", "Huber"], label: null },
            x: { domain: dx, label: "x (m)" },
            y: { domain: dy, label: "y (m)", grid: true },
            marks: [
                Plot.frame({ stroke: "#cccccc" }),
                Plot.line(truth, { x: "x", y: "y", fx: "kernel", stroke: "#444444", strokeWidth: 1.5 }),
                Plot.line(before, { x: "x", y: "y", fx: "kernel", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(est, { x: "x", y: "y", fx: "kernel", stroke: "#246bce", strokeWidth: 2.5 }),
                Plot.dot(est, { x: "x", y: "y", fx: "kernel", fill: "#246bce", r: 3 }),
                Plot.link(links, { x1: "x1", y1: "y1", x2: "x2", y2: "y2", fx: "kernel", stroke: "#147a68", strokeWidth: 2.5, strokeDasharray: "6,4" }),
            ],
        })
        """,
        variables={
            "dx": [float(_mid[0] - _half), float(_mid[0] + _half)],
            "dy": [float(_mid[1] - _half), float(_mid[1] + _half)],
            "truth": _truth, "est": _est, "before": _before, "links": _links,
        },
        width=600,
        height=330,
    )
    _top = max(1.15 * max(case["e_false_l2"], case["e_false_huber"]), 3.0 * _v["delta"])
    _grid = np.linspace(0.0, _top, 241)
    pull_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 50, marginBottom: 40,
            x: { domain: [0, top], label: "whitened error e" },
            y: { grid: true, label: "pull of one edge" },
            marks: [
                Plot.ruleX([delta], { stroke: "#6f5cbd", strokeDasharray: "4,4" }),
                Plot.line(l2, { x: "e", y: "p", stroke: "#444444", strokeWidth: 1.5 }),
                Plot.line(hub, { x: "e", y: "p", stroke: "#6f5cbd", strokeWidth: 2.5 }),
                Plot.dot(pts, { x: "e", y: "p", fill: "#147a68", r: 5 }),
                Plot.text(pts.slice(0, 1), { x: "e", y: "p", text: "text", dy: -14, fill: "#147a68", fontSize: 12, stroke: "white", strokeWidth: 4, paintOrder: "stroke" }),
                Plot.text(pts.slice(1), { x: "e", y: "p", text: "text", dy: 16, fill: "#147a68", fontSize: 12, stroke: "white", strokeWidth: 4, paintOrder: "stroke" }),
            ],
        })
        """,
        variables={
            "top": float(_top),
            "delta": float(_v["delta"]),
            "l2": [{"e": float(e), "p": float(2.0 * e)} for e in _grid],
            "hub": [{"e": float(e), "p": float(huber_pull(e, _v["delta"]))} for e in _grid],
            "pts": [   # labels: L2 above its dot, Huber below its dot, so they stay apart when the two dots meet
                {"e": case["e_false_l2"], "p": 2.0 * case["e_false_l2"], "text": "false edge, L2"},
                {"e": case["e_false_huber"], "p": float(huber_pull(case["e_false_huber"], _v["delta"])), "text": "false edge, Huber"},
            ],
        },
        width=340,
        height=330,
    )
    mo.vstack(
        [
            robust,
            mo.hstack([maps_plot, pull_plot], justify="start", gap=0.5),
            mo.md(
                rf"""
                Left: the map of L2 and the map of Huber. Gray: the true path. Blue: the estimate. Teal dashed: the false loop closure.
                Dashed gray: the estimate before your last drag. Right: the pull of one edge against its whitened error $e$.
                Gray: L2, $2e$. Purple: Huber, $2\min(e, \delta)$, with $\delta = {_v["delta"]:.2f}$ dashed. Teal dots: the false edge.
                """
            ),
        ],
        gap=0.6,
    )
    return (case,)


@app.cell(hide_code=True)
def _(case, mo, robust):
    _d = robust.values["delta"]
    mo.md(rf"""
    **Analogy.** A jury hears many witnesses, and one story disagrees with all the others.
    A Huber jury still listens to that witness, but it caps how far one witness can move the verdict.

    **Do.** Predict first, then drag to check:

    1. Drag the claim $z_f$ to the true distance. What do the L2 map and the Huber map do?
    2. Drag $\delta$ to its largest value. Which kernel does Huber become?
    3. Drag $\delta$ to its smallest value. Does the Huber map reach the error of the clean map?

    **Observe.** The map error against the truth (RMS) is {case["rms_odo"]:.3f} m for the odometry.
    The clean map, the optimum without the false edge, has {case["rms_clean"]:.3f} m.
    With the false loop closure, L2 gives {case["rms_l2"]:.3f} m and Huber gives {case["rms_huber"]:.3f} m.
    Under Huber the false edge stretches to $e = {case["e_false_huber"]:.1f}$ and gets the weight $w = {float(case["weights"][-1]):.3f}$.
    Its pull is ${float(huber_pull(case["e_false_huber"], _d)):.2f}$ under Huber. Under L2 the same edge pulls with ${2.0 * case["e_false_l2"]:.2f}$.
    The smallest weight of a true edge is {float(np.min(case["weights"][:-1])):.3f}. IRLS needed {case["rounds"]} rounds.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: the linear system": mo.md(r"""
            Insert the linear error $e + J\,\Delta x$ into the cost:

            $$F(x + \Delta x) = \sum (e + J\Delta x)^\top \Omega\, (e + J\Delta x) = F(x) + 2\, b^\top \Delta x + \Delta x^\top H\, \Delta x.$$

            Here $H = \sum J^\top \Omega J$ and $b = \sum J^\top \Omega\, e$. The gradient in $\Delta x$ is $2b + 2H\,\Delta x$. Set it to zero: $H\,\Delta x = -b$.
            The same line shows $\nabla F = 2b$ and $\nabla^2 F = 2H$. The test `test_b_and_H_are_half_the_gradient_and_the_hessian` checks both with central differences.
            For our errors the first line holds exactly, because $J$ does not depend on $x$.
            The test `test_one_full_step_lands_on_the_least_squares_solution` compares one step with `np.linalg.lstsq`.
            """),
            "Derivation: who absorbs the gap": mo.md(r"""
            Walk once around the loop. The poses cancel, and the errors obey one rule at every $x$:

            $$e_{\text{loop}} - \sum_k e_{k,k+1} = z_{\text{loop}} - \sum_k z_{k,k+1} = d.$$

            For one loop this rule is the only link between the errors. Any errors that obey it belong to some poses.
            Minimize $\sum_k e_k^\top e_k / \sigma_k^2$ under the rule with a Lagrange multiplier $\lambda$: $e_k = s_k\, \sigma_k^2\, \lambda$.
            Here $s_k = +1$ for the loop closure and $s_k = -1$ for an odometry edge. The rule gives $\lambda = d / \sum \sigma^2$.
            So $|e_k| = \sigma_k^2\, |d| / \sum \sigma^2$, and $F^* = |d|^2 / \sum \sigma^2$.
            The test `test_loop_shares_match_a_direct_solve` compares this with the solver.
            """),
            "Derivation: the step size": mo.md(r"""
            $F$ is an exact quadratic with its minimum at $x^* = x + \Delta x$. So $F(y) = F^* + (y - x^*)^\top H\, (y - x^*)$ for every $y$.
            Take $y = x + \alpha\,\Delta x$. Then $y - x^* = (\alpha - 1)\,\Delta x$, and

            $$F(y) - F^* = (1 - \alpha)^2\, \Delta x^\top H\, \Delta x = (1 - \alpha)^2\, \big(F(x) - F^*\big).$$

            So $\alpha = 1$ lands on the minimum, $\alpha = 2$ keeps $F$, and $\alpha > 2$ climbs.
            The test `test_step_size_shrinks_the_gap_by_one_minus_alpha_squared` checks this.
            """),
            "Derivation: the gauge and the anchor": mo.md(r"""
            Shift every pose by the same vector $t$. Each $x_j - x_i$ stays, so no error changes: $F(x + \mathbf{1} \otimes t) = F(x)$.
            The cost is flat along these two shifts, so $H\,(\mathbf{1} \otimes t) = 0$. That gives two zero eigenvalues in the plane.
            The prior adds $\Omega_0$ to the block of $x_0$ and lifts them.
            At the minimum $x_0$ sits on the prior, because a shift moves it there at no cost. So the map does not depend on $\sigma_0$.
            Each edge fills its two diagonal blocks and two blocks off the diagonal, so most blocks of $H$ stay zero.
            Tests: `test_a_common_shift_is_a_null_direction_of_H`, `test_the_prior_anchor_gives_the_same_map` and `test_nonzero_blocks_match_the_assembled_H`.
            """),
            "Derivation: Huber weights and IRLS": mo.md(r"""
            Write $s = e^\top \Omega\, e$ for the squared whitened error of one edge.
            The g2o form of Huber is $\rho(s) = s$ for $s \le \delta^2$, and $\rho(s) = 2\delta\sqrt{s} - \delta^2$ beyond.
            Its slope is $w = \rho'(s) = \min(1,\ \delta/\sqrt{s})$. The chain rule gives

            $$\nabla_x \sum_k \rho(s_k) = \sum_k w_k\, \nabla_x s_k = 2 \sum_k J_k^\top (w_k\, \Omega_k)\, e_k.$$

            With the weights frozen, this is the gradient of a weighted least-squares cost. IRLS solves that problem, updates the weights and repeats.
            The pull $d\rho / d\sqrt{s} = 2\min(\sqrt{s}, \delta)$ never exceeds $2\delta$.
            Tests: `test_huber_weight_is_the_derivative_of_rho` and `test_irls_stops_at_a_stationary_point_of_the_huber_cost`.

            The Huber cost is convex, but not always strictly convex. Beyond $\delta$ it grows like the length $|e|$.
            Two edges beyond $\delta$ with parallel errors can then trade error at no cost, as in $|a| + |b| = |a + b|$.
            So a small $\delta$ can turn the minimum into a flat valley, and IRLS stops somewhere in it.
            The test `test_a_small_delta_gives_a_flat_valley_of_minima` shows this below the range of the widget.
            Inside the range all true edges stay within $\delta$, and the minimum is one point: `test_the_huber_minimum_is_unique_on_the_widget_range`.
            """),
            "Derivation: the start value of delta": mo.md(r"""
            If the model of an edge is right, $s = e^\top \Omega\, e$ follows $\chi^2$ with 2 degrees of freedom. Its tail is $P(s > c) = \exp(-c/2)$.
            Solve $\exp(-c/2) = 1 - p$ for the $p$-quantile: $c = -2 \ln(1 - p)$.
            The test `test_chi2_quantile_by_monte_carlo` checks it with seeded random draws.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _n = 4 * scenario()["steps_per_side"]
    _so, _sl = 0.10, 0.05                      # the numbers of the question
    _shares = loop_shares(np.r_[np.full(_n, _so), _sl])
    mo.vstack(
        [
            mo.md(rf"""
            ## 4. Teach back

            **Teach back.** A robot closes a loop of {_n} odometry edges, each with $\sigma_{{\text{{odo}}}} = {_so:.2f}$ m.
            Its loop closure is twice as precise: $\sigma_{{\text{{loop}}}} = {_sl:.2f}$ m.
            Which share of the gap does the loop closure keep, and why? Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(
                rf"The loop closure keeps $\sigma_{{\text{{loop}}}}^2 / \sum \sigma^2 = {_sl:.2f}^2 / ({_sl:.2f}^2 + {_n} \cdot {_so:.2f}^2)$, "
                rf"that is {100 * _shares[-1]:.1f} % of the gap. Each odometry edge keeps {100 * _shares[0]:.1f} %. "
                r"The edges act like springs in series. Each spring stretches in proportion to its variance $\sigma^2$, "
                r"so the stiff loop closure gives way least."
            )}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread section 1 and the derivation "who absorbs the gap".
            Then work through Task 2 and Task 4 of lecture 16 in `mobile_robotics/lecture16_graph_slam/README.md`.
            In deck `16-graph-slam` of the Freiburg course (private copy), page 8 shows the springs. Pages 21 to 26 show the error.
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
