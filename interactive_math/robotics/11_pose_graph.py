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
        "drift_slider": (-0.2, 0.2, 0.01),  # smallest value, largest value and step of the drift widget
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
    """e_ij = z_ij - (x_j - x_i) of every edge, shape (m, 2) (deck 16-graph-slam p26; Grisetti et al. 2010, eq. 3).

    Deck p21, g2o and the lecture 16 code use the opposite sign, (x_j - x_i) - z_ij. Then J flips too, and H and b stay.
    """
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
def drift_values():
    """The drift values of the slider, in m: from scenario()["drift_slider"]."""
    lo, hi, step = scenario()["drift_slider"]
    return np.round(np.linspace(lo, hi, int(round((hi - lo) / step)) + 1), 2)


@app.function
def rising_drifts(sigma_odo, sigma_loop):
    """The drift values of the slider at which the optimum lies farther from the truth (RMS) than the odometry."""
    out = []
    for drift in drift_values():
        run = solve_loop(sigma_odo, sigma_loop, drift)
        if rms_error(run["x_opt"], run["truth"]) > rms_error(run["x0"], run["truth"]):
            out.append(float(drift))
    return out


@app.function
def change_verb(before, after):
    """The verb for the change from before to after: 'falls', 'rises' or 'stays the same'."""
    return "falls" if after < before else "rises" if after > before else "stays the same"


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
def huber_rho(r, delta):
    """rho(r) = r^2 for r <= delta, else 2 delta r - delta^2. r is the whitened error length sqrt(s).

    On s = r^2 this is the g2o form rho(s) = s or 2 delta sqrt(s) - delta^2 (robust_kernel_impl.cpp).
    It is twice the rho of Huber 1964: t^2 / 2 for |t| <= k, else k |t| - k^2 / 2.
    """
    a = np.abs(np.asarray(r, dtype=float))
    return np.where(a <= delta, a * a, 2.0 * delta * a - delta * delta)


@app.function
def huber_weight(r, delta):
    """The IRLS weight w = d rho / d s with s = r^2: 1 inside delta, delta / r outside."""
    a = np.abs(np.asarray(r, dtype=float))
    return np.where(a <= delta, 1.0, delta / np.maximum(a, delta))


@app.function
def huber_pull(r, delta):
    """The pull d rho / d r = 2 min(r, delta) of one edge. It never exceeds 2 delta."""
    return 2.0 * np.minimum(np.abs(np.asarray(r, dtype=float)), delta)


@app.function
def whitened_lengths(x, edges, z, omega):
    """The whitened error length r_k = sqrt(e_k^T Omega_k e_k) of each edge: the length of e_k in units of its sigma."""
    e = edge_errors(x, edges, z)
    return np.sqrt(np.asarray(omega, dtype=float) * np.sum(e * e, axis=1))


@app.function
def robust_cost(x, edges, z, omega, delta):
    """The Huber cost sum_k rho(r_k)."""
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
        "r_false_l2": float(whitened_lengths(x_l2, edges, z, omega)[-1]),
        "r_false_huber": float(whitened_lengths(x_h, edges, z, omega)[-1]),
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
def tex_num(value, digits=3):
    """value with `digits` significant digits, for LaTeX: a plain decimal from 1e-4 to 1e5, else tex_sci."""
    a = abs(float(value))
    if a == 0.0:
        return "0"
    if not 1e-4 <= a < 1e5:
        return tex_sci(value, digits - 1)
    return f"{value:.{max(digits - 1 - int(math.floor(math.log10(a))), 0)}f}"


@app.function
def pair_digits(a, b, digits=3):
    """The fewest significant digits, from `digits` to 9, at which tex_num prints a and b differently."""
    for d in range(digits, 9):
        if tex_num(a, d) != tex_num(b, d):
            return d
    return 9


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("What is the error of one edge in a pose graph without headings?",
         "$e_{ij}$ = $z_{ij}$ - ($x_{j}$ - $x_{i}$): the measured move minus the move that the poses predict. It is linear in x."),
        ("One loop has edges with the variances $\\sigma_{k}^{2}$. Which share of the gap does edge k keep at the optimum?",
         "$\\sigma_{k}^{2}$ / sum $\\sigma^{2}$. The edges act like springs in series: the softest spring stretches most. "
         "The minimum cost is F* = |d|${}^{2}$ / sum $\\sigma^{2}$."),
        ("Why is H singular without an anchor?",
         "A common shift of all poses changes no error. In the plane the shifts along x and y give two zero "
         "eigenvalues. A fixed $x_{0}$ or a prior on $x_{0}$ removes them."),
        ("Why does one Gauss-Newton step solve a pose graph without headings?",
         "$J_{i}$ = I and $J_{j}$ = -I do not depend on x, so F is an exact quadratic. H dx = -b jumps to its bottom. "
         "Headings make e nonlinear, and then the steps repeat."),
        ("How does the Huber kernel limit the damage of a false loop closure?",
         "Beyond delta, rho grows only linearly, so the pull of one edge stays at 2 delta. "
         "IRLS gives that edge the weight delta / r. Here r = sqrt($e^{\\top}$ Omega e) is the whitened error length."),
        ("What does a step size alpha do on an exact quadratic?",
         "Each step multiplies F - F* by (1 - alpha)${}^{2}$. alpha = 1 lands at once, alpha = 2 bounces, alpha > 2 diverges."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Edges see only pose differences",
         r"Every measurement between two poses depends on them only through their difference $x_j - x_i$."),
        ("T2", "Gaussian log density: squared error",
         r"The log of the Gaussian density $\mathcal{N}(e;\ 0,\ \sigma^2 I)$ is $-e^\top e/(2\sigma^2)$ plus a constant."),
        ("T3", "Zero gradient at a minimum",
         "At a minimum of a differentiable function on the whole space, the gradient is zero."),
        ("T4", "Linear error: constant Jacobian",
         r"An error that is linear in $x$ has a Jacobian that does not depend on $x$."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("E", "Edge error and weighted cost", ["T1", "T2"]),
        ("S", "Loop gap shared by sigma squared", ["E", "T3"]),
        ("N", "One linear solve reaches the minimum", ["E", "T3", "T4"]),
        ("G", "Anchor fixes the free shift", ["N", "T1"]),
        ("R", "Huber caps a false edge", ["S", "G"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "In a weighted least-squares cost, you halve the sigma of one measurement. What happens to its weight?",
         "It grows 4 times", ["It doubles", "It halves", "It stays the same"],
         r"The weight is the information $1/\sigma^2$, so half the sigma gives four times the weight. "
         r"The answer 'it doubles' weighs by $1/\sigma$ instead of $1/\sigma^2$. "
         "If this was new, read [Weighted least squares and BLUE](../math_for_robotics/03_blue_weighted_least_squares.py), section 1."),
        ("footing", "Each error e has Gaussian noise with variance $\\sigma^{2}$. Which poses make all readings most likely?",
         "Those with the least sum of e² / sigma²",
         ["Those with the least sum of abs(e)", "Those with the least largest abs(e)"],
         r"The log of each density is $-e^2/(2\sigma^2)$ plus a constant (T2). "
         r"Maximum likelihood maximizes the sum of these logs, so it minimizes $\sum e^2/\sigma^2$. "
         "The options with abs(e) drop the square that the Gaussian puts in its exponent. "
         "If this was new, read [Entropy and KL divergence](../foundations/08_entropy_kl.py), section 3."),
        ("footing", "F(t) = a $t^{2}$ + 2 b t + c with a > 0. Where is its minimum?",
         "t = -b/a", ["t = -b/(2a)", "t = b/a", "t = -2b/a"],
         r"Set the slope to zero (T3): $2at + 2b = 0$, so $t = -b/a$. "
         r"The school formula $-B/(2A)$ needs $B = 2b$ here. Reading $B = b$ gives the trap $-b/(2a)$. "
         "If this was new, read [Least squares](../foundations/07_least_squares.py), section 1."),
        (1, "16 odometry edges and the loop closure all have sigma = 0.1 m. Which share of the gap does the loop closure keep?",
         "1/17", ["1/16", "1/2", "All of it"],
         r"Each edge keeps $\sigma_k^2/\sum\sigma^2$. With 17 equal sigmas, each edge keeps 1/17. "
         "The answer 1/16 forgets that the loop closure is one of the springs. "
         "The answer 'all of it' assumes that the newest edge takes the whole gap."),
        (1, "You double the drift and keep both sigmas. What happens to the shares of the gap?",
         "They stay the same", ["They double", "They fall to half"],
         r"The shares $\sigma_k^2/\sum\sigma^2$ contain no gap $d$. "
         r"The drift changes $d$ and $F^* = |d|^2/\sum\sigma^2$, not the shares. "
         r"The answer 'they double' mixes up the share with the stretch $|e_k|$ of an edge."),
        (2, "alpha = 0.5 on this exact quadratic. Which part of F - F* is left after one step?",
         "0.25", ["0.5", "0.75", "0"],
         r"Each step multiplies $F - F^*$ by $(1 - \alpha)^2 = 0.5^2 = 0.25$ (derivation of the step size). "
         r"The answer 0.5 forgets that $F - F^*$ grows with the square of the distance to the bottom."),
        (2, "No anchor and no prior. How many zero eigenvalues does H of this planar pose graph have?",
         "2", ["0", "1", "3"],
         r"A common shift along $x$ or along $y$ changes no difference $x_j - x_i$ (T1), so $H$ is flat in two directions. "
         r"The answer 3 adds a common turn. But a turn changes the moves $x_j - x_i$ that the edges compare."),
        (3, "delta = 2.45 and a false edge stretches to r = 10. How hard does it pull under Huber?",
         "4.9", ["20", "2.45", "10"],
         r"The pull is $2\min(r, \delta) = 2 \cdot 2.45 = 4.9$. Least squares pulls with $2r = 20$. "
         r"The answer 2.45 forgets the factor 2 that $\rho = r^2$ gives inside $\delta$."),
        (3, "delta grows past the whitened length r of every edge. What does the Huber map become?",
         "The L2 map", ["The clean map", "The odometry chain"],
         r"With every $r_k \le \delta$, $\rho(r) = r^2$ on each edge, so Huber is least squares. "
         r"The answer 'the clean map' assumes that Huber deletes the false edge. It only caps its pull at $2\delta$."),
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
    # w = d rho / d s with s = r^2: central differences in s. The pull d rho / d r stays below 2 delta on a grid.
    delta = 1.7
    for r in (0.2, 1.0, 1.69, 1.71, 3.0, 25.0):
        s, h = r * r, 1e-6
        slope = (huber_rho(math.sqrt(s + h), delta) - huber_rho(math.sqrt(s - h), delta)) / (2.0 * h)
        assert abs(slope - huber_weight(r, delta)) < 1e-6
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
    # that cost too: the minima form a flat valley, as a convex cost allows. Edges trade error at no cost
    # only if they share one sigma, and all edges of section 3 do.
    delta, claim = 0.5, 3.5
    case = false_loop_case(delta, claim)
    assert np.ptp(case["omega"]) == 0.0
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


@app.function
def test_rms_error_against_a_hand_computed_value():
    # Distances 0, 5 and 0 m: the RMS is sqrt(25 / 3) m. The mean distance, 5 / 3 m, is a different number.
    x = np.array([[0.0, 0.0], [3.0, 4.0], [1.0, 1.0]])
    truth = np.array([[0.0, 0.0], [0.0, 0.0], [1.0, 1.0]])
    assert abs(rms_error(x, truth) - math.sqrt(25.0 / 3.0)) < 1e-12


@app.function
def test_anchor_information_is_one_over_sigma0_squared():
    # The information matrix is the inverse of the covariance sigma_0^2 I. Check it on the slider range of lg.
    for lg in np.round(np.linspace(-2.0, 2.0, 41), 1):
        inverse = np.linalg.inv((10.0 ** lg) ** 2 * np.eye(2))
        assert np.allclose(anchor_information(lg) * np.eye(2), inverse, rtol=1e-12, atol=0.0)


@app.function
def test_the_rms_sentence_of_section_1_follows_the_numbers():
    # Section 1 prints the RMS of the odometry chain and of the optimum, the verb between them and the drifts at
    # which the RMS rises. Sweep the drift slider at four sigma pairs, three of them corners of the widget.
    # The reference maps come from a cumulative sum and from np.linalg.lstsq, as in the tests above.
    def parse(text):
        if r"\times" in text:
            mantissa, exponent = text.split(r" \times 10^{")
            return float(mantissa) * 10.0 ** int(exponent.rstrip("}"))
        return float(text)

    def printed_well(value, digits):
        # tex_num rounds to `digits` significant digits: the error stays within half a unit of the last digit.
        unit = 10.0 ** (math.floor(math.log10(abs(value))) - digits + 1)
        return abs(parse(tex_num(value, digits)) - value) <= 0.5 * unit * (1.0 + 1e-9)

    for sigma_odo, sigma_loop in ((0.1, 0.1), (0.02, 0.01), (1.0, 2.0), (0.02, 2.0)):
        rising = []
        for drift in drift_values():
            g = loop_graph(drift)
            n = g["n_odo"]
            sigmas = np.r_[np.full(n, sigma_odo), sigma_loop]
            A = np.zeros((n + 1, n))          # one row per edge; the columns hold x_1 ... x_N
            for k, (i, j) in enumerate(g["edges"]):
                if j > 0:
                    A[k, j - 1] += 1.0 / sigmas[k]
                if i > 0:
                    A[k, i - 1] -= 1.0 / sigmas[k]
            x_ls = np.vstack([np.zeros((1, 2)), np.linalg.lstsq(A, g["z"] / sigmas[:, None], rcond=None)[0]])
            x_chain = np.vstack([np.zeros((1, 2)), np.cumsum(g["z"][:n], axis=0)])
            ref0, ref1 = (math.sqrt(float(np.mean(np.sum((x - g["truth"]) ** 2, axis=1)))) for x in (x_chain, x_ls))
            run = solve_loop(sigma_odo, sigma_loop, drift)
            r0, r1 = rms_error(run["x0"], run["truth"]), rms_error(run["x_opt"], run["truth"])
            assert abs(r0 - ref0) < 1e-12 and abs(r1 - ref1) < 1e-9
            assert change_verb(r0, r1) == ("rises" if ref1 > ref0 else "falls")
            for a, b in ((r0, r1), (run["F0"], run["F_opt"])):
                d = pair_digits(a, b)
                assert tex_num(a, d) != tex_num(b, d) and printed_well(a, d) and printed_well(b, d)
                assert d == 3 or tex_num(a, d - 1) == tex_num(b, d - 1)     # no more digits than needed
            assert run["F_opt"] < run["F0"]      # so the caption can always say that the cost falls
            if ref1 > ref0:
                rising.append(float(drift))
        assert rising_drifts(sigma_odo, sigma_loop) == rising
    assert rising_drifts(scenario()["sigma_odo"], scenario()["sigma_loop"])    # the start values show a rise


@app.function
def test_only_a_claim_near_the_truth_beats_the_clean_map():
    # Section 3 says: a map with the extra edge beats the clean map only if the claim lies near the true distance.
    # Sweep the claim slider at both ends of the delta slider. "Near" means within 0.5 m, 5 sigma of the edge.
    side = scenario()["side"]
    for delta in (scenario()["delta_min"], 12.0):
        for claim in np.round(np.linspace(0.0, 6.0, 61), 1):
            case = false_loop_case(delta, claim)
            if min(case["rms_l2"], case["rms_huber"]) < case["rms_clean"]:
                assert abs(claim - side) <= 0.5
        exact = false_loop_case(delta, side)
        assert max(exact["rms_l2"], exact["rms_huber"]) < exact["rms_clean"]


@app.function
def test_quiz_answers():
    # The numbers of quiz_cards(). Closed forms and exact solves: no random numbers, no false failure.
    assert abs(anchor_information(math.log10(0.05)) / anchor_information(math.log10(0.1)) - 4.0) < 1e-9
    # Gaussian log density minus its value at e = 0 is -e^2 / (2 sigma^2), so the most likely e minimize e^2 / sigma^2.
    sigma, e = 0.3, np.linspace(-1.0, 1.0, 9)
    logpdf = -0.5 * e ** 2 / sigma ** 2 - math.log(math.sqrt(2.0 * math.pi) * sigma)
    assert np.allclose(logpdf - logpdf[4], -e ** 2 / (2.0 * sigma ** 2))
    # F(t) = a t^2 + 2 b t + c: the minimum on a fine grid lies at -b / a.
    a, b, t = 2.0, 3.0, np.linspace(-5.0, 5.0, 200_001)
    assert abs(t[np.argmin(a * t * t + 2.0 * b * t + 1.0)] - (-b / a)) < 1e-4
    assert abs(loop_shares(np.r_[np.full(16, 0.1), 0.1])[-1] - 1.0 / 17.0) < 1e-12
    assert np.allclose(solve_loop(0.1, 0.1, 0.05)["shares"], solve_loop(0.1, 0.1, 0.10)["shares"], rtol=0.0, atol=0.0)
    run = solve_loop(0.1, 0.1, 0.05)
    costs, _ = gauss_newton(run["x0"], run["edges"], run["z"], run["omega"], alpha=0.5, steps=1)
    assert abs((costs[1] - run["F_opt"]) / (costs[0] - run["F_opt"]) - 0.25) < 1e-9 and step_gap_ratio(0.5) == 0.25
    H, _ = build_system(run["x0"], run["edges"], run["z"], run["omega"])
    eig = np.linalg.eigvalsh(H)
    assert int(np.sum(eig < 1e-9 * eig[-1])) == 2
    assert abs(float(huber_pull(10.0, 2.45)) - 4.9) < 1e-12 and abs(2.0 * 10.0 - 20.0) < 1e-12
    # delta = 12 lies above every whitened length of the L2 map at these claims: Huber gives the L2 map.
    for claim in (0.0, 3.5, 6.0):
        case = false_loop_case(12.0, claim)
        assert np.all(whitened_lengths(case["x_l2"], case["edges"], case["z"], case["omega"]) <= 12.0)
        assert np.max(np.abs(case["x_huber"] - case["x_l2"])) < 1e-9
        assert np.max(np.abs(case["x_huber"] - case["x_clean"])) > 0.01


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
    | $e_{ij}$ and $F(x)$ | Grisetti et al. 2010, "A Tutorial on Graph-Based SLAM", eq. 3 and 4. Deck `16-graph-slam` of the Freiburg course (private copy): page 26 for $e_{ij}$, page 21 for $F$ |
    | $H\,\Delta x = -b$ and the fixed $x_0$ | Grisetti et al. 2010, eq. 15 and Algorithm 1. Deck `16-graph-slam`, page 27, lists the Gauss-Newton steps |
    | $\rho_{\text{Huber}}$ | g2o `robust_kernel_impl.cpp`. This form is twice the $\rho$ of Huber 1964, "Robust Estimation of a Location Parameter" |
    | Shares of a loop, step size, gauge | Our derivations below; a test checks each one |

    Notation: $x_i$ is the position of pose $i$ in the plane, in m. $z_{ij}$ is the measured move from pose $i$ to pose $j$.
    The poses carry no heading here, so every error is linear in $x$. Lecture 16 adds the heading.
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
    _sc = scenario()
    _n = 4 * _sc["steps_per_side"]
    mo.md(rf"""
    ## 1. One edge is a spring: error and cost

    The measured path misses its own start. Which poses fit all measurements best?
    Each measurement ties two poses together through their difference (T1). The edge error $e_{{ij}} = z_{{ij}} - (x_j - x_i)$ compares the measured move with the predicted move.
    The cost $F(x) = \sum e_{{ij}}^\top \Omega_{{ij}}\, e_{{ij}}$ adds up all squared errors.
    Why squares? With Gaussian noise (T2), $F$ is the negative log likelihood, up to a factor and a constant.
    The information matrix $\Omega_{{ij}} = I/\sigma_{{ij}}^2$ weights each edge: a precise edge counts more.

    The robot drives {_n} moves around a square with sides of {_sc["side"]:.0f} m. A drift adds the same error to each measured move.
    Each measurement also gets Gaussian noise with a standard deviation of {_sc["noise"]:.2f} m per axis.
    At the end the robot recognizes the start, so one loop closure ties $x_{{{_n}}}$ to $x_0$.
    The solver fixes $x_0$ and moves all other poses to the minimum of $F$.
    $\sigma_{{\text{{odo}}}}$ and $\sigma_{{\text{{loop}}}}$ are the sigmas that the solver assumes. They set the weights and leave the data unchanged.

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
                r"z_{k,k+1} &= \text{true move} + \note{dr}{\tangle{drift}} \cdot (1,\ -1) + \text{noise} \\"
                r"e_{ij} &= z_{ij} - (x_j - x_i) \\"
                r"F(x) &= \textstyle\sum e_{ij}^\top\, \Omega_{ij}\, e_{ij}, \quad \Omega_{ij} = I/\sigma_{ij}^2 \\"
                r"\sigma_{\text{odo}} &= \note{so}{\tangle{so}}\ \text{m}, \quad \sigma_{\text{loop}} = \note{sl}{\tangle{sl}}\ \text{m}"
                r"\end{aligned}"
            ),
            parameters={
                "drift": {"value": _sc["drift"], "min_value": _sc["drift_slider"][0], "max_value": _sc["drift_slider"][1],
                          "step": _sc["drift_slider"][2], "digits": 2, "color": UNCERTAINTY},
                "so": {"value": _sc["sigma_odo"], "min_value": 0.02, "max_value": 1.0, "step": 0.01, "digits": 2, "color": UNCERTAINTY},
                "sl": {"value": _sc["sigma_loop"], "min_value": 0.01, "max_value": 2.0, "step": 0.01, "digits": 2, "color": UNCERTAINTY},
            },
            notes={
                "dr": {"text": "drift added to each move", "side": "top"},
                "so": {"text": "assumed sigma of each move: sets its weight", "side": "bottom"},
                "sl": {"text": "assumed sigma of the loop closure", "side": "bottom"},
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
    _dF = pair_digits(loop_run["F0"], loop_run["F_opt"])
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
                Blue: the optimum. Gray: the true path. While you drag, the dashed gray line shows the optimum from before the drag.
                Right: the error $|e_{{ij}}|$ of each edge at the optimum. The cost falls from $F = {tex_num(loop_run["F0"], _dF)}$ to $F^* = {tex_num(loop_run["F_opt"], _dF)}$.
                """
            ),
        ],
        gap=0.6,
    )
    return (loop_run,)


@app.cell(hide_code=True)
def _(loop_run, mo):
    _sh = loop_run["shares"]
    _dF = pair_digits(loop_run["F0"], loop_run["F_opt"])
    _r0 = rms_error(loop_run["x0"], loop_run["truth"])
    _r1 = rms_error(loop_run["x_opt"], loop_run["truth"])
    _dr = pair_digits(_r0, _r1)
    _rise, _count = rising_drifts(loop_run["sigmas"][0], loop_run["sigmas"][-1]), len(drift_values())
    if _r1 > _r0:
        _why = ("Here the drift and the noise partly cancel along the chain, so most odometry poses lie close to the truth. "
                "Closing the gap moves them away from the truth.")
    elif _rise:
        _why = f"At these sigmas the error rises for {len(_rise)} of the {_count} drift values of the slider, for example {_rise[0]:.2f}."
    else:
        _why = f"At these sigmas the error falls for all {_count} drift values of the slider."
    mo.md(rf"""
    **Analogy.** Picture the edges as springs in a closed ring. Pull the ring open by the gap, and every spring stretches.
    A soft spring, one with a large $\sigma$, stretches most. The deck uses masses and springs too (page 8).

    **Do.** Predict first, then drag to check:

    1. Drag $\sigma_{{\text{{loop}}}}$ far below $\sigma_{{\text{{odo}}}}$. Which edges absorb the gap now?
    2. Double the drift. What happens to $F^*$, and to the shares?
    3. Drag $\sigma_{{\text{{loop}}}}$ to its largest value. Does the blue path still close?

    **Observe.** The loop closure keeps ${tex_num(100 * _sh[-1])}$ % of the gap. Each odometry edge keeps ${tex_num(100 * _sh[0])}$ %.
    These shares equal $\sigma_k^2 / \sum \sigma^2$, so the drift cannot change them.
    The minimum cost is $F^* = |d|^2 / \sum \sigma^2 = {tex_num(loop_min_cost(loop_run["gap"], loop_run["sigmas"]), _dF)}$, the same value as the solver gives.
    The map error against the truth (RMS) {change_verb(_r0, _r1)}: ${tex_num(_r0, _dr)}$ m for the odometry, ${tex_num(_r1, _dr)}$ m for the optimum.
    The optimum fits the measurements best, but $F$ does not measure the distance to the truth. {_why}
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_springs = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_springs])
    return (check_springs,)


@app.cell(hide_code=True)
def _(check_springs, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_springs.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. One linear solve: $H\,\Delta x = -b$

    Section 1 shows the minimum of $F$. How does a solver find it? At the minimum the gradient is zero (T3).
    Linearize each error at the current poses: $e_{ij}(x + \Delta x) \approx e_{ij} + J_{ij}\,\Delta x$. The cost becomes a bowl in $\Delta x$.
    Its bottom solves $H\,\Delta x = -b$ with $H = \sum J^\top \Omega J$ and $b = \sum J^\top \Omega\, e$.
    Here $J_i = I$ and $J_j = -I$ do not depend on $x$ (T4), so the bowl is exact. One full step lands on the minimum.
    Deck page 21 and the lecture 16 code write $e_{ij} = (x_j - x_i) - z_{ij}$. Then $J_i = -I$ and $J_j = I$, and $H$ and $b$ stay the same.

    No edge knows where the whole map lies. A common shift of all poses changes no error (T1), so $H$ alone is singular.
    A prior $\Omega_0 = I/\sigma_0^2$ on $x_0$ anchors the map. It adds $\Omega_0$ to $H_{00}$, the block of $x_0$, and $\Omega_0\, x_0$ to $b_0$.
    Here $x_0$ starts at the origin, so the prior adds nothing to $b$. Section 1 fixed $x_0$ outright: that is the limit $\sigma_0 \to 0$.
    """)
    return


@app.cell(hide_code=True)
def _(TangleLatex, UNCERTAINTY, WEIGHT, mo):
    steps = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\sigma_0 &= 10^{\note{s0}{\tangle{lg}}}\ \text{m}, \quad \Omega_0 = I/\sigma_0^2 \\"
                r"H &= \textstyle\sum J^\top \Omega\, J, \quad b = \textstyle\sum J^\top \Omega\, e \\"
                r"H_{00} &\mathrel{+}= \Omega_0, \quad b_0 \mathrel{+}= \Omega_0\, x_0 \\"
                r"H\,\Delta x &= -b \\"
                r"x &\leftarrow x + \note{al}{\tangle{alpha}} \cdot \Delta x"
                r"\end{aligned}"
            ),
            parameters={
                "lg": {"value": 0.0, "min_value": -2.0, "max_value": 2.0, "step": 0.1, "digits": 1, "color": UNCERTAINTY},
                "alpha": {"value": 0.5, "min_value": 0.05, "max_value": 2.5, "step": 0.05, "digits": 2, "color": WEIGHT},
            },
            notes={
                "s0": {"text": "exponent of the prior sigma on $x_0$", "side": "top"},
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
            y: { type: "log", nice: true, grid: true, label: "eigenvalue of H", ticks: 6, tickFormat: "~g" },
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
            y: { type: "log", grid: true, label: "cost F", ticks: 6, tickFormat: "~g", insetBottom: 8 },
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
                Left: the nonzero blocks of $H$, {nonzero_blocks(_n, loop_run["edges"])} of {_n * _n}. A darker cell holds a larger absolute value.
                The odometry edges fill the band, and the loop closure fills the two corner cells.
                Middle: the eigenvalues of $H$; orange marks the two smallest. Right: the cost after each step, in magenta like $\alpha$.
                The gray line is $F^* = {tex_num(loop_run["F_opt"], pair_digits(loop_run["F0"], loop_run["F_opt"]))}$.
                While you drag, gray rings and the dashed gray line show the state from before the drag.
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
    check_solve = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_solve])
    return (check_solve,)


@app.cell(hide_code=True)
def _(check_solve, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_solve.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    _sc = scenario()
    _a, _b = _sc["false_edge"]
    _c = chi2_quantile_2dof(_sc["kernel_quantile"])
    mo.md(rf"""
    ## 3. A false loop closure and the Huber kernel

    Sections 1 and 2 trust every edge as far as its $\sigma$ says. What if one edge is wrong?
    Place recognition sometimes matches two places that only look alike. A false loop closure is a spring on the wrong hook.
    With squared errors its pull grows with its stretch, so one false edge bends the whole map.
    A robust kernel $\rho$ acts on the whitened error length $r_k = \sqrt{{e_k^\top \Omega_k\, e_k}}$ of edge $k$.
    It is the length of $e_k$ in units of its $\sigma$. Least squares adds up $r_k^2$.
    Huber keeps $r_k^2$ up to $\delta$ and grows only linearly beyond. So the pull of one edge never exceeds $2\delta$.

    Iteratively reweighted least squares (IRLS) finds the minimum. Each round gives edge $k$ the weight $w_k = \min(1,\ \delta/r_k)$.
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
                r"\rho_{\text{Huber}}(r) &= \begin{cases} r^2 & r \le \delta \\ 2\,\delta\, r - \delta^2 & r > \delta \end{cases} \\"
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
    _top = max(1.15 * max(case["r_false_l2"], case["r_false_huber"]), 3.0 * _v["delta"])
    _grid = np.linspace(0.0, _top, 241)
    # Labels: L2 above its dot, Huber below its dot, so they stay apart when the two dots meet.
    # A dot in the left half gets its label on its right side, and the other way round: the labels stay in the frame.
    _pts = []
    for _name, _r, _pull, _dy in (("false edge, L2", case["r_false_l2"], 2.0 * case["r_false_l2"], -10),
                                  ("false edge, Huber", case["r_false_huber"], float(huber_pull(case["r_false_huber"], _v["delta"])), 10)):
        _left = _r < 0.5 * _top
        _pts.append({"x": float(_r), "y": float(_pull), "text": _name, "anchor": "start" if _left else "end",
                     "dx": 9 if _left else -9, "dy": _dy})
    pull_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 50, marginBottom: 40,
            x: { domain: [0, top], label: "whitened error length r" },
            y: { grid: true, label: "pull of one edge", insetBottom: 18 },
            marks: [
                Plot.ruleX([delta], { stroke: "#6f5cbd", strokeDasharray: "4,4" }),
                Plot.line(l2, { x: "x", y: "y", stroke: "#444444", strokeWidth: 1.5 }),
                Plot.line(hub, { x: "x", y: "y", stroke: "#6f5cbd", strokeWidth: 2.5 }),
                Plot.dot(pts, { x: "x", y: "y", fill: "#147a68", r: 5 }),
                ...pts.map((q) => Plot.text([q], { x: "x", y: "y", text: "text", textAnchor: q.anchor, dx: q.dx, dy: q.dy,
                    fill: "#147a68", fontSize: 12, stroke: "white", strokeWidth: 4, paintOrder: "stroke" })),
            ],
        })
        """,
        variables={
            "top": float(_top),
            "delta": float(_v["delta"]),
            "l2": [{"x": float(r), "y": float(2.0 * r)} for r in _grid],
            "hub": [{"x": float(r), "y": float(huber_pull(r, _v["delta"]))} for r in _grid],
            "pts": _pts,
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
                While you drag, dashed gray shows the estimate from before the drag. Right: the pull of one edge against its whitened error length $r$.
                Gray: L2, $2r$. Purple: Huber, $2\min(r, \delta)$, with $\delta = {_v["delta"]:.2f}$ dashed. Teal dots: the false edge.
                """
            ),
        ],
        gap=0.6,
    )
    return (case,)


@app.cell(hide_code=True)
def _(case, mo, robust):
    _d, _zf, _side = robust.values["delta"], robust.values["zf"], scenario()["side"]
    _dr = max(pair_digits(case["rms_clean"], case["rms_l2"]), pair_digits(case["rms_clean"], case["rms_huber"]))
    _better = [name for name, key in (("L2", "rms_l2"), ("Huber", "rms_huber")) if case[key] < case["rms_clean"]]
    _near = ""
    if _better:
        _maps = "Both maps now beat" if len(_better) == 2 else f"The {_better[0]} map now beats"
        _near = (f"{_maps} the clean map. The claim of {_zf:.1f} m lies near the true {_side:.1f} m. "
                 "So the extra edge adds information, as a true loop closure does.")
    mo.md(rf"""
    **Analogy.** A jury hears many witnesses, and one story disagrees with all the others.
    A Huber jury still listens to that witness, but it caps how far one witness can move the verdict.

    **Do.** Predict first, then drag to check:

    1. Drag the claim $z_f$ to the true distance. What do the L2 map and the Huber map do?
    2. Drag $\delta$ to its largest value. Which kernel does Huber become?
    3. Drag $\delta$ to its smallest value. Does the Huber map reach the error of the clean map?

    **Observe.** The map error against the truth (RMS) is ${tex_num(case["rms_odo"], _dr)}$ m for the odometry.
    The clean map, the optimum without the false edge, has ${tex_num(case["rms_clean"], _dr)}$ m.
    With the false loop closure, L2 gives ${tex_num(case["rms_l2"], _dr)}$ m and Huber gives ${tex_num(case["rms_huber"], _dr)}$ m.
    Under Huber the false edge stretches to $r = {case["r_false_huber"]:.1f}$ and gets the weight $w = {float(case["weights"][-1]):.3f}$.
    Its pull is ${float(huber_pull(case["r_false_huber"], _d)):.2f}$ under Huber. Under L2 the same edge pulls with ${2.0 * case["r_false_l2"]:.2f}$.
    The smallest weight of a true edge is {float(np.min(case["weights"][:-1])):.3f}. IRLS needed {case["rounds"]} rounds. {_near}
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_huber = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_huber])
    return (check_huber,)


@app.cell(hide_code=True)
def _(check_huber, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_huber.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: the linear system": mo.md(r"""
            Why insert the linear error? The minimum needs a zero gradient (T3), and a quadratic has a simple gradient.
            Insert the linear error $e + J\,\Delta x$ into the cost:

            $$F(x + \Delta x) = \sum (e + J\Delta x)^\top \Omega\, (e + J\Delta x) = F(x) + 2\, b^\top \Delta x + \Delta x^\top H\, \Delta x.$$

            Here $H = \sum J^\top \Omega J$ and $b = \sum J^\top \Omega\, e$. The gradient in $\Delta x$ is $2b + 2H\,\Delta x$. Set it to zero: $H\,\Delta x = -b$.
            The same line shows $\nabla F = 2b$ and $\nabla^2 F = 2H$. The test `test_b_and_H_are_half_the_gradient_and_the_hessian` checks both with central differences.
            For our errors the first line holds exactly, because $J$ does not depend on $x$.
            The test `test_one_full_step_lands_on_the_least_squares_solution` compares one step with `np.linalg.lstsq`.
            """),
            "Derivation: who absorbs the gap": mo.md(r"""
            Why walk around the loop? On a closed walk the poses cancel, and only the errors remain.
            Walk once around the loop. The poses cancel, and the errors obey one rule at every $x$:

            $$e_{\text{loop}} - \sum_k e_{k,k+1} = z_{\text{loop}} - \sum_k z_{k,k+1} = d.$$

            For one loop this rule is the only link between the errors. Any errors that obey it belong to some poses.
            Write the rule as $\sum_k \epsilon_k\, e_k = d$, with $\epsilon_k = +1$ for the loop closure and $\epsilon_k = -1$ for an odometry edge.
            Minimize $F = \sum_k e_k^\top e_k / \sigma_k^2$ under the rule. Add the rule with the Lagrange multiplier $2\lambda$:

            $$L = \sum_k \frac{e_k^\top e_k}{\sigma_k^2} - 2\lambda^\top \Big(\sum_k \epsilon_k\, e_k - d\Big).$$

            Set $\partial L / \partial e_k = 2\, e_k / \sigma_k^2 - 2\, \epsilon_k\, \lambda$ to zero: $e_k = \epsilon_k\, \sigma_k^2\, \lambda$.
            Put this into the rule. With $\epsilon_k^2 = 1$ it gives $\lambda \sum \sigma^2 = d$, so $\lambda = d / \sum \sigma^2$.
            A multiplier without the factor 2 comes out twice as large and gives the same $e_k$.
            So $|e_k| = \sigma_k^2\, |d| / \sum \sigma^2$, and $F^* = \sum_k \sigma_k^2\, |\lambda|^2 = |d|^2 / \sum \sigma^2$.
            The test `test_loop_shares_match_a_direct_solve` compares this with the solver.
            """),
            "Derivation: the step size": mo.md(r"""
            Why does the step size matter? $F$ is a bowl, so a step can land short of the bottom or past it.
            $F$ is an exact quadratic with its minimum at $x^* = x + \Delta x$. So $F(y) = F^* + (y - x^*)^\top H\, (y - x^*)$ for every $y$.
            Take $y = x + \alpha\,\Delta x$. Then $y - x^* = (\alpha - 1)\,\Delta x$, and

            $$F(y) - F^* = (1 - \alpha)^2\, \Delta x^\top H\, \Delta x = (1 - \alpha)^2\, \big(F(x) - F^*\big).$$

            So $\alpha = 1$ lands on the minimum, $\alpha = 2$ keeps $F$, and $\alpha > 2$ climbs.
            The test `test_step_size_shrinks_the_gap_by_one_minus_alpha_squared` checks this.
            """),
            "Derivation: the gauge and the anchor": mo.md(r"""
            Why is $H$ singular? Each edge sees only a difference of two poses (T1).
            Shift every pose by the same vector $t$. Each $x_j - x_i$ stays, so no error changes: $F(x + \mathbf{1} \otimes t) = F(x)$.
            The cost is flat along these two shifts, so $H\,(\mathbf{1} \otimes t) = 0$. That gives two zero eigenvalues in the plane.
            The prior adds $\Omega_0$ to the block of $x_0$ and lifts them.
            At the minimum $x_0$ sits on the prior, because a shift moves it there at no cost. So the map does not depend on $\sigma_0$.
            Each edge fills its two diagonal blocks and two blocks off the diagonal, so most blocks of $H$ stay zero.
            Tests: `test_a_common_shift_is_a_null_direction_of_H`, `test_the_prior_anchor_gives_the_same_map` and `test_nonzero_blocks_match_the_assembled_H`.
            """),
            "Derivation: Huber weights and IRLS": mo.md(r"""
            Why weights? With frozen weights, the Huber problem is a least-squares problem, and section 2 solves those.
            Write $s_k = r_k^2 = e_k^\top \Omega_k\, e_k$ for the squared whitened error of edge $k$.
            The g2o form of Huber is $\rho(s) = s$ for $s \le \delta^2$, and $\rho(s) = 2\delta\sqrt{s} - \delta^2$ beyond.
            Its slope is $w = \rho'(s) = \min(1,\ \delta/\sqrt{s}) = \min(1,\ \delta/r)$. The chain rule gives

            $$\nabla_x \sum_k \rho(s_k) = \sum_k w_k\, \nabla_x s_k = 2 \sum_k J_k^\top (w_k\, \Omega_k)\, e_k.$$

            With the weights frozen, this is the gradient of a weighted least-squares cost. IRLS solves that problem, updates the weights and repeats.
            The pull $d\rho / dr = 2\min(r, \delta)$ never exceeds $2\delta$.
            Tests: `test_huber_weight_is_the_derivative_of_rho` and `test_irls_stops_at_a_stationary_point_of_the_huber_cost`.

            The Huber cost is convex, but not always strictly convex. Beyond $\delta$ it grows linearly in $r$.
            Take two edges beyond $\delta$ with parallel errors and the same $\sigma$.
            They can trade error at no cost, as in $|a| + |b| = |a + b|$. All edges of section 3 share one $\sigma$.
            So a small $\delta$ can turn the minimum into a flat valley, and IRLS stops somewhere in it.
            The test `test_a_small_delta_gives_a_flat_valley_of_minima` shows this below the range of the widget.
            Inside the range all true edges stay within $\delta$, and the minimum is one point: `test_the_huber_minimum_is_unique_on_the_widget_range`.
            """),
            "Derivation: the start value of delta": mo.md(r"""
            Why a quantile of $\chi^2$? A true edge should land beyond $\delta$ only rarely.
            If the model of an edge is right, $s = r^2 = e^\top \Omega\, e$ follows $\chi^2$ with 2 degrees of freedom. Its tail is $P(s > c) = \exp(-c/2)$.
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
            Its loop closure has $\sigma_{{\text{{loop}}}} = {_sl:.2f}$ m, so it carries {(_so / _sl) ** 2:.0f} times the information of an odometry edge.
            Which share of the gap does the loop closure keep? Why does the most trusted edge keep the smallest share?
            Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(
                rf"The loop closure keeps $\sigma_{{\text{{loop}}}}^2 / \sum \sigma^2 = {_sl:.2f}^2 / ({_sl:.2f}^2 + {_n} \cdot {_so:.2f}^2)$, "
                rf"that is ${tex_num(100 * _shares[-1])}$ % of the gap. Each odometry edge keeps ${tex_num(100 * _shares[0])}$ %. "
                r"The edges act like springs in series. Each spring stretches in proportion to its variance $\sigma^2$, "
                r"so the stiff loop closure gives way least."
            )}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread section 1 and the derivation "who absorbs the gap".
            Then work through Task 1 and Task 2 of [lecture 16](../../mobile_robotics/lecture16_graph_slam/README.md).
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
