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
def wall_points(y6=None):
    """Six side-laser readings, seeded: the robot position t (m along its path) and the distance y (m) to the wall.

    The wall is y = 1.0 + 0.3 t. The noise has a standard deviation of 0.2 m; the readings have cm resolution.
    y6 replaces the last reading.
    """
    t = np.arange(6.0)
    y = np.round(1.0 + 0.3 * t + np.random.default_rng(4).normal(0.0, 0.2, 6), 2)
    if y6 is not None:
        y[-1] = y6
    return t, y


@app.function
def design_matrix(t):
    """A = [1, t]: one row (1, t_i) per point, so that A @ (c, m) = c + m t."""
    t = np.asarray(t, dtype=float)
    return np.column_stack([np.ones_like(t), t])


@app.function
def normal_equations(A, b):
    """Solve A^T A x = A^T b. Returns (A^T A, A^T b, x)."""
    ata, atb = A.T @ A, A.T @ b
    return ata, atb, np.linalg.solve(ata, atb)


@app.function
def sum_of_squares(A, b, x):
    """F(x) = ||A x - b||^2, the cost that least squares minimizes."""
    r = A @ np.asarray(x, dtype=float) - b
    return float(r @ r)


@app.function
def cost_gradient(A, b, x):
    """The gradient of F: 2 A^T (A x - b) = 2 A^T A (x - x*). The normal equations set it to zero."""
    return 2.0 * A.T @ (A @ np.asarray(x, dtype=float) - b)


@app.function
def leverage(A, i):
    """h_ii = a_i^T (A^T A)^-1 a_i: the share of a change in reading i that the fitted value at point i follows.

    For a line fit, h_ii = 1/n + (t_i - mean t)^2 / sum_j (t_j - mean t)^2 (Hoaglin and Welsch 1978, the hat matrix).
    """
    return float(A[i] @ np.linalg.solve(A.T @ A, A[i]))


@app.function
def line_pivot(A, i):
    """The t at which the best line does not move when reading i changes. None if no such t exists.

    A change d of reading i moves x* by (A^T A)^-1 a_i d, so the line value at t moves by (1, t) (A^T A)^-1 a_i d.
    For a line fit this factor is 1/n + (t - mean t)(t_i - mean t) / sum_j (t_j - mean t)^2. The pivot is its zero.
    """
    w = np.linalg.solve(A.T @ A, A[i])
    return None if abs(w[1]) <= 1e-12 * float(np.linalg.norm(w)) else float(-w[0] / w[1])


@app.function
def tidy(value, digits=3):
    """A float rounded to `digits`, with -0.0 turned into 0.0, for the live text."""
    return round(float(value), digits) + 0.0


@app.function
def count(n, word):
    """'1 step', '2 steps': a count with its noun, for the live text."""
    return f"{n} {word}" + ("" if n == 1 else "s")


@app.function
def sci(value, digits=2):
    """A number as LaTeX for the live text: 0, plain for 0.001 <= |v| < 1000, else m \\times 10^{k}."""
    v = float(value)
    if v == 0.0:
        return "0"
    if 1e-3 <= abs(v) < 1e3:
        return f"{v:.{digits + 1}g}"
    mantissa, exponent = f"{v:.{digits - 1}e}".split("e")
    return rf"{mantissa} \times 10^{{{int(exponent)}}}"


@app.function
def beacon_layout():
    """Three beacons p_i in a row across the room, and the true robot position, in m. The robot is 5 m from p_1."""
    beacons = np.array([[1.0, 5.0], [5.5, 5.8], [9.0, 4.6]])
    robot = np.array([5.0, 2.0])
    return beacons, robot


@app.function
def measured_ranges(r1):
    """The three range readings: the exact distances robot to beacon, with the reading of beacon 1 set to r1."""
    beacons, robot = beacon_layout()
    r = np.linalg.norm(robot - beacons, axis=1)
    r[0] = r1
    return r


@app.function
def range_errors(x, beacons, r):
    """e_i(x) = ||x - p_i|| - r_i: predicted range minus measured range."""
    return np.linalg.norm(np.asarray(x, dtype=float) - beacons, axis=1) - r


@app.function
def range_cost(x, beacons, r):
    """F(x) = ||e(x)||^2, the sum of the squared range errors."""
    e = range_errors(x, beacons, r)
    return float(e @ e)


@app.function
def range_jacobian(x, beacons):
    """J = de/dx. Row i is the unit vector u_i from beacon i to x.

    A guard keeps it finite on a beacon: there row i is zero, so the range of that beacon gives no direction.
    """
    d = np.asarray(x, dtype=float) - beacons
    n = np.maximum(np.linalg.norm(d, axis=1), 1e-9)
    return d / n[:, None]


@app.function
def range_curvature(x, beacons, r):
    """S = sum_i e_i grad^2 e_i, with grad^2 e_i = (I - u_i u_i^T) / ||x - p_i||: the term that Gauss-Newton drops.

    The exact Hessian of F = ||e||^2 is 2 (J^T J + S). F has a kink on a beacon, so S means nothing there.
    """
    d = np.asarray(x, dtype=float) - beacons
    n = np.maximum(np.linalg.norm(d, axis=1), 1e-9)
    u, e = d / n[:, None], n - r
    return sum(ei * (np.eye(2) - np.outer(ui, ui)) / ni for ui, ei, ni in zip(u, e, n))


@app.function
def gauss_newton_step(x, beacons, r):
    """One Gauss-Newton step dx = -(J^T J)^-1 J^T e at x. Returns (dx, J^T J, J^T e).

    An exactly singular J^T J falls back to the minimum-norm least-squares step.
    """
    J, e = range_jacobian(x, beacons), range_errors(x, beacons, r)
    jtj, jte = J.T @ J, J.T @ e
    try:
        dx = -np.linalg.solve(jtj, jte)
    except np.linalg.LinAlgError:
        dx = -np.linalg.lstsq(jtj, jte, rcond=None)[0]
    return dx, jtj, jte


@app.function
def gauss_newton(x0, beacons, r, n_steps=8, tol=0.0):
    """Up to n_steps Gauss-Newton steps from x0. Returns the path (k + 1, 2) and the cost F at each point.

    The loop stops early if a step leaves the box |x| < 1e6, or after two steps in a row shorter than tol (m).
    """
    path, short = [np.asarray(x0, dtype=float)], 0
    for _ in range(n_steps):
        dx = gauss_newton_step(path[-1], beacons, r)[0]
        nxt = path[-1] + dx
        if not np.all(np.isfinite(nxt)) or np.max(np.abs(nxt)) > 1e6:
            break
        path.append(nxt)
        short = short + 1 if np.linalg.norm(dx) < tol else 0
        if short == 2:
            break
    return np.array(path), np.array([range_cost(p, beacons, r) for p in path])


@app.function
def run_outcome(path, n_steps, tol=1e-9, window=20):
    """How a Gauss-Newton run with a budget of n_steps ends. Returns (kind, k, q).

    "settled": the last step is shorter than tol (m). The path stopped moving after k steps.
    "left": step k + 1 would leave the box |x| < 1e6.
    "shrinking": after k = n_steps steps, each of the last `window` steps is shorter than the one before.
    q is their mean factor per step.
    "restless": after k = n_steps steps, the steps do not shrink steadily.
    """
    steps = np.linalg.norm(np.diff(path, axis=0), axis=1)
    if len(steps) and steps[-1] < tol:
        moving = np.nonzero(steps >= tol)[0]
        return "settled", (int(moving[-1]) + 1 if len(moving) else 0), 0.0
    if len(steps) < n_steps:
        return "left", len(steps), 0.0
    tail = steps[-window - 1:]
    if len(tail) == window + 1 and np.all(np.diff(tail) < 0.0):
        return "shrinking", len(steps), float((tail[-1] / tail[0]) ** (1.0 / window))
    return "restless", len(steps), 0.0


@app.function
def gauss_newton_rate(x, beacons, r):
    """rho = the largest |eigenvalue| of (J^T J)^-1 S at a minimum x.

    Near x a Gauss-Newton step maps the error d to about -(J^T J)^-1 S d (Nocedal and Wright 2006, section 10.3).
    So rho < 1 gives linear convergence at the rate rho, and rho = 0 (all e_i = 0) gives quadratic convergence.
    """
    J = range_jacobian(x, beacons)
    return float(np.max(np.abs(np.linalg.eigvals(np.linalg.solve(J.T @ J, range_curvature(x, beacons, r))))))


@app.function
def tangent_segments(x, beacons, r, half_length=2.5):
    """The straightened range constraints at x: line i touches circle i at p_i + r_i u_i, at right angles to u_i.

    Returns two arrays (3, 2): the two ends of each segment. On a beacon u_i = 0, so its segment has no length.
    """
    u = range_jacobian(x, beacons)
    touch = beacons + r[:, None] * u
    along = np.column_stack([-u[:, 1], u[:, 0]])
    return touch - half_length * along, touch + half_length * along


@app.function
def newton_polish(x, beacons, r, n_steps=60):
    """Damped Newton steps on the exact Hessian 2 (J^T J + S) of F, from x. Returns (point, F at the point).

    A shift makes the Hessian positive definite, and each step halves until F does not rise.
    So F never increases, and the last point is the lowest point of the run.
    """
    x = np.asarray(x, dtype=float)
    f = range_cost(x, beacons, r)
    for _ in range(n_steps):
        J, e = range_jacobian(x, beacons), range_errors(x, beacons, r)
        H = 2.0 * (J.T @ J + range_curvature(x, beacons, r))
        lam = np.linalg.eigvalsh(H)
        dx = -np.linalg.solve(H + max(0.0, 1e-8 * max(1.0, lam[-1]) - lam[0]) * np.eye(2), 2.0 * J.T @ e)
        s = 1.0
        while s > 1e-12 and range_cost(x + s * dx, beacons, r) > f:
            s *= 0.5
        if s <= 1e-12 or np.linalg.norm(s * dx) < 1e-15:
            break
        x = x + s * dx
        f = range_cost(x, beacons, r)
    return x, f


@app.function
def lowest_cost_on_map(beacons, r, lo=-1.0, hi=11.0, n=121):
    """The least-squares answer on the map. Returns (point, F at the point).

    An n x n grid gives its best point and its local minima. newton_polish refines each one, and the lowest result wins.
    """
    g = np.linspace(lo, hi, n)
    pts = np.stack(np.meshgrid(g, g), axis=-1).reshape(-1, 2)
    d = np.linalg.norm(pts[:, None, :] - beacons[None, :, :], axis=2) - r
    F = np.sum(d * d, axis=1).reshape(n, n)
    inner = F[1:-1, 1:-1]
    low = np.ones(inner.shape, dtype=bool)
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            if di or dj:
                low &= inner <= F[1 + di:n - 1 + di, 1 + dj:n - 1 + dj]
    seeds = [int(np.argmin(F))] + [(i + 1) * n + j + 1 for i, j in zip(*np.nonzero(low))]
    return min((newton_polish(pts[k], beacons, r) for k in seeds), key=lambda point_cost: point_cost[1])


@app.function
def bowl_hessian(lmax, lmin, angle_deg=30.0):
    """H = R diag(lmax, lmin) R^T: a quadratic bowl whose steep axis points at angle_deg."""
    a = math.radians(angle_deg)
    rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    return rot @ np.diag([lmax, lmin]) @ rot.T


@app.function
def condition_number(M):
    """kappa = lambda_max / lambda_min of a symmetric matrix (inf if it is not positive definite)."""
    lam = np.linalg.eigvalsh(M)
    return float(lam[-1] / lam[0]) if lam[0] > 0 else math.inf


@app.function
def gradient_descent(H, x0, alpha, max_steps=5000, shrink=1e-3, limit=1e3):
    """x_{k+1} = x_k - alpha grad f(x_k) on f(x) = x^T H x / 2, whose minimum is x = 0.

    Stops when ||x_k|| <= shrink ||x_0|| ("converged"), when ||x_k|| > limit ("diverged"),
    or after max_steps ("slow"). Returns (path, steps, status).
    """
    x = np.asarray(x0, dtype=float)
    start, path = float(np.linalg.norm(x)), [x]
    for k in range(1, max_steps + 1):
        x = x - alpha * (H @ x)
        path.append(x)
        size = float(np.linalg.norm(x))
        if size <= shrink * start:
            return np.array(path), k, "converged"
        if size > limit:
            return np.array(path), k, "diverged"
    return np.array(path), max_steps, "slow"


@app.function
def contraction_factor(alpha, lmax, lmin):
    """rho = max(|1 - alpha lmax|, |1 - alpha lmin|): the error factor of one step on the slowest eigenvector."""
    return max(abs(1.0 - alpha * lmax), abs(1.0 - alpha * lmin))


@app.function
def best_step(lmax, lmin):
    """The fixed step with the smallest rho, alpha* = 2 / (lmax + lmin). Returns (alpha*, rho* = (kappa - 1) / (kappa + 1))."""
    kappa = lmax / lmin
    return 2.0 / (lmax + lmin), (kappa - 1.0) / (kappa + 1.0)


@app.function
def steps_needed(rho, shrink=1e-3):
    """The smallest k with rho^k <= shrink. None if rho >= 1 (no convergence), 1 if rho = 0."""
    if rho >= 1.0:
        return None
    if rho <= 0.0:
        return 1
    return math.ceil(math.log(shrink) / math.log(rho) - 1e-9)


@app.function
def steps_rule_of_thumb(kappa, shrink=1e-3):
    """(kappa / 2) ln(1 / shrink): about the step count of the best fixed step when kappa is large."""
    return 0.5 * kappa * math.log(1.0 / shrink)


@app.function
def bowl_contours(H, f0, shares=(1.0, 0.5, 0.25, 0.1, 0.03, 0.01), n=120):
    """Level sets x^T H x / 2 = share * f0 as rows {x, y, level}, ready for a line plot."""
    lam, vec = np.linalg.eigh(H)
    s = np.linspace(0.0, 2.0 * math.pi, n)
    circle = np.vstack([np.cos(s), np.sin(s)])
    rows = []
    for share in shares:
        pts = (vec @ (np.sqrt(2.0 * share * f0 / lam)[:, None] * circle)).T
        rows += [{"x": float(p[0]), "y": float(p[1]), "level": share} for p in pts]
    return rows


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("What do the normal equations AᵀA x = Aᵀb say about the residual r = b − A x?",
         "Aᵀr = 0: the residual is orthogonal to every column of A. There the gradient 2Aᵀ(A x − b) of F is zero."),
        ("How does Gauss-Newton compute its step?",
         "It straightens the error: e(x + Δx) ≈ e + J Δx. Then it solves that linear least-squares problem, "
         "JᵀJ Δx = −Jᵀe. It repeats at the new x."),
        ("Which fixed step sizes make gradient descent converge on a quadratic bowl?",
         "0 < α < 2/λmax. The best one, α* = 2/(λmax + λmin), shrinks the error by (κ − 1)/(κ + 1) per step."),
        ("What is the condition number κ, and what does a large κ cost?",
         "κ = λmax/λmin. With the best fixed step and a large κ, gradient descent needs about (κ/2) ln(1/ε) steps. "
         "After them the error is ε times its start. A linear solve can lose about log10(κ) digits."),
        ("Why does ICP slide along a long, smooth corridor?",
         "JᵀJ has a tiny eigenvalue along the corridor. The error hardly changes along it, so the scan fixes that direction badly."),
        ("Why does Gauss-Newton need a good start?",
         "It only knows the local shape of the cost. With the default reading r₁ = 5 m, "
         "a start above all three beacons ends in a false minimum. Its cost F stays above 0."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Minimum: every slope is zero",
         r"At every minimum of a differentiable cost on all of $\mathbb{R}^n$, the gradient is zero."),
        ("T2", "Jacobian: the best local line",
         r"The Jacobian $J$ of $e$ at $x$ is the matrix with $e(x + \Delta x) = e(x) + J\,\Delta x$ "
         r"plus a rest that shrinks faster than $\lVert \Delta x \rVert$."),
        ("T3", "Symmetric matrix: perpendicular eigenvectors",
         "Every real symmetric matrix has real eigenvalues and perpendicular eigenvectors that span the whole space."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("N", "Normal equations: gradient zero", ["T1"]),
        ("G", "Gauss-Newton: straighten, then solve", ["T2", "N"]),
        ("D", "Descent shrinks each eigen direction", ["T3"]),
        ("K", "Condition number sets the difficulty", ["D", "G"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "A 2x2 matrix has the columns (2, 0) and (1, 3). Where does it send the point (1, 1)?",
         "(3, 3)", ["(2, 3)", "(2, 4)"],
         "A x adds the columns with the weights x1 and x2: (2, 0) + (1, 3) = (3, 3). "
         "The answer (2, 4) adds the rows instead. "
         "If this was new, read [Matrices as maps](01_linear_maps.py), section 1."),
        ("footing", "H = diag(4, 0.5) acts on the arrow v = (0, 1). What is H v?",
         "(0, 0.5)", ["(0, 4)", "(4, 0.5)", "(0, 1)"],
         r"$v$ lies on the second axis, so $H$ scales it by the second diagonal entry: $H v = 0.5\,v$. "
         "So $v$ is an eigenvector with the eigenvalue 0.5. The answer (4, 0.5) copies the diagonal. "
         "If this was new, read [Matrices as maps](01_linear_maps.py), section 2."),
        ("footing", "Which value does the tangent line of e(x) = x^2 at x = 3 give at x = 3.1?",
         "9.6", ["9.61", "9.3", "9.1"],
         r"The tangent line is $e(3) + e'(3)\,\Delta x = 9 + 6 \cdot 0.1 = 9.6$. "
         r"The answer 9.61 is the curve itself. The line drops the rest $\Delta x^2 = 0.01$. "
         "If this was new, read [Derivatives and Jacobians](03_derivatives_jacobians.py), section 1."),
        (1, "You raise the last reading b6 by 1 m. How far does the best line move at t = 5?",
         "0.52 m", ["1.00 m", "0.17 m", "0.00 m"],
         r"The line follows $b_6$ by the leverage $h_{66} = 1/6 + (5 - 2.5)^2 / 17.5 = 0.52$. "
         r"The answer 0.17 m is $1/n$: it treats every point as equal. A point far from $\bar t$ pulls harder."),
        (1, "You drag b6 up and down. Which point of the best line stays fixed?",
         "The point at t = 1.33", ["The point at t = 2.50", "The point at t = 0.00", "The point at t = 5.00"],
         r"The line at $t$ follows $b_6$ by $1/n + (t - \bar t)(t_6 - \bar t) / \sum_i (t_i - \bar t)^2$. "
         r"This factor is zero at $t = 4/3$. The answer 2.50 is the mean point $\bar t$. "
         r"The line passes through it, but it moves by $1/n$ per meter."),
        (2, "Start at (2, 1) with the default ranges, which agree. How does the gap F - F* shrink?",
         "Its exponent about doubles at each step",
         ["It shrinks by one fixed factor each step", "It drops by one fixed amount each step"],
         r"When the ranges agree, $e = 0$ at the answer, so the dropped term $S$ is zero. "
         r"The convergence is quadratic: the cost falls as about $10^{-2}$, $10^{-6}$, $10^{-14}$. "
         r"A fixed factor $\rho$ holds only when $F^* > 0$."),
        (2, "Start at (2, 9), above the beacon row, with r1 = 5 m. Where does Gauss-Newton end?",
         "At a false minimum, where F stays above 0",
         ["At the true robot, where F is 0", "Nowhere: its steps grow without end"],
         r"Gauss-Newton sees only the straightened errors near its guess (T2). "
         r"From above the row it settles at $(5.21, 8.66)$ with $F = 1.87$. "
         "The answer 'at the true robot' assumes one minimum. This cost has a second, false one."),
        (3, "The bowl has λmax = 4 and λmin = 0.5. Which fixed step sizes α converge?",
         "Every α between 0 and 0.5",
         ["Every α between 0 and 4", "Every α between 0 and 0.44", "Every α between 0 and 0.25"],
         r"Each step multiplies the steep component by $1 - 4\alpha$. "
         r"It shrinks only for $|1 - 4\alpha| < 1$, so $\alpha < 2/\lambda_{\max} = 0.5$. "
         "The answer 4 uses the flat curvature, but the steep wall sets the limit. 0.44 is the best step."),
        (3, "You halve λmin and keep the best fixed step. How does the step count for a 1000-fold cut change?",
         "It about doubles", ["It about halves", "It stays the same", "It grows about four times"],
         r"The count is about $\tfrac{\kappa}{2} \ln(1/\varepsilon)$, linear in $\kappa$. "
         r"Halving $\lambda_{\min}$ doubles $\kappa$ from 8 to 16, and the count goes from 28 to 56 steps. "
         r"Four times would need a count that grows with $\kappa^2$."),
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
def test_normal_equations_match_numpy_lstsq():
    # All tests here are deterministic (fixed data, fixed seeds): none can fail by chance.
    t, y = wall_points()
    A = design_matrix(t)
    reference = np.linalg.lstsq(A, y, rcond=None)[0]          # SVD solver: it never forms A^T A
    assert np.allclose(normal_equations(A, y)[2], reference, atol=1e-12)


@app.function
def test_no_grid_line_beats_the_least_squares_line():
    t, y = wall_points()
    A = design_matrix(t)
    best = normal_equations(A, y)[2]
    # Brute force over 40,401 lines. The grid is shifted by half a step, so x* is no node.
    cs, ms = np.meshgrid(np.linspace(best[0] - 0.995, best[0] + 1.005, 201), np.linspace(best[1] - 0.4975, best[1] + 0.5025, 201))
    grid = np.sum((cs[..., None] + ms[..., None] * t - y) ** 2, axis=-1)
    gap = grid.min() - sum_of_squares(A, y, best)
    # Every node costs more. The nearest node costs at most 6*0.005^2 + 30*0.005*0.0025 + 55*0.0025^2 = 8.7e-4 more.
    assert 0.0 < gap < 1e-3


@app.function
def test_gradient_matches_finite_differences():
    t, y = wall_points()
    A = design_matrix(t)
    x, h = np.array([0.4, 0.7]), 1e-6
    fd = [(sum_of_squares(A, y, x + h * d) - sum_of_squares(A, y, x - h * d)) / (2.0 * h) for d in np.eye(2)]
    assert np.allclose(cost_gradient(A, y, x), fd, atol=1e-6)


@app.function
def test_best_line_passes_through_the_mean_point():
    t, y = wall_points()
    c, m = normal_equations(design_matrix(t), y)[2]
    assert abs(c + m * t.mean() - y.mean()) < 1e-12


@app.function
def test_leverage_is_how_far_the_fit_follows_a_point():
    t, y = wall_points()
    A = design_matrix(t)
    fits = [(A @ normal_equations(A, wall_points(y6)[1])[2])[-1] for y6 in (y[-1] - 1.0, y[-1] + 1.0)]
    assert abs((fits[1] - fits[0]) / 2.0 - leverage(A, 5)) < 1e-12              # the fit is linear in y6
    sxx = float(np.sum((t - t.mean()) ** 2))
    # Hoaglin and Welsch (1978): for a line fit h_ii = 1/n + (t_i - mean)^2 / Sxx.
    assert abs(leverage(A, 5) - (1.0 / 6.0 + (t[5] - t.mean()) ** 2 / sxx)) < 1e-12


@app.function
def test_best_line_turns_about_a_fixed_point():
    t, y = wall_points()
    A = design_matrix(t)
    pivot = line_pivot(A, 5)
    sxx = float(np.sum((t - t.mean()) ** 2))
    # Closed form: t = mean t - Sxx / (n (t_6 - mean t)) = 2.5 - 17.5 / 15 = 4/3 m.
    assert abs(pivot - (t.mean() - sxx / (len(t) * (t[5] - t.mean())))) < 1e-12 and abs(pivot - 4.0 / 3.0) < 1e-12
    # Refit for 13 readings b6 from 0 to 6 m. The line keeps its value at the pivot; at the mean t it moves 1/n per meter.
    fits = [normal_equations(A, wall_points(y6)[1])[2] for y6 in np.linspace(0.0, 6.0, 13)]
    at_pivot = [c + m * pivot for c, m in fits]
    at_mean = [c + m * t.mean() for c, m in fits]
    assert max(at_pivot) - min(at_pivot) < 1e-12
    assert abs((at_mean[-1] - at_mean[0]) / 6.0 - 1.0 / len(t)) < 1e-12


@app.function
def test_line_fit_covariance_matches_a_monte_carlo_run():
    # Seeded, so deterministic. With 40,000 draws each sample (co)variance has a relative standard error below 0.8 %.
    # The 5 % tolerance is more than 6 standard errors: a new seed would fail with a probability below 1e-9.
    t, _ = wall_points()
    A, sigma = design_matrix(t), 0.2
    readings = A @ np.array([1.0, 0.3]) + np.random.default_rng(11).normal(0.0, sigma, (40_000, 6))
    estimates = np.linalg.solve(A.T @ A, A.T @ readings.T).T
    assert np.allclose(np.cov(estimates.T), sigma ** 2 * np.linalg.inv(A.T @ A), rtol=0.05, atol=0.0)


@app.function
def test_normal_matrix_squares_the_condition_number():
    A = design_matrix(wall_points()[0])
    s = np.linalg.svd(A, compute_uv=False)                     # singular values of A itself
    assert abs(condition_number(A.T @ A) / (s[0] / s[-1]) ** 2 - 1.0) < 1e-12


@app.function
def test_range_jacobian_matches_finite_differences():
    beacons, _ = beacon_layout()
    r = measured_ranges(5.0)
    x, h = np.array([3.3, 1.7]), 1e-6
    fd = np.column_stack([(range_errors(x + h * d, beacons, r) - range_errors(x - h * d, beacons, r)) / (2.0 * h)
                          for d in np.eye(2)])
    assert np.allclose(range_jacobian(x, beacons), fd, atol=1e-8)


@app.function
def test_range_hessian_matches_finite_differences():
    beacons, _ = beacon_layout()
    r = measured_ranges(6.0)
    x, h = np.array([3.3, 1.7]), 1e-4
    E = np.eye(2)
    fd = np.array([[(range_cost(x + h * E[i] + h * E[j], beacons, r) - range_cost(x + h * E[i] - h * E[j], beacons, r)
                     - range_cost(x - h * E[i] + h * E[j], beacons, r) + range_cost(x - h * E[i] - h * E[j], beacons, r))
                    / (4.0 * h * h) for j in range(2)] for i in range(2)])      # second differences of F alone
    J = range_jacobian(x, beacons)
    assert np.allclose(2.0 * (J.T @ J + range_curvature(x, beacons, r)), fd, atol=1e-6)


@app.function
def test_gauss_newton_step_solves_the_straightened_problem():
    beacons, _ = beacon_layout()
    r = measured_ranges(5.0)
    x = np.array([2.0, 1.0])
    reference = np.linalg.lstsq(range_jacobian(x, beacons), -range_errors(x, beacons, r), rcond=None)[0]
    assert np.allclose(gauss_newton_step(x, beacons, r)[0], reference, atol=1e-12)


@app.function
def test_step_lands_where_the_tangent_lines_meet_best():
    beacons, _ = beacon_layout()
    r = measured_ranges(6.0)
    x = np.array([2.0, 1.0])
    lo, hi = tangent_segments(x, beacons, r)
    assert np.allclose(np.linalg.norm((lo + hi) / 2.0 - beacons, axis=1), r)          # each line touches its circle
    assert np.allclose(np.sum((hi - lo) * range_jacobian(x, beacons), axis=1), 0.0)   # at right angles to u_i
    normals = np.column_stack([lo[:, 1] - hi[:, 1], hi[:, 0] - lo[:, 0]])             # from the segment ends alone
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    meet = np.linalg.lstsq(normals, np.sum(normals * lo, axis=1), rcond=None)[0]      # least-squares meeting point
    assert np.allclose(x + gauss_newton_step(x, beacons, r)[0], meet, atol=1e-10)


@app.function
def test_gauss_newton_finds_the_robot_from_below_the_beacons():
    beacons, robot = beacon_layout()
    path, costs = gauss_newton((2.0, 1.0), beacons, measured_ranges(5.0), 8)
    assert np.linalg.norm(path[-1] - robot) < 1e-10 and costs[-1] < 1e-20


@app.function
def test_start_above_the_row_ends_in_a_false_minimum():
    beacons, robot = beacon_layout()
    r = measured_ranges(5.0)
    end = gauss_newton((5.0, 9.0), beacons, r, 30)[0][-1]
    ring = [end + 0.05 * np.array([math.cos(a), math.sin(a)]) for a in np.linspace(0.0, 2.0 * math.pi, 72, endpoint=False)]
    assert min(range_cost(p, beacons, r) for p in ring) > range_cost(end, beacons, r)     # a local minimum, by brute force
    assert range_cost(end, beacons, r) > 1.0 and range_cost(robot, beacons, r) < 1e-20    # but a false one
    assert np.allclose(lowest_cost_on_map(beacons, r)[0], robot, atol=1e-8)


@app.function
def test_lowest_cost_on_map_matches_a_zooming_grid_search():
    # A reference without derivatives: a 0.05 m grid over a wider box, then 60 rounds of a 21 x 21 grid
    # that shrinks around the best point. r1 = 1.0: Gauss-Newton cannot settle at the answer. r1 = 9.0: two minima.
    beacons, _ = beacon_layout()
    for r1 in (1.0, 9.0):
        r = measured_ranges(r1)

        def cost(pts):
            return np.sum((np.linalg.norm(pts[:, None, :] - beacons[None, :, :], axis=2) - r) ** 2, axis=1)

        g = np.arange(-6.0, 16.0 + 1e-9, 0.05)
        pts = np.stack(np.meshgrid(g, g), axis=-1).reshape(-1, 2)
        best, half = pts[np.argmin(cost(pts))], 0.1
        for _ in range(60):
            s = np.linspace(-half, half, 21)
            near = best + np.stack(np.meshgrid(s, s), axis=-1).reshape(-1, 2)
            best, half = near[np.argmin(cost(near))], 0.6 * half
        point, value = lowest_cost_on_map(beacons, r)
        assert np.linalg.norm(point - best) < 1e-6 and abs(value - cost(best[None, :])[0]) < 1e-9


@app.function
def test_gauss_newton_rate_matches_a_long_run():
    beacons, _ = beacon_layout()
    r = measured_ranges(1.3)
    best = lowest_cost_on_map(beacons, r)[0]
    errors = np.linalg.norm(gauss_newton(best + np.array([0.05, -0.03]), beacons, r, 60)[0] - best, axis=1)
    measured = (errors[60] / errors[30]) ** (1.0 / 30.0)                        # the error factor per late step
    rho = gauss_newton_rate(best, beacons, r)
    assert 0.0 < rho < 1.0 and abs(measured - rho) < 1e-3
    r = measured_ranges(1.0)                                                    # rho > 1: the answer repels the steps
    best = lowest_cost_on_map(beacons, r)[0]
    assert gauss_newton_rate(best, beacons, r) > 1.0
    assert np.linalg.norm(gauss_newton(best + np.array([1e-6, 0.0]), beacons, r, 60)[0][-1] - best) > 1e-3


@app.function
def test_run_outcome_names_each_ending():
    beacons, robot = beacon_layout()
    path = gauss_newton((2.0, 1.0), beacons, measured_ranges(5.0), 1000, tol=1e-9)[0]
    assert run_outcome(path, 1000) == ("settled", 5, 0.0) and np.linalg.norm(path[-1] - robot) < 1e-12
    path = gauss_newton((2.0, 1.0), beacons, measured_ranges(1.0), 300, tol=1e-9)[0]
    steps = np.diff(path, axis=0)[-100:]
    assert run_outcome(path, 300)[0] == "restless"                              # rho > 1 at the answer,
    assert np.all(np.sum(steps[1:] * steps[:-1], axis=1) < 0.0)                  # and each step reverses the one before
    # r1 = 2.65 lies just below the birth of a second minimum. From above the row the path creeps:
    # its steps shrink for about 170 steps, then grow again, and it settles at the answer after 359 steps.
    r = measured_ranges(2.65)
    kind, _, q = run_outcome(gauss_newton((5.0, 9.0), beacons, r, 100, tol=1e-9)[0], 100)
    assert kind == "shrinking" and 0.9 < q < 1.0
    path, costs = gauss_newton((5.0, 9.0), beacons, r, 1000, tol=1e-9)
    assert run_outcome(path, 1000)[:2] == ("settled", 359) and costs[-1] < lowest_cost_on_map(beacons, r)[1] + 1e-9


@app.function
def test_condition_number_matches_numpy_cond():
    H = bowl_hessian(4.0, 0.5)
    assert abs(condition_number(H) - np.linalg.cond(H)) < 1e-9     # np.linalg.cond uses the SVD
    assert abs(condition_number(H) - 8.0) < 1e-9


@app.function
def test_bowl_axes_and_level_sets():
    H = bowl_hessian(4.0, 0.5)
    a = math.radians(30.0)
    steep, flat = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
    assert np.allclose(H @ steep, 4.0 * steep) and np.allclose(H @ flat, 0.5 * flat)     # eigenvectors at 30 degrees
    for row in bowl_contours(H, 2.0):
        p = np.array([row["x"], row["y"]])
        assert abs(0.5 * p @ H @ p - 2.0 * row["level"]) < 1e-9                         # each point lies on its level set


@app.function
def test_rule_of_thumb_matches_the_exact_count_for_large_kappa():
    for kappa in (100.0, 1000.0):
        exact = steps_needed(best_step(kappa, 1.0)[1])
        assert abs(exact / steps_rule_of_thumb(kappa) - 1.0) < 0.01


@app.function
def test_contraction_factor_matches_a_long_run():
    H, x0 = bowl_hessian(4.0, 0.5), np.array([-1.0, 4.0])
    for alpha in (0.1, 0.3, 0.48):
        path = gradient_descent(H, x0, alpha, max_steps=200, shrink=0.0)[0]
        measured = (np.linalg.norm(path[200]) / np.linalg.norm(path[150])) ** (1.0 / 50.0)
        assert abs(measured - contraction_factor(alpha, 4.0, 0.5)) < 1e-6


@app.function
def test_best_step_minimizes_the_factor():
    alphas = np.linspace(0.001, 0.6, 600_001)                  # brute force over the step size
    rhos = np.maximum(np.abs(1.0 - 4.0 * alphas), np.abs(1.0 - 0.5 * alphas))
    alpha, rho = best_step(4.0, 0.5)
    assert abs(alphas[np.argmin(rhos)] - alpha) < 1e-5 and abs(rhos.min() - rho) < 1e-5


@app.function
def test_gradient_descent_diverges_above_two_over_lmax():
    H = bowl_hessian(4.0, 0.5)
    assert gradient_descent(H, (-1.0, 4.0), 0.49)[2] == "converged"
    assert gradient_descent(H, (-1.0, 4.0), 0.51)[2] == "diverged"


@app.function
def test_steps_needed_matches_a_run_on_the_flat_axis():
    # A start on the flat eigenvector has only the slowest component, so the bound is exact.
    a = math.radians(30.0)
    x0 = 3.0 * np.array([-math.sin(a), math.cos(a)])
    steps = gradient_descent(bowl_hessian(4.0, 0.5), x0, 0.4)[1]
    assert steps == steps_needed(contraction_factor(0.4, 4.0, 0.5))


@app.function
def test_quiz_answers():
    # The numbers of quiz_cards(). All deterministic. Footing: the columns rule, a diagonal matrix, a tangent line.
    assert np.allclose(np.array([[2.0, 1.0], [0.0, 3.0]]) @ np.ones(2), [3.0, 3.0])
    assert np.allclose(np.array([[2.0, 1.0], [0.0, 3.0]]).T @ np.ones(2), [2.0, 4.0])      # rows instead of columns
    assert np.allclose(np.diag([4.0, 0.5]) @ np.array([0.0, 1.0]), [0.0, 0.5])
    assert abs(3.0 ** 2 + 2.0 * 3.0 * 0.1 - 9.6) < 1e-12 and abs(3.1 ** 2 - 9.61) < 1e-12
    # Section 1: leverage 0.52 at t = 5 (1/n = 0.17), the mean 2.50 and the fixed point at t = 4/3.
    t, _ = wall_points()
    A = design_matrix(t)
    assert f"{leverage(A, 5):.2f}" == "0.52" and f"{1.0 / len(t):.2f}" == "0.17" and t.mean() == 2.5
    assert abs(float(np.sum((t - t.mean()) ** 2)) - 17.5) < 1e-12 and f"{line_pivot(A, 5):.2f}" == "1.33"
    # Section 2: from (2, 1) the cost falls as about 1e-2, 1e-6, 1e-14, and the rate at the robot is 0.
    beacons, robot = beacon_layout()
    r = measured_ranges(5.0)
    costs = gauss_newton((2.0, 1.0), beacons, r, 8)[1]
    assert [round(math.log10(c)) for c in costs[2:5]] == [-2, -6, -14] and gauss_newton_rate(robot, beacons, r) < 1e-12
    # From (2, 9) the path settles at (5.21, 8.66) with F = 1.87, a false minimum.
    path, costs = gauss_newton((2.0, 9.0), beacons, r, 30)
    assert np.allclose(path[-1], [5.21, 8.66], atol=5e-3) and f"{costs[-1]:.2f}" == "1.87"
    assert run_outcome(gauss_newton((2.0, 9.0), beacons, r, 1000, tol=1e-9)[0], 1000)[0] == "settled"
    # Section 3: alpha < 2 / lmax = 0.5 converges, the best step is 0.44, kappa 8 -> 16 doubles the count 28 -> 56.
    assert contraction_factor(0.499, 4.0, 0.5) < 1.0 < contraction_factor(0.501, 4.0, 0.5)
    assert f"{best_step(4.0, 0.5)[0]:.2f}" == "0.44" and abs(2.0 / 0.5 - 4.0) < 1e-12
    assert abs(condition_number(bowl_hessian(4.0, 0.5)) - 8.0) < 1e-9
    assert abs(condition_number(bowl_hessian(4.0, 0.25)) - 16.0) < 1e-9
    assert steps_needed(best_step(4.0, 0.5)[1]) == 28 and steps_needed(best_step(4.0, 0.25)[1]) == 56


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

    # Role palette of interactive_math/curriculum.json: one color for each role, in every notebook.
    STATE = {"light": "#246bce", "dark": "#75a7ff"}
    DATA = {"light": "#147a68", "dark": "#5ed5bd"}
    WEIGHT = {"light": "#a23b78", "dark": "#f08bc2"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    return DATA, MODEL, ObservablePlot, STATE, TangleLatex, WEIGHT, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Least squares, Gauss-Newton and gradient descent

    A robot fits models to noisy data all the time. It fits a line to the laser points of a wall.
    ICP fits a pose to a scan, and graph SLAM fits a whole path to its loop closures.
    Each fit minimizes a sum of squared errors. This notebook shows three ways to that minimum, and what makes it hard.

    | Where this idea lives in the repository | File |
    |---|---|
    | Graph-SLAM lesson, lecture 16 | [`mobile_robotics/lecture16_graph_slam/`](../../mobile_robotics/lecture16_graph_slam/README.md) |
    | Your tasks: Gauss-Newton and Levenberg-Marquardt on a pose graph | [`lecture16_graph_slam/exercise.py`](../../mobile_robotics/lecture16_graph_slam/exercise.py) |
    | Our solver: `build_system`, `solve_step`, `optimize` | [`lecture16_graph_slam/solution.py`](../../mobile_robotics/lecture16_graph_slam/solution.py) |
    | ICP lesson, Freiburg sheet 10 | [`mobile_robotics/sheet10_icp/`](../../mobile_robotics/sheet10_icp/README.md) |
    | One Gauss-Newton step of point-to-line ICP: `point_to_line_step` | [`sheet10_icp/solution.py`](../../mobile_robotics/sheet10_icp/solution.py) |
    | A corridor with one flat direction: `make_corridor` | [`sheet10_icp/helpers.py`](../../mobile_robotics/sheet10_icp/helpers.py) |

    Notation: $x$ is the unknown, $e$ the error vector, $J = \partial e / \partial x$ its Jacobian and $F = \lVert e \rVert^2$ the cost.
    Section 3 uses half of it, $f = \tfrac12 \lVert e \rVert^2$. Then the gradient is $J^\top e$, and for a linear $e$ the Hessian is $J^\top J$.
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
    ## 1. The normal equations: the best line in one solve

    The robot drives along a straight path past a wall. At each meter $t_i$ of its path, its side laser reads the distance $y_i$ to the wall.
    The readings are noisy, so no line passes through all six. Which line should the robot keep?
    A line $y = c + m\,t$ predicts the six readings as $A x$.
    Row $i$ of $A$ is $(1, t_i)$, the unknown is $x = (c, m)$, and $b$ holds the readings $y_i$.
    Least squares picks the $x$ with the smallest cost $F(x) = \lVert A x - b \rVert^2$.
    The residuals are vertical, because the laser measures $y$ at a known $t$.
    How can the robot find this $x$ without a search? At the lowest point every slope is zero (T1).
    So there the gradient $\nabla F = 2A^\top (A x - b)$ is zero. This gives the normal equations $A^\top A\, x = A^\top b$.
    Source: Nocedal and Wright, Numerical Optimization (2006), section 10.2; deck `16-graph-slam` pages 23 to 26 (private copy).

    Drag the colored numbers sideways. Click a number to type a value.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, STATE, TangleLatex, mo):
    LINE_STEPS = {"c": 0.05, "m": 0.01}           # the drag steps of your line; the Observe text explains their effect
    line_fit = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\text{your line}\quad & y = \note{cc}{\tangle{c}} + \note{mm}{\tangle{m}}\, t \\"
                r"\text{best line}\quad & A^\top A\, x^* = A^\top b,\quad b_6 = \note{yy}{\tangle{y6}}"
                r"\end{aligned}"
            ),
            parameters={
                "c": {"value": 0.5, "min_value": -1.0, "max_value": 3.0, "step": LINE_STEPS["c"], "digits": 2, "color": STATE},
                "m": {"value": 0.6, "min_value": -0.5, "max_value": 1.0, "step": LINE_STEPS["m"], "digits": 2, "color": STATE},
                "y6": {"value": float(wall_points()[1][-1]), "min_value": 0.0, "max_value": 6.0, "step": 0.05,
                       "digits": 2, "color": DATA},
            },
            notes={
                "cc": "your line at $t = 0$",
                "mm": "rise of your line per meter",
                "yy": "last laser reading, at $t = 5$",
            },
            theme="light",
        )
    )
    return LINE_STEPS, line_fit


@app.cell(hide_code=True)
def _(ObservablePlot, line_fit, mo):
    _v, _v0 = line_fit.values, line_fit.committed_values
    _t, _y = wall_points(_v["y6"])
    _A = design_matrix(_t)
    _ata, _atb, best_x = normal_equations(_A, _y)
    _guess = np.array([_v["c"], _v["m"]])
    _guess_cost, _best_cost = sum_of_squares(_A, _y, _guess), sum_of_squares(_A, _y, best_x)
    _grad, _grad_best = cost_gradient(_A, _y, _guess), cost_gradient(_A, _y, best_x)
    _ends = (-0.5, 5.5)
    _lines = ([{"t": _e, "y": float(_v["c"] + _v["m"] * _e), "s": "your line"} for _e in _ends]
              + [{"t": _e, "y": float(best_x[0] + best_x[1] * _e), "s": "best line"} for _e in _ends])
    _before = [{"t": _e, "y": float(_v0["c"] + _v0["m"] * _e)} for _e in _ends]
    _points = [{"t": float(_a), "y": float(_b), "s": "laser points"} for _a, _b in zip(_t, _y)]
    _res = [{"t": float(_a), "y": float(_b), "fit": float(_v["c"] + _v["m"] * _a), "s": "residuals of your line"}
            for _a, _b in zip(_t, _y)]
    fit_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: [-0.5, 5.5], label: "t: robot position along its path (m)" },
            y: { domain: [-0.5, 6.5], grid: true, label: "y: distance to the wall (m)" },
            color: { legend: true, domain: ["laser points", "your line", "best line", "residuals of your line"],
                     range: ["#147a68", "#246bce", "#222222", "#b45b1b"] },
            marks: [
                Plot.link(res, { x1: "t", y1: "y", x2: "t", y2: "fit", stroke: "s", strokeWidth: 2.5, clip: true }),
                Plot.line(before, { x: "t", y: "y", stroke: "#888888", strokeDasharray: "4,4", clip: true }),
                Plot.line(lines, { x: "t", y: "y", z: "s", stroke: "s", strokeWidth: 2, clip: true }),
                Plot.dot(points, { x: "t", y: "y", fill: "s", r: 5 }),
                Plot.dot(mean, { x: "t", y: "y", symbol: "times", stroke: "#222222", r: 8, strokeWidth: 2.5 }),
            ],
        })
        """,
        variables={"lines": _lines, "before": _before, "points": _points, "res": _res,
                   "mean": [{"t": float(_t.mean()), "y": float(_y.mean())}]},
        width=640,
        height=320,
    )
    mo.vstack(
        [
            line_fit,
            fit_plot,
            mo.md(
                rf"""
                Your line costs $F = {_guess_cost:.3f}$. The best line costs $F^* = {_best_cost:.3f}$, with $c^* = {best_x[0]:.3f}$ and $m^* = {best_x[1]:.3f}$.
                Here the normal equations $A^\top A\, x^* = A^\top b$ read

                $$\begin{{bmatrix}} {_ata[0, 0]:.0f} & {_ata[0, 1]:.0f} \\ {_ata[1, 0]:.0f} & {_ata[1, 1]:.0f} \end{{bmatrix}} x^* = \begin{{bmatrix}} {_atb[0]:.2f} \\ {_atb[1]:.2f} \end{{bmatrix}}.$$

                At your line the gradient is $2A^\top(Ax - b) = ({tidy(_grad[0], 2):.2f},\ {tidy(_grad[1], 2):.2f})$.
                At the black line it is $({tidy(_grad_best[0], 2):.2f},\ {tidy(_grad_best[1], 2):.2f})$.
                At $t = {_t[-1]:.0f}$ the black line reads ${best_x[0] + best_x[1] * _t[-1]:.3f}$ m.
                While you drag, a dashed gray line shows your line from before the drag.
                """
            ),
        ],
        gap=0.6,
    )
    return (best_x,)


@app.cell(hide_code=True)
def _(LINE_STEPS, best_x, line_fit, mo):
    _t, _y = wall_points(line_fit.values["y6"])
    _A = design_matrix(_t)
    _r = _y - _A @ best_x
    _pivot = line_pivot(_A, 5)                                # the t where the best line does not follow b6
    _jump = 2.0 * float(_t @ _t) * LINE_STEPS["m"]            # second entry of 2 A^T A (0, dm)
    mo.md(rf"""
    **Analogy.** Tie the line to each laser point with a vertical spring; the total spring energy is proportional to $F$.
    The line rests where the spring forces and their turning moments cancel, and these two balances are the normal equations.

    **Do.** Predict first, then drag to check:

    1. Drag $b_6$ up and down. Predict where the black cross lies relative to the black line. Which point of the line stays fixed?
    2. Raise $b_6$ by 1 m. How far does the black line move at $t = 5$?
    3. Drag your line as close to the black line as you can. Why do the two gradient numbers not reach $(0, 0)$?

    **Observe.** The residuals of the best line sum to ${tidy(_r.sum()):.3f}$.
    So the black line passes through the mean point $(\bar t, \bar y) = ({_t.mean():.1f}, {_y.mean():.3f})$, the black cross.
    Their moments sum to $\sum_i t_i r_i = {tidy(_t @ _r):.3f}$. Together the two sums are $A^\top r = 0$.
    At $t = {_t[-1]:.0f}$ the black line follows $b_6$ by the leverage $h_{{66}} = {leverage(_A, 5):.3f}$ m per meter.
    For a line fit $h_{{66}} = 1/n + (t_6 - \bar t)^2 / \sum_i (t_i - \bar t)^2$: points far from $\bar t$ pull the line harder.
    Source: Hoaglin and Welsch, The hat matrix in regression and ANOVA (1978).
    At any $t$ the black line follows $b_6$ by $1/n + (t - \bar t)(t_6 - \bar t) / \sum_i (t_i - \bar t)^2$ m per meter (derivation below).
    At the cross this factor is $1/n = {1 / len(_t):.3f}$, and at $t = {_pivot:.2f}$ it is zero.
    There the black line reads ${best_x[0] + best_x[1] * _pivot:.3f}$ m for every $b_6$.
    So a new $b_6$ turns the line about this fixed point, not about the cross.
    The gradient is $2A^\top A\,(x - x^*)$, so it is zero only on the black line.
    Your $c$ and $m$ move in steps of {LINE_STEPS["c"]:.2f} and {LINE_STEPS["m"]:.2f}, so your line cannot sit exactly on it.
    One step of $m$ moves the second gradient number by $2 \sum_i t_i^2 \cdot {LINE_STEPS["m"]:.2f} = {_jump:.2f}$.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_normal = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_normal])
    return (check_normal,)


@app.cell(hide_code=True)
def _(check_normal, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_normal.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Gauss-Newton: straighten the errors, solve, repeat

    A robot measures its ranges $r_i$ to three beacons at $p_i$. Where is the robot?
    The errors $e_i(x) = \lVert x - p_i \rVert - r_i$ are not linear in $x$, so the one solve of section 1 cannot finish the job.
    But near the current guess, the Jacobian $J$ makes them straight (T2): $e(x + \Delta x) \approx e(x) + J\,\Delta x$.
    The straightened problem is linear least squares, so section 1 solves it: $\Delta x = -(J^\top J)^{-1} J^\top e$.
    Each straightened range circle is a tangent line. The step jumps to the point that fits the tangent lines best.
    The straight lines hold only near the guess. So Gauss-Newton straightens again at the new point, and repeats.
    Source: Nocedal and Wright (2006), section 10.3; deck `16-graph-slam` page 27 (private copy).
    """)
    return


@app.cell(hide_code=True)
def _(DATA, STATE, TangleLatex, mo):
    ranging = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"x_0 &= (\note{sx}{\tangle{x0}},\ \note{sy}{\tangle{y0}}) \\"
                r"\Delta x &= -(J^\top J)^{-1} J^\top e,\quad e_1 = \lVert x - p_1 \rVert - \note{rr}{\tangle{r1}}"
                r"\end{aligned}"
            ),
            parameters={
                "x0": {"value": 2.0, "min_value": 0.0, "max_value": 10.0, "step": 0.1, "digits": 1, "color": STATE},
                "y0": {"value": 1.0, "min_value": 0.0, "max_value": 10.0, "step": 0.1, "digits": 1, "color": STATE},
                "r1": {"value": 5.0, "min_value": 1.0, "max_value": 9.0, "step": 0.05, "digits": 2, "color": DATA},
            },
            notes={
                "sx": "start guess: east (m)",
                "sy": "start guess: north (m)",
                "rr": "range reading of beacon 1 (m)",
            },
            theme="light",
        )
    )
    return (ranging,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, ranging):
    _v, _v0 = ranging.values, ranging.committed_values
    _beacons, _robot = beacon_layout()
    _r = measured_ranges(_v["r1"])
    _gn_path, _gn_costs = gauss_newton((_v["x0"], _v["y0"]), _beacons, _r, 8)
    _before = gauss_newton((_v0["x0"], _v0["y0"]), _beacons, measured_ranges(_v0["r1"]), 8)[0]
    _dx, _jtj, _jte = gauss_newton_step(_gn_path[0], _beacons, _r)
    _kappa = condition_number(_jtj)
    _best_point, _best_cost = lowest_cost_on_map(_beacons, _r)
    _lo, _hi = tangent_segments(_gn_path[0], _beacons, _r)
    _floor, _target = 1e-16, 1e-12                # the bottom edge of the right plot, and its dashed line
    _on = [_i + 1 for _i, _p in enumerate(_beacons) if np.linalg.norm(_gn_path[0] - _p) < 1e-9]
    _note = (f" Your start sits on beacon $p_{_on[0]}$. There its range has no direction, so row {_on[0]} of $J$ is zero."
             " That beacon gets no tangent line, and the first step ignores its reading." if _on else "")
    _angles = np.linspace(0.0, 2.0 * math.pi, 145)
    _circles = [{"x": float(_p[0] + _ri * math.cos(_a)), "y": float(_p[1] + _ri * math.sin(_a)), "beacon": _i}
                for _i, (_p, _ri) in enumerate(zip(_beacons, _r)) for _a in _angles]
    _tangents = [{"x1": float(_a[0]), "y1": float(_a[1]), "x2": float(_b[0]), "y2": float(_b[1])} for _a, _b in zip(_lo, _hi)]
    _path = [{"x": float(_p[0]), "y": float(_p[1]), "label": "start" if _k == 0 else ""} for _k, _p in enumerate(_gn_path)]
    map_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            marginLeft: 40, marginRight: 20, marginTop: 20, marginBottom: 40,
            x: { domain: [-0.5, 10.5], label: "east (m)" },
            y: { domain: [-0.5, 10.5], grid: true, label: "north (m)" },
            marks: [
                Plot.line(circles, { x: "x", y: "y", z: "beacon", stroke: "#147a68", strokeWidth: 1.5, clip: true }),
                Plot.link(tangents, { x1: "x1", y1: "y1", x2: "x2", y2: "y2", stroke: "#147a68", strokeWidth: 1.5, strokeDasharray: "5,4", clip: true }),
                Plot.line(before, { x: "x", y: "y", stroke: "#888888", strokeDasharray: "4,4", clip: true }),
                Plot.line(path, { x: "x", y: "y", stroke: "#246bce", strokeWidth: 2, clip: true }),
                Plot.dot(path, { x: "x", y: "y", fill: "#246bce", r: 3.5, clip: true }),
                Plot.text(path, { x: "x", y: "y", text: "label", dx: 14, dy: -10, fill: "#246bce", fontSize: 12, stroke: "white", strokeWidth: 4, paintOrder: "stroke", clip: true }),
                Plot.dot(best, { x: "x", y: "y", stroke: "#444444", r: 9, strokeWidth: 1.5 }),
                Plot.dot(robot, { x: "x", y: "y", symbol: "times", stroke: "#222222", r: 7, strokeWidth: 2.5 }),
                Plot.dot(beacons, { x: "x", y: "y", symbol: "square", fill: "#444444", r: 6 }),
                Plot.text(beacons, { x: "x", y: "y", text: "name", dy: -14, fill: "#444444", fontSize: 12, stroke: "white", strokeWidth: 4, paintOrder: "stroke" }),
            ],
        })
        """,
        variables={
            "circles": _circles,
            "tangents": _tangents,
            "before": [{"x": float(_p[0]), "y": float(_p[1])} for _p in _before],
            "path": _path,
            "best": [{"x": float(_best_point[0]), "y": float(_best_point[1])}],
            "robot": [{"x": float(_robot[0]), "y": float(_robot[1])}],
            "beacons": [{"x": float(_p[0]), "y": float(_p[1]), "name": f"p{_i + 1}"} for _i, _p in enumerate(_beacons)],
        },
        width=400,
        height=400,
    )
    cost_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            marginLeft: 50, marginBottom: 40,
            x: { domain: [0, 8], ticks: 8, label: "Gauss-Newton step k" },
            y: { type: "log", domain: [1e-16, 1e3], grid: true, label: "gap F − F* (log scale)",
                 ticks: [1e-15, 1e-12, 1e-9, 1e-6, 1e-3, 1], tickFormat: (d) => "1e" + Math.round(Math.log10(d)) },
            marks: [
                Plot.ruleY([target], { stroke: "#222222", strokeDasharray: "4,4" }),
                Plot.line(gaps, { x: "k", y: "gap", stroke: "#246bce", strokeWidth: 2, clip: true }),
                Plot.dot(gaps, { x: "k", y: "gap", fill: "#246bce", r: 3.5, clip: true }),
            ],
        })
        """,
        variables={"gaps": [{"k": _k, "gap": max(float(_c) - _best_cost, _floor)} for _k, _c in enumerate(_gn_costs)],
                   "target": _target},
        width=340,
        height=400,
    )
    mo.vstack(
        [
            ranging,
            mo.hstack([map_plot, cost_plot], justify="start", gap=1),
            mo.md(
                rf"""
                Left: beacons (gray squares), their range circles (teal) and the tangent lines at your start (dashed teal).
                Blue: the Gauss-Newton path. Black cross: the true robot. Gray ring: the lowest cost on the map, $F^* = {sci(tidy(_best_cost, 12))}$.
                While you drag, a dashed gray path shows the path from before the drag. {_note}
                Right: the gap $F - F^*$ after each step. The dashed line marks $10^{{{round(math.log10(_target))}}}$.
                Gaps below $10^{{{round(math.log10(_floor))}}}$ sit on the bottom edge. The first step from your start solves

                $$\begin{{bmatrix}} {_jtj[0, 0]:.2f} & {_jtj[0, 1]:.2f} \\ {_jtj[1, 0]:.2f} & {_jtj[1, 1]:.2f} \end{{bmatrix}} \Delta x = -\begin{{bmatrix}} {_jte[0]:.2f} \\ {_jte[1]:.2f} \end{{bmatrix}}, \qquad \Delta x = \begin{{bmatrix}} {_dx[0]:.2f} \\ {_dx[1]:.2f} \end{{bmatrix}}.$$

                The left matrix is $J^\top J$, with the condition number $\kappa = {_kappa:.1f}$ at your start.
                Section 3 explains $\kappa$: a value near 1 means a round bowl.
                """
            ),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo, ranging):
    _v = ranging.values
    _beacons, _robot = beacon_layout()
    _r = measured_ranges(_v["r1"])
    _n, _tol, _target = 1000, 1e-9, 1e-12         # a longer run than the plot; a step below _tol m counts as no move
    _path, _costs = gauss_newton((_v["x0"], _v["y0"]), _beacons, _r, _n, tol=_tol)
    _kind, _k, _q = run_outcome(_path, _n, _tol)
    _best, _best_cost = lowest_cost_on_map(_beacons, _r)
    _rho = gauss_newton_rate(_best, _beacons, _r)
    _end, _end_cost = _path[-1], float(_costs[-1])
    _off = float(np.linalg.norm(_end - _robot))
    _at = f"$({_end[0]:.2f}, {_end[1]:.2f})$"
    if _kind == "settled" and _end_cost <= _best_cost + 1e-9:
        _verdict = ("Gauss-Newton does not move: the start is already the least-squares answer." if _k == 0 else
                    f"Gauss-Newton stops moving after {count(_k, 'step')}, at {_at}. This is the least-squares answer.")
        _verdict += " It sits on the true robot." if _off < 5e-3 else f" It lies {_off:.2f} m from the true robot."
    elif _kind == "settled":
        _verdict = (f"Gauss-Newton stops moving after {count(_k, 'step')}, in a false minimum at {_at} with $F = {sci(_end_cost)}$. "
                    f"The lowest cost on the map is $F^* = {sci(_best_cost)}$, at $({_best[0]:.2f}, {_best[1]:.2f})$.")
    elif _kind == "left":
        _verdict = f"Gauss-Newton diverges: step {_k + 1} would leave the box $|x| < 10^6$ m."
    elif _kind == "shrinking":
        _verdict = (f"After {count(_k, 'step')} Gauss-Newton still moves: its last step is "
                    f"${sci(np.linalg.norm(_path[-1] - _path[-2]))}$ m long. "
                    f"Each late step is about {_q:.3f} times the one before, so the path creeps on slowly.")
    else:
        _late = np.diff(_path[-21:], axis=0)                 # the last 20 steps
        _size = np.maximum(np.linalg.norm(_late, axis=1), 1e-300)
        _turn = float(np.mean(np.sum(_late[1:] * _late[:-1], axis=1) / (_size[1:] * _size[:-1])))
        _verdict = (f"After {count(_k, 'step')} Gauss-Newton has not settled, and its steps do not shrink. "
                    + ("Each late step reverses the one before: the full steps overshoot. " if _turn < -0.9 else "")
                    + "Levenberg-Marquardt in lecture 16 damps such steps.")
    if _best_cost < 1e-20:
        _rate = (f"The ranges agree, so $F^* = {sci(tidy(_best_cost, 12))}$. "
                 "Near the answer the exponent of $F$ roughly doubles at each step: quadratic convergence.")
    elif _rho < 1.0:
        _rate = (f"No point fits all three ranges, so $F^* = {sci(_best_cost)} > 0$. Near the answer each step shrinks "
                 rf"the error by about the rate $\rho = {sci(_rho)}$ of the derivation: linear convergence.")
    else:
        _rate = (f"No point fits all three ranges, so $F^* = {sci(_best_cost)} > 0$. Here the rate of the derivation "
                 rf"is $\rho = {_rho:.2f} \ge 1$: near the answer the full steps grow the error.")
    _hit = np.nonzero(_costs - _best_cost < _target)[0]
    _power = round(math.log10(_target))
    _gap = (f"The gap $F - F^*$ first falls below $10^{{{_power}}}$ at step {_hit[0]}." if len(_hit) else
            f"The gap $F - F^*$ never falls below $10^{{{_power}}}$ in this run.")
    _trace = ", ".join(f"${sci(_c)}$" for _c in _costs[:6])
    mo.md(rf"""
    **Analogy.** A surveyor lays a straight ruler against each curved range circle, where it passes nearest her guess.
    She walks to where the rulers cross best, then lays them again.
    Near the answer the circles are almost straight, so each walk lands much closer.

    **Do.** Predict first, then drag to check:

    1. How many steps until the gap $F - F^*$ falls below $10^{{-12}}$? Predict, then read the right plot.
    2. Set $r_1$ to 6.00. Can any point still reach $F = 0$?
    3. Drag $y_0$ above the beacon row, to 9.0. Where does the path end?

    **Observe.** {_verdict} {_rate}
    {_gap} The cost of the first points was {_trace}.
    Graph SLAM solves the same kind of system for thousands of poses: `build_system` and `solve_step` in lecture 16.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_gauss = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_gauss])
    return (check_gauss,)


@app.cell(hide_code=True)
def _(check_gauss, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_gauss.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Gradient descent and the condition number

    Each Gauss-Newton step builds $J^\top J$ and solves a linear system. Can the slope alone do the job?
    Gradient descent uses only the slope: $x_{k+1} = x_k - \alpha \nabla f(x_k)$, with a step size $\alpha$.
    How fast does it reach the bottom? Test it on the simplest bowl $f(x) = \tfrac12 x^\top H x$, with its bottom at $x = 0$.
    It is $\tfrac12 \lVert e \rVert^2$ for the linear error $e = H^{1/2} x$, so $J = H^{1/2}$ and $J^\top J = H$.
    $H$ is symmetric, so its eigenvectors are perpendicular (T3). They are the two axes of the bowl.
    The eigenvalues of $H$ are its curvatures: $\lambda_{\max}$ across the valley and $\lambda_{\min}$ along its floor.
    Their ratio $\kappa = \lambda_{\max} / \lambda_{\min}$ is the condition number.
    The level lines are ellipses, and their axis ratio is $\sqrt{\kappa}$.
    The steep walls force a small $\alpha$, and the flat floor then takes many steps.
    Gauss-Newton uses $J^\top J = H$, so its step $-H^{-1} \nabla f$ lands on the bottom at once.
    Source: Boyd and Vandenberghe, Convex Optimization (2004), section 9.3.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, WEIGHT, mo):
    descent = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"x_{k+1} &= x_k - \note{aa}{\tangle{alpha}}\, \nabla f(x_k) \\"
                r"\kappa &= \lambda_{\max} / \lambda_{\min} = \note{l1}{\tangle{lmax}} / \note{l2}{\tangle{lmin}}"
                r"\end{aligned}"
            ),
            parameters={
                "alpha": {"value": 0.4, "min_value": 0.01, "max_value": 2.0, "step": 0.01, "digits": 2, "color": WEIGHT},
                "lmax": {"value": 4.0, "min_value": 1.0, "max_value": 10.0, "step": 0.1, "digits": 1, "color": MODEL},
                "lmin": {"value": 0.5, "min_value": 0.05, "max_value": 1.0, "step": 0.05, "digits": 2, "color": MODEL},
            },
            notes={
                "aa": "step size, the learning rate",
                "l1": "curvature across the valley",
                "l2": "curvature along the floor",
            },
            theme="light",
        )
    )
    return (descent,)


@app.cell(hide_code=True)
def _(ObservablePlot, descent, mo):
    _v, _v0 = descent.values, descent.committed_values
    _H = bowl_hessian(_v["lmax"], _v["lmin"])
    _x0 = np.array([-1.0, 4.0])
    gd_shrink, gd_limit = 1e-3, 1e3               # a run converges at this share of its start error, and diverges above this size
    _shown = 300                                  # the plots show at most this many steps
    _path, gd_steps, gd_status = gradient_descent(_H, _x0, _v["alpha"], max_steps=2000, shrink=gd_shrink, limit=gd_limit)
    gd_growth = float(np.linalg.norm(_path[-1]) / np.linalg.norm(_path[0]))
    _before = gradient_descent(bowl_hessian(_v0["lmax"], _v0["lmin"]), _x0, _v0["alpha"], max_steps=_shown,
                               shrink=gd_shrink, limit=gd_limit)[0]
    _a = math.radians(30.0)
    _steep, _flat = np.array([math.cos(_a), math.sin(_a)]), np.array([-math.sin(_a), math.cos(_a)])
    _axes = [{"x1": float(-4.5 * _u[0]), "y1": float(-4.5 * _u[1]), "x2": float(4.5 * _u[0]), "y2": float(4.5 * _u[1])}
             for _u in (_steep, _flat)]
    # Each label sits beside its axis, shifted towards the other axis, so that the line does not cross the text.
    _axis_labels = [{"x": float(3.3 * _steep[0] + 0.55 * _flat[0]), "y": float(3.3 * _steep[1] + 0.55 * _flat[1]),
                     "text": "λmax: steep"},
                    {"x": float(-3.3 * _flat[0] + 0.75 * _steep[0]), "y": float(-3.3 * _flat[1] + 0.75 * _steep[1]),
                     "text": "λmin: flat"}]
    _alpha_max = min(2.0, max(2.5 / _v["lmax"], 1.15 * _v["alpha"]))
    _alphas = np.linspace(0.0, _alpha_max, 301)
    _curve = [{"alpha": float(_al), "rho": contraction_factor(_al, _v["lmax"], _v["lmin"])} for _al in _alphas]
    _astar = best_step(_v["lmax"], _v["lmin"])[0]
    _rho_now, _rho_top = contraction_factor(_v["alpha"], _v["lmax"], _v["lmin"]), 1.6    # 1.6: the top of the right plot
    _off = _rho_now > _rho_top                    # then a triangle on the top edge marks alpha, with the value of rho
    _now = [{"alpha": _v["alpha"], "rho": 0.97 * _rho_top if _off else _rho_now, "label": f"ρ = {_rho_now:.2f}, off the chart"}]
    bowl_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            marginLeft: 40, marginRight: 20, marginTop: 20, marginBottom: 40,
            x: { domain: [-5, 5], label: "x₁" },
            y: { domain: [-5, 5], grid: true, label: "x₂" },
            marks: [
                Plot.line(contours, { x: "x", y: "y", z: "level", stroke: "#b8b8b8", clip: true }),
                Plot.link(axes, { x1: "x1", y1: "y1", x2: "x2", y2: "y2", stroke: "#6f5cbd", strokeWidth: 1.5, strokeOpacity: 0.7 }),
                Plot.arrow(newton, { x1: "x1", y1: "y1", x2: "x2", y2: "y2", stroke: "#222222", strokeDasharray: "5,4", strokeWidth: 1.5 }),
                Plot.line(before, { x: "x", y: "y", stroke: "#888888", strokeDasharray: "4,4", clip: true }),
                Plot.line(path, { x: "x", y: "y", stroke: "#246bce", strokeWidth: 1.5, clip: true }),
                Plot.dot(path, { x: "x", y: "y", fill: "#246bce", r: 2.5, clip: true }),
                Plot.text(labels, { x: "x", y: "y", text: "text", fill: "#6f5cbd", fontSize: 12, stroke: "white", strokeWidth: 4, paintOrder: "stroke" }),
                Plot.dot(bottom, { x: "x", y: "y", symbol: "times", stroke: "#222222", r: 7, strokeWidth: 2.5 }),
            ],
        })
        """,
        variables={
            "contours": bowl_contours(_H, 0.5 * float(_x0 @ _H @ _x0)),
            "axes": _axes,
            "labels": _axis_labels,
            "newton": [{"x1": float(_x0[0]), "y1": float(_x0[1]), "x2": 0.0, "y2": 0.0}],
            "before": [{"x": float(_p[0]), "y": float(_p[1])} for _p in _before[:_shown + 1]],
            "path": [{"x": float(_p[0]), "y": float(_p[1])} for _p in _path[:_shown + 1]],
            "bottom": [{"x": 0.0, "y": 0.0}],
        },
        width=400,
        height=400,
    )
    rho_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            marginLeft: 50, marginBottom: 40,
            x: { domain: [0, amax], label: "step size α" },
            y: { domain: [-0.05, rtop], grid: true, label: "error factor ρ per step" },
            marks: [
                Plot.ruleY([1], { stroke: "#444444", strokeDasharray: "4,4" }),
                Plot.ruleX([astar], { stroke: "#222222", strokeOpacity: 0.5 }),
                Plot.line(curve, { x: "alpha", y: "rho", stroke: "#a23b78", strokeWidth: 2, clip: true }),
                Plot.dot(now, { x: "alpha", y: "rho", fill: "#a23b78", r: 6 }),
                Plot.dot(off, { x: "alpha", y: "rho", symbol: "triangle", fill: "#a23b78", r: 7 }),
                Plot.text(off, { x: "alpha", y: "rho", text: "label", textAnchor: "end", dx: -12, fill: "#a23b78",
                                 fontSize: 12, stroke: "white", strokeWidth: 4, paintOrder: "stroke" }),
            ],
        })
        """,
        variables={"curve": _curve, "astar": _astar, "amax": _alpha_max, "rtop": _rho_top,
                   "now": [] if _off else _now, "off": _now if _off else []},
        width=340,
        height=400,
    )
    mo.vstack(
        [
            descent,
            mo.hstack([bowl_plot, rho_plot], justify="start", gap=1),
            mo.md(
                rf"""
                Left: level lines of the bowl (gray) and its steep and flat axes (purple).
                Blue: the first gradient steps from $(-1, 4)$, at most {_shown} of them. Dashed black arrow: the single Gauss-Newton step.
                While you drag, a dashed gray path shows the run from before the drag.
                Right: the error factor $\rho(\alpha) = \max_i |1 - \alpha \lambda_i|$ for every step size. The dot is your $\alpha$.
                If $\rho > {_rho_top:.1f}$, a triangle on the top edge marks your $\alpha$, with the value of $\rho$.
                The gray vertical line marks the best fixed step $\alpha^* = {_astar:.3f}$. Above the dashed line at $\rho = 1$ the steps diverge.
                """
            ),
        ],
        gap=0.6,
    )
    return gd_growth, gd_limit, gd_shrink, gd_status, gd_steps


@app.cell(hide_code=True)
def _(descent, gd_growth, gd_limit, gd_shrink, gd_status, gd_steps, mo):
    _v = descent.values
    _kappa = condition_number(bowl_hessian(_v["lmax"], _v["lmin"]))
    _rho = contraction_factor(_v["alpha"], _v["lmax"], _v["lmin"])
    _astar, _rstar = best_step(_v["lmax"], _v["lmin"])
    _best_steps = gradient_descent(bowl_hessian(_v["lmax"], _v["lmin"]), (-1.0, 4.0), _astar, shrink=gd_shrink)[1]
    if gd_status == "converged":
        _status = f"This run cuts the error to {100 * gd_shrink:.1f} % of its start in {count(gd_steps, 'step')}."
    elif gd_status == "diverged":
        _status = (r"This run diverges: $\rho > 1$, so the error grows by about $\rho$ per step. "
                   f"Its size passes {gd_limit:.0f} after {count(gd_steps, 'step')}.")
    elif abs(_rho - 1.0) < 1e-9:
        _status = (r"Here $\rho = 1$: the steep error component flips its sign at each step and keeps its size. "
                   f"After {count(gd_steps, 'step')} this run still keeps {100 * gd_growth:.1f} % of its start error.")
    elif _rho > 1.0:
        _status = (f"This run diverges slowly: after {count(gd_steps, 'step')} its error has grown to "
                   f"{gd_growth:.1f} times its start value.")
    else:
        _status = f"After {count(gd_steps, 'step')} this run still keeps {100 * gd_growth:.1f} % of its start error."
    mo.md(rf"""
    **Analogy.** A hiker in fog always walks straight down the local slope.
    In a narrow ravine that slope points at the opposite wall, so the hiker zig-zags and gains little ground.

    **Do.** Predict first, then drag to check:

    1. What is the largest $\alpha$ that still converges? Drag $\alpha$ past it and watch $\rho$ pass 1.
    2. Halve $\lambda_{{\min}}$. How does the number of steps change?
    3. Set both curvatures to 1.0 and $\alpha$ to 1.00. How many steps remain?

    **Observe.** Now $\kappa = {_kappa:.1f}$ and $\rho = {_rho:.4f}$. {_status}
    The best fixed step $\alpha^* = 2/(\lambda_{{\max}} + \lambda_{{\min}}) = {_astar:.3f}$ gives $\rho^* = (\kappa - 1)/(\kappa + 1) = {_rstar:.4f}$.
    It needs {count(_best_steps, 'step')}. No $\alpha$ at or above $2/\lambda_{{\max}} = {2.0 / _v["lmax"]:.3f}$ converges.
    A corridor gives point-to-line ICP a $J^\top J$ with one tiny eigenvalue, along the corridor. The scan then fixes that direction badly.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_descent = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_descent])
    return (check_descent,)


@app.cell(hide_code=True)
def _(check_descent, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_descent.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: the normal equations": mo.md(r"""
            Why expand? A quadratic in $x$ shows its gradient at once.
            Expand the cost: $F(x) = (Ax - b)^\top (Ax - b) = x^\top A^\top A\, x - 2\, b^\top A\, x + b^\top b$.

            Why set the gradient to zero? At the minimum every slope is zero (T1).
            The gradient is $\nabla F = 2A^\top A\, x - 2A^\top b$. Setting it to zero gives $A^\top A\, x = A^\top b$.

            Is this zero a minimum, and the only one? The Hessian answers.
            The Hessian $2A^\top A$ is positive definite when the columns of $A$ are independent. So the solution is the unique minimum.
            With the residual $r = b - Ax$ the equations read $A^\top r = 0$: $r$ is orthogonal to every column of $A$.

            How sure is $x^*$? Noise on the readings moves it.
            Take independent noise of variance $\sigma^2$ on each reading. Then $x^*$ has the covariance $\sigma^2 (A^\top A)^{-1}$.
            Source of this covariance: Kay, Fundamentals of Statistical Signal Processing: Estimation Theory (1993), theorem 4.1.

            Why does one far point pull harder? Follow one reading through the solve.
            A change $\delta$ of reading $i$ moves $x^* = (A^\top A)^{-1} A^\top b$ by $(A^\top A)^{-1} a_i\, \delta$. Here $a_i^\top$ is row $i$ of $A$.
            So the line value at $t$ moves by $(1, t)\,(A^\top A)^{-1} a_i\, \delta$. At $t = t_i$ this factor is the leverage $h_{ii}$.
            For a line fit the factor is $1/n + (t - \bar t)(t_i - \bar t) / \sum_j (t_j - \bar t)^2$.
            If $t_i \ne \bar t$, it is zero at one $t$. A new reading $i$ turns the line about that point.

            Tests: `test_normal_equations_match_numpy_lstsq`, `test_no_grid_line_beats_the_least_squares_line`,
            `test_gradient_matches_finite_differences`, `test_best_line_passes_through_the_mean_point`,
            `test_leverage_is_how_far_the_fit_follows_a_point`, `test_best_line_turns_about_a_fixed_point`,
            `test_line_fit_covariance_matches_a_monte_carlo_run`.
            Source: Nocedal and Wright, Numerical Optimization (2006), section 10.2.
            """),
            "Derivation: the Gauss-Newton step": mo.md(r"""
            Why straighten? A linear error gives a problem that section 1 solves in one step.
            Straighten the error at $x$ with its Jacobian (T2): $e(x + \Delta x) \approx e + J\,\Delta x$, with $J = \partial e / \partial x$.

            The straightened cost $\lVert e + J\,\Delta x \rVert^2$ is a linear least-squares problem in $\Delta x$.
            Section 1 with $A = J$ and $b = -e$ gives $J^\top J\,\Delta x = -J^\top e$.

            What does the step look like on the map? Read the rows of $J$.
            For a range, row $i$ of $J$ is the unit vector $u_i = (x - p_i) / \lVert x - p_i \rVert$.
            The straightened constraint $e_i + u_i^\top \Delta x = 0$ is the tangent line of circle $i$ at $p_i + r_i u_i$.

            Why does it sometimes converge fast and sometimes slowly? Compare with the exact Hessian.
            The exact Hessian of $F$ is $2(J^\top J + S)$, with $S = \sum_i e_i \nabla^2 e_i$.
            For a range, $\nabla^2 e_i = (I - u_i u_i^\top) / \lVert x - p_i \rVert$. Gauss-Newton keeps only $2J^\top J$.
            Near a minimum $x^*$ a step maps the error $d = x - x^*$ to about $-(J^\top J)^{-1} S\, d$.
            The largest absolute eigenvalue of $(J^\top J)^{-1} S$ is the rate $\rho$.
            When the ranges agree, $e = 0$ at the answer. Then $S = 0$, and the convergence is quadratic.
            Otherwise it is linear at the rate $\rho$. A rate $\rho \ge 1$ means that the full steps cannot settle.
            Graph SLAM builds the same system with information matrices: $J^\top \Omega J\,\Delta x = -J^\top \Omega e$.
            Source: Grisetti, Kümmerle, Stachniss and Burgard, A tutorial on graph-based SLAM (2010), equations 10 to 15.
            Lecture 16 builds this system in `build_system` of [`solution.py`](../../mobile_robotics/lecture16_graph_slam/solution.py).

            Tests: `test_range_jacobian_matches_finite_differences`, `test_gauss_newton_step_solves_the_straightened_problem`,
            `test_step_lands_where_the_tangent_lines_meet_best`, `test_gauss_newton_finds_the_robot_from_below_the_beacons`,
            `test_start_above_the_row_ends_in_a_false_minimum`, `test_range_hessian_matches_finite_differences`,
            `test_gauss_newton_rate_matches_a_long_run`, `test_lowest_cost_on_map_matches_a_zooming_grid_search`,
            `test_run_outcome_names_each_ending`.
            Source: Nocedal and Wright (2006), section 10.3.
            """),
            "Derivation: the rate of gradient descent": mo.md(r"""
            Why start from the gradient? A step uses nothing else.
            The gradient of $f(x) = \tfrac12 x^\top H x$ is $Hx$. One step gives $x_{k+1} = (I - \alpha H)\, x_k$.

            Why use the eigenvectors? Along each of them $H$ only scales, and they are perpendicular (T3).
            Write $x_k$ in the eigenvectors of $H$. Each step multiplies component $i$ by $1 - \alpha \lambda_i$.
            The error shrinks only if every $|1 - \alpha\lambda_i| < 1$, so $0 < \alpha < 2/\lambda_{\max}$.

            Which $\alpha$ is best? The slowest component decides.
            The slowest component sets the rate $\rho(\alpha) = \max_i |1 - \alpha \lambda_i|$.
            The best $\alpha$ makes the two extreme factors equal: $1 - \alpha\lambda_{\min} = \alpha\lambda_{\max} - 1$.
            So $\alpha^* = 2/(\lambda_{\max} + \lambda_{\min})$ and $\rho^* = (\kappa - 1)/(\kappa + 1)$.

            How many steps does that cost? Count the factors.
            The error falls below a share $\varepsilon$ after $k \ge \ln \varepsilon / \ln \rho$ steps.
            With the best step and a large $\kappa$, this is about $\tfrac{\kappa}{2} \ln(1/\varepsilon)$ steps.

            Tests: `test_contraction_factor_matches_a_long_run`, `test_best_step_minimizes_the_factor`,
            `test_gradient_descent_diverges_above_two_over_lmax`, `test_steps_needed_matches_a_run_on_the_flat_axis`,
            `test_rule_of_thumb_matches_the_exact_count_for_large_kappa`, `test_bowl_axes_and_level_sets`.
            Source: Boyd and Vandenberghe (2004), section 9.3; Nesterov, Introductory Lectures on Convex Optimization (2004), theorem 2.1.15.
            """),
            "Derivation: the normal equations square the condition number": mo.md(r"""
            Why look at $A^\top A$? The normal equations solve with it, not with $A$.
            Take the singular value decomposition $A = U \Sigma V^\top$. Then $A^\top A = V \Sigma^2 V^\top$.

            So the eigenvalues of $A^\top A$ are the squared singular values of $A$, and $\kappa(A^\top A) = \kappa(A)^2$.
            A solve can lose about $\log_{10} \kappa$ digits. When the residual is small, QR and SVD solvers work on $A$ and avoid the square.
            With a large residual, the problem itself has a $\kappa^2$ term, and no solver avoids it (theorem 18.1).
            The ICP step `point_to_line_step` of sheet 10 calls `np.linalg.lstsq` on $J$ itself: see [`solution.py`](../../mobile_robotics/sheet10_icp/solution.py).

            Tests: `test_normal_matrix_squares_the_condition_number`, `test_condition_number_matches_numpy_cond`.
            Source: Trefethen and Bau, Numerical Linear Algebra (1997), lectures 18 and 19.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _lmax, _lmin, _shrink = 400.0, 4.0, 1e-3
    _alpha, _rho = best_step(_lmax, _lmin)
    mo.vstack(
        [
            mo.md(rf"""
            ## 4. Teach back

            **Teach back.** ICP in a corridor estimates only the shift $(t_x, t_y)$. Its $J^\top J$ has the eigenvalues ${_lmax:.0f}$ and ${_lmin:.0f}$.
            Gradient descent on $\tfrac12 \lVert e \rVert^2$ uses its best fixed step. About how many steps does it need to cut the error {1 / _shrink:.0f}-fold?
            What does one Gauss-Newton step do instead? Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(rf"""
            On $\tfrac12 \lVert e \rVert^2$ the Hessian is $J^\top J$, with $\kappa = {_lmax / _lmin:.0f}$.
            The best step $\alpha^* = {_alpha:.4f}$ shrinks the error by $\rho^* = {_rho:.3f}$ per step.
            That takes {steps_needed(_rho, _shrink)} steps. The rule $\tfrac{{\kappa}}{{2}} \ln(1/\varepsilon)$ gives about {steps_rule_of_thumb(_lmax / _lmin, _shrink):.0f}.
            One Gauss-Newton step solves $J^\top J\,\Delta x = -J^\top e$ and lands on the bottom of the quadratic model.
            The flat direction stays weak. Take independent noise of variance $\sigma^2$ on each reading.
            Then the shift of the straightened problem has the covariance $\sigma^2 (J^\top J)^{{-1}}$ (Kay 1993, theorem 4.1).
            Along the corridor its variance is {_lmax / _lmin:.0f} times the variance across it.
            """)}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread section 3 and the derivation of the rate.
            Then read Boyd and Vandenberghe (2004), section 9.3.
            For the steps of the Gauss-Newton procedure, read deck `16-graph-slam` page 27 of the Freiburg course (private copy).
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
