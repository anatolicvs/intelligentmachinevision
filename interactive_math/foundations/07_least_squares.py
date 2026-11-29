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
    """Six laser points on a straight wall, seeded: t (m along the wall) and the reading y (m).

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
    """The gradient of F: 2 A^T (A x - b). The normal equations set it to zero."""
    return 2.0 * A.T @ (A @ np.asarray(x, dtype=float) - b)


@app.function
def leverage(A, i):
    """h_ii = a_i^T (A^T A)^-1 a_i: the share of a change in reading i that the fitted value at point i follows."""
    return float(A[i] @ np.linalg.solve(A.T @ A, A[i]))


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
    """J = de/dx. Row i is the unit vector u_i from beacon i to x. A guard keeps it finite on a beacon."""
    d = np.asarray(x, dtype=float) - beacons
    n = np.maximum(np.linalg.norm(d, axis=1), 1e-9)
    return d / n[:, None]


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
def gauss_newton(x0, beacons, r, n_steps=8):
    """Up to n_steps Gauss-Newton steps from x0. Returns the path (k + 1, 2) and the cost F at each point.

    The loop stops early if a step leaves the box |x| < 1e6.
    """
    path = [np.asarray(x0, dtype=float)]
    for _ in range(n_steps):
        nxt = path[-1] + gauss_newton_step(path[-1], beacons, r)[0]
        if not np.all(np.isfinite(nxt)) or np.max(np.abs(nxt)) > 1e6:
            break
        path.append(nxt)
    return np.array(path), np.array([range_cost(p, beacons, r) for p in path])


@app.function
def tangent_segments(x, beacons, r, half_length=2.5):
    """The straightened range constraints at x: line i touches circle i at p_i + r_i u_i, at right angles to u_i.

    Returns two arrays (3, 2): the two ends of each segment.
    """
    u = range_jacobian(x, beacons)
    touch = beacons + r[:, None] * u
    along = np.column_stack([-u[:, 1], u[:, 0]])
    return touch - half_length * along, touch + half_length * along


@app.function
def lowest_cost_on_map(beacons, r, lo=-1.0, hi=11.0, n=121):
    """The least-squares answer on the map: the best point of an n x n grid, polished by Gauss-Newton.

    Returns (point, F at the point).
    """
    g = np.linspace(lo, hi, n)
    gx, gy = np.meshgrid(g, g)
    pts = np.stack([gx.ravel(), gy.ravel()], axis=1)
    d = np.linalg.norm(pts[:, None, :] - beacons[None, :, :], axis=2) - r
    path, costs = gauss_newton(pts[np.argmin(np.sum(d * d, axis=1))], beacons, r, 8)
    return path[-1], float(costs[-1])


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
        ("What do the normal equations A^T A x = A^T b say about the residual r = b - A x?",
         "A^T r = 0: the residual is orthogonal to every column of A. There the gradient 2 A^T (A x - b) is zero."),
        ("How does Gauss-Newton compute its step?",
         "It linearizes the error, e(x + dx) ~ e + J dx, and solves that linear least-squares problem: "
         "J^T J dx = -J^T e. Then it repeats at the new x."),
        ("Which fixed step sizes make gradient descent converge on a quadratic bowl?",
         "0 < alpha < 2 / (largest eigenvalue). The best one, 2 / (largest + smallest eigenvalue), "
         "shrinks the error by (kappa - 1) / (kappa + 1) per step."),
        ("What is the condition number kappa, and what does a large kappa cost?",
         "kappa = largest / smallest eigenvalue. Gradient descent needs about (kappa / 2) ln(1 / eps) steps. "
         "A linear solve can lose about log10(kappa) digits."),
        ("Why does ICP slide along a long, smooth corridor?",
         "J^T J has a tiny eigenvalue along the corridor. The error hardly changes along it, so the scan fixes that direction badly."),
        ("Why does Gauss-Newton need a good start?",
         "It only knows the local shape of the cost. Started on the far side of the beacon row, it settles in a false minimum with F > 0."),
    ]


@app.function
def test_normal_equations_match_numpy_lstsq():
    # All tests here are deterministic (fixed data, fixed seed): none can fail by chance.
    t, y = wall_points()
    A = design_matrix(t)
    reference = np.linalg.lstsq(A, y, rcond=None)[0]          # SVD solver: it never forms A^T A
    assert np.allclose(normal_equations(A, y)[2], reference, atol=1e-12)


@app.function
def test_no_grid_line_beats_the_least_squares_line():
    t, y = wall_points()
    A = design_matrix(t)
    best = normal_equations(A, y)[2]
    cs, ms = np.meshgrid(np.linspace(best[0] - 1.0, best[0] + 1.0, 201), np.linspace(best[1] - 0.5, best[1] + 0.5, 201))
    grid = np.sum((cs[..., None] + ms[..., None] * t - y) ** 2, axis=-1)     # brute force over 40,401 lines
    assert grid.min() >= sum_of_squares(A, y, best) - 1e-12
    assert grid.min() - sum_of_squares(A, y, best) < 1e-3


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
    assert abs(leverage(A, 5) - (1.0 / 6.0 + (t[5] - t.mean()) ** 2 / sxx)) < 1e-12   # textbook: 1/n + (t_i - mean)^2 / Sxx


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
    | Graph-SLAM lesson, lecture 16 | [`mobile_robotics/lecture16_graph_slam/`](../../mobile_robotics/lecture16_graph_slam/) |
    | Gauss-Newton and Levenberg-Marquardt on a pose graph: `build_system`, `solve_step`, `optimize` | [`lecture16_graph_slam/exercise.py`](../../mobile_robotics/lecture16_graph_slam/exercise.py) |
    | ICP lesson, Freiburg sheet 10 | [`mobile_robotics/sheet10_icp/`](../../mobile_robotics/sheet10_icp/) |
    | One Gauss-Newton step of point-to-line ICP: `point_to_line_step` | [`sheet10_icp/exercise.py`](../../mobile_robotics/sheet10_icp/exercise.py) |
    | A corridor with one flat direction: `make_corridor` | [`sheet10_icp/helpers.py`](../../mobile_robotics/sheet10_icp/helpers.py) |

    Notation: $x$ is the unknown, $e$ the error vector, $J = \partial e / \partial x$ its Jacobian and $F = \lVert e \rVert^2$ the cost.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. The normal equations: the best line in one solve

    The laser gives six points $(t_i, y_i)$ on a wall. A line $y = c + m\,t$ predicts them as $A x$.
    Row $i$ of $A$ is $(1, t_i)$, the unknown is $x = (c, m)$, and $b$ holds the readings $y_i$.
    Least squares picks the $x$ with the smallest cost $F(x) = \lVert A x - b \rVert^2$.
    At that point the gradient $\nabla F = 2A^\top (A x - b)$ is zero. This gives the normal equations $A^\top A\, x = A^\top b$.
    Source: Nocedal and Wright, Numerical Optimization (2006), section 10.2; deck `16-graph-slam` pages 23 to 26 (private copy).

    Drag the colored numbers sideways. Click a number to type a value.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, STATE, TangleLatex, mo):
    line_fit = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\text{your line}\quad & y = \note{cc}{\tangle{c}} + \note{mm}{\tangle{m}}\, t \\"
                r"\text{best line}\quad & A^\top A\, x^* = A^\top b,\quad b_6 = \note{yy}{\tangle{y6}}"
                r"\end{aligned}"
            ),
            parameters={
                "c": {"value": 0.5, "min_value": -1.0, "max_value": 3.0, "step": 0.05, "digits": 2, "color": STATE},
                "m": {"value": 0.6, "min_value": -0.5, "max_value": 1.0, "step": 0.01, "digits": 2, "color": STATE},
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
    return (line_fit,)


@app.cell(hide_code=True)
def _(ObservablePlot, line_fit, mo):
    _v, _v0 = line_fit.values, line_fit.committed_values
    _t, _y = wall_points(_v["y6"])
    _A = design_matrix(_t)
    _ata, _atb, best_x = normal_equations(_A, _y)
    _guess = np.array([_v["c"], _v["m"]])
    _guess_cost, _best_cost = sum_of_squares(_A, _y, _guess), sum_of_squares(_A, _y, best_x)
    _grad = cost_gradient(_A, _y, _guess)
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
            x: { domain: [-0.5, 5.5], label: "t: position along the wall (m)" },
            y: { domain: [-0.5, 6.5], grid: true, label: "y: laser reading (m)" },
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
                The black cross marks the mean point. The dashed gray line is your line before the last drag.
                """
            ),
        ],
        gap=0.6,
    )
    return (best_x,)


@app.cell(hide_code=True)
def _(best_x, line_fit, mo):
    _t, _y = wall_points(line_fit.values["y6"])
    _A = design_matrix(_t)
    _r = _y - _A @ best_x
    mo.md(rf"""
    **Analogy.** Tie the line to each laser point with a vertical spring; the total spring energy is proportional to $F$.
    The line rests where the spring forces and their turning moments cancel, and these two balances are the normal equations.

    **Do.** Predict first, then drag to check:

    1. Which point must the best line pass through? Compare the black line with the black cross.
    2. Raise $b_6$ by 1 m. How far does the black line move at $t = 5$?
    3. Drag your line onto the black line. What are the two gradient numbers there?

    **Observe.** The residuals of the best line sum to ${tidy(_r.sum()):.3f}$.
    So the line passes through the mean point $({_t.mean():.1f}, {_y.mean():.3f})$.
    Their moments sum to $\sum_i t_i r_i = {tidy(_t @ _r):.3f}$. Together the two sums are $A^\top r = 0$.
    At $t = 5$ the black line follows $b_6$ by the leverage $h_{{66}} = {leverage(_A, 5):.3f}$ m per meter.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Gauss-Newton: straighten the errors, solve, repeat

    A robot measures its ranges $r_i$ to three beacons at $p_i$. Where is the robot?
    The errors $e_i(x) = \lVert x - p_i \rVert - r_i$ are not linear in $x$, so one solve cannot finish the job.
    Gauss-Newton straightens them at the current guess: $e(x + \Delta x) \approx e(x) + J\,\Delta x$.
    The straightened problem is linear least squares, so section 1 solves it: $\Delta x = -(J^\top J)^{-1} J^\top e$.
    Each straightened range circle is a tangent line. The step jumps to the point that fits the tangent lines best.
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
    _floor = 1e-16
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
            y: { type: "log", domain: [1e-16, 1e3], grid: true, label: "cost F (log scale)",
                 ticks: [1e-15, 1e-12, 1e-9, 1e-6, 1e-3, 1], tickFormat: (d) => "1e" + Math.round(Math.log10(d)) },
            marks: [
                Plot.ruleY([best], { stroke: "#222222", strokeDasharray: "4,4" }),
                Plot.line(costs, { x: "k", y: "F", stroke: "#246bce", strokeWidth: 2, clip: true }),
                Plot.dot(costs, { x: "k", y: "F", fill: "#246bce", r: 3.5, clip: true }),
            ],
        })
        """,
        variables={"costs": [{"k": _k, "F": max(float(_c), _floor)} for _k, _c in enumerate(_gn_costs)],
                   "best": max(_best_cost, _floor)},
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
                Blue: the Gauss-Newton path. Black cross: the true robot. Gray ring: the lowest cost on the map.
                Right: the cost after each step. The dashed line is the lowest cost on the map.
                Values below $10^{{{round(math.log10(_floor))}}}$ sit on the bottom edge. The first step from your start solves

                $$\begin{{bmatrix}} {_jtj[0, 0]:.2f} & {_jtj[0, 1]:.2f} \\ {_jtj[1, 0]:.2f} & {_jtj[1, 1]:.2f} \end{{bmatrix}} \Delta x = -\begin{{bmatrix}} {_jte[0]:.2f} \\ {_jte[1]:.2f} \end{{bmatrix}}, \qquad \Delta x = \begin{{bmatrix}} {_dx[0]:.2f} \\ {_dx[1]:.2f} \end{{bmatrix}}.$$

                The left matrix is $J^\top J$, with $\kappa(J^\top J) = {_kappa:.1f}$ at your start.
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
    _n = 40                                       # a longer run than the plot, to see where the path settles
    _path, _costs = gauss_newton((_v["x0"], _v["y0"]), _beacons, _r, _n)
    _best, _best_cost = lowest_cost_on_map(_beacons, _r)
    _end, _end_cost = _path[-1], float(_costs[-1])
    _last = float(np.linalg.norm(_path[-1] - _path[-2])) if len(_path) > 1 else 0.0
    if len(_path) < _n + 1 or _last > 1e-6:
        _verdict = (f"Gauss-Newton has not settled: its last step is still {_last:.2f} m long. "
                    f"Levenberg-Marquardt in lecture 16 damps such steps.")
    elif _end_cost <= _best_cost + 1e-9:
        _verdict = "Gauss-Newton settles at the lowest cost on the map: the least-squares answer."
        _verdict += (" $F$ heads to zero, and its exponent roughly doubles at each late step." if _end_cost < 1e-20
                     else " $F$ stays above zero, so the late steps gain digits at a steady rate.")
    else:
        _verdict = (f"Gauss-Newton settles in a false minimum. "
                    f"The lowest cost on the map is $F = {sci(_best_cost)}$, at $({_best[0]:.2f}, {_best[1]:.2f})$.")
    _trace = ", ".join(f"${sci(_c)}$" for _c in _costs[:6])
    mo.md(rf"""
    **Analogy.** A carpenter copies a curved edge with a straight ruler, one short piece at a time.
    Far from the answer the ruler misses the curve, but near it ruler and curve agree.

    **Do.** Predict first, then drag to check:

    1. How many steps does Gauss-Newton need from the default start? Read the right plot.
    2. Set $r_1$ to 6.00. Can any point still reach $F = 0$?
    3. Drag $y_0$ above the beacon row, to 9.0. Where does the path end?

    **Observe.** {_verdict}
    After {count(len(_path) - 1, 'step')} the path is at $({_end[0]:.2f}, {_end[1]:.2f})$ with $F = {sci(_end_cost)}$, {float(np.linalg.norm(_end - _robot)):.2f} m from the robot.
    The cost of the first points was {_trace}.
    Graph SLAM solves the same kind of system for thousands of poses: `build_system` and `solve_step` in lecture 16.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Gradient descent and the condition number

    Gradient descent uses only the slope: $x_{k+1} = x_k - \alpha \nabla f(x_k)$, with a step size $\alpha$.
    Take the bowl $f(x) = \tfrac12 x^\top H x$, with its bottom at $x = 0$.
    The eigenvalues of $H$ are its curvatures: $\lambda_{\max}$ across the valley and $\lambda_{\min}$ along its floor.
    Their ratio $\kappa = \lambda_{\max} / \lambda_{\min}$ is the condition number. It measures how stretched the valley is.
    The steep walls force a small $\alpha$, and the flat floor then takes many steps.
    For this bowl Gauss-Newton has $J^\top J = H$. Its step $-H^{-1} \nabla f$ lands on the bottom at once.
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
                "l2": "curvature along the valley floor",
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
    gd_shrink = 1e-3                              # a run converges when its error falls to this share of the start
    _shown = 300                                  # the plots show at most this many steps
    _path, gd_steps, gd_status = gradient_descent(_H, _x0, _v["alpha"], max_steps=2000, shrink=gd_shrink)
    gd_growth = float(np.linalg.norm(_path[-1]) / np.linalg.norm(_path[0]))
    _before = gradient_descent(bowl_hessian(_v0["lmax"], _v0["lmin"]), _x0, _v0["alpha"], max_steps=_shown, shrink=gd_shrink)[0]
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
                Plot.text(labels, { x: "x", y: "y", text: "text", fill: "#6f5cbd", fontSize: 12, stroke: "white", strokeWidth: 4, paintOrder: "stroke" }),
                Plot.arrow(newton, { x1: "x1", y1: "y1", x2: "x2", y2: "y2", stroke: "#222222", strokeDasharray: "5,4", strokeWidth: 1.5 }),
                Plot.line(before, { x: "x", y: "y", stroke: "#888888", strokeDasharray: "4,4", clip: true }),
                Plot.line(path, { x: "x", y: "y", stroke: "#246bce", strokeWidth: 1.5, clip: true }),
                Plot.dot(path, { x: "x", y: "y", fill: "#246bce", r: 2.5, clip: true }),
                Plot.dot(bottom, { x: "x", y: "y", symbol: "times", stroke: "#222222", r: 7, strokeWidth: 2.5 }),
            ],
        })
        """,
        variables={
            "contours": bowl_contours(_H, 0.5 * float(_x0 @ _H @ _x0)),
            "axes": _axes,
            "labels": _axis_labels,
            "newton": [{"x1": float(_x0[0]), "y1": float(_x0[1]), "x2": 0.0, "y2": 0.0}],
            "before": [{"x": float(_p[0]), "y": float(_p[1])} for _p in _before[:_shown]],
            "path": [{"x": float(_p[0]), "y": float(_p[1])} for _p in _path[:_shown]],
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
            y: { domain: [0, 1.6], grid: true, label: "error factor ρ per step" },
            marks: [
                Plot.ruleY([1], { stroke: "#444444", strokeDasharray: "4,4" }),
                Plot.ruleX([astar], { stroke: "#222222", strokeOpacity: 0.5 }),
                Plot.line(curve, { x: "alpha", y: "rho", stroke: "#a23b78", strokeWidth: 2, clip: true }),
                Plot.dot(now, { x: "alpha", y: "rho", fill: "#a23b78", r: 6, clip: true }),
            ],
        })
        """,
        variables={"curve": _curve, "astar": _astar, "amax": _alpha_max,
                   "now": [{"alpha": _v["alpha"], "rho": contraction_factor(_v["alpha"], _v["lmax"], _v["lmin"])}]},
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
                Right: the error factor $\rho(\alpha) = \max_i |1 - \alpha \lambda_i|$ for every step size. The dot is your $\alpha$.
                The gray vertical line marks the best fixed step $\alpha^* = {_astar:.3f}$. Above the dashed line at $\rho = 1$ the steps diverge.
                """
            ),
        ],
        gap=0.6,
    )
    return gd_growth, gd_shrink, gd_status, gd_steps


@app.cell(hide_code=True)
def _(descent, gd_growth, gd_shrink, gd_status, gd_steps, mo):
    _v = descent.values
    _kappa = condition_number(bowl_hessian(_v["lmax"], _v["lmin"]))
    _rho = contraction_factor(_v["alpha"], _v["lmax"], _v["lmin"])
    _astar, _rstar = best_step(_v["lmax"], _v["lmin"])
    _best_steps = gradient_descent(bowl_hessian(_v["lmax"], _v["lmin"]), (-1.0, 4.0), _astar, shrink=gd_shrink)[1]
    if gd_status == "converged":
        _status = f"This run cuts the error to {gd_shrink:.1%} of its start in {count(gd_steps, 'step')}."
    elif gd_status == "diverged":
        _status = f"This run diverges: after {count(gd_steps, 'step')} the error is {gd_growth:.0f} times its start value."
    else:
        _status = f"After {count(gd_steps, 'step')} this run still keeps {gd_growth:.1%} of its start error."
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
    mo.accordion(
        {
            "Derivation: the normal equations": mo.md(r"""
            Expand the cost: $F(x) = (Ax - b)^\top (Ax - b) = x^\top A^\top A\, x - 2\, b^\top A\, x + b^\top b$.

            Its gradient is $\nabla F = 2A^\top A\, x - 2A^\top b$. Setting it to zero gives $A^\top A\, x = A^\top b$.

            The Hessian $2A^\top A$ is positive definite when the columns of $A$ are independent. So the solution is the unique minimum.
            With the residual $r = b - Ax$ the equations read $A^\top r = 0$: $r$ is orthogonal to every column of $A$.

            Tests: `test_normal_equations_match_numpy_lstsq`, `test_no_grid_line_beats_the_least_squares_line`,
            `test_gradient_matches_finite_differences`, `test_best_line_passes_through_the_mean_point`.
            Source: Nocedal and Wright, Numerical Optimization (2006), section 10.2.
            """),
            "Derivation: the Gauss-Newton step": mo.md(r"""
            Straighten the error at $x$: $e(x + \Delta x) \approx e + J\,\Delta x$, with $J = \partial e / \partial x$.

            The straightened cost $\lVert e + J\,\Delta x \rVert^2$ is a linear least-squares problem in $\Delta x$.
            Section 1 with $A = J$ and $b = -e$ gives $J^\top J\,\Delta x = -J^\top e$.

            For a range, row $i$ of $J$ is the unit vector $u_i = (x - p_i) / \lVert x - p_i \rVert$.
            The straightened constraint $e_i + u_i^\top \Delta x = 0$ is the tangent line of circle $i$ at $p_i + r_i u_i$.

            When the ranges agree, $J^\top J$ approaches the true curvature near the answer. The convergence is then quadratic.
            Graph SLAM builds the same system with information matrices: $J^\top \Omega J\,\Delta x = -J^\top \Omega e$ (deck `16-graph-slam` page 27).

            Tests: `test_range_jacobian_matches_finite_differences`, `test_gauss_newton_step_solves_the_straightened_problem`,
            `test_step_lands_where_the_tangent_lines_meet_best`, `test_gauss_newton_finds_the_robot_from_below_the_beacons`,
            `test_start_above_the_row_ends_in_a_false_minimum`.
            Source: Nocedal and Wright (2006), section 10.3.
            """),
            "Derivation: the rate of gradient descent": mo.md(r"""
            The gradient of $f(x) = \tfrac12 x^\top H x$ is $Hx$. One step gives $x_{k+1} = (I - \alpha H)\, x_k$.

            Write $x_k$ in the eigenvectors of $H$. Each step multiplies component $i$ by $1 - \alpha \lambda_i$.
            The error shrinks only if every $|1 - \alpha\lambda_i| < 1$, so $0 < \alpha < 2/\lambda_{\max}$.

            The slowest component sets the rate $\rho(\alpha) = \max_i |1 - \alpha \lambda_i|$.
            The best $\alpha$ makes the two extreme factors equal: $1 - \alpha\lambda_{\min} = \alpha\lambda_{\max} - 1$.
            So $\alpha^* = 2/(\lambda_{\max} + \lambda_{\min})$ and $\rho^* = (\kappa - 1)/(\kappa + 1)$.

            The error falls below a share $\varepsilon$ after $k \ge \ln \varepsilon / \ln \rho$ steps.
            For a large $\kappa$ this is about $\tfrac{\kappa}{2} \ln(1/\varepsilon)$ steps.

            Tests: `test_contraction_factor_matches_a_long_run`, `test_best_step_minimizes_the_factor`,
            `test_gradient_descent_diverges_above_two_over_lmax`, `test_steps_needed_matches_a_run_on_the_flat_axis`,
            `test_rule_of_thumb_matches_the_exact_count_for_large_kappa`, `test_bowl_axes_and_level_sets`.
            Source: Boyd and Vandenberghe (2004), section 9.3; Nesterov, Introductory Lectures on Convex Optimization (2004), theorem 2.1.15.
            """),
            "Derivation: the normal equations square the condition number": mo.md(r"""
            Take the singular value decomposition $A = U \Sigma V^\top$. Then $A^\top A = V \Sigma^2 V^\top$.

            So the eigenvalues of $A^\top A$ are the squared singular values of $A$, and $\kappa(A^\top A) = \kappa(A)^2$.
            A solve can lose about $\log_{10} \kappa$ digits. QR and SVD solvers work on $A$ and avoid the square.
            The ICP step `point_to_line_step` of sheet 10 calls `np.linalg.lstsq` on $J$ itself.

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

            **Teach back.** ICP in a corridor gives a $J^\top J$ with the eigenvalues ${_lmax:.0f}$ and ${_lmin:.0f}$.
            Gradient descent uses its best fixed step. About how many steps does it need to cut the error {1 / _shrink:.0f}-fold?
            What does one Gauss-Newton step do instead? Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(rf"""
            $\kappa = {_lmax / _lmin:.0f}$. The best step $\alpha^* = {_alpha:.4f}$ shrinks the error by $\rho^* = {_rho:.3f}$ per step.
            That takes {steps_needed(_rho, _shrink)} steps. The rule $\tfrac{{\kappa}}{{2}} \ln(1/\varepsilon)$ gives about {steps_rule_of_thumb(_lmax / _lmin, _shrink):.0f}.
            One Gauss-Newton step solves $J^\top J\,\Delta x = -J^\top e$ and lands on the bottom of the quadratic model.
            The flat direction stays weak: along the corridor the variance is {_lmax / _lmin:.0f} times the variance across it.
            """)}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread section 3 and the derivation of the rate.
            Then read Boyd and Vandenberghe (2004), section 9.3.
            Or read deck `16-graph-slam` pages 23 to 28 of the Freiburg course (private copy).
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
