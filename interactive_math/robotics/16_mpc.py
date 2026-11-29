# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "marimo>=0.23.3",
#     "wigglystuff==0.6.2",
#     "numpy",
#     "scipy",
# ]
# ///

import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")

with app.setup:
    import math

    import numpy as np
    import scipy.linalg
    import scipy.optimize


@app.function
def cart_model():
    """The cart of Problem 4 (PoRA chapter 3): state x = (p, v), p' = p + v, v' = v + u, time step 1.

    Returns A and B of x_{k+1} = A x_k + B u_k.
    """
    return np.array([[1.0, 1.0], [0.0, 1.0]]), np.array([[0.0], [1.0]])


@app.function
def numbers():
    """The fixed numbers of this notebook.

    Problem 4 of PoRA chapter 3 (section 8 of the closed-loop lesson) gives the start x0, r = 10, N = 3,
    the input limit 1 and 20 steps. Section 2 of this notebook starts the cart at rest and runs 30 steps.
    """
    return {"x0": (-5.5, 3.0), "r": 10.0, "N": 3, "u_max": 1.0, "steps": 20, "steps_2": 30, "n_max": 20}


@app.function
def tex_matrix(M, digits=0, small=False):
    """A matrix as LaTeX text: bmatrix, or a small matrix in brackets that fits into a line of text."""
    body = r" \\ ".join(" & ".join(f"{float(v):.{digits}f}" for v in row) for row in np.atleast_2d(M))
    if small:
        return r"\left[\begin{smallmatrix} " + body + r" \end{smallmatrix}\right]"
    return r"\begin{bmatrix} " + body + r" \end{bmatrix}"


@app.function
def riccati_step(P_next, r):
    """One step back of the Riccati recursion with Q = I and R = r.

    K = (R + B'P B)^-1 B'P A and P = Q + A'P A - A'P B K, with P = P_next on the right.
    Returns (K, P) of the step before P_next.
    """
    A, B = cart_model()
    K = np.linalg.solve(r + B.T @ P_next @ B, B.T @ P_next @ A)
    P = np.eye(2) + A.T @ P_next @ A - A.T @ P_next @ B @ K
    return K, 0.5 * (P + P.T)


@app.function
def riccati_backward(P_end, r, N):
    """The N-step recursion from P_N = P_end. Returns the gains K_0 ... K_{N-1} and P_0 ... P_N.

    The lesson has the same recursion: fundamentals/closed_loop/lqr.py, lqr_discrete_finite.
    """
    Ks, Ps = [None] * N, [None] * (N + 1)
    Ps[N] = np.asarray(P_end, dtype=float)
    for k in reversed(range(N)):
        Ks[k], Ps[k] = riccati_step(Ps[k + 1], r)
    return Ks, Ps


@app.function
def dare(r):
    """P_inf: repeat the Riccati step from P = 0 until P stops changing. The limit solves the DARE (PoRA Eq. 3.22)."""
    P = np.zeros((2, 2))
    for _ in range(100_000):
        _, P_new = riccati_step(P, r)
        if np.max(np.abs(P_new - P)) <= 1e-13 * np.max(np.abs(P_new)):
            return P_new
        P = P_new
    raise RuntimeError("The Riccati recursion did not converge.")


@app.function
def lqr_gain(r):
    """The infinite-horizon LQR: (K_inf, P_inf), with u = -K_inf x."""
    P = dare(r)
    K, _ = riccati_step(P, r)
    return K, P


@app.function
def first_gain(P_end, r, N):
    """K_N: the gain of the first input of the N-step plan, u_0 = -K_N x_0. MPC without limits applies it at every step."""
    Ks, _ = riccati_backward(P_end, r, N)
    return Ks[0]


@app.function
def spectral_radius(K):
    """rho: the largest |eigenvalue| of A - B K. The loop x_{k+1} = (A - B K) x_k settles only when rho < 1."""
    A, B = cart_model()
    return float(np.max(np.abs(np.linalg.eigvals(A - B @ K))))


@app.function
def prediction_matrices(N):
    """Stack the plan: (x_0, ..., x_N) = Sx x_0 + Su (u_0, ..., u_{N-1}). Row block k holds x_k."""
    A, B = cart_model()
    Sx, Su = np.zeros((2 * N + 2, 2)), np.zeros((2 * N + 2, N))
    Sx[0:2] = np.eye(2)
    for k in range(1, N + 1):
        Sx[2 * k:2 * k + 2] = A @ Sx[2 * k - 2:2 * k]
        Su[2 * k:2 * k + 2] = A @ Su[2 * k - 2:2 * k]
        Su[2 * k:2 * k + 2, k - 1] = B[:, 0]
    return Sx, Su


@app.function
def matrix_root(P):
    """L with L'L = P for a symmetric P >= 0 (P = 0 is allowed). Then x'P x = |L x|^2."""
    w, V = np.linalg.eigh(P)
    return np.sqrt(np.clip(w, 0.0, None))[:, None] * V.T


@app.function
def plan_inputs(x0, r, P, N, u_max=math.inf):
    """The MPC plan from x0: the inputs u_0 ... u_{N-1} that minimize J, with |u_k| <= u_max.

    J = sum_k (x_k'x_k + r u_k^2) + x_N'P x_N = |C u - d|^2 is a least-squares problem in u.
    numpy's lstsq solves it without the limit. With the limit, the BVLS method of scipy's
    lsq_linear (bounded-variable least squares, an active-set method) finds the exact minimum.
    """
    Sx, Su = prediction_matrices(N)
    W = np.eye(2 * N + 2)
    W[2 * N:, 2 * N:] = matrix_root(P)
    C = np.vstack([W @ Su, math.sqrt(r) * np.eye(N)])
    d = np.concatenate([-W @ Sx @ np.asarray(x0, dtype=float), np.zeros(N)])
    if math.isinf(u_max):
        return np.linalg.lstsq(C, d, rcond=None)[0]
    return scipy.optimize.lsq_linear(C, d, bounds=(-u_max, u_max), method="bvls").x


@app.function
def rollout(x0, inputs):
    """The states x_0 ... x_n that the model predicts for the given inputs."""
    A, B = cart_model()
    xs = [np.asarray(x0, dtype=float)]
    for u in inputs:
        xs.append(A @ xs[-1] + B[:, 0] * u)
    return np.array(xs)


@app.function
def plan_cost(x0, inputs, r, P):
    """J of a plan, summed term by term along the rollout: sum_k (x_k'x_k + r u_k^2) + x_N'P x_N."""
    xs = rollout(x0, inputs)
    stages = sum(float(x @ x) + r * float(u) ** 2 for x, u in zip(xs[:-1], inputs))
    return stages + float(xs[-1] @ P @ xs[-1])


@app.function
def closed_loop(x0, policy, steps):
    """Run u_k = policy(x_k) on the cart for the given number of steps. Returns the states and the inputs."""
    A, B = cart_model()
    xs, us = [np.asarray(x0, dtype=float)], []
    for _ in range(steps):
        u = float(policy(xs[-1]))
        us.append(u)
        xs.append(A @ xs[-1] + B[:, 0] * u)
    return np.array(xs), np.array(us)


@app.function
def run_feedback(x0, K, steps):
    """The loop u_k = -K x_k. MPC without limits is this loop with K = K_N."""
    return closed_loop(x0, lambda x: -(K @ x)[0], steps)


@app.function
def run_limited_mpc(x0, r, N, u_max, steps):
    """MPC with the limit and the terminal cost P_inf: plan from the measured state, apply u_0, plan again."""
    P = dare(r)
    return closed_loop(x0, lambda x: plan_inputs(x, r, P, N, u_max)[0], steps)


@app.function
def run_clipped_lqr(x0, r, u_max, steps):
    """LQR with the input clipped to the limit: u = clip(-K_inf x, -u_max, u_max)."""
    K, _ = lqr_gain(r)
    return closed_loop(x0, lambda x: np.clip(-(K @ x)[0], -u_max, u_max), steps)


@app.function
def loop_stage_cost(xs, us, r):
    """The cost that a run pays: the sum of x_k'x_k + r u_k^2 over its steps (run_mpc of the lesson counts the same)."""
    return float(np.sum(xs[:-1] ** 2) + r * np.sum(np.square(us)))


@app.function
def loop_cost(x0, K, r):
    """The cost of the loop u = -K x over the whole future: x0'S x0, with S = I + r K'K + F'S F and F = A - B K.

    Returns math.inf when the loop does not settle (rho >= 1).
    """
    A, B = cart_model()
    if spectral_radius(K) >= 1.0 - 1e-9:
        return math.inf
    F = A - B @ K
    M = np.eye(2) + r * K.T @ K
    S = np.linalg.solve(np.eye(4) - np.kron(F.T, F.T), M.reshape(-1)).reshape(2, 2)
    x0 = np.asarray(x0, dtype=float)
    return float(x0 @ S @ x0)


@app.function
def two_step_stop(x0, r):
    """Where the 2-step plan without terminal cost stops the cart: p_0 + v_0 (1 + r).

    Its gain K_2 = [0, 1/(1 + r)] brakes only the speed, by the factor r/(1 + r) at each step.
    """
    return float(x0[0] + x0[1] * (1.0 + r))


@app.function
def overshoot(xs):
    """How far the cart passes the target at p = 0: the largest position above 0 (0 if it never passes)."""
    return float(max(0.0, np.max(xs[:, 0])))


@app.function
def braking_steps(v, u_max):
    """The fewest steps that stop the speed v: each step changes the speed by at most u_max."""
    return math.ceil(abs(v) / u_max - 1e-9)


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("What does MPC do at every time step?",
         "It measures the state and solves the N-step problem from it. It applies only the first input, then repeats."),
        ("Which terminal cost makes the horizon length irrelevant when no limit binds?",
         "P = P_inf, the solution of the DARE. The Riccati recursion then stays at P_inf, so K_N = K_inf for every N."),
        ("Why does N = 2 without a terminal cost not bring the cart to the target?",
         "The input reaches the position only two steps later. The gain K_2 = [0, 1/(1+r)] brakes the speed and ignores the position."),
        ("When does MPC with the limit |u_k| <= u_max equal clipped LQR?",
         "For N = 1 with P = P_inf: J is one parabola in u_0, and the limits cut it at the clip. Also when no limit binds."),
        ("What problem does linear MPC with input limits solve at each step?",
         "A convex quadratic program: quadratic cost, linear model, box limits on u. It has one minimum."),
        ("Why can a longer horizon reduce the overshoot under a tight limit?",
         "The plan sees that the weak motor cannot brake hard later. So it stops pushing earlier."),
    ]


@app.function
def test_dare_matches_scipy():
    # The Riccati fixed point against the Schur-method solver of scipy.
    A, B = cart_model()
    for r in (0.5, 1.0, 10.0, 50.0):
        P_scipy = scipy.linalg.solve_discrete_are(A, B, np.eye(2), np.array([[r]]))
        assert np.max(np.abs(dare(r) - P_scipy)) < 1e-9 * np.max(np.abs(P_scipy))


@app.function
def test_batch_plan_equals_the_riccati_recursion():
    # Two independent solvers of one plan: stacked least squares and the backward recursion.
    x0 = np.array(numbers()["x0"])
    for r, theta, N in [(10.0, 0.0, 3), (1.0, 0.5, 7), (50.0, 2.0, 12), (0.5, 1.0, 1)]:
        P = theta * dare(r)
        u = plan_inputs(x0, r, P, N)
        Ks, _ = riccati_backward(P, r, N)
        xs = rollout(x0, u)
        for k in range(N):
            assert abs(u[k] + (Ks[k] @ xs[k])[0]) < 1e-9


@app.function
def test_plan_cost_equals_the_cost_to_go():
    # The cost summed along the plan equals x0' P_0 x0 of the recursion.
    x0 = np.array(numbers()["x0"])
    for r, theta, N in [(10.0, 0.0, 3), (1.0, 0.5, 7), (50.0, 2.0, 12)]:
        P = theta * dare(r)
        _, Ps = riccati_backward(P, r, N)
        to_go = float(x0 @ Ps[0] @ x0)
        assert abs(plan_cost(x0, plan_inputs(x0, r, P, N), r, P) - to_go) < 1e-9 * to_go


@app.function
def test_dare_tail_makes_every_horizon_lqr():
    # With P = P_inf the batch plan of every horizon starts with the LQR input -K_inf x0.
    x0 = np.array(numbers()["x0"])
    for r in (0.5, 10.0, 50.0):
        K, P = lqr_gain(r)
        for N in range(1, 16):
            assert abs(plan_inputs(x0, r, P, N)[0] + (K @ x0)[0]) < 1e-9


@app.function
def test_plan_cost_brackets_the_best_cost():
    # theta <= 1 promises at most x0'P_inf x0, theta >= 1 at least that, and no loop pays less.
    x0 = np.array(numbers()["x0"])
    r = 10.0
    _, P = lqr_gain(r)
    best = float(x0 @ P @ x0)
    for theta in (0.0, 0.5, 1.0, 1.5, 2.0):
        for N in (1, 2, 3, 5, 10):
            promise = plan_cost(x0, plan_inputs(x0, r, theta * P, N), r, theta * P)
            assert loop_cost(x0, first_gain(theta * P, r, N), r) >= best - 1e-9
            if theta <= 1.0:
                assert promise <= best + 1e-9
            if theta >= 1.0:
                assert promise >= best - 1e-9


@app.function
def test_loop_cost_matches_a_long_run():
    # The Lyapunov formula against 3000 simulated steps of the same loop (the rest decays below 1e-100).
    x0 = np.array(numbers()["x0"])
    r = 10.0
    for theta, N in [(0.0, 3), (0.5, 2), (1.0, 4)]:
        K = first_gain(theta * dare(r), r, N)
        xs, us = run_feedback(x0, K, 3000)
        exact = loop_cost(x0, K, r)
        assert abs(loop_stage_cost(xs, us, r) - exact) < 1e-9 * exact


@app.function
def test_two_step_plan_without_tail_stops_short():
    # N = 1 and P = 0 give u = 0. N = 2 and P = 0: no position gain, and a long run stops at p0 + v0 (1 + r).
    x0 = np.array(numbers()["x0"])
    for r in (1.0, 10.0):
        assert np.max(np.abs(first_gain(np.zeros((2, 2)), r, 1))) < 1e-15
        K = first_gain(np.zeros((2, 2)), r, 2)
        assert abs(K[0, 0]) < 1e-12 and abs(K[0, 1] - 1.0 / (1.0 + r)) < 1e-12
        assert abs(spectral_radius(K) - 1.0) < 1e-12
        xs, _ = run_feedback(x0, K, 2000)
        assert abs(xs[-1, 0] - two_step_stop(x0, r)) < 1e-6 and abs(xs[-1, 1]) < 1e-9


@app.function
def test_limited_plan_beats_a_brute_force_grid():
    # N = 2: no point of an 801 x 801 grid inside the limits beats the solver, and the best point comes close.
    # Here the second input sits at the limit, and the first input moves away from the clipped LQR input.
    x0, r, u_max = np.array([-3.0, 1.0]), 10.0, 0.2
    K, P = lqr_gain(r)
    u = plan_inputs(x0, r, P, 2, u_max)
    grid = np.linspace(-u_max, u_max, 801)
    u0, u1 = np.meshgrid(grid, grid, indexing="ij")
    p1, v1 = x0[0] + x0[1], x0[1] + u0
    p2, v2 = p1 + v1, v1 + u1
    cost = (x0 @ x0 + r * u0**2 + p1**2 + v1**2 + r * u1**2
            + P[0, 0] * p2**2 + 2.0 * P[0, 1] * p2 * v2 + P[1, 1] * v2**2)
    best = plan_cost(x0, u, r, P)
    assert cost.min() >= best - 1e-9
    assert cost.min() - best < 1e-3
    assert abs(u[1]) > u_max - 1e-12 and abs(u[0]) < u_max - 1e-3
    assert abs(u[0] - np.clip(-(K @ x0)[0], -u_max, u_max)) > 1e-2


@app.function
def test_limited_plan_meets_the_optimality_conditions():
    # Central differences of J: zero slope inside the limits, slope <= 0 at +u_max, slope >= 0 at -u_max.
    x0, r, N, u_max = np.array([-10.0, 0.0]), 10.0, 8, 0.2
    P = dare(r)
    u = plan_inputs(x0, r, P, N, u_max)
    h, inside, at_limit = 1e-5, 0, 0
    for k in range(N):
        e = np.zeros(N)
        e[k] = h
        slope = (plan_cost(x0, u + e, r, P) - plan_cost(x0, u - e, r, P)) / (2.0 * h)
        if u[k] >= u_max - 1e-9:
            assert slope <= 1e-6
            at_limit += 1
        elif u[k] <= -u_max + 1e-9:
            assert slope >= -1e-6
            at_limit += 1
        else:
            assert abs(slope) < 1e-6
            inside += 1
    assert inside > 0 and at_limit > 0


@app.function
def test_one_step_mpc_is_clipped_lqr():
    # N = 1 with P = P_inf: J is a parabola in u_0 with its lowest point at -K_inf x0, so the limit gives the clip.
    # Seeded: the same 40 states and limits at every run, so the test cannot fail by chance.
    r = 10.0
    K, P = lqr_gain(r)
    rng = np.random.default_rng(16)
    for _ in range(40):
        x, u_max = rng.uniform(-12.0, 12.0, 2), rng.uniform(0.05, 1.5)
        assert abs(plan_inputs(x, r, P, 1, u_max)[0] - np.clip(-(K @ x)[0], -u_max, u_max)) < 1e-9


@app.function
def test_problem_4_cost_matches_the_lesson():
    # The lesson solves Problem 4 with cvxpy and lists the loop cost 79.29 for the DARE terminal cost
    # (fundamentals/closed_loop/README.md, section 8). Its state limits stay inactive on this path.
    s = numbers()
    xs, us = run_limited_mpc(s["x0"], s["r"], s["N"], s["u_max"], s["steps"])
    assert abs(loop_stage_cost(xs, us, s["r"]) - 79.29) < 0.005
    assert np.all(np.abs(us) <= s["u_max"] + 1e-12)
    assert np.all(xs <= np.array([1.0, 5.0])) and np.all(xs >= np.array([-6.0, -5.0]))


@app.function
def test_braking_takes_at_least_v_over_u_max_steps():
    # Each step changes the speed by at most u_max, so no run stops faster than braking_steps says.
    for N, u_max in [(1, 0.2), (6, 0.2), (12, 0.5)]:
        xs, us = run_limited_mpc((-10.0, 0.0), 10.0, N, u_max, 40)
        assert np.all(np.abs(np.diff(xs[:, 1])) <= u_max + 1e-12)
        peak = int(np.argmax(xs[:, 1]))
        stop = peak + int(np.argmax(xs[peak:, 1] <= 1e-12))
        assert stop > peak and stop - peak >= braking_steps(xs[peak, 1], u_max)


@app.cell
def _():
    import marimo as mo
    from wigglystuff import ObservablePlot, TangleLatex

    # Role palette of interactive_math/curriculum.json: one color for each role, in every notebook.
    STATE = {"light": "#246bce", "dark": "#75a7ff"}
    WEIGHT = {"light": "#a23b78", "dark": "#f08bc2"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    return MODEL, ObservablePlot, STATE, TangleLatex, WEIGHT, mo


@app.cell(hide_code=True)
def _(mo):
    _A, _B = cart_model()
    mo.md(rf"""
    # Model predictive control: horizon and input limits

    A cart on a rail must stop at a target, and its motor has a limit.
    Model predictive control (MPC) plans the next $N$ inputs with a model of the cart.
    It applies only the first input, measures the new state and plans again.

    | Where this idea lives in the repository | File |
    |---|---|
    | MPC lesson, section 8 of the closed-loop lesson | [`fundamentals/closed_loop/README.md`](../../fundamentals/closed_loop/README.md) |
    | MPC with cvxpy: `solve_mpc` and `run_mpc` | [`fundamentals/closed_loop/mpc.py`](../../fundamentals/closed_loop/mpc.py) |
    | The Riccati recursion: `lqr_discrete_finite` | [`fundamentals/closed_loop/lqr.py`](../../fundamentals/closed_loop/lqr.py) |

    Notation: the state $x = (p, v)$ holds the position and the speed of the cart.
    The input $u$ changes the speed. The target is $x = 0$.
    The model of Problem 4 in PoRA chapter 3 moves the cart by one time step:

    $$x_{{k+1}} = A x_k + B u_k, \qquad A = {tex_matrix(_A)}, \quad B = {tex_matrix(_B)}.$$
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. The horizon: how far the plan looks

    At each step MPC solves one optimization problem from the measured state $x_0$:

    $$\min_{u_{0:N-1}} \sum_{k=0}^{N-1} \big(x_k^\top Q x_k + u_k^\top R u_k\big) + x_N^\top P x_N$$

    The sum prices the next $N$ steps. The terminal cost $x_N^\top P x_N$ stands for all later steps: the tail.
    Without limits the best first input is a linear feedback, $u_0 = -K_N x_0$.
    MPC applies it, measures again and repeats. So the loop is $x_{k+1} = (A - B K_N)\,x_k$.
    Here $Q = I$, $R = r$ and $P = \theta P_\infty$.
    The matrix $P_\infty$ solves the discrete algebraic Riccati equation (DARE).
    $x^\top P_\infty x$ is the lowest cost of the whole future from $x$.
    Source: PoRA chapter 3, section 3.4.2, Equation 3.57.

    Drag the colored numbers sideways. Click a number to type a value.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, WEIGHT, mo):
    horizon = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"&\min_{u_{0:N-1}} \sum_{k=0}^{N-1} \big(x_k^\top Q\, x_k + \note{eff}{\tangle{r}} \cdot u_k^2\big) \\"
                r"&\quad + \note{tail}{\tangle{theta}} \cdot x_N^\top P_\infty\, x_N, \qquad N = \note{hor}{\tangle{N}}"
                r"\end{aligned}"
            ),
            parameters={
                "r": {"value": 10.0, "min_value": 0.5, "max_value": 50, "step": 0.5, "digits": 1, "color": WEIGHT},
                "theta": {"value": 0.0, "min_value": 0.0, "max_value": 2.0, "step": 0.05, "digits": 2, "color": WEIGHT},
                "N": {"value": 3, "min_value": 1, "max_value": 20, "step": 1, "digits": 0, "color": MODEL},
            },
            notes={
                "eff": "price of motor effort",
                "tail": "at 1: the exact cost of the tail",
                "hor": "steps the plan looks ahead",
            },
            theme="light",
        )
    )
    return (horizon,)


@app.cell(hide_code=True)
def _(ObservablePlot, horizon, mo):
    _v, _v0 = horizon.values, horizon.committed_values
    _x0 = np.array(numbers()["x0"])
    _steps, _n_max = numbers()["steps"], numbers()["n_max"]
    _n, _r = int(round(_v["N"])), _v["r"]
    k_inf, p_inf = lqr_gain(_r)
    _tail = _v["theta"] * p_inf
    k_n = first_gain(_tail, _r, _n)
    rho_n, rho_inf = spectral_radius(k_n), spectral_radius(k_inf)
    _plan = plan_inputs(_x0, _r, _tail, _n)
    _plan_x = rollout(_x0, _plan)
    loop_x, _ = run_feedback(_x0, k_n, _steps)
    _lqr_x, _ = run_feedback(_x0, k_inf, _steps)
    _p_inf_before = lqr_gain(_v0["r"])[1]
    _k_before = first_gain(_v0["theta"] * _p_inf_before, _v0["r"], int(round(_v0["N"])))
    _before_x, _ = run_feedback(_x0, _k_before, _steps)
    promise = plan_cost(_x0, _plan, _r, _tail)
    pays = loop_cost(_x0, k_n, _r)
    best = float(_x0 @ p_inf @ _x0)

    def _rows(xs, name):
        return [{"k": k, "p": float(x[0]), "s": name} for k, x in enumerate(xs)]

    path_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            color: { legend: true, domain: ["MPC loop", "first plan", "LQR, infinite horizon", "before your last drag"],
                     range: ["#246bce", "#6f5cbd", "#444444", "#888888"] },
            x: { label: "step k", domain: [0, steps] },
            y: { label: "position p", domain: [-7, 7], grid: true },
            marks: [
                Plot.ruleY([0], { stroke: "#147a68", strokeWidth: 1.5 }),
                Plot.line(before, { x: "k", y: "p", stroke: "s", strokeDasharray: "4,4", clip: true }),
                Plot.line(lqr, { x: "k", y: "p", stroke: "s", strokeWidth: 1.5, clip: true }),
                Plot.line(loop, { x: "k", y: "p", stroke: "s", strokeWidth: 2.5, clip: true }),
                Plot.dot(loop, { x: "k", y: "p", fill: "s", r: 2.5, clip: true }),
                Plot.line(plan, { x: "k", y: "p", stroke: "s", strokeWidth: 2, clip: true }),
                Plot.dot(plan, { x: "k", y: "p", fill: "s", r: 4.5, clip: true }),
            ],
        })
        """,
        variables={
            "loop": _rows(loop_x, "MPC loop"),
            "plan": _rows(_plan_x, "first plan"),
            "lqr": _rows(_lqr_x, "LQR, infinite horizon"),
            "before": _rows(_before_x, "before your last drag"),
            "steps": _steps,
        },
        width=560,
        height=330,
    )
    _rhos = [{"n": n, "rho": spectral_radius(first_gain(_tail, _r, n))} for n in range(1, _n_max + 1)]
    rho_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            marginTop: 36,
            x: { label: "horizon N", domain: [0.5, nmax + 0.5], ticks: [1, 5, 10, 15, 20] },
            y: { label: "shrink factor ρ", domain: [0, 1.15], grid: true },
            marks: [
                Plot.ruleY([1], { stroke: "#222222", strokeWidth: 1.5 }),
                Plot.text([{ n: nmax, rho: 1 }], { x: "n", y: "rho", text: () => "never settles", dy: -9, textAnchor: "end", fill: "#222222" }),
                Plot.ruleY([rhoinf], { stroke: "#444444", strokeDasharray: "4,4" }),
                Plot.text([{ n: nmax, rho: rhoinf }], { x: "n", y: "rho", text: () => "LQR", dy: 11, textAnchor: "end", fill: "#444444" }),
                Plot.line(rhos, { x: "n", y: "rho", stroke: "#246bce", strokeWidth: 2 }),
                Plot.dot(rhos, { x: "n", y: "rho", fill: "#246bce", r: 3 }),
                Plot.dot([current], { x: "n", y: "rho", r: 8, stroke: "#6f5cbd", strokeWidth: 3 }),
            ],
        })
        """,
        variables={"rhos": _rhos, "current": {"n": _n, "rho": rho_n}, "rhoinf": rho_inf, "nmax": _n_max},
        width=400,
        height=360,
    )
    mo.vstack(
        [
            horizon,
            mo.hstack([path_plot, rho_plot], justify="start", gap=1),
            mo.md(
                rf"""
                Left: the position of the cart. Blue: the MPC loop. Purple: the first plan, $N = {_n}$ steps long.
                Dark gray: LQR with the infinite horizon. Dashed gray: the loop before your last drag. Teal line: the target.
                Right: the shrink factor $\rho$ of the loop for each horizon. The purple ring marks your $N$.
                """
            ),
        ],
        gap=0.6,
    )
    return best, k_inf, k_n, loop_x, p_inf, pays, promise, rho_inf, rho_n


@app.cell(hide_code=True)
def _(best, horizon, k_inf, k_n, loop_x, mo, p_inf, pays, promise, rho_inf, rho_n):
    _x0 = numbers()["x0"]
    _n, _theta, _r = int(round(horizon.values["N"])), horizon.values["theta"], horizon.values["r"]
    _pays = r"\infty" if math.isinf(pays) else f"{pays:.2f}"
    if _theta == 0.0 and _n == 1:
        _special = r"With $N = 1$ and $\theta = 0$ the plan chooses $u_0 = 0$. The cart coasts and never stops."
    elif _theta == 0.0 and _n == 2:
        _special = (rf"With $N = 2$ and $\theta = 0$ the cart stops at $p_0 + v_0(1 + r) = {two_step_stop(_x0, _r):.2f}$,"
                    " not at the target.")
    else:
        _special = ""
    mo.md(rf"""
    **Analogy.** You drive at night and see the road only as far as your headlights reach.
    That reach is the horizon. The terminal cost is your memory of the road beyond the light.
    With a perfect memory, the reach of the light does not matter.

    **Do.** Predict first, then drag to check:

    1. Drag $N$ to 1. Which input does the plan choose? Where does the cart go?
    2. Drag $N$ to 2. Does the cart stop at the target?
    3. Drag $\theta$ to 1. Does $N$ still change the blue line?

    **Observe.** Now $K_N = [{k_n[0, 0]:.3f},\ {k_n[0, 1]:.3f}]$. LQR uses $K_\infty = [{k_inf[0, 0]:.3f},\ {k_inf[0, 1]:.3f}]$.
    The loop shrinks the error by $\rho = {rho_n:.3f}$ per step. LQR shrinks it by $\rho_\infty = {rho_inf:.3f}$.
    After {numbers()["steps"]} steps the cart is at $p = {loop_x[-1, 0]:.2f}$ and moves with $v = {loop_x[-1, 1]:.2f}$. {_special}
    The first plan promises the cost ${promise:.2f}$. The loop pays ${_pays}$.
    No controller pays less than $x_0^\top P_\infty x_0 = {best:.2f}$, with $P_\infty = {tex_matrix(p_inf, 2, small=True)}$.
    A plan with $\theta < 1$ underprices the tail, so it promises too little.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Input limits: plan with the limit

    A real motor has a limit: $|u_k| \le u_{\max}$. MPC adds the limit to the problem of section 1.
    The limit makes $u_0$ a nonlinear function of $x_0$. A quadratic program (QP) solver finds it at every step.
    A simpler controller clips the LQR input: $u = \operatorname{clip}(-K_\infty x,\ -u_{\max},\ u_{\max})$.
    Clipping acts only when the limit binds. MPC sees the limit coming.
    This section keeps $Q = I$, the weight $r$ of Problem 4 and the terminal cost $P = P_\infty$. The cart starts at rest.
    Source: PoRA chapter 3, section 3.4.2 and Problem 4.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, STATE, TangleLatex, mo):
    limits = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"&\min_{u_{0:N-1}} J \quad \text{subject to} \quad |u_k| \le \note{lim}{\tangle{umax}} \\"
                r"&N = \note{hor}{\tangle{N}}, \qquad x_0 = \big(-\note{start}{\tangle{d}},\ 0\big)"
                r"\end{aligned}"
            ),
            parameters={
                "umax": {"value": 0.2, "min_value": 0.05, "max_value": 1.5, "step": 0.05, "digits": 2, "color": MODEL},
                "N": {"value": 6, "min_value": 1, "max_value": 15, "step": 1, "digits": 0, "color": MODEL},
                "d": {"value": 10.0, "min_value": 1.0, "max_value": 15.0, "step": 0.5, "digits": 1, "color": STATE},
            },
            notes={
                "lim": "largest push of the motor",
                "hor": "steps the plan looks ahead",
                "start": "start distance to the target",
            },
            theme="light",
        )
    )
    return (limits,)


@app.cell(hide_code=True)
def _(ObservablePlot, limits, mo):
    _v, _v0 = limits.values, limits.committed_values
    _r, _steps = numbers()["r"], numbers()["steps_2"]
    _n, _umax, _x0 = int(round(_v["N"])), _v["umax"], (-_v["d"], 0.0)
    mpc_x, mpc_u = run_limited_mpc(_x0, _r, _n, _umax, _steps)
    clip_x, clip_u = run_clipped_lqr(_x0, _r, _umax, _steps)
    _plan_x = rollout(_x0, plan_inputs(_x0, _r, dare(_r), _n, _umax))
    if _v0 == _v:
        _before_x = mpc_x
    else:
        _before_x, _ = run_limited_mpc((-_v0["d"], 0.0), _r, int(round(_v0["N"])), _v0["umax"], _steps)

    def _rows(xs, name):
        return [{"k": k, "p": float(x[0]), "s": name} for k, x in enumerate(xs)]

    def _inputs(us, name):
        return [{"k": k, "u": float(u), "s": name} for k, u in enumerate(list(us) + [us[-1]])]

    position_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            color: { legend: true, domain: ["MPC with the limit", "first plan", "LQR, input clipped", "MPC before your last drag"],
                     range: ["#246bce", "#6f5cbd", "#444444", "#888888"] },
            x: { label: "step k", domain: [0, steps] },
            y: { label: "position p", grid: true },
            marks: [
                Plot.ruleY([0], { stroke: "#147a68", strokeWidth: 1.5 }),
                Plot.line(before, { x: "k", y: "p", stroke: "s", strokeDasharray: "4,4" }),
                Plot.line(clipped, { x: "k", y: "p", stroke: "s", strokeWidth: 2 }),
                Plot.line(mpc, { x: "k", y: "p", stroke: "s", strokeWidth: 2.5 }),
                Plot.dot(mpc, { x: "k", y: "p", fill: "s", r: 2.5 }),
                Plot.line(plan, { x: "k", y: "p", stroke: "s", strokeWidth: 2 }),
                Plot.dot(plan, { x: "k", y: "p", fill: "s", r: 4.5 }),
            ],
        })
        """,
        variables={
            "mpc": _rows(mpc_x, "MPC with the limit"),
            "plan": _rows(_plan_x, "first plan"),
            "clipped": _rows(clip_x, "LQR, input clipped"),
            "before": _rows(_before_x, "MPC before your last drag"),
            "steps": _steps,
        },
        width=540,
        height=330,
    )
    input_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            marginTop: 36,
            x: { label: "step k", domain: [0, steps] },
            y: { label: "input u", domain: [-1.25 * umax, 1.25 * umax], grid: true },
            marks: [
                Plot.ruleY([umax, -umax], { stroke: "#6f5cbd", strokeWidth: 2, strokeDasharray: "6,4" }),
                Plot.text([{ k: steps, u: umax }], { x: "k", y: "u", text: () => "limit", dy: -9, textAnchor: "end", fill: "#6f5cbd" }),
                Plot.line(clipped, { x: "k", y: "u", stroke: "#444444", strokeWidth: 2, curve: "step-after" }),
                Plot.line(mpc, { x: "k", y: "u", stroke: "#246bce", strokeWidth: 2.5, curve: "step-after" }),
            ],
        })
        """,
        variables={
            "mpc": _inputs(mpc_u, "MPC with the limit"),
            "clipped": _inputs(clip_u, "LQR, input clipped"),
            "umax": _umax,
            "steps": _steps,
        },
        width=420,
        height=366,
    )
    mo.vstack(
        [
            limits,
            mo.hstack([position_plot, input_plot], justify="start", gap=1),
            mo.md(
                rf"""
                Left: the position of the cart. Right: the input. Blue: MPC with the limit in the plan.
                Purple dots: the first plan of MPC, $N = {_n}$ steps long. Dark gray: LQR with the input clipped.
                Purple dashed lines: the limits $\pm u_{{\max}} = \pm {_umax:.2f}$.
                Dashed gray: MPC before your last drag. Teal line: the target. The weight is $r = {_r:.0f}$.
                """
            ),
        ],
        gap=0.6,
    )
    return clip_u, clip_x, mpc_u, mpc_x


@app.cell(hide_code=True)
def _(clip_u, clip_x, limits, mo, mpc_u, mpc_x):
    _umax, _r, _steps = limits.values["umax"], numbers()["r"], numbers()["steps_2"]
    _peak = float(np.max(mpc_x[:, 1]))
    _at_limit = int(np.sum(np.abs(mpc_u) >= _umax - 1e-9))
    _gap = float(np.max(np.abs(mpc_x[:, 0] - clip_x[:, 0])))
    mo.md(rf"""
    **Analogy.** A truck with weak brakes must stop at a line. A good driver takes the foot off the gas early.
    Clipped LQR drives like a driver who forgets the weak brakes until the last moment.

    **Do.** Predict first, then drag to check:

    1. Drag $N$ to 1. Do the blue and the gray lines differ?
    2. Raise $N$ one step at a time. At which $N$ does the overshoot stop shrinking?
    3. Drag $u_{{\max}}$ up to 1. Does MPC still beat clipping?

    **Observe.** MPC passes the target by ${overshoot(mpc_x):.2f}$. Clipped LQR passes it by ${overshoot(clip_x):.2f}$.
    Over {_steps} steps MPC pays ${loop_stage_cost(mpc_x, mpc_u, _r):.1f}$ and clipped LQR pays ${loop_stage_cost(clip_x, clip_u, _r):.1f}$.
    The blue and the gray paths differ by at most ${_gap:.3f}$. The MPC input sits at a limit in {_at_limit} of {_steps} steps.
    The top speed of the cart is ${_peak:.2f}$. Braking from it takes at least {braking_steps(_peak, _umax)} steps.
    Each step removes at most $u_{{\max}}$ of speed. A plan shorter than that sees only part of the braking.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    _s = numbers()
    _xs, _us = run_limited_mpc(_s["x0"], _s["r"], _s["N"], _s["u_max"], _s["steps"])
    _cost = loop_stage_cost(_xs, _us, _s["r"])
    mo.accordion(
        {
            "Derivation: the plan as one least-squares problem": mo.md(r"""
            The model gives each predicted state from $x_0$ and the inputs:

            $$x_k = A^k x_0 + \sum_{j=0}^{k-1} A^{k-1-j} B\, u_j, \qquad \text{so} \qquad \mathbf{x} = S_x x_0 + S_u \mathbf{u}.$$

            Write $P = L^\top L$ and put the weights into $W = \operatorname{diag}(I, \dots, I, L)$.
            The cost becomes one sum of squares:

            $$J(\mathbf{u}) = \lVert W(S_x x_0 + S_u \mathbf{u}) \rVert^2 + r\,\lVert \mathbf{u} \rVert^2 = \lVert C\mathbf{u} - d \rVert^2,$$

            $$C = \begin{bmatrix} W S_u \\ \sqrt{r}\, I \end{bmatrix}, \qquad d = \begin{bmatrix} -W S_x x_0 \\ 0 \end{bmatrix}.$$

            Without limits, $\mathbf{u}^* = (C^\top C)^{-1} C^\top d$. It is linear in $x_0$, so $u_0^* = -K_N x_0$.
            With the limits, the problem is a bounded least-squares problem.
            The BVLS method of `scipy.optimize.lsq_linear` solves it exactly.
            The functions `prediction_matrices` and `plan_inputs` do these steps.
            Tests: `test_batch_plan_equals_the_riccati_recursion`, `test_plan_cost_equals_the_cost_to_go`.
            """),
            "Derivation: the Riccati recursion and the DARE terminal cost": mo.md(r"""
            Dynamic programming solves the same problem backward.
            Let $V_k(x) = x^\top P_k x$ be the best cost from step $k$ to step $N$, with $P_N = P$.
            One step back, the best input minimizes a quadratic in $u$:

            $$V_k(x) = \min_u \big(x^\top Q x + u^\top R u + V_{k+1}(Ax + Bu)\big).$$

            Set the derivative to zero. This gives $u = -K_k x$ and the next matrix:

            $$K_k = (R + B^\top P_{k+1} B)^{-1} B^\top P_{k+1} A, \qquad P_k = Q + A^\top P_{k+1} A - A^\top P_{k+1} B K_k.$$

            MPC applies the first gain, $K_N = K_0$. If $P_N = P_\infty$, the fixed point, each step returns $P_\infty$.
            Then $K_N = K_\infty$ for every $N$.
            The step from $P_{k+1}$ to $P_k$ is monotone: a smaller $P_{k+1}$ never gives a larger $P_k$.
            So $P_N = \theta P_\infty$ with $\theta \le 1$ gives $P_0 \le P_\infty$: the plan promises at most $x_0^\top P_\infty x_0$.
            Sources: PoRA chapter 3, Equation 3.22; Murray, Optimization-Based Control, page 4-4.
            Tests: `test_dare_matches_scipy`, `test_dare_tail_makes_every_horizon_lqr`, `test_plan_cost_brackets_the_best_cost`, `test_loop_cost_matches_a_long_run`.
            """),
            "Derivation: why two steps without a tail stop short": mo.md(r"""
            Take $N = 2$ and $\theta = 0$. The cost is $x_0^\top x_0 + r u_0^2 + x_1^\top x_1 + r u_1^2$.
            The input $u_1$ only adds cost, so $u_1 = 0$.
            The input $u_0$ changes $v_1 = v_0 + u_0$, but not $p_1 = p_0 + v_0$.
            So $u_0$ minimizes $r u_0^2 + (v_0 + u_0)^2$, and $u_0 = -v_0/(1 + r)$.
            The gain $K_2 = [0,\ 1/(1+r)]$ has no position part. The loop scales the speed by $r/(1+r)$ at each step.
            The cart stops at $p_0 + v_0 (1 + r)$, not at the target. For $N = 1$ the plan even picks $u_0 = 0$.
            Test: `test_two_step_plan_without_tail_stops_short`.
            """),
            "Derivation: input limits and the optimality conditions": mo.md(rf"""
            With limits, the plan solves $\min J(\mathbf{{u}})$ subject to $-u_{{\max}} \le u_k \le u_{{\max}}$.
            $J$ is a convex quadratic with $r > 0$, so it has one minimum. At the minimum each input meets one condition:

            | Input at the minimum | Slope $\partial J / \partial u_k$ |
            |---|---|
            | inside the limits | $0$ |
            | at $+u_{{\max}}$ | $\le 0$: more push would help, but the motor has no more |
            | at $-u_{{\max}}$ | $\ge 0$ |

            For $N = 1$ and $P = P_\infty$, $J$ is a parabola in $u_0$ with its lowest point at $-K_\infty x_0$.
            The limits cut the parabola, so the best input is the clip. One-step MPC equals clipped LQR.
            For Problem 4 with the DARE terminal cost this solver gives the loop cost ${_cost:.2f}$.
            The cvxpy solver of the lesson lists the same value in its table.
            Tests: `test_limited_plan_beats_a_brute_force_grid`, `test_limited_plan_meets_the_optimality_conditions`, `test_one_step_mpc_is_clipped_lqr`, `test_problem_4_cost_matches_the_lesson`, `test_braking_takes_at_least_v_over_u_max_steps`.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.vstack(
        [
            mo.md(r"""
            ## 3. Teach back

            **Teach back.** A colleague says: "MPC with input limits is LQR with a clip."
            When is the colleague right, and when wrong? Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(r"""
            Right for $N = 1$ with the terminal cost $P_\infty$. Then $J$ is one parabola in $u_0$, and the limits cut it at the clip.
            Right also when the limit never binds. Then both controllers equal LQR.
            Wrong for a longer horizon under a tight limit. The plan sees that the motor cannot brake hard later.
            So it takes the foot off the gas earlier. The blue line of section 2 shows this.
            """)}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread section 2 and the last derivation.
            Then read PoRA chapter 3, section 3.4.2 and Problem 4. Section 8 of the closed-loop lesson runs the same cart.
            """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.vstack(
        [
            mo.md("## 4. Recall\n\nAnswer each question from memory, then open it. The recall deck repeats these questions on later days."),
            mo.accordion({q: mo.md(a) for q, a in recall_cards()}),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
