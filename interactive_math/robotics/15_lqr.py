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
def cart_setup():
    """The cart of sections 1 and 3: time step, start state, rollout lengths, settle band, section 3 weights."""
    return {
        "dt": 0.1,
        "x0": np.array([1.0, 0.0]),
        "n_plot": 100,
        "n_cost": 4000,
        "band": 0.02,
        "weights3": (1.0, 0.0, 1.0),
        "gain_span": 4.0,
    }


@app.function
def cart_model(dt):
    """A cart on a rail, sampled every dt seconds, with a constant push between samples.

    State x = (position s, speed v), input u = acceleration. Exact zero-order hold:
    s' = s + dt v + dt^2 u / 2,  v' = v + dt u.  Returns (A, B) of x' = A x + B u, PoRA (3.17).
    """
    A = np.array([[1.0, dt], [0.0, 1.0]])
    B = np.array([[0.5 * dt * dt], [dt]])
    return A, B


@app.function
def lqr_gain(A, B, R, P):
    """The LQR gain of PoRA (3.20) and (3.23): K = (R + B'PB)^-1 B'PA."""
    return np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)


@app.function
def riccati_step(A, B, Q, R, P):
    """The right side of the Riccati equation, PoRA (3.19) and (3.22).

    A'PA - A'PB (R + B'PB)^-1 B'PA + Q. One step adds one step of horizon to the price P.
    """
    new = A.T @ P @ A - A.T @ P @ B @ lqr_gain(A, B, R, P) + Q
    return 0.5 * (new + new.T)


@app.function
def solve_dare(A, B, Q, R, tol=1e-12, max_steps=20_000):
    """Repeat the Riccati step from P = 0 until P stops changing (the rule of PoRA Problem 2).

    Returns (P, K, steps). The limit P solves the discrete algebraic Riccati equation (3.22).
    """
    P = np.zeros((A.shape[0], A.shape[0]))
    for step in range(1, max_steps + 1):
        new = riccati_step(A, B, Q, R, P)
        if np.max(np.abs(new - P)) <= tol * max(1.0, float(np.max(np.abs(new)))):
            return new, lqr_gain(A, B, R, new), step
        P = new
    raise RuntimeError("The Riccati iteration did not converge. Is (A, B) stabilizable?")


@app.function
def rollout(A, B, K, x0, n):
    """The closed loop x_{t+1} = A x_t + B u_t with u_t = -K x_t for n steps. Returns (states, inputs)."""
    xs = np.zeros((n + 1, A.shape[0]))
    us = np.zeros((n, B.shape[1]))
    xs[0] = x0
    for t in range(n):
        us[t] = -K @ xs[t]
        xs[t + 1] = A @ xs[t] + B @ us[t]
    return xs, us


@app.function
def cost_parts(xs, us, Q, R):
    """The two sums of the cost J of PoRA (3.21): error part sum x'Qx and effort part sum u'Ru."""
    error = float(np.einsum("ti,ij,tj->", xs[:-1], Q, xs[:-1]))
    effort = float(np.einsum("ti,ij,tj->", us, R, us))
    return error, effort


@app.function
def settle_time(xs, dt, band):
    """The first time after which |position| stays within band times the start distance."""
    s = np.abs(xs[:, 0])
    outside = np.nonzero(s > band * s[0])[0]
    return 0.0 if outside.size == 0 else float((outside[-1] + 1) * dt)


@app.function
def cart_lqr(q1, q2, r, n=None):
    """LQR for the cart with Q = diag(q1, q2) and R = r.

    Returns a dict: price P, gain K, Riccati steps, cost J = x0'Px0, a rollout of n steps from x0
    (default: the long one of cart_setup), its error part, effort part and settle time.
    """
    cart = cart_setup()
    A, B = cart_model(cart["dt"])
    Q, R = np.diag([float(q1), float(q2)]), np.array([[float(r)]])
    P, K, steps = solve_dare(A, B, Q, R)
    xs, us = rollout(A, B, K, cart["x0"], cart["n_cost"] if n is None else n)
    error, effort = cost_parts(xs, us, Q, R)
    return {
        "P": P, "K": K, "steps": steps, "J": float(cart["x0"] @ P @ cart["x0"]), "xs": xs, "us": us,
        "error": error, "effort": effort, "settle": settle_time(xs, cart["dt"], cart["band"]),
    }


@app.function
def scalar_riccati(p, a, q, r):
    """The Riccati right side for x' = a x + u with the cost q x^2 + r u^2: f(p) = a^2 p - (a p)^2 / (r + p) + q."""
    return a * a * p - (a * p) ** 2 / (r + p) + q


@app.function
def scalar_lqr(a, q, r):
    """Closed form of the scalar Riccati equation p = f(p).

    Multiply by r + p: p^2 + (r (1 - a^2) - q) p - q r = 0. The roots multiply to -q r < 0,
    so exactly one root is positive. Gain k = a p / (r + p); closed-loop pole a - k = a r / (r + p).
    """
    c = r * (1.0 - a * a) - q
    root = math.sqrt(c * c + 4.0 * q * r)
    p = (root - c) / 2.0 if c <= 0.0 else 2.0 * q * r / (root + c)
    k = a * p / (r + p)
    return {"p": p, "k": k, "pole": a - k}


@app.function
def scalar_iterates(a, q, r, n):
    """p_0 = 0 and p_{j+1} = f(p_j): the price with j steps left. Returns n + 1 values."""
    ps = [0.0]
    for _ in range(n):
        ps.append(scalar_riccati(ps[-1], a, q, r))
    return np.array(ps)


@app.function
def stairs_to_the_fixed_point(a, q, r, tol=1e-6, max_steps=10_000):
    """Iterate p_{j+1} = f(p_j) from p_0 = 0 until |p_j - p*| <= tol p*.

    Returns (steps, gap shrink factor of the last step). Near p* the factor is the slope f'(p*).
    """
    p_star = scalar_lqr(a, q, r)["p"]
    p, gap = 0.0, p_star
    for step in range(1, max_steps + 1):
        p = scalar_riccati(p, a, q, r)
        new_gap = abs(p_star - p)
        if new_gap <= tol * p_star:
            return step, new_gap / gap
        gap = new_gap
    return max_steps, new_gap / gap


@app.function
def pole_curve(a, q, rs):
    """The closed-loop pole a r / (r + p*) for each price of effort r in rs."""
    return np.array([scalar_lqr(a, q, float(r))["pole"] for r in rs])


@app.function
def pole_limit(a):
    """The closed-loop pole when effort is very expensive: a stable a stays, an unstable a moves to its mirror 1/a."""
    return a if abs(a) < 1.0 else 1.0 / a


@app.function
def jury_edge(k1, dt):
    """Lower edge of the stable region of the sampled cart: the loop needs k2 > k1 dt / 2."""
    return k1 * dt / 2.0


@app.function
def jury_stable(k1, k2, dt):
    """Jury test for the sampled cart with u = -(k1, k2) x: stable if and only if k1 > 0 and k1 dt/2 < k2 < 2/dt.

    The closed loop A - BK has the trace 2 - k1 dt^2/2 - k2 dt and the determinant 1 - k2 dt + k1 dt^2/2.
    """
    return k1 > 0 and jury_edge(k1, dt) < k2 < 2.0 / dt


@app.function
def gain_cost(A, B, Q, R, K, x0):
    """Cost of the law u = -K x from x0: J(K) = x0' P_K x0.

    P_K solves the Lyapunov equation P_K = Q + K'RK + (A - BK)' P_K (A - BK).
    Returns (J, largest eigenvalue modulus of A - BK). J is inf if that modulus is 1 or more.
    """
    Acl = A - B @ K
    radius = float(np.max(np.abs(np.linalg.eigvals(Acl))))
    if radius >= 1.0:
        return math.inf, radius
    n = A.shape[0]
    M = Q + K.T @ R @ K
    P = np.linalg.solve(np.eye(n * n) - np.kron(Acl.T, Acl.T), M.reshape(-1)).reshape(n, n)
    return float(x0 @ P @ x0), radius


@app.function
def cost_landscape(A, B, Q, R, x0, k1s, k2s):
    """J(K) of gain_cost for every gain K = (k1, k2) of a grid, in one batch (one input, two states).

    Row i belongs to k2s[i], column j to k1s[j]. The entry is inf where A - BK is not stable.
    """
    n = A.shape[0]
    g1, g2 = np.meshgrid(np.asarray(k1s, float), np.asarray(k2s, float))
    Ks = np.stack([g1.ravel(), g2.ravel()], axis=1)[:, None, :]
    Acl = A[None] - np.einsum("ia,maj->mij", B, Ks)
    stable = np.max(np.abs(np.linalg.eigvals(Acl)), axis=1) < 1.0
    J = np.full(Ks.shape[0], np.inf)
    T = np.transpose(Acl[stable], (0, 2, 1))
    kron = np.einsum("mij,mkl->mikjl", T, T).reshape(-1, n * n, n * n)
    M = Q[None] + np.einsum("mai,ab,mbj->mij", Ks[stable], R, Ks[stable])
    P = np.linalg.solve(np.eye(n * n)[None] - kron, M.reshape(-1, n * n, 1)).reshape(-1, n, n)
    J[stable] = np.einsum("i,mij,j->m", x0, P, x0)
    return J.reshape(g1.shape)


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("What do Q and R price in the LQR cost J?",
         "Q prices the state error, R prices the effort. Only their ratio sets K. Scale both, and only J changes."),
        ("Write the discrete Riccati equation. What does x'Px mean?",
         "P = A'PA - A'PB (R + B'PB)^-1 B'PA + Q. x'Px is the lowest total cost from the state x."),
        ("How do you get the LQR law from P?",
         "K = (R + B'PB)^-1 B'PA, then u = -Kx. At run time it is one matrix product."),
        ("Why does the Riccati iteration from P = 0 converge, and how fast in 1D?",
         "Each step adds one step of horizon. Near p* each step shrinks the gap by the squared closed-loop pole."),
        ("x' = a x + u with a = 2, and effort is very expensive. Where does LQR put the pole?",
         "Near 1/a = 0.5, the mirror of the unstable pole. A loop that grows has an infinite cost."),
        ("How do you compute the cost of any gain K?",
         "Solve P_K = Q + K'RK + (A - BK)'P_K(A - BK), then J = x0'P_K x0. No gain beats the LQR gain."),
    ]


@app.function
def test_riccati_iteration_matches_the_eigenvector_solution():
    # Independent method: the stable eigenvectors [U1; U2] of the symplectic matrix give P = U2 U1^-1
    # (Pappas, Laub and Sandell, IEEE TAC 25(4), 1980). No Riccati step and no iteration.
    A, B = cart_model(0.1)
    for q1, q2, r in [(1.0, 0.0, 1.0), (10.0, 5.0, 0.05), (0.1, 5.0, 10.0)]:
        Q, R = np.diag([q1, q2]), np.array([[r]])
        P, K, _ = solve_dare(A, B, Q, R)
        G = B @ np.linalg.solve(R, B.T)
        Ait = np.linalg.inv(A).T
        w, V = np.linalg.eig(np.block([[A + G @ Ait @ Q, -G @ Ait], [-Ait @ Q, Ait]]))
        U = V[:, np.abs(w) < 1.0]
        P_eig = np.real(U[2:] @ np.linalg.inv(U[:2]))
        assert np.max(np.abs(P - P_eig)) < 1e-8 * np.max(np.abs(P_eig))
        assert np.max(np.abs(riccati_step(A, B, Q, R, P_eig) - P_eig)) < 1e-8 * np.max(np.abs(P_eig))


@app.function
def test_one_bellman_step_gives_the_riccati_right_side():
    # Brute force over u on a grid of step 1e-4: the best u is -K x and the best cost is x' f(P) x.
    A, B = cart_model(0.1)
    Q, R = np.diag([2.0, 0.3]), np.array([[0.5]])
    P = np.array([[3.0, 0.4], [0.4, 1.5]])
    K = lqr_gain(A, B, R, P)
    for x in (np.array([1.0, 0.0]), np.array([-0.4, 2.0])):
        u = np.linspace(-10.0, 10.0, 200_001)
        nxt = (A @ x)[:, None] + B @ u[None, :]
        c = x @ Q @ x + R[0, 0] * u**2 + np.einsum("it,ij,jt->t", nxt, P, nxt)
        assert abs(u[np.argmin(c)] - (-K @ x)[0]) < 2e-4
        assert abs(np.min(c) - x @ riccati_step(A, B, Q, R, P) @ x) < 1e-7


@app.function
def test_price_matches_the_simulated_cost():
    # x0'Px0 against the sum of x'Qx + u'Ru along 4,000 closed-loop steps; the tail is below 1e-30.
    A, B = cart_model(0.1)
    Q, R = np.diag([1.0, 0.5]), np.array([[0.2]])
    P, K, _ = solve_dare(A, B, Q, R)
    for x0 in (np.array([1.0, 0.0]), np.array([-0.3, 2.0])):
        xs, us = rollout(A, B, K, x0, 4000)
        error, effort = cost_parts(xs, us, Q, R)
        assert abs(error + effort - x0 @ P @ x0) < 1e-9 * (x0 @ P @ x0)
        assert abs(gain_cost(A, B, Q, R, K, x0)[0] - x0 @ P @ x0) < 1e-9 * (x0 @ P @ x0)
    other = np.array([[2.0, 1.0]])
    xs, us = rollout(A, B, other, np.array([1.0, 0.0]), 4000)
    assert abs(sum(cost_parts(xs, us, Q, R)) - gain_cost(A, B, Q, R, other, np.array([1.0, 0.0]))[0]) < 1e-9


@app.function
def test_no_gain_beats_lqr():
    # 400 random gains near K* (seed 0), a 60 x 60 grid, and a central finite difference at K*.
    # LQR is optimal for every gain, so no seed can make this test fail: false-failure probability 0.
    A, B = cart_model(0.1)
    Q, R, x0 = np.diag([1.0, 0.0]), np.array([[1.0]]), np.array([1.0, 0.0])
    P, K, _ = solve_dare(A, B, Q, R)
    best = gain_cost(A, B, Q, R, K, x0)[0]
    rng = np.random.default_rng(0)
    for delta in rng.normal(0.0, 0.3, size=(400, 1, 2)):
        assert gain_cost(A, B, Q, R, K + delta, x0)[0] >= best - 1e-9
    centers = (np.arange(60) + 0.5) * 4.0 / 60
    grid = cost_landscape(A, B, Q, R, x0, centers, centers[::-1])
    assert np.min(grid) >= best - 1e-9
    assert abs(grid[7, 50] - gain_cost(A, B, Q, R, np.array([[centers[50], centers[::-1][7]]]), x0)[0]) < 1e-9
    h = 1e-4
    for e in (np.array([[1.0, 0.0]]), np.array([[0.0, 1.0]])):
        slope = (gain_cost(A, B, Q, R, K + h * e, x0)[0] - gain_cost(A, B, Q, R, K - h * e, x0)[0]) / (2 * h)
        assert abs(slope) < 1e-5


@app.function
def test_cost_is_finite_exactly_inside_the_jury_region():
    # The Jury test (from the trace and the determinant) against the eigenvalues inside gain_cost.
    # The grid avoids the exact edges.
    for dt in (0.1, 0.05):
        A, B = cart_model(dt)
        Q, R, x0 = np.diag([1.0, 0.0]), np.array([[1.0]]), np.array([1.0, 0.0])
        for k1 in np.linspace(-0.47, 4.03, 19):
            for k2 in np.linspace(-0.51, 2.3 / dt, 23):
                finite = math.isfinite(gain_cost(A, B, Q, R, np.array([[k1, k2]]), x0)[0])
                assert finite == jury_stable(k1, k2, dt)


@app.function
def test_scalar_closed_form_is_the_limit_of_the_iteration():
    for a, q, r in [(1.2, 1.0, 1.0), (1.5, 0.05, 20.0), (0.5, 2.0, 0.3), (2.0, 1.0, 0.05), (0.1, 5.0, 0.05)]:
        exact = scalar_lqr(a, q, r)
        assert abs(scalar_iterates(a, q, r, 3000)[-1] - exact["p"]) < 1e-9 * exact["p"]
        assert abs(scalar_riccati(exact["p"], a, q, r) - exact["p"]) < 1e-9 * exact["p"]
        P, K, _ = solve_dare(np.array([[a]]), np.array([[1.0]]), np.array([[q]]), np.array([[r]]))
        assert abs(P[0, 0] - exact["p"]) < 1e-8 * exact["p"] and abs(K[0, 0] - exact["k"]) < 1e-8
        # The pole is stable: p (1 - pole^2) = q + r k^2 > 0.
        assert abs(exact["pole"]) < 1.0
        assert abs(exact["p"] * (1 - exact["pole"] ** 2) - (q + r * exact["k"] ** 2)) < 1e-9 * exact["p"]


@app.function
def test_the_slope_at_the_fixed_point_is_the_squared_pole():
    # Central finite difference of f at p*, and the measured gap factor of the stairs.
    for a, q, r in [(1.2, 1.0, 1.0), (1.5, 0.05, 20.0), (0.7, 0.3, 2.0)]:
        exact = scalar_lqr(a, q, r)
        h = 1e-6 * exact["p"]
        slope = (scalar_riccati(exact["p"] + h, a, q, r) - scalar_riccati(exact["p"] - h, a, q, r)) / (2 * h)
        assert abs(slope - exact["pole"] ** 2) < 1e-6
        assert abs(stairs_to_the_fixed_point(a, q, r)[1] - exact["pole"] ** 2) < 1e-3


@app.function
def test_expensive_control_mirrors_the_unstable_pole():
    # r -> infinity: an unstable a > 1 moves to 1/a, a stable a < 1 keeps a. r -> 0: the pole goes to 0.
    for a in (1.5, 2.0, 3.0):
        assert abs(scalar_lqr(a, 1.0, 1e8)["pole"] - 1.0 / a) < 1e-6
    for a in (0.3, 0.8):
        assert abs(scalar_lqr(a, 1.0, 1e8)["pole"] - a) < 1e-6
    for a in (0.1, 0.55, 0.95, 1.05, 1.5, 2.0):
        assert abs(scalar_lqr(a, 0.05, 1e9)["pole"] - pole_limit(a)) < 1e-4
    assert abs(scalar_lqr(1.5, 1.0, 1e-8)["pole"]) < 1e-6
    assert np.all(np.diff(pole_curve(1.5, 1.0, np.geomspace(0.01, 100.0, 50))) > 0)


@app.function
def test_with_a_equal_to_1_the_price_is_the_kalman_variance():
    # Duality with notebook 06: iterate the Kalman variance (predict adds q, update with noise r).
    for q, r in [(0.5, 2.0), (0.01, 5.0), (3.0, 0.1)]:
        var = 10.0
        for _ in range(5000):
            var = var + q
            var = var * r / (var + r)
        p_bar = var + q
        assert abs(scalar_lqr(1.0, q, r)["p"] - p_bar) < 1e-9 * p_bar


@app.function
def test_repository_and_obc_gains():
    # fundamentals/closed_loop/README.md section 13 and third_party/_digests/obc.md section 6:
    # Problem 4 (Q = I, R = 10), OBC Exercises 4.5 and 4.4, cross-checked there against control.dlqr.
    double = (np.array([[1.0, 1.0], [0.0, 1.0]]), np.array([[0.0], [1.0]]))
    unstable = (np.array([[1.0, 0.1], [0.0, 2.0]]), np.array([[0.0], [0.5]]))
    for (A, B), Q, r, want in [
        (double, np.eye(2), 10.0, [0.2054, 0.7835]),
        (double, np.diag([1.0, 0.0]), 1.0, [0.4805, 1.2496]),
        (unstable, np.diag([1.0, 0.0]), 1.0, [0.4880, 3.0961]),
    ]:
        K = solve_dare(A, B, Q, np.array([[r]]))[1]
        assert np.max(np.abs(K.ravel() - np.array(want))) < 6e-5
    # OBC Exercise 4.4(c): horizon 3, terminal cost y^2. P_3 = Q_f, two steps back give P_1, K_0 uses P_1.
    A, B = unstable
    Q, R = np.diag([1.0, 0.0]), np.array([[1.0]])
    P = riccati_step(A, B, Q, R, riccati_step(A, B, Q, R, Q))
    assert np.max(np.abs(lqr_gain(A, B, R, P).ravel() - np.array([0.1948, 0.1168]))) < 6e-5


@app.function
def test_small_steps_give_the_continuous_gain_of_obc_example_3_4():
    # OBC Example 3.4, p.3-14: x'' = u, Q = diag(q^2, 0), R = 1 gives K = [q, sqrt(2 q)] in continuous time.
    # The sampled cart approaches it as dt -> 0, about ten times closer for a ten times smaller step.
    q, gaps = 1.0, []
    for dt in (0.1, 0.01):
        A, B = cart_model(dt)
        K = solve_dare(A, B, np.diag([q * q, 0.0]), np.array([[1.0]]))[1]
        gaps.append(np.max(np.abs(K.ravel() - np.array([q, math.sqrt(2.0 * q)]))))
    assert gaps[1] < 0.01 and 5.0 < gaps[0] / gaps[1] < 20.0


@app.cell
def _():
    import marimo as mo
    from wigglystuff import ObservablePlot, TangleLatex

    # Role palette of interactive_math/curriculum.json: one color for each role, in every notebook.
    WEIGHT = {"light": "#a23b78", "dark": "#f08bc2"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    return MODEL, ObservablePlot, TangleLatex, WEIGHT, mo


@app.cell(hide_code=True)
def _(mo):
    _cart = cart_setup()
    mo.md(rf"""
    # LQR: cost weights, the Riccati equation and the closed loop

    A robot cart on a rail must stop at its target. A hard push arrives fast but costs energy.
    The linear quadratic regulator (LQR) writes both wishes as one cost and finds the best feedback gain.
    This notebook lets you move every number of that trade.

    | Where this idea lives in the repository | File |
    |---|---|
    | LQR lesson 3, PoRA section 3.2 | [`fundamentals/closed_loop/README.md`](../../fundamentals/closed_loop/README.md) |
    | The Riccati step and the LQR solvers | [`fundamentals/closed_loop/lqr.py`](../../fundamentals/closed_loop/lqr.py) |
    | OBC chapter 3, cross-checks with python-control | [`third_party/_digests/obc.md`](../../third_party/_digests/obc.md) |

    Notation: the state $x_t = (s_t, v_t)$ holds the position $s_t$ and the speed $v_t$.
    The input $u_t$ is the push, an acceleration. The model is $x_{{t+1}} = A x_t + B u_t$, PoRA (3.17).
    The time step is $\Delta t = {_cart["dt"]}$ s. The cart starts {_cart["x0"][0]:.0f} m from the target, at rest.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. The cost: a price for error, a price for effort

    LQR does not ask you for a gain. It asks what you care about.
    At each step the error $x_t^\top Q x_t$ costs, and the push $u_t^\top R\, u_t$ costs.
    The cost $J$ adds both over all future steps, PoRA (3.21). LQR finds the inputs with the lowest $J$.
    They turn out to be a fixed gain times the state: $u_t = -K x_t$.

    Drag the colored numbers sideways. Click a number to type a value.
    """)
    return


@app.cell(hide_code=True)
def _(TangleLatex, WEIGHT, mo):
    cost = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"J = \sum_{t=0}^{\infty} \Big( x_t^\top \begin{pmatrix} \note{nq1}{\tangle{q1}} & 0 \\"
                r" 0 & \note{nq2}{\tangle{q2}} \end{pmatrix} x_t + \note{nr}{\tangle{r}}\, u_t^2 \Big)"
            ),
            parameters={
                "q1": {"value": 1.0, "min_value": 0.1, "max_value": 10, "step": 0.1, "digits": 1, "color": WEIGHT},
                "q2": {"value": 0.0, "min_value": 0.0, "max_value": 5, "step": 0.1, "digits": 1, "color": WEIGHT},
                "r": {"value": 1.0, "min_value": 0.05, "max_value": 10, "step": 0.05, "digits": 2, "color": WEIGHT},
            },
            notes={
                "nq1": {"text": "price of distance to the target", "side": "top"},
                "nq2": {"text": "price of speed", "side": "bottom"},
                "nr": {"text": "price of each push", "side": "top"},
            },
            theme="light",
        )
    )
    return (cost,)


@app.cell(hide_code=True)
def _(ObservablePlot, cost, mo):
    _cart = cart_setup()
    _v, _v0 = cost.values, cost.committed_values
    _n, _dt = _cart["n_plot"], _cart["dt"]
    design = cart_lqr(_v["q1"], _v["q2"], _v["r"])
    _old = cart_lqr(_v0["q1"], _v0["q2"], _v0["r"], n=_n)

    def _rows(run, key):
        _values = run["xs"][: _n + 1, 0] if key == "s" else run["us"][:_n, 0]
        return [{"t": round(i * _dt, 2), key: float(x)} for i, x in enumerate(_values)]

    position_plot = ObservablePlot(
        """
        Plot.plot({
            y: { grid: true, label: "position s (m)" },
            x: { label: "time (s)" },
            marks: [
                Plot.ruleY([0]),
                Plot.line(before, { x: "t", y: "s", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(rows, { x: "t", y: "s", stroke: "#246bce", strokeWidth: 2 }),
            ],
        })
        """,
        variables={"rows": _rows(design, "s"), "before": _rows(_old, "s")},
        width=460,
        height=270,
    )
    push_plot = ObservablePlot(
        """
        Plot.plot({
            y: { grid: true, label: "push u (m/s²)" },
            x: { label: "time (s)" },
            marks: [
                Plot.ruleY([0]),
                Plot.line(before, { x: "t", y: "u", stroke: "#888888", strokeDasharray: "4,4", curve: "step-after" }),
                Plot.line(rows, { x: "t", y: "u", stroke: "#444444", strokeWidth: 2, curve: "step-after" }),
            ],
        })
        """,
        variables={"rows": _rows(design, "u"), "before": _rows(_old, "u")},
        width=460,
        height=270,
    )
    _k, _p = design["K"].ravel(), design["P"]
    mo.vstack(
        [
            cost,
            mo.hstack([position_plot, push_plot], justify="start", gap=1),
            mo.md(
                rf"""
                Left: the position $s_t$ (blue). Right: the push $u_t$ (dark gray). While you drag, dashed gray lines keep the old motion.
                The Riccati iteration from $P = 0$ settles after {design["steps"]} steps. It gives the price matrix and the gain:

                $$P = \begin{{pmatrix}} {_p[0, 0]:.3f} & {_p[0, 1]:.3f} \\ {_p[1, 0]:.3f} & {_p[1, 1]:.3f} \end{{pmatrix}}, \qquad K = [{_k[0]:.3f},\ {_k[1]:.3f}].$$

                The first push is $u_0 = -K x_0 = {design["us"][0, 0]:.2f}$.
                The cart stays within {100 * _cart["band"]:.0f} % of its start distance after {design["settle"]:.1f} s.
                """
            ),
        ],
        gap=0.6,
    )
    return (design,)


@app.cell(hide_code=True)
def _(cost, design, mo):
    _v = cost.values
    _twice = cart_lqr(2 * _v["q1"], 2 * _v["q2"], 2 * _v["r"], n=1)
    mo.md(rf"""
    **Analogy.** You carry a full cup of coffee to your desk. You want to arrive soon, but each hard step spills coffee.
    $Q$ says how much you hate waiting. $R$ says how much you hate spills.

    **Do.** Predict first, then drag to check:

    1. Double $q_1$ and double $r$. Does the motion change?
    2. Drag $r$ down to 0.05. How big is the first push? When does the cart arrive?
    3. Raise $q_2$ from 0. Does the cart arrive sooner or later? Does it overshoot?

    **Observe.** The error part is $\sum x_t^\top Q x_t = {design["error"]:.3f}$ and the effort part is $\sum r\,u_t^2 = {design["effort"]:.3f}$.
    Their sum, ${design["error"] + design["effort"]:.3f}$, equals $x_0^\top P x_0 = {design["J"]:.3f}$.
    The price matrix $P$ knows the total cost before the cart moves.
    Double all three weights, and the gain stays $K = [{_twice["K"][0, 0]:.3f},\ {_twice["K"][0, 1]:.3f}]$.
    Only the cost doubles, to $J = {_twice["J"]:.3f}$.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. The Riccati equation: the price of the future

    Suppose the best cost from the state $x$ is a price $x^\top P x$.
    One step of dynamic programming adds today's cost to the price of tomorrow and picks the best push.
    The result is again a quadratic price, and its matrix is the right side of the Riccati equation:

    $$P = A^\top P A - A^\top P B\,(R + B^\top P B)^{-1} B^\top P A + Q.$$

    Start with $P = 0$ and repeat. Each step adds one step of horizon, PoRA (3.19).
    The limit solves the equation, PoRA (3.22). Here the state is one number: $x_{t+1} = a\,x_t + u_t$.
    Then $P$ is one number $p$, and the price of the state $x$ is $p\,x^2$.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, WEIGHT, mo):
    riccati = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"p = \note{na}{\tangle{a}}^2\, p - \frac{(\tangle{a}\, p)^2}{\note{nr}{\tangle{r}} + p}"
                r" + \note{nq}{\tangle{q}}"
            ),
            parameters={
                "a": {"value": 1.2, "min_value": 0.1, "max_value": 2.0, "step": 0.05, "digits": 2, "color": MODEL},
                "r": {"value": 1.0, "min_value": 0.05, "max_value": 20, "step": 0.05, "digits": 2, "color": WEIGHT},
                "q": {"value": 1.0, "min_value": 0.05, "max_value": 5, "step": 0.05, "digits": 2, "color": WEIGHT},
            },
            notes={
                "na": {"text": "growth per step without a push", "side": "top"},
                "nr": {"text": "price of each push", "side": "bottom"},
                "nq": {"text": "price of the error", "side": "top"},
            },
            theme="light",
        )
    )
    return (riccati,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, riccati):
    _v, _v0 = riccati.values, riccati.committed_values
    price = scalar_lqr(_v["a"], _v["q"], _v["r"])
    _old = scalar_lqr(_v0["a"], _v0["q"], _v0["r"])
    _ps = np.linspace(0.0, 1.3 * max(price["p"], _old["p"]), 161)
    _iters = scalar_iterates(_v["a"], _v["q"], _v["r"], 40)
    _stairs = [{"x": 0.0, "y": 0.0}]
    for _lo, _hi in zip(_iters[:-1], _iters[1:]):
        _stairs += [{"x": float(_lo), "y": float(_hi)}, {"x": float(_hi), "y": float(_hi)}]
    stairs_plot = ObservablePlot(
        """
        Plot.plot({
            x: { label: "price with j steps left", domain: [0, top] },
            y: { label: "price with j + 1 steps left", domain: [0, top], grid: true },
            marks: [
                Plot.line([{ p: 0 }, { p: top }], { x: "p", y: "p", stroke: "#aaaaaa" }),
                Plot.line(before, { x: "p", y: "f", stroke: "#888888", strokeDasharray: "4,4", clip: true }),
                Plot.line(stairs, { x: "x", y: "y", stroke: "#246bce", strokeOpacity: 0.6 }),
                Plot.line(curve, { x: "p", y: "f", stroke: "#246bce", strokeWidth: 2, clip: true }),
                Plot.dot([fixed], { x: "p", y: "p", fill: "#222222", r: 4.5 }),
            ],
        })
        """,
        variables={
            "top": float(_ps[-1]),
            "curve": [{"p": float(p), "f": float(f)} for p, f in zip(_ps, scalar_riccati(_ps, _v["a"], _v["q"], _v["r"]))],
            "before": [{"p": float(p), "f": float(f)} for p, f in zip(_ps, scalar_riccati(_ps, _v0["a"], _v0["q"], _v0["r"]))],
            "stairs": _stairs,
            "fixed": {"p": price["p"]},
        },
        width=430,
        height=300,
    )
    _rs = np.geomspace(0.01, 100.0, 121)
    pole_plot = ObservablePlot(
        """
        Plot.plot({
            x: { type: "log", label: "price of each push r", domain: [0.01, 100], ticks: [0.01, 0.1, 1, 10, 100], tickFormat: "~g" },
            y: { label: "closed-loop pole a − k", domain: [0, 1], grid: true },
            marks: [
                Plot.ruleY([limit], { stroke: "#888888", strokeDasharray: "4,3" }),
                Plot.text([limit], { x: 0.012, y: (d) => d, text: () => "limit for large r", textAnchor: "start", dy: -9,
                                     fill: "#444444", fontSize: 12 }),
                Plot.line(before, { x: "r", y: "pole", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(curve, { x: "r", y: "pole", stroke: "#6f5cbd", strokeWidth: 2 }),
                Plot.dot([now], { x: "r", y: "pole", fill: "#a23b78", r: 5.5 }),
            ],
        })
        """,
        variables={
            "curve": [{"r": float(r), "pole": float(z)} for r, z in zip(_rs, pole_curve(_v["a"], _v["q"], _rs))],
            "before": [{"r": float(r), "pole": float(z)} for r, z in zip(_rs, pole_curve(_v0["a"], _v0["q"], _rs))],
            "now": {"r": _v["r"], "pole": price["pole"]},
            "limit": pole_limit(_v["a"]),
        },
        width=430,
        height=300,
    )
    mo.vstack(
        [
            riccati,
            mo.hstack([stairs_plot, pole_plot], justify="start", gap=1),
            mo.md(
                rf"""
                Left: the right side $f(p)$ (blue) meets the diagonal $f(p) = p$ (gray) at $p^* = {price["p"]:.4f}$ (black dot).
                The blue stairs start at $p = 0$. Each stair adds one step of horizon.
                Right: the closed-loop pole $a - k$ for each price of effort $r$ (purple). The magenta dot marks your $r$.
                The dashed line is the limit for large $r$: ${pole_limit(_v["a"]):.3f}$. While you drag, dashed gray curves keep the old ones.
                """
            ),
        ],
        gap=0.6,
    )
    return (price,)


@app.cell(hide_code=True)
def _(mo, price, riccati):
    _v = riccati.values
    _steps, _factor = stairs_to_the_fixed_point(_v["a"], _v["q"], _v["r"])
    mo.md(rf"""
    **Analogy.** A chess player looks one move ahead, then two, then three.
    At some depth, a deeper look changes nothing. The Riccati stairs do the same with the price $p$.

    **Do.** Predict first, then drag to check:

    1. Set $a$ to 1.5: alone, the state grows by half at each step. Does $p^*$ stay finite?
    2. Keep $a = 1.5$ and drag $r$ up to 20. Where does the pole go? Compare it with $1/a$.
    3. Drag $r$ down to 0.05. What happens to the gain $k$ and to the pole?

    **Observe.** Now $p^* = {price["p"]:.4f}$, the gain is $k = a\,p^*/(r + p^*) = {price["k"]:.4f}$, and the pole is $a - k = {price["pole"]:.4f}$.
    Without a push the state would grow by the factor $a = {_v["a"]:.2f}$ at each step.
    The stairs reach $p^*$ to six digits after {_steps} steps.
    Near $p^*$ each stair shrinks the gap by the factor ${_factor:.4f}$. That is $(a - k)^2 = {price["pole"] ** 2:.4f}$.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    _cart = cart_setup()
    _q1, _q2, _r = _cart["weights3"]
    mo.md(rf"""
    ## 3. The closed loop: try to beat $u = -Kx$

    The price gives the gain: $K = (R + B^\top P B)^{{-1}} B^\top P A$, PoRA (3.23).
    The law $u_t = -K x_t$ closes the loop: $x_{{t+1}} = (A - BK)\,x_t$.
    Any other gain has a cost too. Its price $P_K$ solves the Lyapunov equation
    $P_K = Q + K^\top R K + (A - BK)^\top P_K (A - BK)$.
    Try to beat LQR by hand. This section keeps the weights $q_1 = {_q1:g}$, $q_2 = {_q2:g}$, $r = {_r:g}$.
    """)
    return


@app.cell(hide_code=True)
def _():
    _cart = cart_setup()
    _A, _B = cart_model(_cart["dt"])
    _q1, _q2, _r = _cart["weights3"]
    game = cart_lqr(_q1, _q2, _r)
    _cells, _span = 60, _cart["gain_span"]
    _centers = (np.arange(_cells) + 0.5) * _span / _cells
    _grid = cost_landscape(_A, _B, np.diag([_q1, _q2]), np.array([[_r]]), _cart["x0"], _centers, _centers[::-1])
    _ratio = np.where(np.isfinite(_grid), _grid / game["J"], 1000.0)
    landscape = {"n": _cells, "span": _span, "v": [round(float(x), 4) for x in _ratio.ravel()]}
    return game, landscape


@app.cell(hide_code=True)
def _(TangleLatex, WEIGHT, mo):
    _span = cart_setup()["gain_span"]
    gain = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"u_t &= -\begin{pmatrix} \note{nk1}{\tangle{k1}} & \note{nk2}{\tangle{k2}} \end{pmatrix} x_t \\"
                r"x_{t+1} &= (A - BK)\, x_t"
                r"\end{aligned}"
            ),
            parameters={
                "k1": {"value": 2.0, "min_value": 0.05, "max_value": _span, "step": 0.05, "digits": 2, "color": WEIGHT},
                "k2": {"value": 1.0, "min_value": 0.0, "max_value": _span, "step": 0.05, "digits": 2, "color": WEIGHT},
            },
            notes={
                "nk1": {"text": "push per meter of distance", "side": "top"},
                "nk2": {"text": "push per meter per second of speed", "side": "top"},
            },
            theme="light",
        )
    )
    return (gain,)


@app.cell(hide_code=True)
def _(ObservablePlot, game, gain, landscape, mo):
    _cart = cart_setup()
    _A, _B = cart_model(_cart["dt"])
    _q1, _q2, _r = _cart["weights3"]
    _v, _v0 = gain.values, gain.committed_values
    _K = np.array([[_v["k1"], _v["k2"]]])
    _J, _radius = gain_cost(_A, _B, np.diag([_q1, _q2]), np.array([[_r]]), _K, _cart["x0"])
    trial = {"J": _J, "radius": _radius}
    _n, _dt = _cart["n_plot"], _cart["dt"]

    def _path(K):
        return [{"t": round(i * _dt, 2), "s": float(s)} for i, s in enumerate(rollout(_A, _B, K, _cart["x0"], _n)[0][:, 0])]

    _best = game["K"].ravel()
    bowl_plot = ObservablePlot(
        """
        Plot.plot({
            x: { domain: [0, span], label: "k1: push per meter" },
            y: { domain: [0, span], label: "k2: push per m/s" },
            color: { type: "log", domain: [1, 10], range: ["#ffffff", "#5f5f5f"], clamp: true, legend: true,
                     label: "cost of K / cost of LQR", width: 320, marginLeft: 14, ticks: [1, 2, 5, 10], tickFormat: "d" },
            marks: [
                Plot.raster(v, { width: n, height: n, x1: 0, y1: span, x2: span, y2: 0, imageRendering: "auto" }),
                Plot.contour(v, { width: n, height: n, x1: 0, y1: span, x2: span, y2: 0,
                                  thresholds: [1.1, 1.5, 2, 4], stroke: "#999999", fill: "none", strokeWidth: 0.8 }),
                Plot.areaY(wedge, { x: "k1", y1: 0, y2: "k2", fill: "#222222" }),
                Plot.text([wedge[1]], { x: "k1", y: "k2", text: () => "unstable", textAnchor: "end",
                                        dx: -6, dy: -9, fontSize: 12, fontWeight: "bold", fill: "white" }),
                Plot.dot([before], { x: "k1", y: "k2", stroke: "#888888", r: 6, strokeWidth: 1.5 }),
                Plot.dot([best], { x: "k1", y: "k2", symbol: "times", stroke: "#222222", r: 7, strokeWidth: 2.5 }),
                Plot.dot([now], { x: "k1", y: "k2", fill: "#a23b78", stroke: "white", r: 6 }),
            ],
        })
        """,
        variables={
            "v": landscape["v"],
            "n": landscape["n"],
            "span": landscape["span"],
            "wedge": [{"k1": 0.0, "k2": 0.0}, {"k1": landscape["span"], "k2": jury_edge(landscape["span"], _cart["dt"])}],
            "best": {"k1": float(_best[0]), "k2": float(_best[1])},
            "now": {"k1": _v["k1"], "k2": _v["k2"]},
            "before": {"k1": _v0["k1"], "k2": _v0["k2"]},
        },
        width=400,
        height=380,
    )
    track_plot = ObservablePlot(
        """
        Plot.plot({
            y: { domain: [-1.5, 1.5], grid: true, label: "position s (m)" },
            x: { label: "time (s)" },
            marks: [
                Plot.ruleY([0]),
                Plot.line(before, { x: "t", y: "s", stroke: "#888888", strokeDasharray: "4,4", clip: true }),
                Plot.line(best, { x: "t", y: "s", stroke: "#444444", strokeWidth: 2 }),
                Plot.line(mine, { x: "t", y: "s", stroke: "#246bce", strokeWidth: 2, clip: true }),
            ],
        })
        """,
        variables={
            "mine": _path(_K),
            "before": _path(np.array([[_v0["k1"], _v0["k2"]]])),
            "best": _path(game["K"]),
        },
        width=480,
        height=330,
    )
    mo.vstack(
        [
            gain,
            mo.hstack([bowl_plot, track_plot], justify="start", gap=1),
            mo.md(
                rf"""
                Left: the cost of each gain divided by the LQR cost. Darker is worse.
                In the black wedge below the line $k_2 = k_1 \Delta t / 2$ the loop is unstable.
                The black cross marks the LQR gain $K^* = [{_best[0]:.3f},\ {_best[1]:.3f}]$. The magenta dot marks your gain.
                Right: the position with your gain (blue) and with $K^*$ (dark gray).
                While you drag, a gray ring keeps the old gain and a dashed gray line its motion.
                """
            ),
        ],
        gap=0.6,
    )
    return (trial,)


@app.cell(hide_code=True)
def _(game, mo, trial):
    if math.isfinite(trial["J"]):
        _verdict = (
            rf"Your gain costs $J(K) = {trial['J']:.3f}$. That is {100 * (trial['J'] / game['J'] - 1):.1f} % above"
            rf" $J(K^*) = {game['J']:.3f}$. The eigenvalues of $A - BK$ have the largest modulus {trial['radius']:.4f}."
        )
    else:
        _verdict = (
            rf"Your gain makes the loop unstable. The eigenvalues of $A - BK$ have the largest modulus {trial['radius']:.4f}."
            r" The error grows, and the cost is infinite."
        )
    mo.md(rf"""
    **Analogy.** You set a shower tap. Turn it hard, and the water swings between hot and cold. Turn it softly, and you wait.
    The gray bowl shows every way to turn the tap. LQR sits at its bottom.

    **Do.** Predict first, then drag to check:

    1. Can any dot beat the cross? Drag $k_1$ and $k_2$ and watch the cost.
    2. Set $k_2$ to 0. What does the cart do?
    3. Drag $k_1$ up to 4. Is a harder push always better?

    **Observe.** {_verdict}
    Below 1 the error dies out. Above 1 it grows.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: the Riccati equation is one step of dynamic programming": mo.md(r"""
            Suppose the cost after this step is the price $x^\top P x$. The cost of the input $u$ from the state $x$ is

            $$c(u) = x^\top Q x + u^\top R u + (Ax + Bu)^\top P\,(Ax + Bu).$$

            It is a bowl in $u$. Set its slope to zero: $2Ru + 2B^\top P (Ax + Bu) = 0$. Thus

            $$u = -(R + B^\top P B)^{-1} B^\top P A\, x = -Kx.$$

            Put this $u$ back into $c(u)$. Every term is quadratic in $x$, and the matrix is the right side of the Riccati equation.
            The test `test_one_bellman_step_gives_the_riccati_right_side` finds the best $u$ by brute force.
            The test `test_riccati_iteration_matches_the_eigenvector_solution` solves the equation by a second method.
            """),
            "Derivation: the scalar price, its slope and the mirror pole": mo.md(r"""
            With $A = a$ and $B = 1$ the equation reads

            $$p = a^2 p - \frac{(ap)^2}{r + p} + q = q + \frac{a^2 r\,p}{r + p}.$$

            Multiply by $r + p$:

            $$p^2 + \big(r(1 - a^2) - q\big)\,p - q\,r = 0.$$

            The two roots multiply to $-q\,r < 0$, so exactly one root is positive. The gain and the pole are

            $$k = \frac{a\,p}{r + p}, \qquad a - k = \frac{a\,r}{r + p}.$$

            The price obeys $p\,(1 - (a - k)^2) = q + r\,k^2 > 0$. So the pole always lies inside the unit circle.
            The slope of the right side is $f'(p) = a^2 r^2 / (r + p)^2$, which equals $(a - k)^2$ at $p^*$.
            That slope sets the speed of the stairs.
            For large $r$ and $a > 1$, the price grows like $p \approx r\,(a^2 - 1)$, so the pole tends to $1/a$.
            For $a = 1$ the equation is $p^2 - q\,p - q\,r = 0$: the steady Kalman variance of [notebook 06](06_kalman_1d.py).
            Control and estimation share one equation.
            Tests: `test_scalar_closed_form_is_the_limit_of_the_iteration`, `test_the_slope_at_the_fixed_point_is_the_squared_pole`,
            `test_expensive_control_mirrors_the_unstable_pole` and `test_with_a_equal_to_1_the_price_is_the_kalman_variance`.
            """),
            "Derivation: the cost of any gain, and the stability edge": mo.md(r"""
            With $u = -Kx$ the state follows $x_t = (A - BK)^t x_0$. Each step costs $x_t^\top (Q + K^\top R K)\, x_t$.
            The sum is $x_0^\top P_K x_0$, where $P_K = Q + K^\top R K + (A - BK)^\top P_K (A - BK)$.
            The sum is finite only if every eigenvalue of $A - BK$ lies inside the unit circle.
            For the LQR gain, $P_K$ equals the Riccati solution $P$.
            Every other gain costs more, because LQR is the best of all input sequences, not only of linear laws.

            For the sampled cart, $A - BK$ has the trace $2 - k_1 \Delta t^2/2 - k_2 \Delta t$ and the determinant $1 - k_2 \Delta t + k_1 \Delta t^2/2$.
            The Jury test of $z^2 - \text{trace}\, z + \text{det}$ gives the stable region: $k_1 > 0$ and $k_1 \Delta t/2 < k_2 < 2/\Delta t$.
            Tests: `test_price_matches_the_simulated_cost`, `test_no_gain_beats_lqr` and `test_cost_is_finite_exactly_inside_the_jury_region`.
            The gains of the repository lesson and of OBC come out again in `test_repository_and_obc_gains`.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.vstack(
        [
            mo.md(r"""
            ## 4. Teach back

            **Teach back.** A friend says: "Choose a big gain, then the robot is fast."
            Answer the friend with the cost $J$ and the price $P$. Answer aloud before you open the answer.
            """),
            mo.accordion(
                {
                    "Answer": mo.md(r"""
                    A big gain pushes hard, so the effort part $\sum u^\top R u$ grows.
                    A small gain lets the error part $\sum x^\top Q x$ grow. LQR finds the gain with the lowest sum.
                    The Riccati equation gives the price $P$ of the future.
                    The gain $K = (R + B^\top P B)^{-1} B^\top P A$ weighs today's push against that price.
                    In section 3, no dot beats the cross. A gain that is too big even makes the sampled loop unstable.
                    """)
                }
            ),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread section 1 and the first derivation.
            Then read lesson 3 of [`fundamentals/closed_loop/README.md`](../../fundamentals/closed_loop/README.md), PoRA equations (3.17) to (3.23).
            For a second view, read section 6 of the [OBC digest](../../third_party/_digests/obc.md): OBC chapter 3, Theorem 3.2 and Example 3.4.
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
