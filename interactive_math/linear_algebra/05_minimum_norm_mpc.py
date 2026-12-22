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
def min_norm(A, b):
    """The minimum-norm solution of A x = b for a wide A with independent rows, through the QR of A^T.

    A^T = Q R gives A = R^T Q^T, so x = Q (R^T)^-1 b: one forward substitution, no A A^T.
    """
    Q, R = np.linalg.qr(np.asarray(A, dtype=float).T)
    return Q @ np.linalg.solve(R.T, np.asarray(b, dtype=float))


@app.function
def min_norm_normal(A, b):
    """The same solution through the normal form x = A^T (A A^T)^-1 b. Squares the condition number."""
    A = np.asarray(A, dtype=float)
    return A.T @ np.linalg.solve(A @ A.T, np.asarray(b, dtype=float))


@app.function
def two_motor_split(k1, k2, tau, t):
    """Currents (u1, u2) with k1 u1 + k2 u2 = tau: the minimum-norm split plus t along the null direction.

    Returns (u, u_star, n) with the unit null vector n = (-k2, k1)/|k|.
    """
    k = np.array([k1, k2], dtype=float)
    u_star = k * tau / (k @ k)
    n = np.array([-k2, k1]) / np.linalg.norm(k)
    return u_star + t * n, u_star, n


@app.function
def cart_model(dt):
    """Exact discrete model of a cart on a rail (double integrator): x = (position, velocity), input = acceleration."""
    return np.array([[1.0, dt], [0.0, 1.0]]), np.array([0.5 * dt * dt, dt])


@app.function
def reach_matrix(A, B, N):
    """M = [A^(N-1) B, ..., A B, B] and A^N: x_N = A^N x_0 + M u for the input sequence u = (u_0, ..., u_(N-1))."""
    cols, Ak = [], np.eye(len(A))
    for _ in range(N):
        cols.append(Ak @ B)
        Ak = A @ Ak
    return np.column_stack(cols[::-1]), Ak


@app.function
def steer_cart(d, N, dt=0.1):
    """Minimum-energy inputs that move the cart from rest at 0 to rest at d in N steps. Returns (u, M, b)."""
    A, B = cart_model(dt)
    M, AN = reach_matrix(A, B, N)
    b = np.array([d, 0.0]) - AN @ np.zeros(2)
    return min_norm(M, b), M, b


@app.function
def null_shape(M):
    """A fixed input shape (one sine period) with its row-space part removed, scaled to unit length: M n = 0."""
    N = M.shape[1]
    s = np.sin(2.0 * math.pi * (np.arange(N) + 0.5) / N)
    n = s - min_norm(M, M @ s)
    return n / np.linalg.norm(n)


@app.function
def cart_states(u, dt=0.1):
    """The cart states x_0 ... x_N from rest at 0 under the inputs u."""
    A, B = cart_model(dt)
    xs = [np.zeros(2)]
    for uk in u:
        xs.append(A @ xs[-1] + B * uk)
    return np.array(xs)


@app.function
def pole_params():
    """Our balancing robot: cart mass (kg), pendulum mass (kg) at length (m), gravity (m/s^2), control step (s)."""
    return {"M": 1.0, "m": 0.3, "l": 0.5, "g": 9.81, "dt": 0.02}


@app.function
def pole_rhs(s, u):
    """Nonlinear cart-pole: s = (x, x', theta, theta') with theta from upright; u = horizontal force on the cart (N).

    From the Lagrangian: (M + m) x'' + m l cos(theta) theta'' - m l sin(theta) theta'^2 = u and
    l theta'' + cos(theta) x'' - g sin(theta) = 0.
    """
    p = pole_params()
    M, m, l, g = p["M"], p["m"], p["l"], p["g"]
    x, xd, th, thd = s
    c, sn = math.cos(th), math.sin(th)
    xdd = (u - m * g * sn * c + m * l * thd * thd * sn) / (M + m - m * c * c)
    return np.array([xd, xdd, thd, (g * sn - xdd * c) / l])


@app.function
def pole_energy(s):
    """Kinetic plus potential energy (J) of the cart-pole: constant when u = 0."""
    p = pole_params()
    M, m, l, g = p["M"], p["m"], p["l"], p["g"]
    x, xd, th, thd = s
    return 0.5 * (M + m) * xd ** 2 + m * l * math.cos(th) * xd * thd + 0.5 * m * l * l * thd ** 2 + m * g * l * math.cos(th)


@app.function
def rk4_step(s, u, h):
    """One Runge-Kutta 4 step of the nonlinear cart-pole with a constant force u."""
    k1 = pole_rhs(s, u)
    k2 = pole_rhs(s + 0.5 * h * k1, u)
    k3 = pole_rhs(s + 0.5 * h * k2, u)
    k4 = pole_rhs(s + h * k3, u)
    return s + h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


@app.function
def expm_series(X, terms=30):
    """exp(X) by its Taylor series. Accurate for the small |X| of one control step."""
    out, term = np.eye(len(X)), np.eye(len(X))
    for k in range(1, terms):
        term = term @ X / k
        out = out + term
    return out


@app.function
def pole_linear():
    """The cart-pole linearized at upright, held constant over each step (exact zero-order hold). Returns (A, B)."""
    p = pole_params()
    M, m, l, g, dt = p["M"], p["m"], p["l"], p["g"], p["dt"]
    Ac = np.array([[0, 1, 0, 0], [0, 0, -m * g / M, 0], [0, 0, 0, 1], [0, 0, (M + m) * g / (M * l), 0]], dtype=float)
    Bc = np.array([0.0, 1.0 / M, 0.0, -1.0 / (M * l)])
    Z = np.zeros((5, 5))
    Z[:4, :4], Z[:4, 4] = Ac, Bc
    E = expm_series(Z * dt)
    return E[:4, :4], E[:4, 4]


@app.function
def horizon_gain(N):
    """The receding-horizon law u = -K s: plan the minimum-norm inputs that reach s_N = 0, apply the first one.

    u_seq = -min_norm(M, A^N s) is linear in s, so its first entry is -K s with K = first row of M^+ A^N.
    """
    A, B = pole_linear()
    M, AN = reach_matrix(A, B, N)
    Q, R = np.linalg.qr(M.T)
    return (Q @ np.linalg.solve(R.T, AN))[0]


@app.function
def balance(N, lean_deg, T=4.0, sub=4):
    """Run the receding-horizon law on the nonlinear cart-pole from a lean. Stops when |theta| > 30 degrees.

    Returns (times, states, forces, fall time or None).
    """
    p = pole_params()
    dt = p["dt"]
    K = horizon_gain(N)
    s = np.array([0.0, 0.0, math.radians(lean_deg), 0.0])
    ts, ss, us = [0.0], [s], []
    for k in range(int(round(T / dt))):
        u = float(-K @ s)
        for _ in range(sub):
            s = rk4_step(s, u, dt / sub)
        ts.append((k + 1) * dt)
        ss.append(s)
        us.append(u)
        if abs(s[2]) > math.radians(30.0):
            return np.array(ts), np.array(ss), np.array(us), (k + 1) * dt
    return np.array(ts), np.array(ss), np.array(us), None


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("What is the minimum-norm solution of a wide system A x = b?",
         "x* = Aᵀ(AAᵀ)⁻¹b. It lies in the row space of A, so it is orthogonal to every null-space vector."),
        ("How does ROB 101 compute it without forming AAᵀ?",
         "QR of Aᵀ: Aᵀ = QR, so A = RᵀQᵀ. Solve Rᵀ y = b by forward substitution, then x* = Q y."),
        ("Why is every other solution longer?",
         "Any solution is x* + n with A n = 0. Since x* ⟂ n, |x|² = |x*|² + |n|² (Pythagoras)."),
        ("How much energy does it take to move a cart a distance d from rest to rest in time T?",
         "At least 12 d²/T³ (the integral of the squared acceleration). Twice the time costs one eighth of the energy."),
        ("How many steps does a linear system with n states need to reach any target?",
         "At least n: the matrix M = [Aⁿ⁻¹B … B] needs n independent columns."),
        ("How does the ROB 101 Segway project turn a minimum-norm solve into feedback?",
         "At every step it plans the minimum-norm inputs that bring the state to zero in N steps. It applies the first and plans again. "
         "The first input is −K s with a fixed K."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "A matrix keeps sums",
         r"Every matrix keeps sums: $A (x + n) = A x + A n$."),
        ("T2", "Pythagoras: squared lengths add",
         r"For perpendicular vectors $u$ and $v$, $\lVert u + v \rVert^2 = \lVert u \rVert^2 + \lVert v \rVert^2$."),
        ("T3", "Effort: the squared length",
         r"This notebook measures the effort of an input vector $u$ by $\lVert u \rVert^2$: "
         r"Joule heat for motor currents, $\sum u_k^2\, \Delta t$ for accelerations."),
        ("T4", "Linear model: next state",
         r"A discrete linear model computes the next state from the present one: $x_{k+1} = A x_k + B u_k$."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("M", "Minimum norm: perpendicular to null space", ["T1", "T2", "T3"]),
        ("Q", "QR of the transpose finds it", ["M"]),
        ("R", "N steps: one wide system", ["T4"]),
        ("E", "Minimum steering energy: 12 d²/T³", ["M", "R"]),
        ("P", "Plan, apply the first, replan", ["R", "Q"]),
        ("G", "Least-effort inputs, and feedback from them", ["E", "P"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "A x = b and A n = 0. What is A (x + 3 n)?",
         "b", ["b + 3n", "4b", "0"],
         r"$A (x + 3n) = A x + 3 A n = b + 0$ (T1). "
         r"The answer $b + 3n$ forgets that $A$ acts on $n$ too, and $A n = 0$. "
         "If this was new, read [Rank and null space](03_rank_null_space.py), section 2."),
        ("footing", "A = Q R is a QR factorization. What kind of matrix is R?",
         "Upper triangular", ["Lower triangular", "Orthogonal", "Diagonal"],
         r"Gram-Schmidt builds column $k$ of $A$ from $q_1, \dots, q_k$ only, so $R_{ij} = 0$ for $i > j$. "
         "Orthogonal describes Q, not R. "
         "If this was new, read [Gram-Schmidt and QR](04_gram_schmidt_qr.py), section 1."),
        ("footing", "Two perpendicular vectors have the lengths 3 and 4. How long is their sum?",
         "5", ["7", "1", "12"],
         r"Pythagoras (T2): $\sqrt{3^2 + 4^2} = 5$. The answer 7 adds the lengths, which holds only for parallel vectors. "
         "If this was new, read [Gram-Schmidt and QR](04_gram_schmidt_qr.py), section 1."),
        (1, "k1 = 1, k2 = 0.5 and τ = 2. What is the minimum-norm split (u1, u2)?",
         "(1.6, 0.8) A", ["(1.0, 2.0) A", "(1.33, 1.33) A", "(2.0, 0.0) A"],
         r"$u^* = k\,\tau / \lVert k \rVert^2 = (1, 0.5) \cdot 2 / 1.25$. All four options give the torque 2. "
         "(1.0, 2.0) splits the torque equally, and (1.33, 1.33) splits the current equally. "
         "Both lie farther from the origin."),
        (1, "You move a distance t = 1.5 along the solution line from u*. By how much does the heat grow?",
         "2.25 A²", ["1.50 A²", "3.00 A²", "0.00 A²"],
         r"The step is perpendicular to $u^*$, so Pythagoras (T2) adds $t^2 = 2.25$ A². "
         "The answer 0.00 assumes that every solution costs the same heat. The answer 1.50 grows linearly in t."),
        (2, "You double the number of steps N, and so the time. By what factor does the minimum energy fall?",
         "About 8", ["About 2", "About 4", "About 16"],
         r"The minimum energy is about $12 d^2 / T^3$, and $2^3 = 8$. "
         "The answer 2 expects the energy to fall like the time."),
        (2, "You add α n with M n = 0 to the input plan. Where does the cart end?",
         "At the goal, at rest", ["Short of the goal", "Past the goal", "At the goal, still moving"],
         r"$x_N = A^N x_0 + M (u^* + \alpha n) = A^N x_0 + M u^*$ (T1): the end state does not change. "
         "Only the path between start and goal changes, and its energy."),
        (3, "Lean 10 degrees. You shorten the horizon from 50 to 6 steps. What does the robot do?",
         "It falls", ["It balances with smaller forces", "It balances faster"],
         "A short plan asks for forces above 1000 N. The real pole then swings far past the small angles of the linear model. "
         "The linear closed loop is stable for every horizon, so the answer that it balances faster is tempting."),
        (3, "You double the initial state s. What happens to the first force of the plan?",
         "It doubles", ["It stays the same", "It grows four times"],
         r"The plan solves $M u = -A^N s$ with minimum norm, and that solve is linear in $s$. "
         r"So $u_0 = -K s$ with a fixed $K$. The answer four times mixes up the force with its effort, which grows like the square."),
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
def test_min_norm_matches_the_pseudoinverse():
    rng = np.random.default_rng(11)
    for m, n in ((1, 2), (2, 5), (4, 30)):
        A, b = rng.normal(size=(m, n)), rng.normal(size=m)
        x = min_norm(A, b)
        assert np.allclose(A @ x, b, atol=1e-12)
        assert np.allclose(x, np.linalg.pinv(A) @ b, atol=1e-12)
        assert np.allclose(x, min_norm_normal(A, b), atol=1e-10)


@app.function
def test_two_motor_split_and_pythagoras():
    for k1, k2, tau, t in ((1.0, 0.5, 2.0, 0.7), (0.3, 1.8, -1.5, -2.0)):
        u, u_star, n = two_motor_split(k1, k2, tau, t)
        assert abs(k1 * u[0] + k2 * u[1] - tau) < 1e-12
        assert abs(u_star @ n) < 1e-12
        assert abs(u @ u - (u_star @ u_star + t * t)) < 1e-12
        # Brute force over the solution line: no point is shorter than u_star.
        line = [two_motor_split(k1, k2, tau, s)[0] for s in np.linspace(-5, 5, 2001)]
        assert min(np.linalg.norm(p) for p in line) >= np.linalg.norm(u_star) - 1e-12


@app.function
def test_steering_reaches_the_goal_and_is_orthogonal_to_the_null_space():
    u, M, b = steer_cart(2.0, 20)
    assert np.allclose(cart_states(u)[-1], [2.0, 0.0], atol=1e-12)
    n = null_shape(M)
    assert np.allclose(M @ n, 0.0, atol=1e-12) and abs(u @ n) < 1e-12
    assert np.allclose(cart_states(u + 0.8 * n)[-1], [2.0, 0.0], atol=1e-12)


@app.function
def test_one_step_cannot_steer_two_states():
    A, B = cart_model(0.1)
    assert np.linalg.matrix_rank(reach_matrix(A, B, 1)[0]) == 1
    assert np.linalg.matrix_rank(reach_matrix(A, B, 2)[0]) == 2


@app.function
def test_energy_approaches_twelve_d_squared_over_t_cubed():
    # Sum of u^2 dt against the continuous minimum 12 d^2 / T^3. The gap shrinks like 1/N^2.
    d, dt = 2.0, 0.1
    for N, rel in ((20, 0.01), (100, 0.001)):
        u = steer_cart(d, N, dt)[0]
        T = N * dt
        assert abs(float(u @ u) * dt / (12.0 * d * d / T ** 3) - 1.0) < rel


@app.function
def test_cart_pole_conserves_energy_without_force():
    s = np.array([0.0, 0.3, 0.4, -0.2])
    e0 = pole_energy(s)
    for _ in range(1000):
        s = rk4_step(s, 0.0, 0.001)
    assert abs(pole_energy(s) - e0) < 1e-8


@app.function
def test_zero_order_hold_matches_many_euler_steps():
    p = pole_params()
    A, B = pole_linear()
    M, m, l, g, dt = p["M"], p["m"], p["l"], p["g"], p["dt"]
    Ac = np.array([[0, 1, 0, 0], [0, 0, -m * g / M, 0], [0, 0, 0, 1], [0, 0, (M + m) * g / (M * l), 0]], dtype=float)
    E = np.linalg.matrix_power(np.eye(4) + Ac * dt / 20000, 20000)
    assert np.allclose(A, E, atol=1e-6)
    # The linear model matches the nonlinear plant for a tiny state and force: a finite-difference check of B.
    s1 = np.zeros(4)
    for _ in range(40):
        s1 = rk4_step(s1, 1e-6, dt / 40)
    assert np.allclose(s1 / 1e-6, B, rtol=1e-4, atol=1e-9)


@app.function
def test_gain_is_the_first_planned_input():
    A, B = pole_linear()
    s = np.array([0.1, -0.2, 0.15, 0.3])
    for N in (4, 10, 50):
        M, AN = reach_matrix(A, B, N)
        plan = min_norm(M, -AN @ s)
        assert abs(plan[0] + horizon_gain(N) @ s) < 1e-9 * max(1.0, abs(plan[0]))
        assert np.allclose(M @ plan + AN @ s, 0.0, atol=1e-6 * max(1.0, np.max(np.abs(plan))))


@app.function
def test_shortest_horizon_is_deadbeat_and_all_are_stable():
    A, B = pole_linear()
    Acl = A - np.outer(B, horizon_gain(4))
    assert np.max(np.abs(np.linalg.matrix_power(Acl, 4))) < 1e-6 * np.max(np.abs(Acl))
    for N in (4, 6, 10, 20, 50, 100, 200):
        assert np.max(np.abs(np.linalg.eigvals(A - np.outer(B, horizon_gain(N))))) < 1.0


@app.function
def test_long_horizon_balances_and_short_horizon_falls():
    t, s, u, fall = balance(50, 10.0)
    assert fall is None and abs(s[-1, 2]) < math.radians(0.5) and np.max(np.abs(u)) < 20.0
    t, s, u, fall = balance(6, 10.0)
    assert fall is not None and np.max(np.abs(u)) > 1000.0


@app.function
def test_qr_route_beats_the_normal_form_at_long_horizons():
    A, B = pole_linear()
    M, AN = reach_matrix(A, B, 200)
    b = -AN @ np.array([0.0, 0.0, 0.2, 0.0])
    scale = np.linalg.norm(b)
    assert np.linalg.norm(M @ min_norm(M, b) - b) < 1e-9 * scale
    assert np.linalg.cond(M @ M.T) > 1e15


@app.function
def test_quiz_answers():
    # The numbers of quiz_cards(). The two seeded matrices are fixed, so no check can fail by chance.
    A = np.array([[1.0, 2.0, -1.0]])
    n, x = np.array([1.0, 0.0, 1.0]), np.array([1.0, 1.0, 0.0])
    assert abs((A @ n)[0]) < 1e-12 and np.allclose(A @ (x + 3 * n), A @ x)      # footing 1: A(x + 3n) = b
    Q, R = np.linalg.qr(np.random.default_rng(4).normal(size=(5, 3)))
    assert np.allclose(np.tril(R, -1), 0.0)                                        # footing 2: R upper triangular
    assert abs(np.linalg.norm(np.array([3.0, 0.0]) + np.array([0.0, 4.0])) - 5.0) < 1e-12   # footing 3
    us = two_motor_split(1.0, 0.5, 2.0, 0.0)[1]                                    # section 1: (1.6, 0.8)
    assert np.allclose(us, [1.6, 0.8], atol=1e-12)
    for other in ([1.0, 2.0], [4.0 / 3.0, 4.0 / 3.0], [2.0, 0.0]):                 # the wrong splits: same torque, more heat
        assert abs(1.0 * other[0] + 0.5 * other[1] - 2.0) < 1e-12 and np.dot(other, other) > us @ us
    u, us, _ = two_motor_split(1.0, 0.5, 2.0, 1.5)
    assert abs(u @ u - us @ us - 2.25) < 1e-12                                      # t = 1.5 adds 2.25
    e20, e40 = (float(steer_cart(2.0, N)[0] @ steer_cart(2.0, N)[0]) for N in (20, 40))
    assert abs(e20 / e40 - 8.0) < 0.05                                              # section 2: about 8
    ustar, M, _ = steer_cart(2.0, 20)
    assert np.allclose(cart_states(ustar + 1.5 * null_shape(M))[-1], [2.0, 0.0], atol=1e-12)
    assert balance(6, 10.0)[3] is not None and balance(50, 10.0)[3] is None         # section 3: N = 6 falls
    s = np.array([0.0, 0.0, math.radians(10.0), 0.0])
    assert abs(horizon_gain(50) @ (2.0 * s) - 2.0 * (horizon_gain(50) @ s)) < 1e-9    # the force doubles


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


@app.cell(hide_code=True)
def _():
    import marimo as mo
    from wigglystuff import ObservablePlot, TangleLatex

    # Role palette of interactive_math/curriculum.json: one color for each role, in every notebook.
    STATE = {"light": "#246bce", "dark": "#75a7ff"}
    UNCERTAINTY = {"light": "#b45b1b", "dark": "#ffad66"}
    DATA = {"light": "#147a68", "dark": "#5ed5bd"}
    WEIGHT = {"light": "#a23b78", "dark": "#f08bc2"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    return DATA, MODEL, ObservablePlot, STATE, TangleLatex, UNCERTAINTY, WEIGHT, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Minimum-norm solutions: from motor currents to a balancing robot

    A wide system $A x = b$ has more unknowns than equations, so it has infinitely many solutions.
    Robots meet this all the time: two motors for one torque, a hundred inputs for one target state.
    The solution of minimum length is special. It costs the least energy, and one QR factorization finds it.
    Solved again at every step, it becomes a feedback law that balances an inverted pendulum.

    | Where this idea lives in the repository | File |
    |---|---|
    | Null space and rank of a wide Jacobian | [`03_rank_null_space.py`](03_rank_null_space.py) |
    | QR factorization and the loss of orthogonality | [`04_gram_schmidt_qr.py`](04_gram_schmidt_qr.py) |
    | MPC with a quadratic cost and input limits | [`16_mpc.py`](../robotics/16_mpc.py) |
    | LQR: the infinite-horizon cousin of this controller | [`15_lqr.py`](../robotics/15_lqr.py) |
    | Pendulum dynamics from the Lagrangian | [`17_pendulum_dynamics.py`](../robotics/17_pendulum_dynamics.py) |

    | Source | Formulas in this notebook |
    |---|---|
    | ROB 101 textbook (Grizzle 2021), sections 9.9 and 9.10; ROB 101 Julia homework 7 | the minimum-norm solution through the QR of $A^\top$; steering a linear model |
    | ROB 101 textbook, appendix B | discrete-time models of differential equations |
    | ROB 101 Project 3 ("Segway meets optimization") | the idea of MPC as a repeated minimum-norm solve (our model, numbers and code are new) |
    | Kwon and Pearson (1977), *IEEE Transactions on Automatic Control* 22(5), 838 to 842 | receding horizon with a terminal constraint stabilizes |
    | Hespanha, *Linear Systems Theory* (2018), minimum-energy control | the controllability Gramian and the energy $12 d^2 / T^3$ |

    The ROB 101 material is GPL-3.0 code and CC BY-NC 4.0 text. This notebook copies none of it: the examples and the code are our own.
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
    ## 1. One equation, two unknowns: two motors share one joint

    Two motors drive one joint through gears. Motor $i$ gives the torque $k_i u_i$ for the current $u_i$.
    The joint needs $k_1 u_1 + k_2 u_2 = \tau$: one equation, two unknowns. Which split should the robot pick?
    Add any $n$ with $k \cdot n = 0$ to a solution, and the torque stays the same (T1). So the solutions fill a whole line.
    Copper heat grows like $u_1^2 + u_2^2$ (T3), so the coolest split is the point of the line closest to the origin.
    That point is $u^* = k\, \tau / \lVert k \rVert^2$: it points along $k$, perpendicular to the line.
    Why is it the closest? Every other solution is $u^* + t\, n$ with $n \perp k$.
    Pythagoras (T2) then gives $\lVert u \rVert^2 = \lVert u^* \rVert^2 + t^2$.
    Source: ROB 101 textbook, section 9.9.

    Drag the colored numbers sideways. Click a number to type a value.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, STATE, TangleLatex, mo):
    split = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"&\note{k1}{\tangle{k1}}\, u_1 + \note{k2}{\tangle{k2}}\, u_2 = \note{tau}{\tangle{tau}} \\"
                r"&u = u^* + \note{tt}{\tangle{t}}\, n"
                r"\end{aligned}"
            ),
            parameters={
                "k1": {"value": 1.0, "min_value": 0.1, "max_value": 2.0, "step": 0.05, "digits": 2, "color": MODEL},
                "k2": {"value": 0.5, "min_value": 0.1, "max_value": 2.0, "step": 0.05, "digits": 2, "color": MODEL},
                "tau": {"value": 2.0, "min_value": -4.0, "max_value": 4.0, "step": 0.1, "digits": 1, "color": DATA},
                "t": {"value": 1.0, "min_value": -3.0, "max_value": 3.0, "step": 0.05, "digits": 2, "color": STATE},
            },
            notes={
                "k1": "torque per amp, motor 1",
                "k2": "torque per amp, motor 2",
                "tau": "torque the joint needs (N m)",
                "tt": "step along the solution line",
            },
            theme="light",
        )
    )
    return (split,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, split):
    _v, _v0 = split.values, split.committed_values
    _k1, _k2, _tau, _t = (float(_v[_n]) for _n in ("k1", "k2", "tau", "t"))
    _u, _us, _n = two_motor_split(_k1, _k2, _tau, _t)
    _u0 = two_motor_split(*(float(_v0[_n]) for _n in ("k1", "k2", "tau", "t")))[0]
    _line = [{"x": float(_p[0]), "y": float(_p[1])} for _p in (_us - 12 * _n, _us + 12 * _n)]
    _circ = []
    for _r, _id in ((float(np.linalg.norm(_us)), "min"), (float(np.linalg.norm(_u)), "now")):
        _circ += [{"x": _r * math.cos(_a), "y": _r * math.sin(_a), "id": _id} for _a in np.linspace(0, 2 * math.pi, 97)]
    _plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: [-5, 5], label: "current of motor 1, u1 (A)" },
            y: { domain: [-5, 5], grid: true, label: "current of motor 2, u2 (A)" },
            marks: [
                Plot.line(line, { x: "x", y: "y", stroke: "#147a68", strokeWidth: 2, clip: true }),
                Plot.line(circ, { x: "x", y: "y", z: "id", stroke: "#888888", strokeDasharray: "3,3", clip: true }),
                Plot.arrow([{x1: 0, y1: 0, x2: us[0], y2: us[1]}], { x1: "x1", y1: "y1", x2: "x2", y2: "y2", stroke: "#6f5cbd", strokeWidth: 2 }),
                Plot.link([{x1: us[0], y1: us[1], x2: u[0], y2: u[1]}], { x1: "x1", y1: "y1", x2: "x2", y2: "y2", stroke: "#246bce", strokeWidth: 2 }),
                Plot.dot([{x: before[0], y: before[1]}], { x: "x", y: "y", r: 6, stroke: "#888888", strokeDasharray: "2,2" }),
                Plot.dot([{x: u[0], y: u[1]}], { x: "x", y: "y", r: 6, fill: "#246bce" }),
                Plot.dot([{x: us[0], y: us[1]}], { x: "x", y: "y", r: 5, fill: "#6f5cbd" }),
            ],
        })
        """,
        variables={"line": _line, "circ": _circ, "us": [float(_c) for _c in _us], "u": [float(_c) for _c in _u],
                   "before": [float(_c) for _c in _u0]},
        width=420,
        height=420,
    )
    _heat, _heat_star = float(_u @ _u), float(_us @ _us)
    mo.vstack(
        [
            split,
            _plot,
            mo.md(
                rf"""
                Green: all current pairs that give the torque $\tau$. Purple: the minimum-norm split $u^*$, perpendicular to the line.
                Blue: your split $u$. Dashed circles: equal heat through $u^*$ and through $u$. While you drag, a dashed gray dot marks $u$ from before the drag.
                $u^* = ({_us[0]:.2f}, {_us[1]:.2f})$ A and $u = ({_u[0]:.2f}, {_u[1]:.2f})$ A.
                Heat: $\lVert u \rVert^2 = {_heat:.2f}$, which equals $\lVert u^* \rVert^2 + t^2 = {_heat_star:.2f} + {_t * _t:.2f}$.
                """
            ),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo, split):
    _k1, _k2 = float(split.values["k1"]), float(split.values["k2"])
    mo.md(rf"""
    **Analogy.** Two people push a stuck car, one with a longer lever. The least total strain gives each a share in proportion to their lever.

    **Do.** Predict first, then drag to check:

    1. Set $t = 0$. Where does the blue dot sit, and how do the two circles look?
    2. Make $k_1$ four times $k_2$. Which motor now carries most of the current?
    3. Flip the sign of $\tau$. What happens to $u^*$?

    **Observe.** The minimum-norm split gives the currents in the ratio $u_1 : u_2 = k_1 : k_2 = {_k1:.2f} : {_k2:.2f}$.
    The stronger motor works harder, because its current buys more torque.
    Any step $t$ along the line adds exactly $t^2$ to the heat: Pythagoras, since $n \perp u^*$.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_split = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_split])
    return (check_split,)


@app.cell(hide_code=True)
def _(check_split, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_split.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Many inputs, two targets: steering a cart with the least effort

    Section 1 had one equation and two unknowns. Steering a cart to a goal gives two equations and many unknowns.
    A cart on a rail obeys $x_{k+1} = A x_k + B u_k$ (T4), with the state $x$ = (position, velocity) and the acceleration $u$.
    Why unroll the model? Each input $u_k$ reaches the end state through the steps after it.
    After $N$ steps, $x_N = A^N x_0 + M u$ with $M = [A^{N-1} B, \dots, A B, B]$: two equations, $N$ unknowns.
    So the geometry of section 1 applies again.
    The minimum-norm $u$ reaches the goal with the least $\sum u_k^2$ (T3). ROB 101 computes it from the QR of $M^\top$.
    The null space of $M$ holds input changes that leave $x_N$ alone. A step $\alpha$ along one of them costs $\alpha^2$ extra (T2).
    Source: ROB 101 textbook, sections 9.9 and 9.10; Hespanha (2018), minimum-energy control.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, STATE, TangleLatex, WEIGHT, mo):
    steer = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"x_N &= (\note{dd}{\tangle{d}}\ \text{m},\ 0),\quad N = \note{nn}{\tangle{N}} \\"
                r"u &= u^* + \note{aa}{\tangle{alpha}}\, n"
                r"\end{aligned}"
            ),
            parameters={
                "d": {"value": 2.0, "min_value": -3.0, "max_value": 3.0, "step": 0.1, "digits": 1, "color": DATA},
                "N": {"value": 20, "min_value": 2, "max_value": 60, "step": 1, "digits": 0, "color": STATE},
                "alpha": {"value": 0.0, "min_value": -3.0, "max_value": 3.0, "step": 0.1, "digits": 1, "color": WEIGHT},
            },
            notes={
                "dd": "goal position, at rest",
                "nn": "steps of 0.1 s",
                "aa": "step into the null space",
            },
            theme="light",
        )
    )
    return (steer,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, steer):
    _v, _v0 = steer.values, steer.committed_values
    _d, _N, _alpha = float(_v["d"]), int(_v["N"]), float(_v["alpha"])
    _dt = 0.1
    _us, _M, _b = steer_cart(_d, _N, _dt)
    _n = null_shape(_M)
    _u = _us + _alpha * _n
    _xs, _xs_star = cart_states(_u, _dt), cart_states(_us, _dt)
    _u_prev = steer_cart(float(_v0["d"]), int(_v0["N"]), _dt)[0]
    _xs_prev = cart_states(_u_prev, _dt)
    _t = np.arange(_N + 1) * _dt
    _pos = ([{"t": float(_a), "p": float(_x[0]), "c": "minimum norm u*"} for _a, _x in zip(_t, _xs_star)]
            + [{"t": float(_a), "p": float(_x[0]), "c": "u* + α n"} for _a, _x in zip(_t, _xs)]
            + [{"t": float(_a), "p": float(_x[0]), "c": "before the drag"} for _a, _x in zip(np.arange(len(_xs_prev)) * _dt, _xs_prev)])
    _acc = ([{"t": float(_k * _dt), "u": float(_a), "c": "minimum norm u*"} for _k, _a in enumerate(_us)]
            + [{"t": float(_k * _dt), "u": float(_a), "c": "u* + α n"} for _k, _a in enumerate(_u)])
    _pos_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: [0, 6], label: "time (s)" },
            y: { domain: [-3.5, 3.5], grid: true, label: "position (m)" },
            color: { legend: true, domain: ["minimum norm u*", "u* + α n", "before the drag"], range: ["#6f5cbd", "#246bce", "#888888"] },
            marks: [
                Plot.ruleY([goal], { stroke: "#147a68", strokeDasharray: "4,4" }),
                Plot.line(pos.filter((d) => d.c === "before the drag"), { x: "t", y: "p", stroke: "c", strokeWidth: 1.5, strokeDasharray: "4,4", clip: true }),
                Plot.line(pos.filter((d) => d.c !== "before the drag"), { x: "t", y: "p", stroke: "c", strokeWidth: 2, clip: true }),
            ],
        })
        """,
        variables={"pos": _pos, "goal": _d},
        width=330,
        height=280,
    )
    _acc_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: [0, 6], label: "time (s)" },
            y: { grid: true, label: "acceleration u (m/s²)" },
            color: { domain: ["minimum norm u*", "u* + α n"], range: ["#6f5cbd", "#246bce"] },
            marks: [
                Plot.ruleY([0], { stroke: "#444444" }),
                Plot.line(acc, { x: "t", y: "u", stroke: "c", strokeWidth: 2, curve: "step-after" }),
            ],
        })
        """,
        variables={"acc": _acc},
        width=330,
        height=280,
    )
    _E_star, _E = float(_us @ _us) * _dt, float(_u @ _u) * _dt
    _T = _N * _dt
    mo.vstack(
        [
            steer,
            mo.hstack([_pos_plot, _acc_plot], justify="start", gap=1),
            mo.md(
                rf"""
                Left: the cart position. The dashed green line marks the goal. Right: the accelerations, held for 0.1 s each.
                Both input plans end at the goal at rest: the final state is $({_xs[-1][0]:.3f}, {_xs[-1][1]:.3f})$.
                The energy $\sum u_k^2\, \Delta t$ is {_E_star:.3f} for $u^*$ and {_E:.3f} for $u^* + \alpha n$, so the null step adds $\alpha^2 \Delta t$.
                The continuous minimum $12 d^2 / T^3$ with $T = {_T:.1f}$ s is {12 * _d * _d / _T ** 3:.3f}.
                """
            ),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo, steer):
    _d, _N = float(steer.values["d"]), int(steer.values["N"])
    _e1 = float(steer_cart(_d, _N)[0] @ steer_cart(_d, _N)[0]) * 0.1
    _e2 = float(steer_cart(_d, 2 * _N)[0] @ steer_cart(_d, 2 * _N)[0]) * 0.1
    mo.md(rf"""
    **Analogy.** Parking a car: more time means a gentler foot on the pedal. Twice the time needs only one eighth of the effort.

    **Do.** Predict first, then drag to check:

    1. Double $N$. By what factor does the minimum energy fall?
    2. Set $N = 2$. Can the cart still reach the goal at rest? How hard does it push?
    3. Drag $\alpha$. Does the cart still stop at the goal? What changes?

    **Observe.** With $N = {_N}$ the minimum energy is {_e1:.4f}. With $2N = {2 * _N}$ steps it is {_e2:.4f}, a factor of {_e1 / _e2:.1f}.
    Two states need at least two steps: $M$ then has two independent columns. $N = 1$ leaves $M$ with rank 1.
    The null step changes the path but never the end point. That freedom is what an optimizer spends on other goals.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_steer = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_steer])
    return (check_steer,)


@app.cell(hide_code=True)
def _(check_steer, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_steer.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Plan, apply one step, plan again: balancing an inverted pendulum

    A two-wheeled balancing robot behaves like an inverted pendulum on a cart. Ours: a 1.0 kg cart, and 0.3 kg on a 0.5 m pole.
    Its state is $s$ = (position, speed, lean angle, lean rate). A new force $u$ on the cart starts every 0.02 s.
    Section 2 planned a whole input sequence in advance. A shove or a model error spoils such a plan. How can the robot react?
    At each step the controller plans the minimum-norm forces that bring the linear model to $s_N = 0$ in $N$ steps.
    It applies only the first force, measures the new state, and plans again. This is model predictive control (MPC).
    The plan is linear in $s$, so the first force is $u = -K s$ with one fixed gain $K$.
    The simulated robot is the full nonlinear model. It falls when the lean passes 30°.
    Source: ROB 101 Project 3; Kwon and Pearson (1977); ROB 101 textbook, appendix B.
    """)
    return


@app.cell(hide_code=True)
def _(STATE, TangleLatex, UNCERTAINTY, mo):
    mpc = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"N &= \note{nn}{\tangle{N}}\ \text{steps} \\"
                r"\theta_0 &= \note{th}{\tangle{lean}}^\circ"
                r"\end{aligned}"
            ),
            parameters={
                "N": {"value": 50, "min_value": 4, "max_value": 200, "step": 1, "digits": 0, "color": STATE},
                "lean": {"value": 10.0, "min_value": 1.0, "max_value": 25.0, "step": 0.5, "digits": 1, "color": UNCERTAINTY},
            },
            notes={
                "nn": "planning horizon, 0.02 s each",
                "th": "lean after a shove",
            },
            theme="light",
        )
    )
    return (mpc,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, mpc):
    _v, _v0 = mpc.values, mpc.committed_values
    _N, _lean = int(_v["N"]), float(_v["lean"])
    _t, _s, _u, _fall = balance(_N, _lean)
    _t0, _s0, _u0, _ = balance(int(_v0["N"]), float(_v0["lean"]))
    _traj = ([{"t": float(_a), "y": math.degrees(float(_x[2])), "c": "lean θ (degrees)"} for _a, _x in zip(_t, _s)]
             + [{"t": float(_a), "y": 10 * float(_x[0]), "c": "cart position × 10 (m)"} for _a, _x in zip(_t, _s)]
             + [{"t": float(_a), "y": math.degrees(float(_x[2])), "c": "lean before the drag"} for _a, _x in zip(_t0, _s0)])
    _plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: [0, 4], label: "time (s)" },
            y: { domain: [-35, 35], grid: true, label: "degrees, or meters × 10" },
            color: { legend: true, domain: ["lean θ (degrees)", "cart position × 10 (m)", "lean before the drag"], range: ["#246bce", "#147a68", "#888888"] },
            marks: [
                Plot.ruleY([-30, 30], { stroke: "#b45b1b", strokeDasharray: "4,4" }),
                Plot.line(traj.filter((d) => d.c === "lean before the drag"), { x: "t", y: "y", stroke: "c", strokeWidth: 1.5, strokeDasharray: "4,4", clip: true }),
                Plot.line(traj.filter((d) => d.c !== "lean before the drag"), { x: "t", y: "y", stroke: "c", strokeWidth: 2, clip: true }),
            ],
        })
        """,
        variables={"traj": _traj},
        width=600,
        height=260,
    )
    _grid = [4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50, 60, 80, 100, 120, 150, 200]
    _s_init = np.array([0.0, 0.0, math.radians(_lean), 0.0])
    _force = [{"N": _g, "F": abs(float(horizon_gain(_g) @ _s_init))} for _g in _grid]
    _fplot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            marginLeft: 55,
            x: { type: "log", domain: [4, 200], label: "horizon N (steps of 0.02 s)" },
            y: { type: "log", grid: true, label: "first force |u0| (N)" },
            marks: [
                Plot.line(force, { x: "N", y: "F", stroke: "#444444", strokeWidth: 2 }),
                Plot.dot([now], { x: "N", y: "F", r: 6, fill: "#246bce" }),
            ],
        })
        """,
        variables={"force": _force, "now": {"N": _N, "F": abs(float(horizon_gain(_N) @ _s_init))}},
        width=600,
        height=220,
    )
    if _fall is None:
        _status = (f"The robot balances. After 4 s the lean is {math.degrees(_s[-1][2]):.2f}° and the cart sits at {_s[-1][0]:.2f} m. "
                   f"The largest force was {np.max(np.abs(_u)):.1f} N.")
    else:
        _status = (f"The robot falls after {_fall:.2f} s. The planner asked for {np.max(np.abs(_u)):.0f} N, "
                   "and the pole swung past 30° within one step.")
    mo.vstack(
        [
            mpc,
            _plot,
            _fplot,
            mo.md(
                rf"""
                Top: the lean and the cart position of the nonlinear robot under the receding-horizon law. Dashed orange: the 30° fall limit.
                While you drag, a dashed gray line shows the lean from before the drag.
                Bottom: the first force of the plan against the horizon, for your lean. The blue dot marks your $N$.
                {_status}
                """
            ),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo, mpc):
    _N = int(mpc.values["N"])
    _K = horizon_gain(_N)
    _A, _B = pole_linear()
    _rho = float(np.max(np.abs(np.linalg.eigvals(_A - np.outer(_B, _K)))))
    _M = reach_matrix(_A, _B, _N)[0]
    _cond = float(np.linalg.cond(_M @ _M.T))
    mo.md(rf"""
    **Analogy.** Balancing a broom on your hand. Plan to have it upright in a tenth of a second, and your hand jerks wildly. Plan for a second, and you move smoothly.

    **Do.** Predict first, then drag to check:

    1. Shorten the horizon from 50 to 10 steps. Does the robot still balance?
    2. Lengthen it to 200 steps. What happens to the force, and to the time the robot needs?
    3. With $N = 50$, increase the lean. Where is the limit of this controller?

    **Observe.** For $N = {_N}$ the gain is $K = ({_K[0]:.1f}, {_K[1]:.1f}, {_K[2]:.1f}, {_K[3]:.1f})$.
    The linear closed loop $A - BK$ has the spectral radius {_rho:.3f}, below 1. So the linear model is stable for every horizon.
    A short horizon demands huge forces. The real pole then swings far beyond the small angles where the linear model holds.
    Here $M M^\top$ has the condition number {_cond:.1e}. Near $N = 200$ it passes $10^{{15}}$: only the QR route of ROB 101 stays accurate.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_mpc = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_mpc])
    return (check_mpc,)


@app.cell(hide_code=True)
def _(check_mpc, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_mpc.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: the minimum-norm solution": mo.md(r"""
            Why test against a null-space vector? Every solution is one solution plus such a vector (T1).
            Let $x^* = A^\top (A A^\top)^{-1} b$. Then $A x^* = b$. For any $n$ with $A n = 0$: $n \cdot x^* = (A n)^\top (A A^\top)^{-1} b = 0$.
            Every solution has the form $x^* + n$, so $\lVert x^* + n \rVert^2 = \lVert x^* \rVert^2 + \lVert n \rVert^2 \ge \lVert x^* \rVert^2$.

            Why not compute $(A A^\top)^{-1}$ directly? The product $A A^\top$ squares the condition number.
            QR route: $A^\top = Q R$ gives $A A^\top = R^\top R$ and $x^* = Q R (R^\top R)^{-1} b = Q (R^\top)^{-1} b$.
            So solve $R^\top y = b$ by forward substitution, then $x^* = Q y$. No product $A A^\top$, so no squared condition number.

            Tests: `test_min_norm_matches_the_pseudoinverse`, `test_two_motor_split_and_pythagoras`, `test_qr_route_beats_the_normal_form_at_long_horizons`.
            Source: ROB 101 textbook, section 9.9.
            """),
            "Derivation: the energy of steering a cart": mo.md(r"""
            Why discretize exactly? The input stays constant over each step, so the step map has a closed form (T4).
            Exact discretization of $\ddot p = u$ with $u$ held for $\Delta t$: $A = \begin{bmatrix} 1 & \Delta t \\ 0 & 1 \end{bmatrix}$, $B = (\Delta t^2/2, \Delta t)$.
            Unrolling gives $x_N = A^N x_0 + \sum_k A^{N-1-k} B u_k$. That sum is $M u$.

            Why go to continuous time? There the minimum energy has a closed form to compare with.
            In continuous time the minimum of $\int_0^T u^2\, dt$ is $b^\top W^{-1} b$ with the Gramian $W = \int_0^T e^{A s} B B^\top e^{A^\top s} ds$.
            For the cart $W = \begin{bmatrix} T^3/3 & T^2/2 \\ T^2/2 & T \end{bmatrix}$, and $b = (d, 0)$ gives $d^2 \cdot 12 / T^3$.
            The discrete sum $\sum u_k^2 \Delta t$ approaches this value as $N$ grows.

            Tests: `test_steering_reaches_the_goal_and_is_orthogonal_to_the_null_space`, `test_one_step_cannot_steer_two_states`,
            `test_energy_approaches_twelve_d_squared_over_t_cubed`.
            Source: ROB 101 textbook, sections 9.9 and 9.10; Hespanha (2018), minimum-energy control.
            """),
            "Derivation: the receding-horizon gain": mo.md(r"""
            Why is the controller a fixed gain? The target $-A^N s$ is linear in $s$, and so is the minimum-norm solve (T1).
            The plan solves $M u = -A^N s$ with minimum norm, so $u = -M^{+} A^N s$, linear in $s$. The first entry is $u_0 = -K s$.
            For $N = 4$ the plan reaches $s_4 = 0$ exactly: $(A - BK)^4 = 0$, a deadbeat controller.
            Why does the plan stabilize the robot? It ends at $s_N = 0$ in every replanning.
            Kwon and Pearson (1977) showed that the terminal constraint $s_N = 0$ makes the linear closed loop stable.

            The linear model holds the force constant over each 0.02 s step, $A = e^{A_c \Delta t}$. The simulated robot uses the nonlinear equations with Runge-Kutta 4.

            Tests: `test_cart_pole_conserves_energy_without_force`, `test_zero_order_hold_matches_many_euler_steps`,
            `test_gain_is_the_first_planned_input`, `test_shortest_horizon_is_deadbeat_and_all_are_stable`, `test_long_horizon_balances_and_short_horizon_falls`.
            Source: Kwon and Pearson (1977); ROB 101 Project 3.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _u, _M, _b = steer_cart(1.0, 30)
    _E = float(_u @ _u) * 0.1
    mo.vstack(
        [
            mo.md(r"""
            ## 4. Teach back

            **Teach back.** A cart must move 1 m from rest to rest in 3 s, in 30 steps of 0.1 s.
            Which input plan uses the least energy, and how do you compute it without forming $M M^\top$? Roughly how much energy does it need?
            Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(rf"""
            The minimum-norm plan $u^* = M^\top (M M^\top)^{{-1}} b$ with $b = (1, 0)$. Compute it from the QR of $M^\top$: solve $R^\top y = b$, then $u^* = Q y$.
            Its energy is {_E:.4f}, close to the continuous value $12 \cdot 1^2 / 3^3 = {12 / 27:.4f}$.
            Any other plan adds a null-space part and costs more.
            """)}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread section 2 and the derivation of the minimum-norm solution.
            Then read ROB 101 textbook, sections 9.9 and 9.10.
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
