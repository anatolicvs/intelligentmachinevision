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
    """The cart of sections 1 and 3: time step, start state, rollout lengths, band, section 3 weights and gain grid."""
    return {
        "dt": 0.1,
        "x0": np.array([1.0, 0.0]),
        "n_plot": 100,
        "n_cost": 4000,
        "band": 0.02,
        "weights3": (1.0, 0.0, 1.0),
        "gain_span": 4.0,
        "gain_step": 0.05,
    }


@app.function
def cart_model(dt):
    """A cart on a rail, sampled every dt seconds, with a constant push between samples.

    State x = (position s, speed v), input u = acceleration. Exact zero-order hold of s'' = u, no Euler step:
    s_{t+1} = s_t + dt v_t + dt^2 u_t / 2,  v_{t+1} = v_t + dt u_t (Astrom and Wittenmark,
    Computer-Controlled Systems, chapter 2). Returns (A, B) of x_{t+1} = A x_t + B u_t, the form of PoRA (3.17).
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
    """The closed loop x_{t+1} = A x_t + B u_t with u_t = -K x_t for n steps. Returns (states, inputs).

    One product per step: x_{t+1} = (A - BK) x_t. The inputs follow afterwards as u_t = -K x_t.
    """
    Acl = A - B @ K
    xs = np.zeros((n + 1, A.shape[0]))
    xs[0] = x0
    for t in range(n):
        xs[t + 1] = Acl @ xs[t]
    return xs, -xs[:-1] @ K.T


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
def arrival_time(xs, dt, band):
    """The first time at which |position| is within band times the start distance (inf if never)."""
    s = np.abs(xs[:, 0])
    inside = np.nonzero(s <= band * s[0])[0]
    return math.inf if inside.size == 0 else float(inside[0] * dt)


@app.function
def overshoot(xs):
    """How far the position passes the target, as a share of the start distance (0 if it never passes)."""
    s = xs[:, 0] * np.sign(xs[0, 0])
    return max(0.0, -float(np.min(s))) / abs(float(xs[0, 0]))


@app.function
def cart_lqr(q1, q2, r, n=None):
    """LQR for the cart with Q = diag(q1, q2) and R = r.

    Returns a dict: price P, gain K, Riccati steps, cost J = x0'Px0, a rollout of n steps from x0
    (default: the long one of cart_setup), its error part, effort part, settle time, arrival time and overshoot.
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
        "arrive": arrival_time(xs, cart["dt"], cart["band"]), "overshoot": overshoot(xs),
    }


@app.function
def scalar_riccati(p, a, q, r):
    """The Riccati right side for x_{t+1} = a x_t + u_t with the cost q x^2 + r u^2: f(p) = a^2 p - (a p)^2 / (r + p) + q."""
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
def slider_values(lo, hi, step):
    """Every value that a TangleLatex number with these bounds can send: lo + n step for n = 0, 1, ...

    The widget rounds each value to two more decimals than step, so 0.05 + 19 * 0.05 arrives as exactly 1.0.
    """
    digits = len(f"{step:g}".partition(".")[2]) + 2
    return [round(lo + n * step, digits) for n in range(int(round((hi - lo) / step)) + 1)]


@app.function
def loop_kind(radius, tol=1e-9):
    """Name the closed loop from the largest eigenvalue modulus of A - BK.

    "stable" below 1 - tol: the error dies out. "edge" within tol of 1: the error keeps its size.
    "unstable" above 1 + tol: the error grows. Rounding puts some exact edge gains 1e-16 below 1; tol catches them.
    """
    if radius < 1.0 - tol:
        return "stable"
    return "edge" if radius <= 1.0 + tol else "unstable"


@app.function
def gain_cost(A, B, Q, R, K, x0):
    """Cost of the law u = -K x from x0: J(K) = x0' P_K x0.

    If loop_kind calls A - BK stable, P_K solves the Lyapunov equation P_K = Q + K'RK + (A - BK)' P_K (A - BK).
    Returns (J, largest eigenvalue modulus of A - BK). On or beyond the edge J is inf: the error does not
    die out, and a solution of the Lyapunov equation, if any, is not the cost (it can even be negative).
    """
    Acl = A - B @ K
    radius = float(np.max(np.abs(np.linalg.eigvals(Acl))))
    if loop_kind(radius) != "stable":
        return math.inf, radius
    n = A.shape[0]
    M = Q + K.T @ R @ K
    P = np.linalg.solve(np.eye(n * n) - np.kron(Acl.T, Acl.T), M.reshape(-1)).reshape(n, n)
    return float(x0 @ P @ x0), radius


@app.function
def cost_landscape(A, B, Q, R, x0, k1s, k2s):
    """J(K) of gain_cost for every gain K = (k1, k2) of a grid, in one batch (one input, two states).

    Row i belongs to k2s[i], column j to k1s[j]. The entry is inf where loop_kind does not call A - BK stable.
    """
    n = A.shape[0]
    g1, g2 = np.meshgrid(np.asarray(k1s, float), np.asarray(k2s, float))
    Ks = np.stack([g1.ravel(), g2.ravel()], axis=1)[:, None, :]
    Acl = A[None] - np.einsum("ia,maj->mij", B, Ks)
    radii = np.max(np.abs(np.linalg.eigvals(Acl)), axis=1)
    stable = np.array([loop_kind(float(x)) == "stable" for x in radii], dtype=bool)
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
         "P = A'PA - A'PB (R + B'PB)${}^{-1}$ B'PA + Q. x'Px is the lowest total cost from the state x."),
        ("How do you get the LQR law from P?",
         "K = (R + B'PB)${}^{-1}$ B'PA, then u = -Kx. At run time it is one matrix product."),
        ("Why does the Riccati iteration from P = 0 converge, and how fast in 1D?",
         "$P_{j}$ is the lowest cost with j steps left. It only grows with j, and the cost of any stabilizing gain "
         "bounds it. So it converges. Near p* each step shrinks the gap by the squared closed-loop pole."),
        ("$x_{t+1}$ = a $x_{t}$ + $u_{t}$ (discrete time) with a = 2, and effort is very expensive. Where does LQR put the pole?",
         "Near 1/a = 0.5, the mirror image of the unstable pole a in the unit circle. A loop that grows has an "
         "infinite cost."),
        ("How do you compute the cost of any gain K?",
         "If every eigenvalue of A - BK lies inside the unit circle: solve $P_{K}$ = Q + K'RK + (A - BK)'$P_{K}$(A - BK), "
         "then J = x0'$P_{K}$ x0. Otherwise the cost is infinite. No gain beats the LQR gain."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Bowl: lowest where gradient is zero",
         "A quadratic cost with a positive definite matrix has exactly one minimum: the point where its gradient is zero."),
        ("T2", "Best cost: today plus best tomorrow",
         r"Bellman: the best cost $V$ from a state $x$ obeys $V(x) = \min_u \big(c(x, u) + V(x')\big)$, "
         r"where the input $u$ leads to $x'$."),
        ("T3", "A minimum beats every candidate",
         "The least value of a function over a set is never above its value at any member of the set."),
        ("T4", "Growing bounded sequences converge",
         "A sequence of numbers that never falls and never passes a fixed bound converges."),
        ("T5", "Powers inside unit circle die out",
         r"The powers $z^t$ of a complex number $z$ go to zero exactly when $z$ lies inside the unit circle."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("R", "Riccati step: one Bellman step", ["T1", "T2"]),
        ("S", "Riccati stairs converge to P", ["R", "T3", "T4"]),
        ("J", "Price P gives the lowest cost", ["S"]),
        ("L", "Pole inside circle: error dies out", ["T5"]),
        ("G", "No gain beats the LQR gain", ["J", "L", "T3"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "A push u costs u², and it leaves the error (1 + u)², which costs as much. "
                    "Which u makes u² + (1 + u)² smallest?",
         "-0.5", ["-1.0", "0.0"],
         r"The slope $2u + 2(1 + u)$ is zero at $u = -0.5$, and the total cost there is 0.5. "
         "The answer -1.0 wipes out the error, but the push alone then costs 1. "
         "The answer 0.0 saves the push, but the error alone costs 1. "
         "If this was new, read [Least squares](../foundations/07_least_squares.py), section 1."),
        ("footing", "An error follows e(t+1) = a·e(t). For which a does it die out from every start?",
         "Every a between -1 and 1", ["Every a below 1", "Every a between 0 and 1"],
         r"The error is $e_t = a^t e_0$. Its size shrinks at each step exactly when $-1 < a < 1$. "
         r"A negative $a$ such as $-0.5$ flips the sign at each step, and the size still shrinks. "
         r"The trap 'every a below 1' forgets $a = -2$: it flips the sign and doubles the size. "
         "If this was new, read [Linear systems and triangular solves](../linear_algebra/01_linear_systems.py), "
         "section 2."),
        ("footing", "An iteration shrinks the gap to its fixed point by the factor 0.5 at each step. "
                    "The gap is 8 now. How large is it after 3 steps?",
         "1", ["2", "4", "6.5"],
         r"Each step multiplies the gap by 0.5: $8 \cdot 0.5^3 = 1$. "
         "The answer 6.5 subtracts 0.5 per step, but the shrink is a factor, not a fixed amount. "
         "The answer 2 stops one step early. "
         "If this was new, read [Contraction mappings](../math_for_robotics/09_contraction_mapping.py), section 1."),
        (1, "You double q1, q2 and r together. What happens to the gain K?",
         "It stays the same", ["It doubles as well", "It falls to half"],
         "Doubling every price doubles the cost of every input sequence. "
         "The cheapest sequence stays the cheapest (T3), so the inputs and the gain stay. Only J doubles. "
         "The trap 'it doubles' reads the weights as gains. They are prices, and only their ratio sets K."),
        (1, "At q1 = 1 and r = 1 you raise the price of speed q2 from 0 to 5. What does the cart do?",
         "Less overshoot, later arrival",
         ["More overshoot, earlier arrival", "Less overshoot, earlier arrival", "No change at all"],
         r"With $q_2 = 0$ the cart arrives after 3.2 s and overshoots by 4.3 %. "
         r"With $q_2 = 5$ it arrives after 9.1 s, without overshoot. A price of speed makes the cart creep. "
         "The trap 'earlier arrival' mixes up arrival and settling. "
         "A small q2 can shorten the settle time, but the arrival never comes sooner."),
        (2, "Without a push, the state doubles at each step (a = 2). You raise the price r of the push "
            "without bound. Where does the pole a − k end?",
         "Near 0.5", ["Near 2.0", "Near 1.0", "Near 0.0"],
         r"A pole outside the unit circle lets the error grow, and then the cost is infinite. "
         r"So LQR keeps the pole inside, even for an expensive push. It moves the pole to the mirror image $1/a = 0.5$. "
         "The trap 2.0 means no push at all, and then the state doubles forever. "
         "A pole near 0.0 is the limit for a cheap push."),
        (2, "With a = 1.2 and q = r = 1, the stairs start at p = 0. What do the prices $p_{j}$ do as j grows?",
         "They grow and settle at p*", ["They grow without end", "They overshoot p*, then fall back"],
         r"Each extra step adds a cost that is never negative, so $p_j$ never falls. "
         r"A stable gain bounds every $p_j$ (T3). A growing, bounded sequence converges (T4), here to $p^* = 1.952$. "
         r"The trap 'without end' looks at $a > 1$ alone. The push keeps the closed loop stable."),
        (3, "The time step is 0.1 s and k1 = 2. Below which speed gain k2 does the loop turn unstable?",
         "0.1", ["0", "0.2", "20"],
         r"The Jury test gives the stable region $k_1 \Delta t / 2 < k_2 < 2 / \Delta t$. "
         r"Here $k_1 \Delta t / 2 = 2 \cdot 0.1 / 2 = 0.1$. At exactly 0.1 the error keeps its size. "
         "The answer 0 ignores the sampling: the black wedge below the edge is unstable. "
         r"The answer 0.2 forgets the factor $1/2$, and 20 is the upper edge $2 / \Delta t$."),
        (3, "You find a stable gain K other than the LQR gain K*. How does its cost J(K) compare with J(K*)?",
         "It is higher", ["It is lower", "It is the same"],
         "LQR has the lowest cost of all input sequences (section 2). "
         r"The inputs $u_t = -K x_t$ are one candidate, so they cannot cost less (T3). "
         "The trap 'lower' expects a stiffer gain to win. In the bowl of section 3, no dot beats the cross."),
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
    # LQR is optimal for every gain, and gain_cost gives inf on and beyond the stability edge.
    # So no seed can make this test fail: false-failure probability 0.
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
    # One grid entry against the summed cost of 4,000 closed-loop steps (no Lyapunov solve): row 7 is k2, column 50 is k1.
    xs, us = rollout(A, B, np.array([[centers[50], centers[::-1][7]]]), x0, 4000)
    assert abs(grid[7, 50] - sum(cost_parts(xs, us, Q, R))) < 1e-9 * grid[7, 50]
    h = 1e-4
    for e in (np.array([[1.0, 0.0]]), np.array([[0.0, 1.0]])):
        slope = (gain_cost(A, B, Q, R, K + h * e, x0)[0] - gain_cost(A, B, Q, R, K - h * e, x0)[0]) / (2 * h)
        assert abs(slope) < 1e-5


@app.function
def test_every_slider_gain_costs_at_least_the_lqr_cost():
    # Every (k1, k2) that the sliders of section 3 can send, rounded like the widget. Four of them lie
    # exactly on the edge k2 = k1 dt / 2, where rounding can put the modulus 1e-16 below 1.
    # There a 20,000-step rollout (no eigenvalues) keeps its size, so J must be inf, never negative.
    cart = cart_setup()
    dt, span, step = cart["dt"], cart["gain_span"], cart["gain_step"]
    A, B = cart_model(dt)
    q1, q2, r = cart["weights3"]
    Q, R, x0 = np.diag([q1, q2]), np.array([[r]]), cart["x0"]
    best = cart_lqr(q1, q2, r)["J"]
    edge = []
    for k1 in slider_values(step, span, step):
        for k2 in slider_values(0.0, span, step):
            J, radius = gain_cost(A, B, Q, R, np.array([[k1, k2]]), x0)
            assert J == math.inf or J >= best - 1e-9
            assert math.isfinite(J) == jury_stable(k1, k2, dt)
            if loop_kind(radius) == "edge":
                edge.append((k1, k2))
    assert edge == [(1.0, 0.05), (2.0, 0.1), (3.0, 0.15), (4.0, 0.2)]
    for k1, k2 in edge:
        s = np.abs(rollout(A, B, np.array([[k1, k2]]), x0, 20_000)[0][:, 0])
        assert 0.99 < np.max(s[-1000:]) / np.max(s[:1000]) < 1.01


@app.function
def test_cost_is_finite_exactly_inside_the_jury_region():
    # The Jury test (from the trace and the determinant) against the eigenvalues inside gain_cost.
    # This grid stays off the edges; test_every_slider_gain_costs_at_least_the_lqr_cost covers the exact edges.
    for dt in (0.1, 0.05):
        A, B = cart_model(dt)
        Q, R, x0 = np.diag([1.0, 0.0]), np.array([[1.0]]), np.array([1.0, 0.0])
        for k1 in np.linspace(-0.47, 4.03, 19):
            for k2 in np.linspace(-0.51, 2.3 / dt, 23):
                finite = math.isfinite(gain_cost(A, B, Q, R, np.array([[k1, k2]]), x0)[0])
                assert finite == jury_stable(k1, k2, dt)


@app.function
def test_cart_model_is_the_exact_sampled_double_integrator():
    # Zero-order hold: (A, B) are blocks of exp(M dt) with M = [[0, 1, 0], [0, 0, 1], [0, 0, 0]]
    # (state s, v and the held push u). A Taylor series of exp gives it; M^3 = 0 makes it exact.
    for dt in (0.1, 0.05, 0.7):
        M = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]]) * dt
        E, term = np.eye(3), np.eye(3)
        for k in range(1, 12):
            term = term @ M / k
            E = E + term
        A, B = cart_model(dt)
        assert np.max(np.abs(E[:2, :2] - A)) < 1e-15 and np.max(np.abs(E[:2, 2:] - B)) < 1e-15


@app.function
def test_doubling_all_weights_keeps_the_gain_and_doubles_the_price():
    # Two separate Riccati iterations. The equation is linear in (P, Q, R) together, so P(2Q, 2R) = 2 P(Q, R).
    A, B = cart_model(0.1)
    for q1, q2, r in [(1.0, 0.0, 1.0), (0.3, 2.0, 0.05), (10.0, 5.0, 10.0)]:
        Q, R = np.diag([q1, q2]), np.array([[r]])
        P, K, _ = solve_dare(A, B, Q, R)
        P2, K2, _ = solve_dare(A, B, 2 * Q, 2 * R)
        assert np.max(np.abs(K2 - K)) < 1e-9 * np.max(np.abs(K))
        assert np.max(np.abs(P2 - 2 * P)) < 1e-9 * np.max(np.abs(P))


@app.function
def test_settle_arrival_and_overshoot_of_known_sequences():
    # A geometric decay rho^t first enters the band b at t = ceil(ln b / ln rho) and stays inside.
    # The sign flip (-rho)^t has the same times and passes the target by rho at t = 1.
    dt, band = 0.1, 0.02
    for rho in (0.9, 0.5, 0.99):
        t = math.ceil(math.log(band) / math.log(rho))
        for sign in (1.0, -1.0):
            xs = np.stack([(sign * rho) ** np.arange(3000), np.zeros(3000)], axis=1)
            assert abs(arrival_time(xs, dt, band) - t * dt) < 1e-9
            assert abs(settle_time(xs, dt, band) - t * dt) < 1e-9
            assert abs(overshoot(xs) - (rho if sign < 0 else 0.0)) < 1e-12
    # A path that enters the band at step 2, leaves it at step 3 (5 % past the target) and returns.
    xs = np.array([[1.0, 0.0], [0.5, 0.0], [0.01, 0.0], [-0.05, 0.0], [0.001, 0.0], [0.0, 0.0]])
    assert abs(arrival_time(xs, dt, band) - 0.2) < 1e-12 and abs(settle_time(xs, dt, band) - 0.4) < 1e-12
    assert abs(overshoot(xs) - 0.05) < 1e-12


@app.function
def test_without_a_speed_price_the_overshoot_is_that_of_obc_example_3_4():
    # OBC Example 3.4, p.3-14 (continuous time): Q = diag(q^2, 0), R = 1 gives the damping ratio 1/sqrt(2)
    # for every q, so the overshoot is exp(-pi zeta / sqrt(1 - zeta^2)) = e^-pi. The sampled cart stays
    # within 0.1 percentage point of it over the slider box of section 1, always outside the band.
    # A price of speed q2 delays the arrival and shrinks the overshoot.
    band = cart_setup()["band"]
    for q1 in (0.1, 1.0, 10.0):
        for r in (0.05, 1.0, 10.0):
            runs = [cart_lqr(q1, q2, r, n=1000) for q2 in (0.0, 0.5, 2.0, 5.0)]
            assert abs(runs[0]["overshoot"] - math.exp(-math.pi)) < 1e-3 and runs[0]["overshoot"] > band
            assert all(a["arrive"] <= b["arrive"] for a, b in zip(runs, runs[1:]))
            assert all(a["overshoot"] >= b["overshoot"] for a, b in zip(runs, runs[1:]))


@app.function
def test_the_stairs_grow_and_stay_below_the_cost_of_any_stable_gain():
    # p_j, the lowest cost with j steps left, never falls. A stable gain k costs (q + r k^2) / (1 - (a - k)^2)
    # from x = 1 (a geometric sum), and no p_j exceeds it. Growing and bounded: the stairs converge to p*.
    for a, q, r in [(1.2, 1.0, 1.0), (2.0, 0.05, 20.0), (0.5, 2.0, 0.3)]:
        ps = scalar_iterates(a, q, r, 400)
        assert np.all(np.diff(ps) >= -1e-12 * ps[-1])
        for k in np.linspace(a - 0.99, a + 0.99, 23):
            assert np.max(ps) <= (q + r * k * k) / (1.0 - (a - k) ** 2) * (1 + 1e-12)
        assert abs(ps[-1] - scalar_lqr(a, q, r)["p"]) < 1e-9 * ps[-1]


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
def test_with_a_equal_to_1_the_price_is_the_predicted_kalman_variance():
    # Duality with notebook 06: iterate the Kalman variance (predict adds q, update with noise r).
    # The price is the predicted variance, just before an update, not the updated variance.
    for q, r in [(0.5, 2.0), (0.01, 5.0), (3.0, 0.1)]:
        var = 10.0
        for _ in range(5000):
            var = var + q
            var = var * r / (var + r)
        p_bar = var + q
        assert abs(scalar_lqr(1.0, q, r)["p"] - p_bar) < 1e-9 * p_bar


@app.function
def test_repository_and_obc_gains():
    # fundamentals/closed_loop/README.md section 13:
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


@app.function
def test_quiz_answers():
    # Footing: one LQR step with A = B = R = P = 1 is the bowl u^2 + (1 + u)^2. Its best push is -0.5 and its
    # least value 0.5. A grid of step 1e-4 agrees, and the pushes -1 and 0 both cost 1. All tests here are
    # deterministic: none can fail by chance.
    one, zero = np.array([[1.0]]), np.zeros((1, 1))
    assert abs(lqr_gain(one, one, one, one)[0, 0] - 0.5) < 1e-12
    assert abs(riccati_step(one, one, zero, one, one)[0, 0] - 0.5) < 1e-12
    u = np.linspace(-2.0, 1.0, 30_001)
    c = u**2 + (1.0 + u) ** 2
    assert abs(u[np.argmin(c)] + 0.5) < 1e-9 and abs(np.min(c) - 0.5) < 1e-9
    for push in (-1.0, 0.0):
        assert abs(push**2 + (1.0 + push) ** 2 - 1.0) < 1e-15
    # Footing: e(t+1) = a e(t) dies out exactly for -1 < a < 1 (400 steps without a push); a gap of 8 that
    # shrinks by the factor 0.5 per step is 1 after 3 steps.
    for a in (-0.9, -0.5, 0.5, 0.9):
        assert abs(rollout(np.array([[a]]), one, zero, np.array([1.0]), 400)[0][-1, 0]) < 1e-15
    for a in (-2.0, -1.1, 1.1):
        assert abs(rollout(np.array([[a]]), one, zero, np.array([1.0]), 400)[0][-1, 0]) > 1e15
    assert 8.0 * 0.5**3 == 1.0
    # Section 1: doubling q1, q2 and r keeps K and doubles J. Raising q2 from 0 to 5 (q1 = r = 1) moves the
    # arrival from 3.2 s to 9.1 s and the overshoot from 4.3 % to 0; q2 = 0.5 settles sooner but arrives later.
    base, twice = cart_lqr(1.0, 0.0, 1.0), cart_lqr(2.0, 0.0, 2.0)
    assert np.max(np.abs(twice["K"] - base["K"])) < 1e-9 and abs(twice["J"] - 2 * base["J"]) < 1e-9 * base["J"]
    free, some, slow = (cart_lqr(1.0, q2, 1.0, n=1000) for q2 in (0.0, 0.5, 5.0))
    assert abs(free["arrive"] - 3.2) < 1e-9 and abs(slow["arrive"] - 9.1) < 1e-9
    assert abs(100 * free["overshoot"] - 4.3) < 0.05 and slow["overshoot"] == 0.0
    assert some["settle"] < free["settle"] and some["arrive"] > free["arrive"]
    # Section 2: with a = 2 an expensive push puts the pole near 1/a = 0.5, a cheap push near 0. With a = 1.2 and
    # q = r = 1 the stairs never fall (up to rounding), never pass p* = 1.952 and settle there.
    assert abs(scalar_lqr(2.0, 1.0, 1e8)["pole"] - 0.5) < 1e-6 and pole_limit(2.0) == 0.5
    assert abs(scalar_lqr(2.0, 1.0, 1e-8)["pole"]) < 1e-6
    ps, p_star = scalar_iterates(1.2, 1.0, 1.0, 200), scalar_lqr(1.2, 1.0, 1.0)["p"]
    assert np.all(np.diff(ps) >= -1e-12 * p_star) and np.max(ps) <= p_star * (1 + 1e-12)
    assert abs(ps[-1] - p_star) < 1e-12 and abs(p_star - 1.952) < 5e-4
    # Section 3: with dt = 0.1 and k1 = 2 the loop is unstable below k2 = 0.1, on the edge at 0.1 and stable
    # above; the upper edge is 2/dt = 20. Three gains other than K* all cost more than J(K*).
    cart = cart_setup()
    A, B = cart_model(cart["dt"])
    q1, q2, r = cart["weights3"]
    Q, R = np.diag([q1, q2]), np.array([[r]])
    assert cart["dt"] == 0.1 and abs(jury_edge(2.0, 0.1) - 0.1) < 1e-15 and abs(2.0 / 0.1 - 20.0) < 1e-12
    kinds = [loop_kind(gain_cost(A, B, Q, R, np.array([[2.0, k2]]), cart["x0"])[1]) for k2 in (0.05, 0.1, 0.15)]
    assert kinds == ["unstable", "edge", "stable"]
    assert jury_stable(2.0, 19.9, 0.1) and not jury_stable(2.0, 20.1, 0.1)
    best = cart_lqr(q1, q2, r)
    for K in (np.array([[2.0, 1.0]]), best["K"] + 0.05, best["K"] * np.array([[1.5, 0.8]])):
        assert gain_cost(A, B, Q, R, K, cart["x0"])[0] > best["J"]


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
    WEIGHT = {"light": "#a23b78", "dark": "#f08bc2"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    return MODEL, ObservablePlot, TangleLatex, WEIGHT, mo


@app.cell(hide_code=True)
def _(mo):
    _cart = cart_setup()
    mo.md(rf"""
    # LQR: cost weights, the Riccati equation and the closed loop

    A robot cart on a rail must stop at its target. With a hard push the cart arrives fast, but the push costs energy.
    The linear quadratic regulator (LQR) writes both wishes as one cost and finds the best feedback gain.
    This notebook lets you move every number of that trade.

    | Where this idea lives in the repository | File |
    |---|---|
    | LQR lesson 3, PoRA section 3.2 | [`fundamentals/closed_loop/README.md`](../../fundamentals/closed_loop/README.md) |
    | The Riccati step and the LQR solvers | [`fundamentals/closed_loop/lqr.py`](../../fundamentals/closed_loop/lqr.py) |

    Notation: the state $x_t = (s_t, v_t)$ holds the position $s_t$ and the speed $v_t$.
    The input $u_t$ is the push, an acceleration. It stays constant for one time step $\Delta t = {_cart["dt"]}$ s.
    Then the cart moves exactly: $s_{{t+1}} = s_t + \Delta t\, v_t + \Delta t^2 u_t / 2$ and $v_{{t+1}} = v_t + \Delta t\, u_t$.
    In the form $x_{{t+1}} = A x_t + B u_t$ of PoRA (3.17), this gives

    $$A = \begin{{pmatrix}} 1 & \Delta t \\ 0 & 1 \end{{pmatrix}}, \qquad B = \begin{{pmatrix}} \Delta t^2/2 \\ \Delta t \end{{pmatrix}}.$$

    This is the exact sampling of $\ddot s = u$ with a held push, Åström and Wittenmark, *Computer-Controlled Systems*, chapter 2.
    The cart starts {_cart["x0"][0]:.0f} m from the target, at rest.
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
    ## 1. The cost: a price for error, a price for effort

    Which gain should the cart use? A hard push brings it in fast, but the push costs energy.
    A soft push saves energy, but the error lasts longer. No gain wins on both counts.
    So LQR does not ask you for a gain. It asks what you care about.
    At each step the error $x_t^\top Q x_t$ costs, and the push $u_t^\top R\, u_t$ costs.
    Here $Q = \operatorname{diag}(q_1, q_2)$ and $R = r$, so the error costs $q_1 s_t^2 + q_2 v_t^2$ and the push costs $r\,u_t^2$.
    The cost $J$ adds both over all future steps, PoRA (3.21). LQR finds the inputs with the lowest $J$.
    No other inputs cost less (T3).
    They turn out to be a fixed gain times the state: $u_t = -K x_t$. Section 2 shows where $K$ comes from.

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
                "nq1": {"text": "price of the squared distance", "side": "top"},
                "nq2": {"text": "price of the squared speed", "side": "bottom"},
                "nr": {"text": "price of the squared push", "side": "top"},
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
    _old = design if _v0 == _v else cart_lqr(_v0["q1"], _v0["q2"], _v0["r"], n=_n)

    def _rows(run, key):
        _values = run["xs"][: _n + 1, 0] if key == "s" else run["us"][:_n, 0]
        return [{"t": round(i * _dt, 2), key: float(x)} for i, x in enumerate(_values)]

    position_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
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
            width, height,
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
                The band is {100 * _cart["band"]:.0f} % of the start distance around the target.
                The cart arrives in the band after {design["arrive"]:.1f} s and stays in it after {design["settle"]:.1f} s.
                Its overshoot past the target is {100 * design["overshoot"]:.1f} % of the start distance.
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
    # The same cart without a price of speed; 1,000 steps (100 s) hold its arrival and overshoot.
    _free = design if _v["q2"] == 0 else cart_lqr(_v["q1"], 0.0, _v["r"], n=1000)
    mo.md(rf"""
    **Analogy.** You carry a full cup of coffee to your desk: hurry, and hard steps spill coffee.
    $Q$ prices the wait, and $R$ prices the spills.

    **Do.** Predict first, then drag to check:

    1. Double all three weights $q_1$, $q_2$ and $r$. Does the motion change?
    2. Drag $r$ down to 0.05. How big is the first push? When does the cart arrive?
    3. Click Reset. Raise $q_2$ to 0.5, then to 5. Does the cart arrive sooner or later? Does it overshoot?

    **Observe.** The error part is $\sum x_t^\top Q x_t = {design["error"]:.3f}$ and the effort part is $\sum r\,u_t^2 = {design["effort"]:.3f}$.
    Their sum, ${design["error"] + design["effort"]:.3f}$, equals $x_0^\top P x_0 = {design["J"]:.3f}$.
    The price matrix $P$ knows the total cost before the cart moves.
    Double all three weights, and the gain stays $K = [{_twice["K"][0, 0]:.3f},\ {_twice["K"][0, 1]:.3f}]$.
    Only the cost doubles, to $J = {_twice["J"]:.3f}$.

    With $q_2 = 0$ the cart arrives after {_free["arrive"]:.1f} s and overshoots by {100 * _free["overshoot"]:.1f} %.
    For every $q_1$ and $r$ of the sliders this overshoot is larger than the band (fourth derivation).
    A small $q_2$ pulls the overshoot into the band, so the settle time can drop at first.
    A large $q_2$ makes the cart creep, so it arrives later.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_cost = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_cost])
    return (check_cost,)


@app.cell(hide_code=True)
def _(check_cost, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_cost.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. The Riccati equation: the price of the future

    Section 1 used a price matrix $P$ and a gain $K$. Where do they come from?
    A sum over all future steps is hard to minimize at once. Bellman (T2) cuts it after the first step.
    Suppose the best cost from the state $x$ is a price $x^\top P x$.
    One step of dynamic programming adds today's cost to the price of tomorrow and picks the best push.
    That sum is a bowl in the push, so the best push has a zero gradient (T1).
    The result is again a quadratic price, and its matrix is the right side of the Riccati equation:

    $$P = A^\top P A - A^\top P B\,(R + B^\top P B)^{-1} B^\top P A + Q.$$

    Start with $P = 0$ and repeat. Each step adds one step of horizon, PoRA (3.19).
    The price grows with each step. But it stays below the cost of any gain that makes the error die out (T3).
    A growing, bounded sequence converges (T4).
    So the steps converge if such a gain exists, and the limit solves the equation, PoRA (3.22).

    Does the limit give a loop that settles? One number shows it best.
    Here the state is one number: $x_{t+1} = a\,x_t + u_t$. Then $P$ is one number $p$, and the price of the state $x$ is $p\,x^2$.
    The push $u_t = -k\,x_t$ gives $x_{t+1} = (a - k)\,x_t$. The factor $a - k$ is the closed-loop pole.
    If its size is below 1, the error dies out (T5).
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
                # One pixel per step: a drag from 1 to 20 is 380 px, not 2,660 px.
                "r": {"value": 1.0, "min_value": 0.05, "max_value": 20, "step": 0.05, "digits": 2, "color": WEIGHT,
                      "pixels_per_step": 1},
                "q": {"value": 1.0, "min_value": 0.05, "max_value": 5, "step": 0.05, "digits": 2, "color": WEIGHT},
            },
            notes={
                "na": {"text": "factor per step, no push", "side": "top"},
                "nr": {"text": "price of the squared push", "side": "bottom"},
                "nq": {"text": "price of the squared error", "side": "top"},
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
            width, height,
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
            width, height,
            x: { type: "log", label: "price of effort r", domain: [0.01, 100], ticks: [0.01, 0.1, 1, 10, 100], tickFormat: "~g" },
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
                Left: the right side $f(p)$ (blue) meets the diagonal $y = p$ (gray) at $p^* = {price["p"]:.4f}$ (black dot).
                The blue stairs start at $p = 0$. Each stair adds one step of horizon.
                A move up to the blue curve is one Riccati step. A move across to the diagonal makes the result the next input.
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
    **Analogy.** A phone bill halves every month, and each stair adds one more month to the total.
    The total grows, but the far months cost little, so it settles.

    **Do.** Predict first, then drag to check:

    1. Set $a$ to 1.5: alone, the state grows by half at each step. Does $p^*$ stay finite?
    2. Keep $a = 1.5$ and drag $r$ up to 20. Where does the pole go? Compare it with $1/a$.
    3. Drag $r$ down to 0.05. What happens to the gain $k$ and to the pole?

    **Observe.** Now $p^* = {price["p"]:.4f}$, the gain is $k = a\,p^*/(r + p^*) = {price["k"]:.4f}$, and the pole is $a - k = {price["pole"]:.4f}$.
    Without a push, each step multiplies the state by $a = {_v["a"]:.2f}$.
    The stairs reach $p^*$ to six digits after {_steps} steps.
    Near $p^*$ each stair shrinks the gap by the factor ${_factor:.4f}$.
    That is close to $(a - k)^2 = {price["pole"] ** 2:.4f}$, the slope of $f$ at $p^*$.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_riccati = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_riccati])
    return (check_riccati,)


@app.cell(hide_code=True)
def _(check_riccati, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_riccati.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    _cart = cart_setup()
    _q1, _q2, _r = _cart["weights3"]
    mo.md(rf"""
    ## 3. The closed loop: try to beat $u = -Kx$

    Section 1 claimed that no inputs cost less than those of LQR. Can a gain of your own do better?
    To compare, every gain needs its own cost.
    The price gives the gain: $K = (R + B^\top P B)^{{-1}} B^\top P A$, PoRA (3.23).
    The law $u_t = -K x_t$ closes the loop: $x_{{t+1}} = (A - BK)\,x_t$.
    Any other gain $K$ has a cost too. Suppose every eigenvalue of $A - BK$ lies inside the unit circle.
    Then the error dies out (T5). The cost is $x_0^\top P_K x_0$, and the price $P_K$ solves the Lyapunov equation

    $$P_K = Q + K^\top R K + (A - BK)^\top P_K (A - BK).$$

    Otherwise the error does not die out, and the cost is infinite.
    The inputs of any gain are one candidate for the LQR minimum (T3).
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
    _span, _step = cart_setup()["gain_span"], cart_setup()["gain_step"]
    gain = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"u_t &= -\begin{pmatrix} \note{nk1}{\tangle{k1}} & \note{nk2}{\tangle{k2}} \end{pmatrix} x_t \\"
                r"x_{t+1} &= (A - BK)\, x_t"
                r"\end{aligned}"
            ),
            parameters={
                "k1": {"value": 2.0, "min_value": _step, "max_value": _span, "step": _step, "digits": 2, "color": WEIGHT},
                "k2": {"value": 1.0, "min_value": 0.0, "max_value": _span, "step": _step, "digits": 2, "color": WEIGHT},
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
            width, height,
            x: { domain: [0, span], label: "k1: push per meter" },
            y: { domain: [0, span], label: "k2: push per m/s" },
            color: { type: "log", domain: [1, 10], range: ["#ffffff", "#5f5f5f"], clamp: true, legend: true,
                     label: "cost of K / cost of LQR", width: 320, marginLeft: 14, ticks: [1, 2, 5, 10], tickFormat: "d" },
            marks: [
                Plot.raster(v, { width: n, height: n, x1: 0, y1: span, x2: span, y2: 0, imageRendering: "auto" }),
                Plot.contour(v, { width: n, height: n, x1: 0, y1: span, x2: span, y2: 0,
                                  thresholds: [1.1, 1.5, 2, 4], stroke: "#999999", fill: "none", strokeWidth: 0.8 }),
                Plot.areaY(wedge, { x: "k1", y1: 0, y2: "k2", fill: "#222222" }),
                Plot.text([label], { x: "k1", y: "k2", text: () => "unstable", textAnchor: "end",
                                     fontSize: 10, fontWeight: "bold", fill: "white" }),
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
            # The label sits inside the black wedge, at its thick end.
            "label": {"k1": 0.985 * landscape["span"], "k2": 0.45 * jury_edge(landscape["span"], _cart["dt"])},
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
            width, height,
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
                In the black wedge below the line $k_2 = k_1 \Delta t / 2$ the loop is unstable. On the line itself the error keeps its size.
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
    _kind = loop_kind(trial["radius"])
    if _kind == "stable":
        _verdict = (
            rf"Your gain costs $J(K) = {trial['J']:.3f}$. That is {100 * (trial['J'] / game['J'] - 1):.1f} % above"
            rf" $J(K^*) = {game['J']:.3f}$. The eigenvalues of $A - BK$ have the largest modulus {trial['radius']:.4f}."
        )
    elif _kind == "edge":
        _verdict = (
            rf"Your gain sits on the stability edge. The eigenvalues of $A - BK$ have the modulus {trial['radius']:.4f}."
            r" The error neither dies out nor grows, so the cost is infinite."
        )
    else:
        _verdict = (
            rf"Your gain makes the loop unstable. The eigenvalues of $A - BK$ have the largest modulus {trial['radius']:.4f}."
            r" The error grows, and the cost is infinite."
        )
    mo.md(rf"""
    **Analogy.** Turn a shower tap hard, and the water swings between hot and cold, but a soft turn makes you wait.
    The gray bowl shows every way to turn the tap, and LQR sits at its bottom.

    **Do.** Predict first, then drag to check:

    1. Can any dot beat the cross? Drag $k_1$ and $k_2$ and watch the cost.
    2. Click Reset. Drag $k_2$ down to 0.1, then to 0. What does the cart do each time?
    3. Click Reset, then drag $k_1$ up to 4. Is a harder push always better?

    **Observe.** {_verdict}
    Below 1 the error dies out. At 1 it keeps its size. Above 1 it grows.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_loop = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_loop])
    return (check_loop,)


@app.cell(hide_code=True)
def _(check_loop, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_loop.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: the Riccati equation is one step of dynamic programming": mo.md(r"""
            Why only one step? Bellman (T2): the best cost is the best choice of today's input plus the best cost after it.
            Suppose the cost after this step is the price $x^\top P x$. The cost of the input $u$ from the state $x$ is

            $$c(u) = x^\top Q x + u^\top R u + (Ax + Bu)^\top P\,(Ax + Bu).$$

            Why set the slope to zero? It is a bowl in $u$, and a bowl is lowest where its gradient is zero (T1).
            Set its slope to zero: $2Ru + 2B^\top P (Ax + Bu) = 0$. Thus

            $$u = -(R + B^\top P B)^{-1} B^\top P A\, x = -Kx.$$

            Why put $u$ back? The result is the best cost from $x$, and it must again be a price of the same form.
            Put this $u$ back into $c(u)$. Expand the last term and collect the terms in $K$:

            $$c(-Kx) = x^\top \big(Q + A^\top P A - 2 A^\top P B K + K^\top (R + B^\top P B) K\big)\, x.$$

            The gain obeys $(R + B^\top P B) K = B^\top P A$.
            So the last term is $x^\top K^\top B^\top P A\, x = x^\top A^\top P B K\, x$, and one of the two middle terms cancels:

            $$c(-Kx) = x^\top \big(Q + A^\top P A - A^\top P B\,(R + B^\top P B)^{-1} B^\top P A\big)\, x.$$

            The matrix in the brackets is the right side of the Riccati equation, PoRA (3.19).
            The test `test_one_bellman_step_gives_the_riccati_right_side` finds the best $u$ by brute force.
            The test `test_riccati_iteration_matches_the_eigenvector_solution` solves the equation by a second method.
            That method uses eigenvectors, Pappas, Laub and Sandell, IEEE TAC 25(4), 1980.
            """),
            "Derivation: the scalar price, its slope and the mirror pole": mo.md(r"""
            Why go down to one number? Then the price, the gain and the pole all have a closed form.
            This derivation is ours. It starts from PoRA (3.22). With $A = a$ and $B = 1$ the equation reads

            $$p = a^2 p - \frac{(ap)^2}{r + p} + q = q + \frac{a^2 r\,p}{r + p}.$$

            Multiply by $r + p$:

            $$p^2 + \big(r(1 - a^2) - q\big)\,p - q\,r = 0.$$

            The two roots multiply to $-q\,r < 0$, so exactly one root is positive. The gain and the pole are

            $$k = \frac{a\,p}{r + p}, \qquad a - k = \frac{a\,r}{r + p}.$$

            The price obeys $p\,(1 - (a - k)^2) = q + r\,k^2 > 0$. So the pole always lies inside the unit circle.

            Why do the stairs converge? Costs are never negative, so a longer horizon never costs less: $p_{j+1} \ge p_j$.
            A stable gain $k$ costs $(q + r\,k^2)/(1 - (a - k)^2)$ from $x = 1$, and no $p_j$ exceeds that cost (T3).
            A growing, bounded sequence converges (T4).
            Why look at the slope? Near $p^*$ each stair multiplies the gap by the slope of the right side.
            The slope of the right side is $f'(p) = a^2 r^2 / (r + p)^2$, which equals $(a - k)^2$ at $p^*$.
            That slope sets the speed of the stairs.

            Why can the pole not stay at $a > 1$ for an expensive push? The error would grow, and its cost would be infinite.
            For large $r$ and $a > 1$, the price grows like $p \approx r\,(a^2 - 1)$, so the pole tends to $1/a$.
            The point $1/a$ is the mirror image of $a$ in the unit circle.
            For $a = 1$ the equation is $p^2 - q\,p - q\,r = 0$.
            That is the steady predicted variance $\bar P_\infty$ of [notebook 06](06_kalman_1d.py), just before each update.
            Control and estimation share one equation.
            Tests: `test_scalar_closed_form_is_the_limit_of_the_iteration`, `test_the_stairs_grow_and_stay_below_the_cost_of_any_stable_gain`,
            `test_the_slope_at_the_fixed_point_is_the_squared_pole`, `test_expensive_control_mirrors_the_unstable_pole`
            and `test_with_a_equal_to_1_the_price_is_the_predicted_kalman_variance`.
            """),
            "Derivation: the cost of any gain, and the stability edge": mo.md(r"""
            Why a sum of powers? Under a fixed gain, each step multiplies the state by the same matrix $A - BK$.
            With $u = -Kx$ the state follows $x_t = (A - BK)^t x_0$. Each step costs $x_t^\top (Q + K^\top R K)\, x_t$.
            Suppose every eigenvalue of $A - BK$ lies inside the unit circle. Then $x_t$ dies out (T5), and the sum is finite:

            $$J(K) = x_0^\top P_K x_0, \qquad P_K = \sum_{t=0}^{\infty} \big((A - BK)^\top\big)^t (Q + K^\top R K)\,(A - BK)^t.$$

            Split off the first term of the sum: $P_K = Q + K^\top R K + (A - BK)^\top P_K (A - BK)$.
            This is the Lyapunov equation, Åström and Wittenmark, *Computer-Controlled Systems*, chapter 3.
            If an eigenvalue lies on or outside the circle, the error of the cart does not die out. The cost is infinite.
            The Lyapunov equation can then still have a solution, and $x_0^\top P_K x_0$ can even be negative. That number is not the cost.
            For the LQR gain, $P_K$ equals the Riccati solution $P$.
            Every other gain costs more, because LQR is the best of all input sequences, not only of linear laws (T3).

            Why look for the edge? Gains beyond it have an infinite cost, so the bowl ends there.
            For the sampled cart of the notation paragraph,

            $$A - BK = \begin{pmatrix} 1 - k_1 \Delta t^2/2 & \Delta t - k_2 \Delta t^2/2 \\ -k_1 \Delta t & 1 - k_2 \Delta t \end{pmatrix}.$$

            It has the trace $2 - k_1 \Delta t^2/2 - k_2 \Delta t$ and the determinant $1 - k_2 \Delta t + k_1 \Delta t^2/2$.
            The Jury test of $z^2 - \text{trace}\, z + \text{det}$ gives the stable region: $k_1 > 0$ and $k_1 \Delta t/2 < k_2 < 2/\Delta t$.
            Source of the Jury test: Åström and Wittenmark, *Computer-Controlled Systems*, chapter 3.
            On the edge $k_2 = k_1 \Delta t / 2$ the determinant is 1.
            Inside the slider box the eigenvalues on this edge are a complex pair on the unit circle. So the error keeps its size.
            Tests: `test_price_matches_the_simulated_cost`, `test_no_gain_beats_lqr`, `test_every_slider_gain_costs_at_least_the_lqr_cost`
            and `test_cost_is_finite_exactly_inside_the_jury_region`.
            `test_cart_model_is_the_exact_sampled_double_integrator` checks $A$ and $B$.
            The gains of the repository lesson and of OBC come out again in `test_repository_and_obc_gains`.
            """),
            "Derivation: the overshoot without a price of speed": mo.md(rf"""
            Why is the overshoot the same for every $q_1$ and $r$? The continuous-time cart answers it in closed form.
            OBC Example 3.4 solves the continuous-time cart: $Q = \operatorname{{diag}}(q^2, 0)$ and $R = 1$ give $K = [q,\ \sqrt{{2q}}]$.
            The closed loop $\ddot s + \sqrt{{2q}}\,\dot s + q\,s = 0$ has the damping ratio $\zeta = 1/\sqrt 2$ for every $q$.
            From $s = 1$ at rest, its overshoot is $e^{{-\pi \zeta / \sqrt{{1 - \zeta^2}}}} = e^{{-\pi}} = {100 * math.exp(-math.pi):.1f}$ %.
            Why divide by $r$? Scaling the cost keeps the best inputs (T3, section 1).
            Divide the cost by $r$: with $q_2 = 0$ the cart of section 1 is this example with $q = \sqrt{{q_1/r}}$.
            Over the slider box, the sampled cart stays within 0.1 percentage point of this overshoot. So the cart always leaves the band again.
            Test: `test_without_a_speed_price_the_overshoot_is_that_of_obc_example_3_4`.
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
                    In section 3, no dot beats the cross.
                    A stiff gain $k_1$ with too little speed gain $k_2$ even makes the sampled loop unstable: the black wedge.
                    """)
                }
            ),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread sections 1 and 3, and the first and third derivations.
            Then read lesson 3 of [`fundamentals/closed_loop/README.md`](../../fundamentals/closed_loop/README.md).
            Its source is the section "Discrete-time LQR" of [PoRA chapter 3](https://porabook.com/book/closed-loop-control/), equations (3.17) to (3.23).
            For a second view, read OBC chapter 3, Theorem 3.2 and Example 3.4.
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
