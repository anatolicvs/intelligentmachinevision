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

    These are Euler steps: the input u_t changes v_{t+1} and reaches the position only at p_{t+2}.
    Returns A and B of x_{t+1} = A x_t + B u_t.
    """
    return np.array([[1.0, 1.0], [0.0, 1.0]]), np.array([[0.0], [1.0]])


@app.function
def numbers():
    """The fixed numbers of this notebook.

    Problem 4 of PoRA chapter 3 (section 8 of the closed-loop lesson) gives the start x0, r = 10, N = 3,
    the input limit 1 and 20 steps. The state limits x_lower <= x <= x_upper are those of the lesson code
    (fundamentals/closed_loop/demo.py). Section 2 starts the cart at rest. Its plots show steps_2 steps.
    Its numbers come from long_2 steps, so both carts settle (test_section_2_runs_settle_inside_the_long_run).
    """
    return {"x0": (-5.5, 3.0), "r": 10.0, "N": 3, "u_max": 1.0, "x_lower": (-6.0, -5.0), "x_upper": (1.0, 5.0),
            "steps": 20, "steps_2": 40, "long_2": 200, "n_max": 20}


@app.function
def tex_matrix(M, digits=0, small=False):
    """A matrix as LaTeX text: bmatrix, or a small matrix in brackets that fits into a line of text."""
    body = r" \\ ".join(" & ".join(f"{float(v):.{digits}f}" for v in row) for row in np.atleast_2d(M))
    if small:
        return r"\left[\begin{smallmatrix} " + body + r" \end{smallmatrix}\right]"
    return r"\begin{bmatrix} " + body + r" \end{bmatrix}"


@app.function
def riccati_step(P_next, r):
    """One step back of the Riccati recursion with Q = I and R = r, PoRA Eq. 3.19 and 3.20.

    K = (R + B'P B)^-1 B'P A and P = Q + A'P A - A'P B K, with P = P_next on the right.
    Returns (K, P) of the step before P_next.
    """
    A, B = cart_model()
    K = np.linalg.solve(r + B.T @ P_next @ B, B.T @ P_next @ A)
    P = np.eye(2) + A.T @ P_next @ A - A.T @ P_next @ B @ K
    return K, 0.5 * (P + P.T)


@app.function
def riccati_backward(P_end, r, N):
    """The N-step recursion of a plan from P_N = P_end. Returns the gains K_0 ... K_{N-1} and P_0 ... P_N.

    The index k counts plan steps. The lesson has the same recursion: fundamentals/closed_loop/lqr.py, lqr_discrete_finite.
    """
    Ks, Ps = [None] * N, [None] * (N + 1)
    Ps[N] = np.asarray(P_end, dtype=float)
    for k in reversed(range(N)):
        Ks[k], Ps[k] = riccati_step(Ps[k + 1], r)
    return Ks, Ps


@app.function
def dare(r, _cache={}):
    """P_inf: repeat the Riccati step from P = 0 until P stops changing. The limit solves the DARE (PoRA Eq. 3.22).

    The result stays in a small cache, because section 2 needs it at every drag. Treat it as read-only.
    """
    key = float(r)
    if key not in _cache:
        if len(_cache) > 64:
            _cache.clear()
        P = np.zeros((2, 2))
        for _ in range(100_000):
            _, P_new = riccati_step(P, r)
            if np.max(np.abs(P_new - P)) <= 1e-13 * np.max(np.abs(P_new)):
                break
            P = P_new
        else:
            raise RuntimeError("The Riccati recursion did not converge.")
        _cache[key] = P_new
    return _cache[key]


@app.function
def lqr_gain(r):
    """The infinite-horizon LQR: (K_inf, P_inf), with u = -K_inf x."""
    P = dare(r)
    K, _ = riccati_step(P, r)
    return K, P


@app.function
def first_gain(P_end, r, N):
    """K^(N): the gain of the first input of the N-step plan, u_0 = -K^(N) x_0. It is K_0 of riccati_backward.

    MPC without limits applies this gain at every real step t.
    """
    Ks, _ = riccati_backward(P_end, r, N)
    return Ks[0]


@app.function
def spectral_radius(K):
    """rho: the largest |eigenvalue| of A - B K, the long-run rate of the loop x_{t+1} = (A - B K) x_t.

    |x_t|^(1/t) tends to rho. The error decays to 0 only when rho < 1. Single steps can still grow |x_t|.
    """
    A, B = cart_model()
    return float(np.max(np.abs(np.linalg.eigvals(A - B @ K))))


@app.function
def largest_step_growth(xs):
    """The largest factor |x_{t+1}| / |x_t| of one step of a run. Above 1, that step moved the state away from 0."""
    norms = np.linalg.norm(np.asarray(xs, dtype=float), axis=1)
    return float(np.max(norms[1:] / np.maximum(norms[:-1], 1e-300)))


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

    J = sum_k (x_k'x_k + r u_k^2) + x_N'P x_N = |C u - d|^2 is a least-squares problem in u
    (the batch approach of Borrelli, Bemporad and Morari). numpy's lstsq solves it without the limit.
    With the limit, the BVLS method of scipy's lsq_linear (bounded-variable least squares, an active-set
    method of Stark and Parker, 1995) finds the exact minimizer.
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
    """Run u_t = policy(x_t) on the cart for the given number of real steps. Returns the states and the inputs."""
    A, B = cart_model()
    xs, us = [np.asarray(x0, dtype=float)], []
    for _ in range(steps):
        u = float(policy(xs[-1]))
        us.append(u)
        xs.append(A @ xs[-1] + B[:, 0] * u)
    return np.array(xs), np.array(us)


@app.function
def run_feedback(x0, K, steps):
    """The loop u_t = -K x_t. MPC without limits is this loop with K = K^(N)."""
    return closed_loop(x0, lambda x: -(K @ x)[0], steps)


@app.function
def lqr_safe_level(r, u_max):
    """The level c: from each x with x'P_inf x <= c, the LQR loop never asks for more than u_max.

    Along the LQR loop x'P_inf x never grows: the DARE reads P = Q + K'R K + F'P F with F = A - B K.
    On the set z'P_inf z <= c, Cauchy-Schwarz bounds |K z| by sqrt(c K P_inf^-1 K'). So c = u_max^2 / (K P_inf^-1 K').
    Inside this set the LQR plan obeys the limit, so it is also the best plan with the limit, for every N.
    MPC with P = P_inf and clipped LQR then both act as LQR.
    """
    K, P = lqr_gain(r)
    return u_max**2 / float((K @ np.linalg.solve(P, K.T))[0, 0])


@app.function
def run_limited_mpc(x0, r, N, u_max, steps, _cache={}):
    """MPC with the limit and the terminal cost P_inf: plan from the measured state, apply u_0, plan again.

    Returns the states, the inputs and one flag per step: True when the plan meets the limit after its
    first input while it brakes (a planned input at the limit against the planned speed).
    Inside the set of lqr_safe_level the best plan is plain LQR, so the loop skips the solve there.
    test_safe_set_shortcut_equals_the_full_solve checks this shortcut against a solve at every step.
    The results stay in a small cache, so the run before a drag costs nothing while you drag.
    Treat the returned arrays as read-only.
    """
    key = (float(x0[0]), float(x0[1]), float(r), int(N), float(u_max), int(steps))
    if key not in _cache:
        if len(_cache) > 128:
            _cache.clear()
        A, B = cart_model()
        K, P = lqr_gain(r)
        level = lqr_safe_level(r, u_max)
        xs, us, late = [np.asarray(x0, dtype=float)], [], []
        for _ in range(steps):
            x = xs[-1]
            if float(x @ P @ x) <= level:
                u, brakes = -float((K @ x)[0]), False
            else:
                plan = plan_inputs(x, r, P, N, u_max)
                speeds = rollout(x, plan)[:, 1]
                u = float(plan[0])
                brakes = any(abs(plan[k]) >= u_max - 1e-9 and plan[k] * speeds[k] < 0.0 for k in range(1, N))
            us.append(u)
            late.append(brakes)
            xs.append(A @ x + B[:, 0] * u)
        _cache[key] = (np.array(xs), np.array(us), np.array(late, dtype=bool))
    return _cache[key]


@app.function
def run_clipped_lqr(x0, r, u_max, steps):
    """LQR with the input clipped to the limit: u = clip(-K_inf x, -u_max, u_max). This baseline is our own."""
    K, _ = lqr_gain(r)
    return closed_loop(x0, lambda x: np.clip(-(K @ x)[0], -u_max, u_max), steps)


@app.function
def limit_steps(xs, us, u_max):
    """Steps with the input at the limit: (all, while the cart speeds up, while it brakes).

    The input speeds the cart up when it pushes along the speed (u v >= 0, also from rest). It brakes when u v < 0.
    """
    at = np.abs(us) >= u_max - 1e-9
    push = us * xs[:-1, 1] >= 0.0
    return int(np.sum(at)), int(np.sum(at & push)), int(np.sum(at & ~push))


@app.function
def clip_differs(xs, us, r, u_max):
    """For each step of a run: True when its input differs from the clipped LQR input at the same state."""
    K, _ = lqr_gain(r)
    clip = np.clip(-(xs[:-1] @ K.T)[:, 0], -u_max, u_max)
    return np.abs(us - clip) > 1e-7


@app.function
def loop_stage_cost(xs, us, r):
    """The cost that a run pays: the sum of x_t'x_t + r u_t^2 over its steps (run_mpc of the lesson counts the same)."""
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
    """The point that the loop of the 2-step plan without terminal cost approaches: p_0 + v_0 (1 + r).

    Its gain K^(2) = [0, 1/(1 + r)] brakes only the speed, by the factor r/(1 + r) at each step.
    The cart comes ever closer to this point but does not reach it in a finite number of steps.
    """
    return float(x0[0] + x0[1] * (1.0 + r))


@app.function
def overshoot(xs):
    """How far the cart passes the target at p = 0: the largest position above 0 (0 if it never passes).

    Give it a run that has settled. A short window misses a peak that comes later.
    """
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
         "P = $P_{\\mathrm{inf}}$, the solution of the DARE. The Riccati recursion then stays at $P_{\\mathrm{inf}}$, so $K^{N}$ = $K_{\\mathrm{inf}}$ for every N."),
        ("Why does N = 2 without a terminal cost not bring the cart to the target?",
         "The input reaches the position only two steps later. "
         "The gain $K^{2}$ = [0, 1/(1+r)] brakes the speed and ignores the position."),
        ("When does MPC with the limit |$u_{k}$| <= $u_{\\mathrm{max}}$ and P = $P_{\\mathrm{inf}}$ pick the clipped LQR input?",
         "When its plan has no active limit after the first input. The rest of the plan is then plain LQR. "
         "So J is one parabola in $u_{0}$, and the limits cut it at the clip. N = 1 is one such case. "
         "MPC differs only when a plan meets the limit later, for example while braking."),
        ("What problem does linear MPC with input limits solve at each step?",
         "A convex quadratic program: quadratic cost, linear model, box limits on u. "
         "R = r > 0 makes it strictly convex, so it has exactly one minimizer."),
        ("Why can a longer horizon reduce the overshoot under a tight limit?",
         "The tail cost x'$P_{\\mathrm{inf}}$ x assumes braking without a limit, so it underprices the tail. "
         "A longer plan sees that the weak motor cannot brake hard later. So it stops pushing earlier."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "MPC: plan, apply first input, repeat",
         "MPC solves an N-step plan from the measured state, applies only its first input, then plans again."),
        ("T2", "Best cost: today plus best tomorrow",
         r"Bellman: the best cost $V_k$ from plan step $k$ obeys $V_k(x) = \min_u \big(c(x, u) + V_{k+1}(x')\big)$, "
         r"where $u$ leads from $x$ to $x'$."),
        ("T3", "Parabola on an interval: clip vertex",
         r"On an interval $[l, h]$, the parabola $a u^2 + b u$ with $a > 0$ is lowest at its vertex $-b/(2a)$ "
         r"clipped to $[l, h]$."),
        ("T4", "Speed changes by u per step",
         r"In the model of this notebook, $v_{t+1} = v_t + u_t$: each step changes the speed by exactly the input."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("K", "Riccati recursion gives the plan gains", ["T2"]),
        ("L", "Loop runs the first plan gain", ["K", "T1"]),
        ("D", "DARE tail: every horizon gives LQR", ["K", "L"]),
        ("C", "No later limit: MPC equals clip", ["D", "T3"]),
        ("G", "Longer plan brakes early, overshoots less", ["C", "T4"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "LQR gives a price matrix P∞. What does xᵀP∞x tell you about a state x?",
         "The lowest total cost from x", ["The cost of the next step from x", "The cost of the next N steps from x"],
         r"$P_\infty$ is the limit of the Riccati steps. Each step adds one step of horizon, so the limit covers "
         "the whole future. The trap 'next N steps' mixes up the infinite price with a plan of N steps. "
         "If this was new, read [LQR](15_lqr.py), section 2."),
        ("footing", "A cart obeys p(t+1) = p(t) + v(t) and v(t+1) = v(t) + u(t). It starts at rest at p = 0. "
                    "The inputs are u(0) = 1 and u(1) = 0. Where is it at t = 2?",
         "1", ["1.5", "2"],
         r"The input changes $v_1$ to 1, but $p_1 = p_0 + v_0 = 0$. Then $p_2 = p_1 + v_1 = 1$. "
         "The answer 2 lets the input move the position at once. "
         "The answer 1.5 uses the exact model of the LQR notebook. There the push moves the position in its own step. "
         "If this was new, read [Minimum-norm solutions](../linear_algebra/05_minimum_norm_mpc.py), section 2."),
        ("footing", "Which u with -1 ≤ u ≤ 1 makes (u - 3)² smallest?",
         "1", ["3", "0", "-1"],
         r"Without the limit, the slope $2(u - 3)$ is zero at $u = 3$. Across the whole interval the slope is negative, "
         "so the parabola keeps falling up to the end u = 1. The answer 3 ignores the limit. "
         "The answer 0 takes the middle of the interval. "
         "If this was new, read [Least squares](../foundations/07_least_squares.py), section 1."),
        (1, "N = 2, θ = 0 and r = 10. The cart starts at x0 = (-5.5, 3). Which position does the loop approach?",
         "27.5", ["0", "-2.5", "24.5"],
         r"The gain $K^{(2)} = [0,\ 1/(1 + r)]$ brakes only the speed, by the factor $r/(1 + r)$ per step. "
         r"The positions add up to $p_0 + v_0 (1 + r) = -5.5 + 3 \cdot 11 = 27.5$ (third derivation). "
         "The answer 0 expects every MPC loop to reach the target. The answer 24.5 uses r in place of 1 + r."),
        (1, "N = 3, r = 10 and θ = 0.5. How does the cost that the first plan promises compare with the loop's cost?",
         "It promises less than the loop pays",
         ["It promises more than the loop pays", "It promises what the loop pays"],
         r"With $\theta \le 1$ the tail underprices the future. The plan promises 76.02, below $x_0^\top P_\infty x_0 = 78.06$. "
         "No loop pays less than 78.06, and this one pays 78.53 (second derivation). "
         r"The trap 'what the loop pays' holds only for $\theta = 1$. Then every $N$ gives LQR, and both are 78.06."),
        (2, "At $u_{\\mathrm{max}}$ = 0.2 and d = 10 you raise N from 1 to 15, one step at a time. What does the overshoot do?",
         "It shrinks until N = 7, then stays flat",
         ["It shrinks at every step up to N = 15", "It stays the same for every N", "It grows with N"],
         "A longer plan sees the weak brakes earlier, so it stops pushing earlier. "
         "The overshoot falls from 1.95 at N = 1 to 0.31 at N = 7. At the start values the top speed is 1.4. "
         "Each step removes at most 0.2 of speed (T4), so braking takes 7 steps. "
         "A plan of 7 steps sees the whole braking. The trap 'every step' misses this end."),
        (2, "At $u_{\\mathrm{max}}$ = 1 and d = 10 the limit binds only while the cart speeds up. "
            "How do MPC and clipped LQR compare?",
         "They move the same way", ["MPC passes the target by less", "MPC passes the target by more"],
         "MPC differs from the clip only when a plan meets the limit after its first input. "
         "Here the plans meet the limit only while the cart speeds up, and there both push with the full limit. "
         "Otherwise the rest of the plan is LQR, and the limit cuts the parabola in u at the clip (T3). "
         "The trap 'by less' expects MPC to win every time."),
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
def test_riccati_step_is_monotone():
    # P <= P' in the Loewner order gives step(P) <= step(P'): the difference has no negative eigenvalue.
    # Seeded: the same 200 random pairs at every run, so the test cannot fail by chance.
    rng = np.random.default_rng(161)
    for _ in range(200):
        G, H = rng.normal(size=(2, 2)), rng.normal(size=(2, 2))
        P_small = G @ G.T
        r = float(rng.uniform(0.5, 50.0))
        diff = riccati_step(P_small + H @ H.T, r)[1] - riccati_step(P_small, r)[1]
        assert np.min(np.linalg.eigvalsh(diff)) >= -1e-9 * (1.0 + np.max(np.abs(diff)))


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
def test_rho_is_the_long_run_rate_not_a_step_factor():
    # At the defaults rho = 0.880, but single steps grow |x_t|. Over 400 steps |x_t|^(1/t) comes close to rho.
    x0 = np.array(numbers()["x0"])
    K = first_gain(np.zeros((2, 2)), 10.0, 3)
    xs, _ = run_feedback(x0, K, 400)
    assert largest_step_growth(xs[:21]) > 1.0
    assert abs(np.linalg.norm(xs[-1]) ** (1.0 / 400) - spectral_radius(K)) < 0.01


@app.function
def test_two_step_plan_without_tail_stops_short():
    # N = 1 and P = 0 give u = 0. N = 2 and P = 0: no position gain, and a long run approaches p0 + v0 (1 + r).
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
def test_mpc_picks_the_clip_without_a_later_limit():
    # A plan with no active limit after u_0 starts with the clipped LQR input, for every N (the last derivation).
    # Seeded: the same 600 states, limits and horizons at every run, so the test cannot fail by chance.
    r = 10.0
    K, P = lqr_gain(r)
    rng = np.random.default_rng(1616)
    checked = clipped = 0
    for _ in range(600):
        x, u_max, N = rng.uniform(-12.0, 12.0, 2), rng.uniform(0.1, 1.5), int(rng.integers(2, 13))
        u = plan_inputs(x, r, P, N, u_max)
        if np.all(np.abs(u[1:]) < u_max - 1e-9):
            checked += 1
            clipped += abs(u[0]) >= u_max - 1e-9
            assert abs(u[0] - np.clip(-(K @ x)[0], -u_max, u_max)) < 1e-9
    assert checked >= 40 and clipped >= 10


@app.function
def test_mpc_equals_clipped_lqr_at_a_loose_limit():
    # Section 2 at u_max = 1 and d = 10: the limit binds only while the cart speeds up, and the loops agree for every N.
    s = numbers()
    clip_x, _ = run_clipped_lqr((-10.0, 0.0), s["r"], 1.0, s["long_2"])
    for N in range(1, 16):
        xs, us, late = run_limited_mpc((-10.0, 0.0), s["r"], N, 1.0, s["long_2"])
        assert np.max(np.abs(xs - clip_x)) < 1e-9
        at, speeding_up, braking = limit_steps(xs, us, 1.0)
        assert at == speeding_up > 0 and braking == 0 and not np.any(late)
        assert not np.any(clip_differs(xs, us, s["r"], 1.0))


@app.function
def test_safe_set_shortcut_equals_the_full_solve():
    # run_limited_mpc skips the solve inside the set of lqr_safe_level. A loop that solves at every step agrees.
    # Then: from random states inside the set, 300 LQR steps never ask for more than u_max.
    # Seeded: the same 100 states at every run, so the test cannot fail by chance.
    r = 10.0
    K, P = lqr_gain(r)
    for d, N, u_max in [(10.0, 6, 0.2), (15.0, 15, 0.1), (5.0, 3, 0.5), (12.0, 1, 0.3)]:
        full_x, full_u = closed_loop((-d, 0.0), lambda x: plan_inputs(x, r, P, N, u_max)[0], 80)
        xs, us, _ = run_limited_mpc((-d, 0.0), r, N, u_max, 80)
        assert np.max(np.abs(xs - full_x)) < 1e-9 and np.max(np.abs(us - full_u)) < 1e-9
    A, B = cart_model()
    rng = np.random.default_rng(1617)
    for _ in range(100):
        u_max, z = rng.uniform(0.1, 1.5), rng.normal(size=2)
        x = z * math.sqrt(lqr_safe_level(r, u_max) / float(z @ P @ z)) * rng.uniform(0.0, 1.0)
        for _ in range(300):
            assert abs((K @ x)[0]) <= u_max + 1e-12
            x = (A - B @ K) @ x


@app.function
def test_section_2_runs_settle_inside_the_long_run():
    # The slowest corner of the sliders, u_max = 0.1 and d = 15: each loop peaks inside the plotted window.
    # Each long run ends inside the safe set, so the cost after it is x'P_inf x, below 1e-12.
    s = numbers()
    r, u_max, d = s["r"], 0.1, 15.0
    _, P = lqr_gain(r)
    runs = [run_limited_mpc((-d, 0.0), r, N, u_max, s["long_2"])[:2] for N in (1, 2, 6, 15)]
    runs.append(run_clipped_lqr((-d, 0.0), r, u_max, s["long_2"]))
    for xs, _ in runs:
        assert int(np.argmax(xs[:, 0])) <= s["steps_2"]
        assert float(xs[-1] @ P @ xs[-1]) < min(1e-12, lqr_safe_level(r, u_max))


@app.function
def test_default_overshoot_stops_shrinking_at_the_braking_steps():
    # Section 2 at its defaults: a longer plan never raises the overshoot.
    # The overshoot stops shrinking at the braking steps of the default run (Do task 1).
    s = numbers()
    runs = [run_limited_mpc((-10.0, 0.0), s["r"], N, 0.2, s["long_2"])[0] for N in range(1, 16)]
    peaks = [overshoot(xs) for xs in runs]
    assert all(b <= a + 1e-9 for a, b in zip(peaks, peaks[1:]))
    n_stop = next(N for N in range(1, 16) if all(abs(p - peaks[-1]) < 1e-9 for p in peaks[N - 1:]))
    assert n_stop == braking_steps(float(np.max(runs[5][:, 1])), 0.2)


@app.function
def test_braking_steps_match_a_linear_program():
    # braking_steps against linprog: inputs within the limit stop the speed v in n steps, but not in n - 1 steps.
    for v, u_max in [(1.4, 0.2), (1.494, 0.2), (2.0, 0.5), (0.31, 0.1), (3.0, 1.5)]:
        n = braking_steps(v, u_max)
        for steps, feasible in [(n, True), (n - 1, False)]:
            res = scipy.optimize.linprog(np.zeros(steps), A_eq=np.ones((1, steps)), b_eq=[-v],
                                         bounds=[(-u_max, u_max)] * steps, method="highs")
            assert (res.status == 0) == feasible


@app.function
def test_problem_4_cost_matches_the_lesson():
    # The lesson solves Problem 4 with cvxpy and lists the loop cost 79.29 for the DARE terminal cost
    # (fundamentals/closed_loop/README.md, section 8). This solver leaves out the state limits.
    # So every predicted state of every plan must stay inside them, not only the path.
    s = numbers()
    lower, upper = np.array(s["x_lower"]), np.array(s["x_upper"])
    xs, us, _ = run_limited_mpc(s["x0"], s["r"], s["N"], s["u_max"], s["steps"])
    assert abs(loop_stage_cost(xs, us, s["r"]) - 79.29) < 0.005
    assert np.all(np.abs(us) <= s["u_max"] + 1e-12)
    P = dare(s["r"])
    for x in xs[:-1]:
        plan_x = rollout(x, plan_inputs(x, s["r"], P, s["N"], s["u_max"]))
        assert np.all(plan_x <= upper) and np.all(plan_x >= lower)


@app.function
def test_quiz_answers():
    # All tests here are deterministic: none can fail by chance.
    # Footing: x0'P_inf x0 is the cost of the whole LQR future (3000 simulated steps), more than the cost of the
    # next step and more than a plan of N = 3 steps without a tail promises.
    s = numbers()
    x0, r = np.array(s["x0"]), s["r"]
    K, P = lqr_gain(r)
    best = float(x0 @ P @ x0)
    xs, us = run_feedback(x0, K, 3000)
    assert abs(loop_stage_cost(xs, us, r) - best) < 1e-9 * best
    assert float(x0 @ x0) + r * float(us[0]) ** 2 < best
    assert plan_cost(x0, plan_inputs(x0, r, np.zeros((2, 2)), 3), r, np.zeros((2, 2))) < best
    # Footing: from rest at p = 0 with u(0) = 1 and u(1) = 0 the Euler cart is at p = 1 at t = 2. The exact model
    # of the LQR notebook (time step 1, B = (1/2, 1)) gives 1.5.
    assert np.allclose(rollout((0.0, 0.0), [1.0, 0.0])[2], [1.0, 1.0])
    A_exact, B_exact = np.array([[1.0, 1.0], [0.0, 1.0]]), np.array([0.5, 1.0])
    assert abs((A_exact @ (A_exact @ np.zeros(2) + B_exact * 1.0))[0] - 1.5) < 1e-15
    # Footing: on -1 <= u <= 1 the parabola (u - 3)^2 is lowest at the clipped vertex 1 (a grid of step 1e-4).
    u = np.linspace(-1.0, 1.0, 20_001)
    assert abs(u[np.argmin((u - 3.0) ** 2)] - 1.0) < 1e-12 and float(np.clip(3.0, -1.0, 1.0)) == 1.0
    # Section 1: N = 2 without a tail approaches p0 + v0 (1 + r) = 27.5; p0 + v0 = -2.5 and p0 + v0 r = 24.5.
    assert abs(two_step_stop(x0, r) - 27.5) < 1e-12
    assert abs(run_feedback(x0, first_gain(np.zeros((2, 2)), r, 2), 2000)[0][-1, 0] - 27.5) < 1e-6
    assert abs(x0[0] + x0[1] + 2.5) < 1e-12 and abs(x0[0] + x0[1] * r - 24.5) < 1e-12
    # Section 1: N = 3, theta = 0.5 promises 76.02 < 78.06 = x0'P_inf x0 < 78.53, the cost the loop pays.
    # With theta = 1 the promise and the pay both equal 78.06.
    promise = plan_cost(x0, plan_inputs(x0, r, 0.5 * P, 3), r, 0.5 * P)
    pays = loop_cost(x0, first_gain(0.5 * P, r, 3), r)
    assert abs(promise - 76.02) < 0.005 and abs(best - 78.06) < 0.005 and abs(pays - 78.53) < 0.005
    assert abs(plan_cost(x0, plan_inputs(x0, r, P, 3), r, P) - best) < 1e-9 * best
    assert abs(loop_cost(x0, first_gain(P, r, 3), r) - best) < 1e-9 * best
    # Section 2: at u_max = 0.2 and d = 10 the overshoot falls strictly from 1.95 (N = 1) to 0.31 (N = 7), then
    # stays; the top speed of the default run (N = 6) is 1.4, and braking from it takes 7 steps.
    runs = [run_limited_mpc((-10.0, 0.0), r, N, 0.2, s["long_2"])[0] for N in range(1, 16)]
    peaks = [overshoot(xs) for xs in runs]
    assert all(b < a - 1e-6 for a, b in zip(peaks[:7], peaks[1:7]))
    assert all(abs(p - peaks[6]) < 1e-9 for p in peaks[6:])
    assert abs(peaks[0] - 1.95) < 0.005 and abs(peaks[6] - 0.31) < 0.005
    top = float(np.max(runs[5][:, 1]))
    assert abs(top - 1.4) < 1e-9 and braking_steps(top, 0.2) == 7
    # Section 2: at u_max = 1 and d = 10, MPC and clipped LQR move the same way for every N.
    clip_x, _ = run_clipped_lqr((-10.0, 0.0), r, 1.0, s["long_2"])
    for N in (1, 6, 15):
        assert np.max(np.abs(run_limited_mpc((-10.0, 0.0), r, N, 1.0, s["long_2"])[0] - clip_x)) < 1e-9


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
    In the loop, $t$ counts the real steps. In a plan, $k$ counts the steps from the measured state.
    Problem 4 in chapter 3 of PoRA (Principles of Robot Autonomy) moves the cart by one time step:

    $$x_{{t+1}} = A x_t + B u_t, \qquad A = {tex_matrix(_A)}, \quad B = {tex_matrix(_B)}.$$

    These are Euler steps, not the exact model of the LQR notebook ([`15_lqr.py`](15_lqr.py)).
    There $u_t$ already moves $p_{{t+1}}$. Here $u_t$ moves only $p_{{t+2}}$.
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
    ## 1. The horizon: how far the plan looks

    LQR finds one gain for the whole infinite future, but its problem has no motor limit.
    A plan of a few steps can hold a limit (section 2). But is a short plan enough?
    MPC (T1) plans $N$ steps from the measured state, applies the first input and plans again.
    At each step MPC solves one optimization problem from the measured state $x_0$:

    $$\min_{u_{0:N-1}} \sum_{k=0}^{N-1} \big(x_k^\top Q x_k + u_k^\top R u_k\big) + x_N^\top P x_N$$

    Call this cost $J$. The sum prices the next $N$ steps. The terminal cost $x_N^\top P x_N$ prices all later steps: the tail.
    What must the tail know, and how long must the plan be?
    Without limits the Riccati recursion (T2) gives the best first input as a feedback, $u_0 = -K^{(N)} x_0$.
    MPC applies only this input, measures again and plans again.
    So the loop is $x_{t+1} = (A - B K^{(N)})\,x_t$. Source: PoRA section 3.4.2, Equation 3.57.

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
                "tail": "tail weight; 1 = LQR tail cost",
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
    _n, _r, _theta = int(round(_v["N"])), _v["r"], _v["theta"]
    k_inf, p_inf = lqr_gain(_r)
    _tail = _theta * p_inf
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
    growth = largest_step_growth(loop_x)
    # With N = 2 and theta = 0 the loop creeps towards a stop point: draw it as a thin black line.
    _stop = [two_step_stop(_x0, _r)] if (_n == 2 and _theta == 0.0) else []
    _stop_rows = [{"k": _steps, "p": p, "label": f"stop point {p:.2f}"} for p in _stop]
    # The position axis follows the data, so a cart that leaves the old frame stays visible.
    _ps = np.concatenate([loop_x[:, 0], _plan_x[:, 0], _lqr_x[:, 0], _before_x[:, 0], _stop])
    _ylo, _yhi = min(-7.0, 1.1 * float(np.min(_ps))), max(7.0, 1.1 * float(np.max(_ps)))

    def _rows(xs, name):
        return [{"k": k, "p": float(x[0]), "s": name} for k, x in enumerate(xs)]

    path_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            color: { legend: true, domain: ["MPC loop", "first plan", "LQR, infinite horizon", "before the drag (while dragging)"],
                     range: ["#246bce", "#6f5cbd", "#444444", "#888888"] },
            x: { label: "step t", domain: [0, steps] },
            y: { label: "position p", domain: [ylo, yhi], grid: true },
            marks: [
                Plot.ruleY([0], { stroke: "#147a68", strokeWidth: 1.5 }),
                Plot.ruleY(stop, { y: "p", stroke: "#222222", strokeWidth: 1 }),
                Plot.text(stop, { x: "k", y: "p", text: "label", dy: -8, textAnchor: "end", fill: "#222222" }),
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
            "before": _rows(_before_x, "before the drag (while dragging)"),
            "stop": _stop_rows,
            "steps": _steps,
            "ylo": _ylo,
            "yhi": _yhi,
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
            y: { label: "long-run shrink rate ρ", domain: [0, 1.15], grid: true },
            marks: [
                Plot.ruleY([1], { stroke: "#222222", strokeWidth: 1.5 }),
                Plot.text([{ n: nmax, rho: 1 }], { x: "n", y: "rho", text: () => "ρ = 1: the error does not decay", dy: -9, textAnchor: "end", fill: "#222222" }),
                Plot.ruleY([rhoinf], { stroke: "#444444", strokeWidth: 1 }),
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
    _stop_text = r"The thin black line marks the stop point $p_0 + v_0(1 + r)$." if _stop else ""
    mo.vstack(
        [
            horizon,
            mo.hstack([path_plot, rho_plot], justify="start", gap=1),
            mo.md(
                rf"""
                Here $Q = I$, $R = r$ and $P = \theta P_\infty$. The cart starts at $x_0 = ({_x0[0]:g}, {_x0[1]:g})$.
                $P_\infty$ solves the discrete algebraic Riccati equation (DARE), PoRA Equation 3.22.
                So $x^\top P_\infty x$ is the lowest cost of the whole future from $x$.
                Left: the position $p_t$ of the cart. Blue: the MPC loop. Purple: the first plan, with horizon $N = {_n}$.
                Dark gray: LQR with the infinite horizon. Teal line: the target. {_stop_text}
                While you drag, the dashed gray line keeps the loop from before the drag.
                Right: the long-run shrink rate $\rho$ of the loop for each horizon. The purple ring marks your $N$.
                """
            ),
        ],
        gap=0.6,
    )
    return best, growth, k_inf, k_n, loop_x, p_inf, pays, promise, rho_inf, rho_n


@app.cell(hide_code=True)
def _(best, growth, horizon, k_inf, k_n, loop_x, mo, p_inf, pays, promise, rho_inf, rho_n):
    _x0 = numbers()["x0"]
    _n, _theta, _r = int(round(horizon.values["N"])), horizon.values["theta"], horizon.values["r"]
    _pays = r"\infty" if math.isinf(pays) else f"{pays:.2f}"
    if rho_n < 1.0 - 1e-9:
        _rate = (r"Over many steps the error $|x_t|$, the distance of the state from 0, shrinks about like $\rho^t$."
                 " Single steps can make it larger.")
    else:
        _rate = r"With $\rho = 1$ the error $|x_t|$ never decays to 0."
    if _theta == 0.0 and _n == 1:
        _special = r"With $N = 1$ and $\theta = 0$ the plan chooses $u_0 = 0$. The cart coasts and never stops."
    elif _theta == 0.0 and _n == 2:
        _special = (rf"With $N = 2$ and $\theta = 0$ the cart approaches $p_0 + v_0(1 + r) = {two_step_stop(_x0, _r):.2f}$"
                    r" as $t$ grows. It never reaches the target.")
    else:
        _special = ""
    mo.md(rf"""
    **Analogy.** Your headlights reach as far as the horizon, and the terminal cost is your memory of the road beyond.
    Without memory the dark road looks free, so a short plan sees no reason to brake.
    With a perfect memory, the reach of the light does not matter.

    **Do.** Predict first, then drag to check:

    1. Drag $N$ to 1. Which input does the plan choose? Where does the cart go?
    2. Drag $N$ to 2. Does the cart stop at the target?
    3. Drag $\theta$ to 1. Does $N$ still change the blue line?

    **Observe.** Now $K^{{(N)}} = [{k_n[0, 0]:.3f},\ {k_n[0, 1]:.3f}]$. LQR uses $K_\infty = [{k_inf[0, 0]:.3f},\ {k_inf[0, 1]:.3f}]$.
    The long-run rate $\rho = {rho_n:.3f}$ is the largest absolute eigenvalue of $A - BK^{{(N)}}$. LQR has $\rho_\infty = {rho_inf:.3f}$.
    {_rate} Here the largest step multiplies $|x_t|$ by ${growth:.2f}$.
    After {numbers()["steps"]} steps the cart is at $p = {loop_x[-1, 0]:.2f}$ and moves with $v = {loop_x[-1, 1]:.2f}$. {_special}
    The first plan promises the cost ${promise:.2f}$. The loop pays ${_pays}$.
    No controller pays less than $x_0^\top P_\infty x_0 = {best:.2f}$, with $P_\infty = {tex_matrix(p_inf, 2, small=True)}$.
    A plan with $\theta < 1$ underprices the tail, so it promises too little.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_horizon = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_horizon])
    return (check_horizon,)


@app.cell(hide_code=True)
def _(check_horizon, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_horizon.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Input limits: plan with the limit

    With the tail $P_\infty$, section 1 found that every horizon gives LQR. So why plan at all?
    A real motor has a limit: $|u_k| \le u_{\max}$. MPC adds the limit to the problem of section 1.
    A quadratic program (QP) solver then finds the plan, and $u_0$ becomes a nonlinear function of $x_0$.
    Each step changes the speed by at most $u_{\max}$ (T4), so braking takes time.
    The tail cost $x^\top P_\infty x$ assumes braking without a limit.
    With the limit it underprices the tail, so $N$ matters again.
    As our own baseline, LQR clips its input: $u = \operatorname{clip}(-K_\infty x,\ -u_{\max},\ u_{\max})$.
    Clipping acts only when the limit binds. MPC sees the limit coming.
    This section keeps $Q = I$, the weight $r$ of Problem 4 and the terminal cost $P = P_\infty$. The cart starts at rest.
    Source: PoRA section 3.4.2 and Problem 4.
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
                "umax": {"value": 0.2, "min_value": 0.1, "max_value": 1.5, "step": 0.05, "digits": 2, "color": MODEL},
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
    _r, _steps, _long = numbers()["r"], numbers()["steps_2"], numbers()["long_2"]
    _n, _umax, _x0 = int(round(_v["N"])), _v["umax"], (-_v["d"], 0.0)
    mpc_x, mpc_u, mpc_late = run_limited_mpc(_x0, _r, _n, _umax, _long)
    clip_x, clip_u = run_clipped_lqr(_x0, _r, _umax, _long)
    _plan_x = rollout(_x0, plan_inputs(_x0, _r, dare(_r), _n, _umax))
    _before_x = run_limited_mpc((-_v0["d"], 0.0), _r, int(round(_v0["N"])), _v0["umax"], _long)[0]

    def _rows(xs, name):
        return [{"k": k, "p": float(x[0]), "s": name} for k, x in enumerate(xs[:_steps + 1])]

    def _inputs(us, name):
        _shown = [float(u) for u in us[:_steps]]
        return [{"k": k, "u": u, "s": name} for k, u in enumerate(_shown + [_shown[-1]])]

    position_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            color: { legend: true, domain: ["MPC with the limit", "first plan", "LQR, input clipped", "MPC before the drag (while dragging)"],
                     range: ["#246bce", "#6f5cbd", "#444444", "#888888"] },
            x: { label: "step t", domain: [0, steps] },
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
            "before": _rows(_before_x, "MPC before the drag (while dragging)"),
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
            x: { label: "step t", domain: [0, steps] },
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
                Purple dots: the first plan of MPC, with horizon $N = {_n}$. Dark gray: LQR with the input clipped.
                Purple dashed lines: the limits $\pm u_{{\max}} = \pm {_umax:.2f}$. Teal line: the target. The weight is $r = {_r:.0f}$.
                While you drag, the dashed gray line keeps MPC from before the drag.
                The plots show {_steps} steps. The numbers below come from {_long} steps, long enough for both carts to settle.
                """
            ),
        ],
        gap=0.6,
    )
    return clip_u, clip_x, mpc_late, mpc_u, mpc_x


@app.cell(hide_code=True)
def _(clip_u, clip_x, limits, mo, mpc_late, mpc_u, mpc_x):
    _umax, _r = limits.values["umax"], numbers()["r"]
    _peak = float(np.max(mpc_x[:, 1]))
    _at, _push, _brake = limit_steps(mpc_x, mpc_u, _umax)
    _differs = clip_differs(mpc_x, mpc_u, _r, _umax)
    _n_diff, _n_diff_brake = int(np.sum(_differs)), int(np.sum(_differs & mpc_late))
    if _n_diff == 0:
        _why = ""
    elif _n_diff_brake == _n_diff:
        _why = "In each of them, its plan meets the limit later, while braking."
    else:
        _why = f"In {_n_diff_brake} of them, its plan meets the limit later, while braking."
    _gap = float(np.max(np.abs(mpc_x[:, 0] - clip_x[:, 0])))
    mo.md(rf"""
    **Analogy.** A truck with weak brakes must stop at a line. A good driver takes the foot off the gas early.
    Clipped LQR drives like a driver who forgets the weak brakes until the last moment.

    **Do.** Predict first, then drag to check:

    1. Read the braking steps in Observe. Predict the $N$ at which the overshoot stops shrinking. Then raise $N$ one step at a time to check.
    2. Drag $N$ to 1. Do the blue and the dark gray (clipped LQR) lines differ?
    3. Drag $u_{{\max}}$ up to 1. Does MPC still beat clipping? In which steps does the limit bind?

    **Observe.** MPC passes the target by ${overshoot(mpc_x):.2f}$. Clipped LQR passes it by ${overshoot(clip_x):.2f}$.
    In total MPC pays ${loop_stage_cost(mpc_x, mpc_u, _r):.1f}$ and clipped LQR pays ${loop_stage_cost(clip_x, clip_u, _r):.1f}$.
    The blue and the dark gray paths differ by at most ${_gap:.3f}$.
    The MPC input sits at the limit in {_at} steps. In {_push} of them the cart speeds up, in {_brake} it brakes.
    In {_n_diff} steps the MPC input differs from the clipped LQR input at the same state. {_why}
    The top speed of the cart is ${_peak:.2f}$. Braking from it takes at least {braking_steps(_peak, _umax)} steps.
    Each step removes at most $u_{{\max}}$ of speed.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_limits = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_limits])
    return (check_limits,)


@app.cell(hide_code=True)
def _(check_limits, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_limits.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    _s = numbers()
    _xs, _us, _ = run_limited_mpc(_s["x0"], _s["r"], _s["N"], _s["u_max"], _s["steps"])
    _cost = loop_stage_cost(_xs, _us, _s["r"])
    _xl, _xu = _s["x_lower"], _s["x_upper"]
    mo.accordion(
        {
            "Derivation: the plan as one least-squares problem": mo.md(r"""
            Why stack the plan? Each predicted state is linear in the inputs, so the whole cost is one sum of squares.
            The model gives each predicted state from $x_0$ and the inputs:

            $$x_k = A^k x_0 + \sum_{j=0}^{k-1} A^{k-1-j} B\, u_j, \qquad \text{so} \qquad \mathbf{x} = S_x x_0 + S_u \mathbf{u}.$$

            Write $P = L^\top L$ and put the weights into $W = \operatorname{diag}(I, \dots, I, L)$.
            The cost becomes one sum of squares:

            $$J(\mathbf{u}) = \lVert W(S_x x_0 + S_u \mathbf{u}) \rVert^2 + r\,\lVert \mathbf{u} \rVert^2 = \lVert C\mathbf{u} - d \rVert^2,$$

            $$C = \begin{bmatrix} W S_u \\ \sqrt{r}\, I \end{bmatrix}, \qquad d = \begin{bmatrix} -W S_x x_0 \\ 0 \end{bmatrix}.$$

            Without limits, $\mathbf{u}^* = (C^\top C)^{-1} C^\top d$. It is linear in $x_0$, so $u_0^* = -K^{(N)} x_0$.
            With the limits, the problem is a bounded least-squares problem.
            The BVLS method of `scipy.optimize.lsq_linear` solves it exactly (Stark and Parker, 1995).
            The functions `prediction_matrices` and `plan_inputs` do these steps.
            Source: Borrelli, Bemporad and Morari (2017), Predictive Control for Linear and Hybrid Systems, the batch approach.
            Tests: `test_batch_plan_equals_the_riccati_recursion`, `test_plan_cost_equals_the_cost_to_go`.
            """),
            "Derivation: the Riccati recursion and the DARE terminal cost": mo.md(r"""
            Why go backward? Bellman (T2): the best cost from plan step $k$ needs the best cost from step $k + 1$.
            Dynamic programming solves the same problem backward.
            Let $V_k(x) = x^\top P_k x$ be the best cost from plan step $k$ to step $N$, with $P_N = P$.
            One step back, the best input minimizes a quadratic in $u$:

            $$V_k(x) = \min_u \big(x^\top Q x + u^\top R u + V_{k+1}(Ax + Bu)\big).$$

            Set the derivative to zero. This gives $u = -K_k x$ and the next matrix, PoRA Equations 3.19 and 3.20:

            $$K_k = (R + B^\top P_{k+1} B)^{-1} B^\top P_{k+1} A, \qquad P_k = Q + A^\top P_{k+1} A - A^\top P_{k+1} B K_k.$$

            MPC applies only the first gain of the plan: $K^{(N)}$ is $K_0$ of this $N$-step recursion.
            If $P_N = P_\infty$, the fixed point of the DARE (PoRA Equation 3.22), each step returns $P_\infty$.
            Then $K^{(N)} = K_\infty$ for every $N$.

            Why compare two tails? A smaller tail must give a smaller promise, and the monotone step shows it.
            The step is monotone in the Loewner order. Here $M \preceq M'$ means that $M' - M$ has no negative eigenvalue.
            For a gain $K$, let $M_K(P) = Q + K^\top R K + (A - BK)^\top P (A - BK)$. It grows with $P$.
            It also equals $P_k + (K - K_k)^\top (R + B^\top P B)(K - K_k)$ for $P = P_{k+1}$.
            So $P_k$ is the smallest $M_K(P_{k+1})$ over all $K$.
            Take $P_{k+1} \preceq P'_{k+1}$, and let $K'_k$ be the gain of $P'_{k+1}$:

            $$P_k \preceq M_{K'_k}(P_{k+1}) \preceq M_{K'_k}(P'_{k+1}) = P'_k.$$

            So $P_N = \theta P_\infty$ with $\theta \le 1$ gives $P_0 \preceq P_\infty$, and $\theta \ge 1$ gives $P_0 \succeq P_\infty$.
            A plan with $\theta \le 1$ thus promises at most $x_0^\top P_\infty x_0$.
            Sources: PoRA chapter 3, Equations 3.19, 3.20 and 3.22.
            Monotonicity: Bitmead and Gevers (1991), in The Riccati Equation, Springer.
            Terminal cost: Murray, Optimization-Based Control, page 4-4.
            Tests: `test_dare_matches_scipy`, `test_dare_tail_makes_every_horizon_lqr`, `test_riccati_step_is_monotone`,
            `test_plan_cost_brackets_the_best_cost`, `test_loop_cost_matches_a_long_run`, `test_rho_is_the_long_run_rate_not_a_step_factor`.
            """),
            "Derivation: why two steps without a tail stop short": mo.md(r"""
            Why does the short plan ignore the position? The input changes the speed first (T4), and the position only one step later.
            Take $N = 2$ and $\theta = 0$. The cost is $x_0^\top x_0 + r u_0^2 + x_1^\top x_1 + r u_1^2$.
            The input $u_1$ only adds cost, so $u_1 = 0$.
            The input $u_0$ changes $v_1 = v_0 + u_0$, but not $p_1 = p_0 + v_0$.
            So $u_0$ minimizes $r u_0^2 + (v_0 + u_0)^2$, and $u_0 = -v_0/(1 + r)$.
            The gain $K^{(2)} = [0,\ 1/(1+r)]$ has no position part. The loop scales the speed by $r/(1+r)$ at each step.
            So the cart approaches $p_0 + v_0 (1 + r)$ as $t$ grows, not the target.
            For $N = 1$ the cost holds only $x_0^\top x_0 + r u_0^2$. The input cannot change $x_0$, so the plan picks $u_0 = 0$.
            Test: `test_two_step_plan_without_tail_stops_short`.
            """),
            "Derivation: input limits and the optimality conditions": mo.md(rf"""
            Why can MPC and the clip agree? A parabola cut by limits is lowest at its clipped vertex (T3).
            With limits, the plan solves $\min J(\mathbf{{u}})$ subject to $-u_{{\max}} \le u_k \le u_{{\max}}$.
            $R = r > 0$ makes $J$ strictly convex, so it has exactly one minimizer.
            The KKT conditions hold at the minimizer. For a convex problem they also prove a minimum.
            For box limits each input meets one condition:

            | Input at the minimizer | Slope $\partial J / \partial u_k$ |
            |---|---|
            | inside the limits | $0$ |
            | at $+u_{{\max}}$ | $\le 0$: more push would help, but the motor has no more |
            | at $-u_{{\max}}$ | $\ge 0$ |

            For $N = 1$ and $P = P_\infty$, $J$ is a parabola in $u_0$ with its lowest point at $-K_\infty x_0$.
            The limits cut the parabola, so the best input is the clip (T3). One-step MPC equals clipped LQR.

            The same holds for every $N$ at a state where the plan has no active limit after $u_0$.
            Remove the limits of $u_1, \dots, u_{{N-1}}$. The minimizer still meets the conditions of the table, so it stays.
            Without these limits, the rest of the plan is plain LQR from $x_1$, with the cost $x_1^\top P_\infty x_1$.
            So $J$ is again a parabola in $u_0$, and the limit cuts it at the clip.
            MPC can differ from the clip only when its plan meets the limit after the first input.
            In section 2 at $u_{{\max}} = 1$ and $d = 10$, plans meet the limit only while the cart speeds up.
            There MPC and the clip both push with $u_{{\max}}$. So the two loops agree.
            Braking from the speed $v$ takes at least $\lceil |v| / u_{{\max}} \rceil$ steps, because each step changes $v$ by at most $u_{{\max}}$ (T4).

            Why skip the solve near the target? There the limit cannot bind.
            Where $x^\top P_\infty x$ stays below `lqr_safe_level`, the LQR loop never asks for more than $u_{{\max}}$.
            There the best plan is plain LQR, so `run_limited_mpc` skips the solve.

            Problem 4 also has the state limits $({_xl[0]:g}, {_xl[1]:g}) \le x \le ({_xu[0]:g}, {_xu[1]:g})$ of the lesson code.
            This solver leaves them out. All predicted states of the {_s["steps"]} plans stay inside them, so they are inactive.
            Then the loop cost is ${_cost:.2f}$. The cvxpy solver of the lesson, with the state limits, lists the same value.
            Sources: Boyd and Vandenberghe (2004), Convex Optimization, section 5.5.3, for the KKT conditions.
            The comparison with clipped LQR is our own. PoRA does not treat it.
            Tests: `test_limited_plan_beats_a_brute_force_grid`, `test_limited_plan_meets_the_optimality_conditions`,
            `test_one_step_mpc_is_clipped_lqr`, `test_mpc_picks_the_clip_without_a_later_limit`,
            `test_mpc_equals_clipped_lqr_at_a_loose_limit`, `test_safe_set_shortcut_equals_the_full_solve`,
            `test_section_2_runs_settle_inside_the_long_run`, `test_default_overshoot_stops_shrinking_at_the_braking_steps`,
            `test_braking_steps_match_a_linear_program`, `test_problem_4_cost_matches_the_lesson`.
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
            Right for any $N$ at a state where the plan has no active limit after its first input.
            Then the rest of the plan is plain LQR, and $J$ is again that parabola.
            Right also in section 2 at $u_{\max} = 1$: there the limit binds only while the cart speeds up.
            In those steps MPC and the clip both push with $u_{\max}$.
            Wrong when a plan meets the limit later, while braking. Then MPC takes the foot off the gas earlier.
            The blue line of section 2 then passes the target by less.
            """)}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread section 2 and the derivation "Input limits and the optimality conditions".
            The tests `test_one_step_mpc_is_clipped_lqr` and `test_mpc_picks_the_clip_without_a_later_limit` check both cases.
            PoRA does not treat clipped LQR. For MPC itself, read PoRA section 3.4.2 and Problem 4.
            Section 8 of the closed-loop lesson runs the same cart.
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
