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
def wall_matrix(theta1_deg, theta2_deg):
    """N with the rows n_i = (cos theta_i, sin theta_i): the unit normals of the two walls."""
    t = np.radians([theta1_deg, theta2_deg])
    return np.column_stack([np.cos(t), np.sin(t)])


@app.function
def wall_det(theta1_deg, theta2_deg):
    """det N = cos t1 sin t2 - sin t1 cos t2 = sin(t2 - t1)."""
    return math.sin(math.radians(theta2_deg - theta1_deg))


@app.function
def wall_fix(theta1_deg, theta2_deg, d1, d2, tol=1e-9):
    """Solve n_1 . p = d1, n_2 . p = d2 for the position p of the robot.

    Returns (kind, p). kind is "one" (a unique fix), "none" (parallel walls that disagree)
    or "many" (both readings describe the same line). p is None unless kind is "one".
    """
    det = wall_det(theta1_deg, theta2_deg)
    if abs(det) > tol:
        N = wall_matrix(theta1_deg, theta2_deg)
        # Cramer's rule for 2 x 2: p = N^-1 d with N^-1 = adj(N) / det N.
        p = np.array([N[1, 1] * d1 - N[0, 1] * d2, -N[1, 0] * d1 + N[0, 0] * d2]) / det
        return "one", p
    # Parallel walls: n_2 = s n_1 with s = +1 or -1. The two lines agree when d2 = s d1.
    s = 1.0 if math.cos(math.radians(theta2_deg - theta1_deg)) > 0 else -1.0
    return ("many" if abs(d2 - s * d1) <= tol else "none"), None


@app.function
def fix_shift_per_meter(theta1_deg, theta2_deg):
    """How far the fix moves per meter of error in d1: |N^-1 e_1| = 1 / |sin(t2 - t1)|."""
    return 1.0 / abs(wall_det(theta1_deg, theta2_deg))


@app.function
def fix_region(theta1_deg, theta2_deg, d1, d2, sigma):
    """The corners of {p : |n_i . p - d_i| <= sigma}: a parallelogram, as a closed ring of 5 points."""
    N = wall_matrix(theta1_deg, theta2_deg)
    ring = [(1, 1), (1, -1), (-1, -1), (-1, 1), (1, 1)]
    return np.array([np.linalg.solve(N, [d1 + a * sigma, d2 + b * sigma]) for a, b in ring])


@app.function
def fix_region_area(theta1_deg, theta2_deg, sigma):
    """The area of the parallelogram of fix_region: (2 sigma)^2 / |det N|."""
    return 4.0 * sigma ** 2 / abs(wall_det(theta1_deg, theta2_deg))


@app.function
def wall_segment(theta_deg, d, half_length=30.0):
    """Two end points of the wall line n . p = d: through d n, along (-sin, cos)."""
    t = math.radians(theta_deg)
    n, along = np.array([math.cos(t), math.sin(t)]), np.array([-math.sin(t), math.cos(t)])
    return d * n - half_length * along, d * n + half_length * along


@app.function
def forward_substitution(L, b):
    """Solve L x = b for a lower triangular L, from the top row down.

    x_i = (b_i - sum_{j < i} L_ij x_j) / L_ii. Raises ZeroDivisionError on a zero diagonal entry.
    """
    L, b = np.asarray(L, dtype=float), np.asarray(b, dtype=float)
    x = np.zeros(len(b))
    for i in range(len(b)):
        if L[i, i] == 0.0:
            raise ZeroDivisionError(f"L[{i}, {i}] = 0")
        x[i] = (b[i] - L[i, :i] @ x[:i]) / L[i, i]
    return x


@app.function
def back_substitution(U, b, tol=1e-12):
    """Solve U x = b for an upper triangular U, from the bottom row up.

    x_i = (b_i - sum_{j > i} U_ij x_j) / U_ii. Returns (x, failed_row). On a diagonal entry with
    |U_ii| <= tol the loop stops: failed_row is that row (0-based), and x holds nan from there up.
    """
    U, b = np.asarray(U, dtype=float), np.asarray(b, dtype=float)
    n = len(b)
    x = np.full(n, np.nan)
    for i in range(n - 1, -1, -1):
        if abs(U[i, i]) <= tol:
            return x, i
        x[i] = (b[i] - U[i, i + 1:] @ x[i + 1:]) / U[i, i]
    return x, None


@app.function
def push_sequence(n):
    """The motor push u_k (m/s gained per step) of the speed example, k = 1..n: seeded, fixed."""
    k = np.arange(1, n + 1)
    return 0.2 + 0.1 * np.sin(0.3 * k)


@app.function
def recursion_matrix(a, n):
    """L of the recursion v_k - a v_{k-1} = u_k, k = 1..n, v_0 = 0: ones on the diagonal, -a below it."""
    return np.eye(n) - a * np.eye(n, k=-1)


@app.function
def speed_run(a, n, eps=0.0):
    """Speeds v_1..v_n from forward substitution of L v = u, with u_1 misread by eps."""
    u = push_sequence(n)
    u[0] += eps
    return forward_substitution(recursion_matrix(a, n), u)


@app.function
def recursion_condition_bounds(a, n):
    """Bounds on kappa_2(L) of recursion_matrix(a, n).

    Lower: |a|^(n-1), because L^-1 holds a^(n-1) in its corner and ||L|| >= 1.
    Upper: (1 + |a|) / (1 - |a|) for |a| < 1, from ||L|| <= 1 + |a| and ||L^-1|| <= sum_k |a|^k. None otherwise.
    """
    low = abs(a) ** (n - 1)
    high = (1.0 + abs(a)) / (1.0 - abs(a)) if abs(a) < 1.0 else None
    return low, high


@app.function
def demo_upper(u33):
    """The 5 x 5 upper triangular system of section 3, with the entry U_33 set to u33. Returns (U, b)."""
    U = np.array([
        [2.0, -1.0, 0.5, 1.0, 0.0],
        [0.0, 3.0, 1.0, -2.0, 0.5],
        [0.0, 0.0, u33, 1.0, -1.0],
        [0.0, 0.0, 0.0, 1.5, 2.0],
        [0.0, 0.0, 0.0, 0.0, 4.0],
    ])
    return U, np.array([1.0, 2.0, 3.0, 4.0, 8.0])


@app.function
def triangular_flops(n):
    """Flops of one triangular solve: n(n-1)/2 multiplications, as many subtractions, n divisions = n^2."""
    return n * n


@app.function
def elimination_flops(n):
    """Flops of Gaussian elimination without pivoting on [A | b], before the back substitution.

    Step k clears m = n-1-k rows: 1 division, 2(m) flops on the row of A, 2 on b, per row.
    Sum over m = 1..n-1 of m (2m + 3) = (n-1) n (2n-1) / 3 + 3 n (n-1) / 2, about 2 n^3 / 3.
    """
    return (n - 1) * n * (2 * n - 1) // 3 + 3 * n * (n - 1) // 2


@app.function
def counted_triangular_solve(n):
    """Count the flops of forward substitution by running its loops on an n x n system."""
    flops = 0
    for i in range(n):
        flops += 2 * i      # i multiplications and i subtractions
        flops += 1          # one division
    return flops


@app.function
def counted_elimination(n):
    """Count the flops of Gaussian elimination without pivoting by running its loops."""
    flops = 0
    for k in range(n - 1):
        for _i in range(k + 1, n):
            flops += 1                       # the multiplier l = a_ik / a_kk
            flops += 2 * (n - 1 - k)         # a_ij -= l a_kj for j > k
            flops += 2                       # b_i -= l b_k
    return flops


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("What can happen with two linear equations in two unknowns?",
         "One solution (the lines cross), none (parallel lines) or infinitely many (the same line). "
         "det ≠ 0 gives exactly one solution."),
        ("Why do two nearly parallel walls give a poor position fix?",
         "det N = sin(θ₂ − θ₁) is small. One meter of error in d₁ moves the fix by 1/|sin(θ₂ − θ₁)| meters."),
        ("How does forward substitution solve L x = b?",
         "From the top row down: $x_{i}$ = ($b_{i}$ − $\\Sigma_{j<i}$ $L_{ij}$ $x_{j}$) / $L_{ii}$. Back substitution runs the same loop from the bottom."),
        ("What is the determinant of a triangular matrix, and when does a triangular solve fail?",
         "The product of the diagonal entries. A zero on the diagonal makes det = 0, and the solve divides by zero."),
        ("Does det L = 1 mean that L x = b is a safe problem?",
         "No. L of $x_{k}$ = a $x_{k-1}$ + $u_{k}$ has det 1, but κ(L) ≥ |a|${}^{n-1}$. For |a| > 1 an input error grows as $a^{k-1}$."),
        ("What does a triangular solve cost, against Gaussian elimination?",
         "n² flops against about 2n³/3. For n = 1000 that is 10⁶ against 6.7 × 10⁸."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Each equation is a line",
         r"Every equation $n^\top p = d$ with a unit vector $n$ describes a straight line in the plane."),
        ("T2", "A solution fits every equation",
         "A solution of a system of equations is a point that satisfies every equation of the system."),
        ("T3", "Triangular: zeros on one side",
         "A lower triangular matrix has only zeros above its diagonal. An upper triangular matrix has only zeros below it."),
        ("T4", "A flop is one arithmetic step",
         "One flop is one addition, subtraction, multiplication or division of two numbers."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("W", "Two lines: one, none or many", ["T1", "T2"]),
        ("F", "Forward substitution: top row down", ["T2", "T3"]),
        ("E", "det 1, yet errors grow", ["F"]),
        ("B", "Back substitution: bottom row up", ["T2", "T3"]),
        ("C", "One solve costs n squared flops", ["F", "B", "T4"]),
        ("G", "Which systems solve, safely and fast", ["W", "E", "C"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "What is the determinant of the matrix with the rows (2, 1) and (4, 3)?",
         "2", ["10", "-2", "5"],
         r"$\det A = ad - bc = 2 \cdot 3 - 1 \cdot 4 = 2$. The answer 10 adds the two products instead of subtracting. "
         "The answer -2 subtracts in the wrong order, and 5 adds the diagonal. "
         "If this was new, read [Matrices as maps](../foundations/01_linear_maps.py), section 1."),
        ("footing", "A 2 x 2 matrix has det A = 0. What does y = A x do to the unit square?",
         "It flattens it onto a line or a point",
         ["It keeps its area and its shape", "It turns it by a right angle", "It mirrors it across a line"],
         r"The image has the area $|\det A|$ times the area of the square, here 0. "
         r"A mirror image has $\det A < 0$, not 0. A turn keeps $|\det A| = 1$. "
         "If this was new, read [Matrices as maps](../foundations/01_linear_maps.py), section 1."),
        ("footing", "How do you get entry i of the product A x?",
         "Row i of A times x, as a dot product",
         ["Column i of A times x, as a dot product", "The diagonal entry Aᵢᵢ times xᵢ", "The sum of row i of A, times xᵢ"],
         r"$y_1 = a\,x_1 + b\,x_2$: row 1 of $A$ meets every entry of $x$. "
         r"Column $i$ is where the unit vector $e_i$ lands, a different thing. "
         "If this was new, read [Matrices as maps](../foundations/01_linear_maps.py), section 1."),
        (1, "The two wall normals differ by 30 degrees. How far does 1 m of error in d1 move the fix?",
         "2 m", ["0.5 m", "1 m", "1.15 m"],
         r"The fix moves $1/|\sin(\theta_2 - \theta_1)| = 1/\sin 30^\circ = 2$ m. "
         "The answer 0.5 m multiplies by the sine instead of dividing. "
         r"The answer 1.15 m uses the cosine. A small angle gap gives a small $\det N$, and the fix moves far."),
        (1, "The walls are parallel, and the two readings disagree. How many positions fit both readings?",
         "None", ["Exactly one", "Infinitely many"],
         "Two parallel lines that are not the same line never meet. So no point satisfies both equations (T2). "
         r"Infinitely many needs the two readings to describe the same line. In both cases $\det N = 0$."),
        (2, "a = 1.2, and the first push is misread by 0.5 m/s. What is the speed error at step 3?",
         "0.72 m/s", ["0.5 m/s", "0.6 m/s", "0.864 m/s"],
         r"The gap at step $k$ is $a^{k-1}\varepsilon = 1.2^2 \cdot 0.5 = 0.72$ m/s. "
         "The answer 0.864 m/s counts one factor too many: step 1 already holds the error. "
         r"The answer 0.5 m/s forgets that each step multiplies the old speed by $a$."),
        (2, "You raise a from 0.9 to 1.2, with n = 30. Which number grows?",
         "Only the condition number of L",
         ["Only the determinant of L", "Both the determinant and the condition number", "Neither of the two"],
         r"$\det L$ is the product of the diagonal ones, so it stays 1 (T3). "
         r"The condition number is at least $|a|^{n-1}$, and it grows with $a$. "
         "If you picked both, you expected the determinant to measure error growth. It does not."),
        (3, "$U_{33}$ = 0 in the 5 x 5 system. Which unknowns does back substitution still find?",
         "x5 and x4", ["x1 and x2", "None of them", "All except x3"],
         r"Back substitution starts at the bottom row, so it finds $x_5$, then $x_4$. "
         r"Row 3 divides by $U_{33} = 0$, and the loop stops. "
         "The answer x1 and x2 runs the loop from the top, as forward substitution does. "
         r"All except x3 forgets that rows 2 and 1 need $x_3$."),
        (3, "You double the number of unknowns n. By what factor does one triangular solve get more expensive?",
         "4", ["2", "8", "16"],
         r"A triangular solve costs $n^2$ flops, and $(2n)^2 = 4n^2$. "
         r"The answer 8 is the factor of elimination, which costs about $\tfrac23 n^3$. "
         "The answer 2 counts one flop per unknown."),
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
def test_wall_fix_matches_numpy_solve():
    # Deterministic: a fixed list of wall pairs, so the test cannot fail by chance.
    for t1, t2, d1, d2 in [(0, 70, 2.0, 1.5), (10, 100, -1.0, 2.5), (45, 46, 1.0, 1.1), (0, 179, 0.5, -0.4)]:
        kind, p = wall_fix(t1, t2, d1, d2)
        assert kind == "one" and np.allclose(p, np.linalg.solve(wall_matrix(t1, t2), [d1, d2]), atol=1e-10)


@app.function
def test_det_of_wall_matrix_is_the_sine_of_the_angle_gap():
    for t1 in range(0, 91, 15):
        for t2 in range(0, 271, 10):
            assert abs(wall_det(t1, t2) - np.linalg.det(wall_matrix(t1, t2))) < 1e-12   # LU-based numpy det


@app.function
def test_fix_moves_one_over_sine_per_meter():
    # Independent route: a central difference of the solved fix in d1.
    for t1, t2 in [(0, 70), (20, 35), (0, 92)]:
        h = 1e-5
        move = (wall_fix(t1, t2, 2.0 + h, 1.5)[1] - wall_fix(t1, t2, 2.0 - h, 1.5)[1]) / (2 * h)
        assert abs(np.linalg.norm(move) - fix_shift_per_meter(t1, t2)) < 1e-6


@app.function
def test_fix_region_area_matches_shoelace_and_monte_carlo():
    t1, t2, d1, d2, sigma = 0, 70, 2.0, 1.5, 0.05
    ring = fix_region(t1, t2, d1, d2, sigma)
    shoelace = 0.5 * abs(np.sum(ring[:-1, 0] * ring[1:, 1] - ring[1:, 0] * ring[:-1, 1]))
    assert abs(shoelace - fix_region_area(t1, t2, sigma)) < 1e-12
    # Monte Carlo from the definition |n_i . p - d_i| <= sigma, no inverse. Seeded: deterministic.
    # 400,000 points in the bounding box: the standard error is below 0.4 % of the area, the tolerance 2 %.
    lo, hi = ring.min(axis=0), ring.max(axis=0)
    pts = lo + (hi - lo) * np.random.default_rng(1).random((400_000, 2))
    inside = np.all(np.abs(pts @ wall_matrix(t1, t2).T - [d1, d2]) <= sigma, axis=1)
    estimate = inside.mean() * np.prod(hi - lo)
    assert abs(estimate / fix_region_area(t1, t2, sigma) - 1.0) < 0.02


@app.function
def test_parallel_walls_give_none_or_many():
    assert wall_fix(30, 30, 1.0, 2.0)[0] == "none"
    assert wall_fix(30, 30, 1.5, 1.5)[0] == "many"
    assert wall_fix(30, 210, 1.5, -1.5)[0] == "many"      # the same line, seen from its other side
    assert wall_fix(30, 210, 1.5, 1.5)[0] == "none"
    # numpy agrees: the matrix is singular, and its rank is 1.
    assert np.linalg.matrix_rank(wall_matrix(30, 210)) == 1


@app.function
def test_forward_and_back_substitution_match_numpy():
    # Seeded random triangular systems with diagonal entries in [1, 2]: deterministic and well conditioned.
    rng = np.random.default_rng(7)
    for n in (1, 3, 8, 20):
        L = np.tril(rng.normal(size=(n, n)), -1) + np.diag(1.0 + rng.random(n))
        b = rng.normal(size=n)
        assert np.allclose(forward_substitution(L, b), np.linalg.solve(L, b), atol=1e-10)
        x, failed = back_substitution(L.T, b)
        assert failed is None and np.allclose(x, np.linalg.solve(L.T, b), atol=1e-10)


@app.function
def test_forward_substitution_is_the_simulation_loop():
    a, n = 0.9, 30
    v, loop = 0.0, []
    for u in push_sequence(n):          # the plain recursion v_k = a v_{k-1} + u_k, no matrix
        v = a * v + u
        loop.append(v)
    assert np.allclose(speed_run(a, n), loop, atol=1e-12)


@app.function
def test_input_error_grows_as_a_power_of_a():
    for a in (0.8, 1.0, 1.2):
        n, eps = 25, 0.5
        gap = speed_run(a, n, eps) - speed_run(a, n)
        assert np.allclose(gap, eps * a ** np.arange(n), rtol=1e-9, atol=1e-12)


@app.function
def test_det_of_a_triangular_matrix_is_the_product_of_its_diagonal():
    rng = np.random.default_rng(3)
    for n in (2, 5, 9):
        U = np.triu(rng.normal(size=(n, n)))
        assert abs(np.linalg.det(U) - np.prod(np.diag(U))) < 1e-10 * max(1.0, abs(np.prod(np.diag(U))))
    assert abs(np.linalg.det(recursion_matrix(1.4, 12)) - 1.0) < 1e-12    # det L = 1 for every a


@app.function
def test_condition_number_of_the_recursion_lies_within_its_bounds():
    for a in (0.5, 0.9, 1.1, 1.5):
        for n in (5, 20, 40):
            kappa = np.linalg.cond(recursion_matrix(a, n))           # SVD, independent of the bounds
            low, high = recursion_condition_bounds(a, n)
            assert kappa >= low * (1 - 1e-9)
            if high is not None:
                assert kappa <= high * (1 + 1e-9)


@app.function
def test_back_substitution_stops_at_a_zero_pivot():
    x, failed = back_substitution(*demo_upper(0.0))
    assert failed == 2 and np.isnan(x[:3]).all() and np.allclose(x[3:], [0.0, 2.0])
    assert abs(np.linalg.det(demo_upper(0.0)[0])) < 1e-12
    x, failed = back_substitution(*demo_upper(1.0))
    assert failed is None and np.allclose(x, np.linalg.solve(*demo_upper(1.0)), atol=1e-12)


@app.function
def test_flop_formulas_match_counted_loops():
    for n in range(1, 16):
        assert counted_triangular_solve(n) == triangular_flops(n)
        assert counted_elimination(n) == elimination_flops(n)
    assert abs(elimination_flops(1000) / (2 * 1000 ** 3 / 3) - 1.0) < 0.003


@app.function
def test_quiz_answers():
    # The numbers of quiz_cards(), all deterministic: no random draw, so no false failure.
    A = np.array([[2.0, 1.0], [4.0, 3.0]])
    assert abs(np.linalg.det(A) - 2.0) < 1e-12                                   # footing 1: ad - bc
    assert abs(A[0, 0] * A[1, 1] + A[0, 1] * A[1, 0] - 10.0) < 1e-12              # the trap: ad + bc
    flat = np.array([[1.0, 2.0], [2.0, 4.0]])
    assert abs(np.linalg.det(flat)) < 1e-12 and np.linalg.matrix_rank(flat) == 1    # footing 2: a flat image
    x = np.array([1.0, -2.0])
    assert np.allclose(A @ x, [A[0] @ x, A[1] @ x])                                 # footing 3: rows, not columns
    assert not np.allclose(A @ x, [A[:, 0] @ x, A[:, 1] @ x])
    assert abs(fix_shift_per_meter(0, 30) - 2.0) < 1e-12                           # section 1: 1 / sin 30
    assert abs(math.sin(math.radians(30)) - 0.5) < 1e-12
    assert abs(1.0 / math.cos(math.radians(30)) - 1.15) < 0.005
    assert wall_fix(30, 30, 1.0, 2.0)[0] == "none"                                 # parallel, disagreeing
    gap = speed_run(1.2, 3, 0.5) - speed_run(1.2, 3)                               # section 2: a^(k-1) eps
    assert abs(gap[2] - 0.72) < 1e-12 and abs(gap[1] - 0.6) < 1e-12 and abs(gap[0] - 0.5) < 1e-12
    assert abs(1.2 ** 3 * 0.5 - 0.864) < 1e-12
    for a in (0.9, 1.2):
        assert abs(np.linalg.det(recursion_matrix(a, 30)) - 1.0) < 1e-9
    assert np.linalg.cond(recursion_matrix(1.2, 30)) > 10.0 * np.linalg.cond(recursion_matrix(0.9, 30))
    x, failed = back_substitution(*demo_upper(0.0))                                # section 3: zero pivot
    assert failed == 2 and np.isnan(x[:3]).all() and not np.isnan(x[3:]).any()
    assert triangular_flops(200) == 4 * triangular_flops(100)                      # cost factor 4
    assert abs(elimination_flops(2000) / elimination_flops(1000) - 8.0) < 0.01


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

    # One color for each role, the same in every chapter (AUTHORING.md).
    UNCERTAINTY = {"light": "#b45b1b", "dark": "#ffad66"}
    DATA = {"light": "#147a68", "dark": "#5ed5bd"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    return DATA, MODEL, ObservablePlot, TangleLatex, UNCERTAINTY, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Linear systems and triangular solves

    A robot turns many measurements into one answer by solving linear equations.
    Two wall distances give a position. A list of motor pushes gives a list of speeds.
    This notebook opens the computational linear algebra track. When does a system have a solution? How does a computer find it fast?

    | Where this idea lives in the repository | File |
    |---|---|
    | The determinant as the area of a mapped square | [`01_linear_maps.py`](../foundations/01_linear_maps.py) |
    | Every square system becomes two triangular solves: the next notebook | [`02_lu_factorization.py`](02_lu_factorization.py) |
    | Dead reckoning from odometry: the recursion of section 2 with noise | [`03_odometry_motion_model.py`](../robotics/03_odometry_motion_model.py) |
    | A Kalman filter keeps the same recursion stable with measurements | [`06_kalman_1d.py`](../robotics/06_kalman_1d.py) |

    | Source | Formulas in this notebook |
    |---|---|
    | J. W. Grizzle, *ROB 101: Computational Linear Algebra* (University of Michigan, 2021), sections 1.2 and 2.6 | the three cases, the 2 x 2 determinant |
    | ROB 101 textbook, sections 3.3 to 3.6; ROB 101 Julia homework 2 and 4 | forward and back substitution, the determinant of a triangular matrix |
    | Higham, *Accuracy and Stability of Numerical Algorithms* (2002), chapter 8 | the condition number of a triangular matrix |
    | Golub and Van Loan, *Matrix Computations* (2013), sections 3.1 and 3.2 | the flop counts |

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
    ## 1. Two walls, two equations: one, none or many solutions

    A robot needs its position $p$, but a wall sensor gives only one distance. Where can the robot stand?
    Wall $i$ has the unit normal $n_i = (\cos\theta_i, \sin\theta_i)$.
    The reading $d_i$ puts $p$ on the line $n_i^\top p = d_i$ (T1). One reading leaves a whole line of positions.
    A second wall gives a second line, and $p$ must lie on both lines (T2).
    So two readings give two equations, $N p = d$, with the rows $n_1^\top$ and $n_2^\top$ in $N$.
    When do two lines share exactly one point? If $\det N = \sin(\theta_2 - \theta_1) \ne 0$, they cross once.
    Parallel walls give $\det N = 0$. Then the readings either disagree (no solution) or describe one line (infinitely many).
    Source: ROB 101 textbook, sections 1.2 and 2.6.

    Drag the colored numbers sideways. Click a number to type a value.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, TangleLatex, mo):
    walls = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"n_1^\top p &= \note{d1}{\tangle{d1}},\quad \theta_1 = \note{t1}{\tangle{t1}}^\circ \\"
                r"n_2^\top p &= \note{d2}{\tangle{d2}},\quad \theta_2 = \note{t2}{\tangle{t2}}^\circ"
                r"\end{aligned}"
            ),
            parameters={
                "d1": {"value": 2.0, "min_value": -1.0, "max_value": 4.0, "step": 0.05, "digits": 2, "color": DATA},
                "t1": {"value": 0, "min_value": 0, "max_value": 90, "step": 1, "digits": 0, "color": MODEL},
                "d2": {"value": 1.5, "min_value": -1.0, "max_value": 4.0, "step": 0.05, "digits": 2, "color": DATA},
                "t2": {"value": 70, "min_value": 0, "max_value": 270, "step": 1, "digits": 0, "color": MODEL},
            },
            notes={
                "d1": "distance reading to wall 1 (m)",
                "t1": "direction of wall 1 normal",
                "d2": "distance reading to wall 2 (m)",
                "t2": "direction of wall 2 normal",
            },
            theme="light",
        )
    )
    return (walls,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, walls):
    _v, _v0 = walls.values, walls.committed_values
    _sigma = 0.15                                    # reading noise of each wall (m), for the orange region
    _kind, _p = wall_fix(_v["t1"], _v["t2"], _v["d1"], _v["d2"])
    _kind0, _p0 = wall_fix(_v0["t1"], _v0["t2"], _v0["d1"], _v0["d2"])
    _det = wall_det(_v["t1"], _v["t2"])
    _segs = []
    for _name, (_t, _d) in {"wall 1": (_v["t1"], _v["d1"]), "wall 2": (_v["t2"], _v["d2"])}.items():
        _a, _b = wall_segment(_t, _d)
        _segs.append({"x1": float(_a[0]), "y1": float(_a[1]), "x2": float(_b[0]), "y2": float(_b[1]), "s": _name})
    _bands = []
    for _t, _d in ((_v["t1"], _v["d1"]), (_v["t2"], _v["d2"])):
        for _sign in (-1.0, 1.0):
            _a, _b = wall_segment(_t, _d + _sign * _sigma)
            _bands.append({"x1": float(_a[0]), "y1": float(_a[1]), "x2": float(_b[0]), "y2": float(_b[1])})
    _ring = ([{"x": float(_q[0]), "y": float(_q[1])} for _q in fix_region(_v["t1"], _v["t2"], _v["d1"], _v["d2"], _sigma)]
             if _kind == "one" else [])
    _fix = [{"x": float(_p[0]), "y": float(_p[1])}] if _kind == "one" else []
    _before = [{"x": float(_p0[0]), "y": float(_p0[1])}] if _kind0 == "one" else []
    _plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: [-1, 5], label: "x (m)" },
            y: { domain: [-1, 5], grid: true, label: "y (m)" },
            color: { legend: true, domain: ["wall 1", "wall 2"], range: ["#147a68", "#6f5cbd"] },
            marks: [
                Plot.link(bands, { x1: "x1", y1: "y1", x2: "x2", y2: "y2", stroke: "#b45b1b", strokeOpacity: 0.5, strokeDasharray: "3,3", clip: true }),
                Plot.link(segs, { x1: "x1", y1: "y1", x2: "x2", y2: "y2", stroke: "s", strokeWidth: 2, clip: true }),
                Plot.line(ring, { x: "x", y: "y", stroke: "#b45b1b", fill: "#b45b1b", fillOpacity: 0.25, clip: true }),
                Plot.dot(before, { x: "x", y: "y", stroke: "#888888", r: 7, strokeDasharray: "3,3", clip: true }),
                Plot.dot(fix, { x: "x", y: "y", fill: "#246bce", r: 5, clip: true }),
                Plot.dot([{x: 0, y: 0}], { x: "x", y: "y", symbol: "times", stroke: "#222222", r: 6 }),
            ],
        })
        """,
        variables={"segs": _segs, "bands": _bands, "ring": _ring, "fix": _fix, "before": _before},
        width=440,
        height=440,
    )
    if _kind == "one":
        _text = (rf"The walls cross: $\det N = \sin(\theta_2 - \theta_1) = {_det:.3f}$, and the fix is "
                 rf"$p = ({_p[0]:.2f}, {_p[1]:.2f})$ m (blue dot).")
    elif _kind == "none":
        _text = r"The walls are parallel, so $\det N = 0$. The two readings disagree: no position fits both. There is no solution."
    else:
        _text = r"The walls are parallel, so $\det N = 0$. Both readings describe the same line: every point on it fits. There are infinitely many solutions."
    mo.vstack(
        [
            walls,
            _plot,
            mo.md(
                rf"""
                {_text}
                Green and purple: the two wall lines. Dashed orange: each line moved by $\pm {_sigma * 100:.0f}$ cm of reading noise.
                The orange region holds every position that fits both readings within that noise. Black cross: the map origin.
                While you drag, a dashed gray ring marks the fix from before the drag.
                """
            ),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo, walls):
    _v = walls.values
    _sigma = 0.15
    _kind = wall_fix(_v["t1"], _v["t2"], _v["d1"], _v["d2"])[0]
    if _kind == "one":
        _obs = (f"One meter of error in $d_1$ moves the fix by $1/|\\sin(\\theta_2 - \\theta_1)| = {fix_shift_per_meter(_v['t1'], _v['t2']):.2f}$ m, along wall 2. "
                f"The orange region has the area $(2\\sigma)^2 / |\\det N| = {fix_region_area(_v['t1'], _v['t2'], _sigma) * 1e4:.0f}$ cm². "
                f"Perpendicular walls give the smallest region, {fix_region_area(0, 90, _sigma) * 1e4:.0f} cm².")
    else:
        _obs = ("With $\\det N = 0$ the matrix $N$ has no inverse. "
                "A solver that divides by $\\det N$ must check it first, as the code of `wall_fix` does.")
    mo.md(rf"""
    **Analogy.** Two rulers laid on a table cross at one point. At a right angle the crossing is sharp.
    Nearly parallel rulers cross somewhere far along, and a tiny nudge slides the crossing a long way.

    **Do.** Predict first, then drag to check:

    1. Which $\theta_2$ gives the smallest orange region? Drag $\theta_2$ to check.
    2. Set $\theta_2 = \theta_1$. Then drag $d_2$ until it equals $d_1$. What happens to the solution?
    3. Set $\theta_2 = \theta_1 + 180^\circ$. Which $d_2$ now gives infinitely many solutions?

    **Observe.** {_obs}
    A small determinant does not stop the solve. It warns that reading errors grow on the way to the answer.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_walls = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_walls])
    return (check_walls,)


@app.cell(hide_code=True)
def _(check_walls, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_walls.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Forward substitution: the simulation loop is a triangular solve

    Section 1 solved two equations at once. A simulation has one equation for each time step.
    Must a computer solve them all at once, or is there a shortcut?
    A robot with drag keeps the share $a$ of its speed from one step to the next. Its motor adds the push $u_k$:
    $v_k = a\, v_{k-1} + u_k$, with $v_0 = 0$. Write all $n$ steps as one system $L v = u$.
    $L$ has ones on its diagonal and $-a$ directly below it: it is lower triangular (T3).
    So row 1 holds only $v_1$. Row 2 holds $v_1$ and $v_2$, and row 1 already gave $v_1$.
    Forward substitution uses this from the top row down: $v_i = (u_i - \sum_{j<i} L_{ij} v_j) / L_{ii}$.
    For this $L$ that is exactly the simulation loop.
    The determinant of a triangular matrix is the product of its diagonal, so $\det L = 1$ for every $a$.
    Does $\det L = 1$ make the solve safe? Drag $a$ and watch the error.
    Source: ROB 101 textbook, sections 3.3 to 3.5; ROB 101 Julia homework 2, problems 4 and 5.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, UNCERTAINTY, mo):
    recursion = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"v_k &= \note{aa}{\tangle{a}}\, v_{k-1} + u_k,\quad k \le \note{nn}{\tangle{n}} \\"
                r"\tilde u_1 &= u_1 + \note{ee}{\tangle{eps}}"
                r"\end{aligned}"
            ),
            parameters={
                "a": {"value": 0.9, "min_value": 0.5, "max_value": 1.5, "step": 0.01, "digits": 2, "color": MODEL},
                "n": {"value": 30, "min_value": 5, "max_value": 60, "step": 1, "digits": 0, "color": MODEL},
                "eps": {"value": 0.5, "min_value": -1.0, "max_value": 1.0, "step": 0.05, "digits": 2, "color": UNCERTAINTY},
            },
            notes={
                "aa": "share of speed kept per step",
                "nn": "number of steps",
                "ee": "misread first push (m/s)",
            },
            theme="light",
        )
    )
    return (recursion,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, recursion):
    _v, _v0 = recursion.values, recursion.committed_values
    _a, _n, _eps = _v["a"], int(_v["n"]), _v["eps"]
    _true, _bad = speed_run(_a, _n), speed_run(_a, _n, _eps)
    _before = speed_run(_v0["a"], int(_v0["n"]), _v0["eps"])
    _gap = np.abs(_bad - _true)
    _rows = ([{"k": _k + 1, "v": float(_x), "s": "true speed"} for _k, _x in enumerate(_true)]
             + [{"k": _k + 1, "v": float(_x), "s": "with the misread push"} for _k, _x in enumerate(_bad)])
    _speed_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: [0, 60], label: "step k" },
            y: { domain: [-1, 6], grid: true, label: "speed v_k (m/s)" },
            color: { legend: true, domain: ["true speed", "with the misread push"], range: ["#246bce", "#b45b1b"] },
            marks: [
                Plot.line(before, { x: "k", y: "v", stroke: "#888888", strokeDasharray: "4,4", clip: true }),
                Plot.line(rows, { x: "k", y: "v", stroke: "s", strokeWidth: 2, clip: true }),
            ],
        })
        """,
        variables={"rows": _rows, "before": [{"k": _k + 1, "v": float(_x)} for _k, _x in enumerate(_before)]},
        width=380,
        height=320,
    )
    _err_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            marginLeft: 50,
            x: { domain: [0, 60], label: "step k" },
            y: { type: "log", domain: [1e-6, 1e6], grid: true, label: "speed error |ṽ_k − v_k| (log scale)" },
            marks: [
                Plot.line(err, { x: "k", y: "e", stroke: "#b45b1b", strokeWidth: 2, clip: true }),
            ],
        })
        """,
        variables={"err": [{"k": _k + 1, "e": max(float(_e), 1e-12)} for _k, _e in enumerate(_gap)]},
        width=320,
        height=320,
    )
    _kappa = float(np.linalg.cond(recursion_matrix(_a, _n)))
    _low, _high = recursion_condition_bounds(_a, _n)
    _bound = (f"For $|a| < 1$ it stays below $(1 + |a|)/(1 - |a|) = {_high:.1f}$ at any length."
              if _high is not None else f"It is at least $|a|^{{n-1}} = {_low:.3g}$.")
    mo.vstack(
        [
            recursion,
            mo.hstack([_speed_plot, _err_plot], justify="start", gap=1),
            mo.md(
                rf"""
                Left: the speeds from forward substitution, with and without the misread first push.
                While you drag, a dashed gray line shows the misread run from before the drag.
                Right: the gap between the two runs, on a log scale. At step $n = {_n}$ it is ${_gap[-1]:.3g}$ m/s.
                $\det L = {np.prod(np.diag(recursion_matrix(_a, _n))):.0f}$, but the condition number is $\kappa(L) = {_kappa:.3g}$. {_bound}
                """
            ),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo, recursion):
    _v = recursion.values
    _a, _n, _eps = _v["a"], int(_v["n"]), _v["eps"]
    if _a < 1.0:
        _fate = f"With $a = {_a:.2f} < 1$ the error fades: drag forgets the misread push."
    elif abs(_a - 1.0) < 1e-9:
        _fate = "With $a = 1$ the error stays at its first size: dead reckoning keeps an early error forever."
    else:
        _fate = f"With $a = {_a:.2f} > 1$ the error grows at every step: the recursion is unstable."
    mo.md(rf"""
    **Analogy.** A rumor passed down a line of people. If each person repeats it a bit weaker, it dies out.
    If each person adds to it, a small slip at the front becomes a big story at the end.

    **Do.** Predict first, then drag to check:

    1. Set $a = 1.00$. How does the error at step $n$ compare with $\varepsilon$?
    2. Set $a = 1.20$ and $n = 40$. Predict the error at the last step from $a^{{n-1}} \varepsilon$.
    3. Does $\det L$ change when you drag $a$? Does $\kappa(L)$?

    **Observe.** {_fate}
    The gap at step $k$ is exactly $a^{{k-1}} \varepsilon$: here ${abs(_eps) * abs(_a) ** (_n - 1):.3g}$ m/s at $k = {_n}$.
    The determinant is 1 in every case, so it says nothing about this growth. The condition number does.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_loop = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_loop])
    return (check_loop,)


@app.cell(hide_code=True)
def _(check_loop, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_loop.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Back substitution, a zero on the diagonal, and the cost of a solve

    A full system has no row with a single unknown. Gaussian elimination makes one: it turns the system into $U x = b$.
    $U$ is upper triangular, so its bottom row holds only $x_n$ (T3).
    Back substitution runs the loop of section 2 from the bottom row up: $x_i = (b_i - \sum_{j>i} U_{ij} x_j) / U_{ii}$.
    Each step divides by $U_{ii}$. What if that entry is zero?
    A zero diagonal entry stops the loop: then $\det U = 0$, and $U x = b$ has no unique solution.
    A good solver checks each $U_{ii}$ and reports the row, as ROB 101 Julia homework 4 asks.
    How much work is one solve? Count the flops (T4).
    Each row costs one division and a short dot product, so a triangular solve costs $n^2$ flops.
    Gaussian elimination of a full matrix costs about $\tfrac23 n^3$ flops before that.
    Source: ROB 101 textbook, section 3.6; Golub and Van Loan (2013), sections 3.1 and 3.2.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, mo):
    backsub = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"U x &= b,\quad U_{33} = \note{u33}{\tangle{u33}} \\"
                r"\text{cost} &= n^2,\quad n = \note{nn}{\tangle{n}}"
                r"\end{aligned}"
            ),
            parameters={
                "u33": {"value": 1.0, "min_value": -2.0, "max_value": 2.0, "step": 0.05, "digits": 2, "color": MODEL},
                "n": {"value": 100, "min_value": 2, "max_value": 2000, "step": 2, "digits": 0, "color": MODEL},
            },
            notes={
                "u33": "third diagonal entry of U",
                "nn": "number of unknowns",
            },
            theme="light",
        )
    )
    return (backsub,)


@app.cell(hide_code=True)
def _(ObservablePlot, backsub, mo):
    _v, _v0 = backsub.values, backsub.committed_values
    _U, _b = demo_upper(_v["u33"])
    _x, _failed = back_substitution(_U, _b)
    _bars = [{"i": f"x{_i + 1}", "x": float(_x[_i]) if not np.isnan(_x[_i]) else 0.0,
              "s": "solved" if not np.isnan(_x[_i]) else "not reached"} for _i in range(5)]
    _sol_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: ["x1", "x2", "x3", "x4", "x5"], label: "unknown" },
            y: { domain: [-6, 6], grid: true, label: "value" },
            color: { legend: true, domain: ["solved", "not reached"], range: ["#246bce", "#bbbbbb"] },
            marks: [
                Plot.ruleY([0]),
                Plot.barY(bars, { x: "i", y: "x", fill: "s", clip: true }),
                Plot.dot(bars.filter(d => d.s == "not reached"), { x: "i", y: 0, symbol: "times", stroke: "#888888", r: 6 }),
            ],
        })
        """,
        variables={"bars": _bars},
        width=320,
        height=300,
    )
    _ns = np.unique(np.round(np.logspace(np.log10(2), np.log10(2000), 60)).astype(int))
    _rows = ([{"n": int(_m), "f": triangular_flops(int(_m)), "s": "triangular solve, n²"} for _m in _ns]
             + [{"n": int(_m), "f": elimination_flops(int(_m)), "s": "elimination, about 2n³/3"} for _m in _ns])
    _n = int(_v["n"])
    _now = [{"n": _n, "f": triangular_flops(_n)}, {"n": _n, "f": max(elimination_flops(_n), 1)}]
    _cost_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            marginLeft: 50,
            x: { type: "log", domain: [2, 2000], label: "unknowns n (log scale)" },
            y: { type: "log", domain: [1, 1e10], grid: true, label: "flops (log scale)" },
            color: { legend: true, domain: ["triangular solve, n²", "elimination, about 2n³/3"], range: ["#246bce", "#444444"] },
            marks: [
                Plot.ruleX([before], { stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.ruleX([now[0].n], { stroke: "#6f5cbd" }),
                Plot.line(rows, { x: "n", y: "f", stroke: "s", strokeWidth: 2 }),
                Plot.dot(now, { x: "n", y: "f", fill: "#6f5cbd", r: 5 }),
            ],
        })
        """,
        variables={"rows": _rows, "now": _now, "before": int(_v0["n"])},
        width=380,
        height=300,
    )
    if _failed is None:
        _text = (rf"Back substitution solves all five rows: $x = ({', '.join(f'{_q:.2f}' for _q in _x)})$. "
                 rf"$\det U = {np.prod(np.diag(_U)):.2f}$.")
    else:
        _text = (rf"Back substitution solves rows 5 and 4, then stops at row {_failed + 1}: $U_{{{_failed + 1}{_failed + 1}}} = 0$. "
                 rf"$\det U = 0$, so $U x = b$ has no unique solution.")
    mo.vstack(
        [
            backsub,
            mo.hstack([_sol_plot, _cost_plot], justify="start", gap=1),
            mo.md(
                rf"""
                {_text}
                Left: the solution of the 5 x 5 system. Right: the flops of one solve against $n$, both axes on a log scale.
                While you drag, a dashed gray line marks the $n$ from before the drag.
                """
            ),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(backsub, mo):
    _v = backsub.values
    _n = int(_v["n"])
    _x = back_substitution(*demo_upper(_v["u33"]))[0]
    _x3 = "" if np.isnan(_x[2]) else rf" Now $x_3 = 5 / U_{{33}} = {_x[2]:.2f}$: a small $U_{{33}}$ gives a large $x_3$."
    mo.md(rf"""
    **Analogy.** Unpacking a stack of boxes. Only the top box is free at first, and each box you lift frees the next one.
    A box glued to the table stops the whole job at that layer.

    **Do.** Predict first, then drag to check:

    1. Drag $U_{{33}}$ toward 0. Which unknowns grow, and which stay the same?
    2. Set $U_{{33}} = 0$. Which rows does back substitution still solve?
    3. Double $n$. By what factor do the two costs grow?

    **Observe.** Rows 5 and 4 never use $U_{{33}}$, so $x_5$ and $x_4$ stay fixed.
    {_x3}
    For $n = {_n}$ a triangular solve costs {triangular_flops(_n):,} flops. Elimination costs {elimination_flops(_n):,}.
    That is {elimination_flops(_n) / triangular_flops(_n):.0f} times more. The next notebook factors once and then only does triangular solves.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_backsub = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_backsub])
    return (check_backsub,)


@app.cell(hide_code=True)
def _(check_backsub, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_backsub.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: the 2 x 2 determinant and the fix": mo.md(r"""
            Why the determinant? The test $\det N \ne 0$ separates one solution from none or many (section 1).
            $N = \begin{bmatrix} \cos\theta_1 & \sin\theta_1 \\ \cos\theta_2 & \sin\theta_2 \end{bmatrix}$, so
            $\det N = \cos\theta_1 \sin\theta_2 - \sin\theta_1 \cos\theta_2 = \sin(\theta_2 - \theta_1)$.

            Why invert $N$? The fix is $p = N^{-1} d$, so $N^{-1}$ shows how an error in $d$ reaches $p$.
            For $\det N \ne 0$, $N^{-1} = \frac{1}{\det N} \begin{bmatrix} \sin\theta_2 & -\sin\theta_1 \\ -\cos\theta_2 & \cos\theta_1 \end{bmatrix}$.

            Why change $d_1$ alone? A reading error of one wall is a change of one entry of $d$.
            A change $\delta$ of $d_1$ moves the fix by $\delta N^{-1} e_1 = \frac{\delta}{\det N} (\sin\theta_2, -\cos\theta_2)$.
            That vector lies along wall 2 and has the length $|\delta| / |\sin(\theta_2 - \theta_1)|$.

            Why an area? Both readings carry noise at once, so the fix can land anywhere in a region.
            The orange region is the image of the square $|e_1|, |e_2| \le \sigma$ under $N^{-1}$.
            A linear map scales areas by $|\det|$, so its area is $(2\sigma)^2 / |\det N|$.

            Tests: `test_wall_fix_matches_numpy_solve`, `test_det_of_wall_matrix_is_the_sine_of_the_angle_gap`,
            `test_fix_moves_one_over_sine_per_meter`, `test_fix_region_area_matches_shoelace_and_monte_carlo`,
            `test_parallel_walls_give_none_or_many`.
            Source: ROB 101 textbook, sections 1.2 and 2.6.
            """),
            "Derivation: the error of the recursion and the condition number": mo.md(r"""
            Why subtract the two runs? Their difference is the error that the misread push causes, and nothing else.
            The misread run solves $L \tilde v = u + \varepsilon e_1$. Subtract $L v = u$: $L (\tilde v - v) = \varepsilon e_1$.

            Why forward substitution again? The error solves a lower triangular system too (T3).
            Forward substitution of $\varepsilon e_1$ gives $\varepsilon, a\varepsilon, a^2\varepsilon, \dots$: the gap at step $k$ is $a^{k-1}\varepsilon$.

            Why look at $L^{-1}$? Every input error reaches the speeds through $L^{-1}$, so its size bounds the damage.
            The same steps show that $L^{-1}$ holds $a^{i-j}$ at row $i$, column $j \le i$. Its corner entry is $a^{n-1}$.
            So $\lVert L^{-1} \rVert_2 \ge |a|^{n-1}$. With $\lVert L \rVert_2 \ge 1$, $\kappa(L) \ge |a|^{n-1}$.

            Why an upper bound as well? It shows that with drag, $|a| < 1$, the solve stays safe at any length.
            For $|a| < 1$: $\lVert L \rVert_2 \le 1 + |a|$ and $\lVert L^{-1} \rVert_2 \le \sum_k |a|^k \le 1/(1 - |a|)$.
            So $\kappa(L) \le (1 + |a|)/(1 - |a|)$, at any length $n$.
            $\det L = 1$ in both cases: the determinant does not measure how much a solve amplifies errors.

            Tests: `test_forward_substitution_is_the_simulation_loop`, `test_input_error_grows_as_a_power_of_a`,
            `test_condition_number_of_the_recursion_lies_within_its_bounds`, `test_det_of_a_triangular_matrix_is_the_product_of_its_diagonal`.
            Source: Higham (2002), chapter 8; ROB 101 textbook, section 3.4.
            """),
            "Derivation: the flop counts": mo.md(r"""
            Why count row by row? Each row of the loop does the same kinds of flops (T4), only more of them further down.
            Row $i$ of a triangular solve needs $i - 1$ multiplications, $i - 1$ subtractions and one division.
            The sum over $i = 1, \dots, n$ is $n(n-1) + n = n^2$.

            Why count elimination as well? A full system needs it before any triangular solve can start (section 3).
            Step $k$ of elimination clears $m = n - k$ rows below the pivot. Each row needs one division for the multiplier.
            It needs $2m$ flops for the rest of the row of $A$, and 2 for $b$.
            The sum $\sum_{m=1}^{n-1} m(2m + 3) = \frac{(n-1)n(2n-1)}{3} + \frac{3n(n-1)}{2}$ is about $\tfrac23 n^3$.

            Tests: `test_flop_formulas_match_counted_loops`, `test_forward_and_back_substitution_match_numpy`,
            `test_back_substitution_stops_at_a_zero_pivot`.
            Source: Golub and Van Loan (2013), sections 3.1 and 3.2.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _a, _n, _eps = 1.1, 50, 0.01
    mo.vstack(
        [
            mo.md(rf"""
            ## 4. Teach back

            **Teach back.** A robot integrates $x_k = {_a}\, x_{{k-1}} + u_k$ over {_n} steps. Its first input is off by {_eps} m.
            Its matrix $L$ has $\det L = 1$. Is the result safe? What is the error at the last step?
            Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(rf"""
            No. Forward substitution carries the first error forward with the factor $a$ at each step.
            At step {_n} it is $a^{{{_n - 1}}} \cdot {_eps} = {_a ** (_n - 1) * _eps:.3f}$ m.
            The condition number shows the danger: $\kappa(L) = {np.linalg.cond(recursion_matrix(_a, _n)):.0f}$.
            The determinant is the product of the diagonal ones, so it cannot see the off-diagonal $-a$.
            """)}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread section 2 and the derivation of the error of the recursion.
            Then read ROB 101 textbook, sections 3.3 to 3.6, and Higham (2002), section 8.1.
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
