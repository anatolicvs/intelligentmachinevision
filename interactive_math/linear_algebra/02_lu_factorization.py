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
def demo_matrix(a11):
    """The 3 x 3 matrix of section 1, with the top-left entry set to a11. det = 39 a11 - 42."""
    return np.array([[a11, 2.0, 1.0], [4.0, 7.0, 3.0], [-2.0, 1.0, 6.0]])


@app.function
def peel(M, k):
    """Peel k layers off M: M - sum_{i<k} C_i R_i, with R_i the pivot row and C_i the pivot column / pivot.

    No row swaps. Returns (L, U, rest, failed): the first k columns of L, the first k rows of U,
    the remaining matrix, and the 0-based step at which a zero pivot stopped the peeling (None if none did).
    """
    M = np.asarray(M, dtype=float)
    n = len(M)
    L, U, rest = np.zeros((n, n)), np.zeros((n, n)), M.copy()
    for i in range(k):
        pivot = rest[i, i]
        if pivot == 0.0:
            return L, U, rest, i
        U[i] = rest[i]                         # R_i: the row of the pivot
        L[:, i] = rest[:, i] / pivot           # C_i: the column of the pivot, scaled so that L_ii = 1
        rest = rest - np.outer(L[:, i], U[i])  # zeros row i and column i of the rest
    return L, U, rest, None


@app.function
def doolittle(M):
    """LU without row swaps by the dot-product (Doolittle) formulas, a second algorithm for the tests.

    U_ij = M_ij - sum_{k<i} L_ik U_kj (j >= i);  L_ji = (M_ji - sum_{k<i} L_jk U_ki) / U_ii (j > i).
    """
    M = np.asarray(M, dtype=float)
    n = len(M)
    L, U = np.eye(n), np.zeros((n, n))
    for i in range(n):
        for j in range(i, n):
            U[i, j] = M[i, j] - L[i, :i] @ U[:i, j]
        for j in range(i + 1, n):
            L[j, i] = (M[j, i] - L[j, :i] @ U[:i, i]) / U[i, i]
    return L, U


@app.function
def lu_partial(A):
    """LU with partial pivoting: P A = L U. Each step swaps the row with the largest |entry| of the
    column into the pivot place, then peels one layer. Returns (perm, L, U, swaps): P A = A[perm].
    """
    A = np.asarray(A, dtype=float)
    n = len(A)
    rest, perm, L, U, swaps = A.copy(), np.arange(n), np.zeros((n, n)), np.zeros((n, n)), 0
    for i in range(n):
        p = i + int(np.argmax(np.abs(rest[i:, i])))
        if p != i:
            rest[[i, p]], perm[[i, p]], L[[i, p]] = rest[[p, i]], perm[[p, i]], L[[p, i]]
            swaps += 1
        if rest[i, i] == 0.0:
            raise ZeroDivisionError(f"column {i} has no nonzero pivot: A is singular")
        U[i, i:] = rest[i, i:]                          # R_i: the pivot row
        L[i:, i] = rest[i:, i] / rest[i, i]             # C_i: the pivot column over the pivot
        rest[i:, i:] -= np.outer(L[i:, i], U[i, i:])    # peel one layer
    return perm, L, U, swaps


@app.function
def forward_substitution(L, b):
    """Solve L y = b for a lower triangular L, from the top row down."""
    y = np.zeros(len(b))
    for i in range(len(b)):
        y[i] = (b[i] - L[i, :i] @ y[:i]) / L[i, i]
    return y


@app.function
def back_substitution(U, y):
    """Solve U x = y for an upper triangular U, from the bottom row up."""
    n = len(y)
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (y[i] - U[i, i + 1:] @ x[i + 1:]) / U[i, i]
    return x


@app.function
def lu_solve(factors, b):
    """Solve A x = b from P A = L U: forward substitution of L y = P b, then back substitution of U x = y."""
    perm, L, U, _ = factors
    return back_substitution(U, forward_substitution(L, np.asarray(b, dtype=float)[perm]))


@app.function
def lu_det(factors):
    """det A = (-1)^swaps prod_i U_ii, because det P = (-1)^swaps and det L = 1."""
    perm, L, U, swaps = factors
    return (-1.0) ** swaps * float(np.prod(np.diag(U)))


@app.function
def tiny_pivot_errors(p):
    """Solve [[eps, 1], [1, 1]] x = [1, 2] with eps = 10^-p, without and with a row swap.

    Returns (error without swap, error with swap, growth factor without swap). The exact answer is
    x1 = 1/(1 - eps), x2 = (1 - 2 eps)/(1 - eps). The growth factor is max |U| / max |A|.
    """
    eps = 10.0 ** (-p)
    A, b = np.array([[eps, 1.0], [1.0, 1.0]]), np.array([1.0, 2.0])
    exact = np.array([1.0 / (1.0 - eps), (1.0 - 2.0 * eps) / (1.0 - eps)])
    L, U, _, _ = peel(A, 2)
    L[1, 1] = 1.0
    plain = back_substitution(U, forward_substitution(L, b))
    swapped = lu_solve(lu_partial(A), b)
    growth = float(np.max(np.abs(U)) / np.max(np.abs(A)))
    return float(np.max(np.abs(plain - exact))), float(np.max(np.abs(swapped - exact))), growth


@app.function
def truss(h):
    """A Warren truss bridge of span 8 m and height h: 5 bottom joints, 4 top joints, 15 members.

    Returns (joints (9, 2), members as pairs of joint indices). Joint 0 is a pin, joint 4 a roller.
    """
    bottom = [(2.0 * i, 0.0) for i in range(5)]
    top = [(1.0 + 2.0 * i, h) for i in range(4)]
    members = [(i, i + 1) for i in range(4)] + [(5 + i, 6 + i) for i in range(3)]
    for i in range(4):
        members += [(i, 5 + i), (5 + i, i + 1)]
    return np.array(bottom + top), members


@app.function
def truss_matrix(h):
    """The 18 x 18 equilibrium matrix A of the truss: A f + P = 0 at every joint.

    Unknowns f: the 15 member forces (tension positive), then the reactions R0x, R0y (pin) and R4y (roller).
    Rows 2j and 2j+1: the x and y force balance of joint j. A member pulls each end toward the other end.
    """
    joints, members = truss(h)
    A = np.zeros((2 * len(joints), len(members) + 3))
    for m, (a, b) in enumerate(members):
        u = (joints[b] - joints[a]) / np.linalg.norm(joints[b] - joints[a])
        A[2 * a:2 * a + 2, m] += u
        A[2 * b:2 * b + 2, m] -= u
    A[0, 15], A[1, 16], A[9, 17] = 1.0, 1.0, 1.0
    return A


@app.function
def robot_load(s, weight):
    """The joint loads P (18,) of a robot of the given weight (kN) at s meters on the bottom chord.

    The weight splits between the two bottom joints around s by the lever rule.
    """
    P = np.zeros(18)
    s = min(max(s, 0.0), 8.0)
    i = min(int(s // 2.0), 3)
    share = (s - 2.0 * i) / 2.0
    P[2 * i + 1] -= weight * (1.0 - share)
    P[2 * (i + 1) + 1] -= weight * share
    return P


@app.function
def bending_moment(x, s, weight, span=8.0):
    """The moment (kN m) at x of a simple beam of the given span with one load at s: the beam view of the truss."""
    left = weight * (span - s) / span
    return left * x - (weight * (x - s) if x > s else 0.0)


@app.function
def lu_flops(n):
    """Flops of the LU factorization: step k divides m = n-1-k entries and updates an m x m block.

    sum_{m=1}^{n-1} (m + 2 m^2) = n(n-1)/2 + (n-1)n(2n-1)/3, about 2n^3/3.
    """
    return n * (n - 1) // 2 + (n - 1) * n * (2 * n - 1) // 3


@app.function
def counted_lu_flops(n):
    """Count the flops of lu_partial by running its loops (swaps cost no flops)."""
    flops = 0
    for i in range(n):
        m = n - 1 - i
        flops += m             # the multipliers L[i+1:, i]
        flops += 2 * m * m     # rest[i+1:, i+1:] -= outer(L, row)
    return flops


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("What is the second way to multiply two matrices, and why does LU need it?",
         "A B = $\\Sigma_{k}$ (column k of A)(row k of B): a sum of column-times-row pieces. "
         "LU peels one such piece off the matrix at each step: M = Σ $C_{k}$ $R_{k}$ = L U."),
        ("What does one peeling step of LU do?",
         "It takes the pivot row as R, the pivot column divided by the pivot as C, and subtracts C R. "
         "This zeros the first row and the first column of the rest."),
        ("Why does LU swap rows?",
         "A zero pivot stops the peeling, and a tiny pivot gives huge multipliers that wipe out digits. "
         "Partial pivoting moves the largest entry of the column into the pivot place, so |$L_{ij}$| ≤ 1."),
        ("How do you solve A x = b once you have P A = L U?",
         "Forward substitution of L y = P b, then back substitution of U x = y. Each costs n² flops."),
        ("How does LU give the determinant?",
         "det A = (−1)${}^{number of row swaps}$ times the product of the diagonal of U."),
        ("Why factor once and solve many times?",
         "The factorization costs about 2n³/3 flops, each pair of triangular solves 2n². "
         "A new load needs only the solves; a new matrix needs a new factorization."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Product: row times column",
         r"Entry $(i, j)$ of $A B$ is the dot product of row $i$ of $A$ and column $j$ of $B$."),
        ("T2", "Swapping equations keeps solutions",
         "Swapping two equations of a system, in A and in b alike, keeps every solution."),
        ("T3", "Doubles keep 53 binary digits",
         "A double-precision number keeps at most 53 binary digits, about 16 decimal digits. Rounding drops every digit beyond them."),
        ("T4", "A joint at rest: zero force",
         "Every joint of a bridge at rest has zero net force, in x and in y."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("P", "Peeling gives M = L U", ["T1"]),
        ("Z", "Zero pivot stops the peeling", ["P"]),
        ("S", "Tiny pivot wipes out digits", ["P", "T3"]),
        ("W", "Row swaps keep multipliers small", ["Z", "S", "T2"]),
        ("B", "Bridge: two equations per joint", ["T4"]),
        ("G", "Factor once, solve each load", ["W", "B"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "Forward substitution solves L y = b. Which unknown does it find first?",
         "y1, from the top row", ["yn, from the bottom row", "All of them at once", "The largest one first"],
         r"Row 1 of a lower triangular $L$ holds only $y_1$, so $y_1 = b_1 / L_{11}$. "
         "The answer yn describes back substitution on an upper triangular matrix. "
         "If this was new, read [Linear systems](01_linear_systems.py), section 2."),
        ("footing", "What does one triangular solve with n unknowns cost?",
         "n² flops", ["n flops", "n³ flops", "2n³/3 flops"],
         r"Row $i$ needs $i - 1$ multiplications, $i - 1$ subtractions and one division. The sum is $n^2$. "
         r"The answer $\tfrac23 n^3$ is the cost of elimination on a full matrix. "
         "If this was new, read [Linear systems](01_linear_systems.py), section 3."),
        ("footing", "Which parts of A and B give entry (2, 3) of the product A B?",
         "Row 2 of A and column 3 of B",
         ["Column 2 of A and row 3 of B", "Row 2 of A and row 3 of B", "Column 3 of A and row 2 of B"],
         r"Entry $(i, j)$ is row $i$ of $A$ times column $j$ of $B$ (T1). "
         "Column times row gives a whole matrix, not one entry: section 1 uses exactly that. "
         "If this was new, read [Matrices as maps](../foundations/01_linear_maps.py), section 1."),
        (1, "$M_{11}$ = 2 and $M_{21}$ = 4. What is the first multiplier $L_{21}$?",
         "2", ["0.5", "4", "8"],
         r"$C_1$ is column 1 divided by the pivot, so $L_{21} = 4 / 2 = 2$. "
         "The answer 0.5 divides the pivot by the entry. The answer 4 forgets to divide."),
        (1, "Set $M_{11}$ = 0. The matrix keeps det M = -42. What does plain peeling do?",
         "It stops at peel 1", ["It runs through all three peels", "It stops at peel 3"],
         r"Peel 1 divides column 1 by the pivot $M_{11} = 0$. "
         r"If you expected all three peels, you trusted $\det M \ne 0$ to protect the peeling. "
         "It does not. A row swap fixes this matrix: section 2."),
        (2, "No row swap and ε = 10⁻⁶. What is the growth factor max|U| / max|A|?",
         "About one million", ["About one", "About one millionth", "About two"],
         r"$U_{22} = 1 - 1/\varepsilon = -999{,}999$, and the largest entry of $A$ is 1. "
         "If you picked about one, you expected the factors to stay as small as the matrix. "
         "The tiny pivot makes them huge."),
        (2, "ε = 10⁻¹². Which solve keeps every digit of x?",
         "Only the solve with the row swap", ["Only the solve without a swap", "Both solves", "Neither solve"],
         "With the swap, the pivot is 1 and no entry grows. "
         r"Without it, the error of $x_1$ is $2.2 \times 10^{-5}$ (second derivation). "
         "If you picked both solves, you trusted the harmless matrix. The order of the rows matters too."),
        (3, "You double the robot weight W. What happens to every member force?",
         "It doubles", ["It stays the same", "It grows four times", "Only the forces near the robot double"],
         r"$A f = -P$ is linear in $P$, and $P$ doubles with $W$. "
         "The answer about the forces near the robot forgets that every joint equation shares the load."),
        (3, "The robot moves to a new position s. What must the computer redo?",
         "Only the two triangular solves", ["The factorization and the two solves", "Only the factorization"],
         r"The position changes only the load $P(s)$, not the matrix $A$. So $P A = L U$ stays valid. "
         "Only a new matrix, for example a new height h, needs a new factorization."),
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
def test_peeling_rebuilds_the_matrix():
    M = demo_matrix(2.0)
    L, U, rest, failed = peel(M, 3)
    assert failed is None and np.allclose(rest, 0.0, atol=1e-12)
    assert np.allclose(L @ U, M, atol=1e-12)
    assert np.allclose(np.triu(L, 1), 0.0) and np.allclose(np.diag(L), 1.0) and np.allclose(np.tril(U, -1), 0.0)


@app.function
def test_peeling_matches_the_doolittle_formulas():
    # A second algorithm (dot products, no rank-one updates) gives the same unique factors.
    for a11 in (2.0, -0.7, 3.5):
        L, U, _, _ = peel(demo_matrix(a11), 3)
        L2, U2 = doolittle(demo_matrix(a11))
        assert np.allclose(L, L2, atol=1e-12) and np.allclose(U, U2, atol=1e-12)


@app.function
def test_each_peel_zeros_one_more_row_and_column():
    M = demo_matrix(2.0)
    for k in range(4):
        rest = peel(M, k)[2]
        assert np.allclose(rest[:k, :], 0.0, atol=1e-12) and np.allclose(rest[:, :k], 0.0, atol=1e-12)


@app.function
def test_determinant_from_the_peeled_diagonal():
    for a11 in (2.0, 0.5, -1.0, 3.0):
        U = peel(demo_matrix(a11), 3)[1]
        assert abs(np.prod(np.diag(U)) - (39.0 * a11 - 42.0)) < 1e-9          # cofactor expansion by hand
        assert abs(np.prod(np.diag(U)) - np.linalg.det(demo_matrix(a11))) < 1e-9


@app.function
def test_zero_pivot_stops_the_peeling():
    assert peel(demo_matrix(0.0), 3)[3] == 0


@app.function
def test_partial_pivoting_factors_and_solves():
    # Seeded random matrices: deterministic, so the test cannot fail by chance.
    rng = np.random.default_rng(5)
    for n in (2, 5, 12, 18):
        A, b = rng.normal(size=(n, n)), rng.normal(size=n)
        factors = lu_partial(A)
        perm, L, U, swaps = factors
        assert np.allclose(A[perm], L @ U, atol=1e-10)
        assert np.max(np.abs(L)) <= 1.0 + 1e-12                           # partial pivoting bounds the multipliers
        assert np.allclose(lu_solve(factors, b), np.linalg.solve(A, b), atol=1e-9)
        assert abs(lu_det(factors) - np.linalg.det(A)) < 1e-9 * max(1.0, abs(np.linalg.det(A)))


@app.function
def test_tiny_pivot_destroys_the_plain_solve_but_not_the_swapped_one():
    plain, swapped, growth = tiny_pivot_errors(12.0)
    assert plain > 1e-6 and swapped < 1e-15
    assert abs(growth - (1e12 - 1.0)) < 1e-3                                # max |U| = |1 - 1/eps|
    plain, swapped, _ = tiny_pivot_errors(1.0)
    assert plain < 1e-14 and swapped < 1e-15


@app.function
def test_truss_matrix_needs_row_swaps():
    A = truss_matrix(1.5)
    assert np.min(np.abs(np.diag(A))) == 0.0                                # a zero on the diagonal: plain LU stops
    assert peel(A, 18)[3] is not None
    assert lu_partial(A)[3] > 0


@app.function
def test_truss_solution_is_in_global_equilibrium():
    # Independent of the joint equations: the reactions balance the weight and its moment about joint 0.
    for s in (0.7, 4.0, 6.3):
        f = lu_solve(lu_partial(truss_matrix(1.5)), -robot_load(s, 10.0))
        assert abs(f[16] + f[17] - 10.0) < 1e-9 and abs(f[15]) < 1e-9
        assert abs(8.0 * f[17] - 10.0 * s) < 1e-9


@app.function
def test_top_chord_force_is_the_beam_moment_over_the_height():
    # Method of sections: cut the top chord member over x = 4 m (joints 6-7). Moments about joint 2 at (4, 0).
    for h in (0.8, 1.5, 3.0):
        for s in (1.0, 4.0, 7.0):
            f = lu_solve(lu_partial(truss_matrix(h)), -robot_load(s, 10.0))
            assert abs(f[5] + bending_moment(4.0, s, 10.0) / h) < 1e-9          # member 5 joins joints 6 and 7


@app.function
def test_truss_solve_matches_numpy():
    A = truss_matrix(1.5)
    b = -robot_load(3.1, 12.0)
    assert np.allclose(lu_solve(lu_partial(A), b), np.linalg.solve(A, b), atol=1e-10)


@app.function
def test_lu_flop_formula_matches_counted_loops():
    for n in range(1, 25):
        assert counted_lu_flops(n) == lu_flops(n)
    assert abs(lu_flops(1000) / (2 * 1000 ** 3 / 3) - 1.0) < 0.003


@app.function
def test_quiz_answers():
    # The numbers of quiz_cards(), all deterministic: no random draw, so no false failure.
    L = np.array([[2.0, 0.0, 0.0], [1.0, 3.0, 0.0], [4.0, -1.0, 5.0]])
    b = np.array([4.0, 5.0, 6.0])
    assert abs(forward_substitution(L, b)[0] - b[0] / L[0, 0]) < 1e-12          # footing 1: y1 from row 1 alone
    for n in (1, 7, 50):
        assert sum(2 * i + 1 for i in range(n)) == n * n                       # footing 2: n^2 flops
    A, B = demo_matrix(2.0), demo_matrix(-0.7).T
    assert abs((A @ B)[1, 2] - A[1] @ B[:, 2]) < 1e-12                         # footing 3: row 2 times column 3
    assert abs((A @ B)[1, 2] - A[:, 1] @ B[2]) > 1e-3
    assert abs(peel(demo_matrix(2.0), 1)[0][1, 0] - 2.0) < 1e-12                # section 1: L21 = 4 / 2
    assert abs(np.linalg.det(demo_matrix(0.0)) + 42.0) < 1e-9 and peel(demo_matrix(0.0), 3)[3] == 0
    assert abs(tiny_pivot_errors(6.0)[2] - 999_999.0) < 1e-3                    # section 2: growth factor
    plain, swapped, _ = tiny_pivot_errors(12.0)
    assert plain > 1e-6 and swapped < 1e-15
    factors = lu_partial(truss_matrix(1.5))                                     # section 3: one factorization
    f10, f20 = lu_solve(factors, -robot_load(3.0, 10.0)), lu_solve(factors, -robot_load(3.0, 20.0))
    assert np.allclose(f20, 2.0 * f10, atol=1e-12)
    for s in (1.0, 6.5):                                                        # the same factors for a new s
        assert np.allclose(lu_solve(factors, -robot_load(s, 10.0)),
                           np.linalg.solve(truss_matrix(1.5), -robot_load(s, 10.0)), atol=1e-10)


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
    STATE = {"light": "#246bce", "dark": "#75a7ff"}
    DATA = {"light": "#147a68", "dark": "#5ed5bd"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    return DATA, MODEL, ObservablePlot, STATE, TangleLatex, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # LU factorization: peeling, pivoting and the cost of a solve

    A robot that solves the same kind of linear system many times should not start from scratch each time.
    LU factorization splits a square matrix into a lower and an upper triangular factor, once.
    After that, every new right-hand side costs two triangular solves.

    | Where this idea lives in the repository | File |
    |---|---|
    | Forward and back substitution, the flop counts | [`01_linear_systems.py`](01_linear_systems.py) |
    | The determinant as an area scale | [`01_linear_maps.py`](../foundations/01_linear_maps.py) |
    | LU of A^T A tests linear independence: the next notebook | [`03_rank_null_space.py`](03_rank_null_space.py) |
    | A large structured solve of MPC: Schur complement and conjugate gradients | [`20_pcg_mpc.py`](../robotics/20_pcg_mpc.py) |

    | Source | Formulas in this notebook |
    |---|---|
    | ROB 101 textbook (Grizzle 2021), sections 4.4 and 4.5 | matrix multiplication by rows and columns, and as a sum of column-times-row pieces |
    | ROB 101 textbook, sections 5.3 to 5.8 and 6.1; ROB 101 Julia homework 3 and 4 | LU by peeling, LU with row permutations, the determinant from LU |
    | ROB 101 textbook, section 5.10 | the idea of a truss bridge as a large linear system (our truss and numbers are new) |
    | Trefethen and Bau, *Numerical Linear Algebra* (1997), lectures 20 to 22 | the growth factor, the cost $\tfrac23 n^3$ |
    | Hibbeler, *Structural Analysis*, chapter 3 | the method of joints and the method of sections |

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
    ## 1. Peeling the onion: LU as a sum of column-times-row pieces

    Notebook 01 solved a triangular system in $n^2$ flops. A full matrix $M$ is not triangular.
    Can we write $M$ as a product of two triangular matrices, and then solve twice?
    First look at a product from a new side. Entry $(i, j)$ of $A B$ is row $i$ of $A$ times column $j$ of $B$ (T1).
    Collect the terms with the same $k$. Then $A B$ is a sum of pieces: column $k$ of $A$ times row $k$ of $B$.
    LU runs this backwards. Take the pivot row of $M$ as $R_1$, and the pivot column divided by the pivot as $C_1$.
    Why divide by the pivot? Then $C_1 R_1$ copies row 1 and column 1 of $M$ exactly.
    So $M - C_1 R_1$ has zeros in its first row and its first column. Repeat on the rest.
    After $n$ peels, $M = \sum_k C_k R_k = L U$: the columns $C_k$ form $L$, and the rows $R_k$ form $U$.
    Source: ROB 101 textbook, sections 4.5 and 5.3; the textbook credits a video of G. Strang for this view.

    Drag the colored numbers sideways. Click a number to type a value.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, mo):
    peeling = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"&M - \textstyle\sum_{i=1}^{\note{kk}{\tangle{k}}} C_i R_i \\"
                r"&M_{11} = \note{aa}{\tangle{a11}}"
                r"\end{aligned}"
            ),
            parameters={
                "k": {"value": 1, "min_value": 0, "max_value": 3, "step": 1, "digits": 0, "color": MODEL},
                "a11": {"value": 2.0, "min_value": -1.0, "max_value": 4.0, "step": 0.1, "digits": 1, "color": MODEL},
            },
            notes={
                "kk": "layers peeled so far",
                "aa": "top-left entry: the first pivot",
            },
            theme="light",
        )
    )
    return (peeling,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, peeling):
    _v = peeling.values
    _k, _a = int(_v["k"]), float(_v["a11"])
    _M = demo_matrix(_a)
    _L, _U, _rest, _failed = peel(_M, _k)
    _done = _k if _failed is None else _failed
    _cells = []
    for _name, _X in (("L: the columns C", _L), ("U: the rows R", _U), ("the rest", _rest)):
        for _i in range(3):
            for _j in range(3):
                _known = (_name.startswith("L") and _j < _done) or (_name.startswith("U") and _i < _done) or _name == "the rest"
                _cells.append({"panel": _name, "i": _i + 1, "j": _j + 1, "v": float(_X[_i, _j]) if _known else None,
                               "t": f"{_X[_i, _j]:.2f}" if _known else "·"})
    _plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            marginTop: 30,
            fx: { domain: ["L: the columns C", "U: the rows R", "the rest"], label: null },
            x: { domain: [1, 2, 3], label: "column", axis: null },
            y: { domain: [1, 2, 3], label: "row", axis: null },
            color: { type: "diverging", domain: [-8, 8], scheme: "PuOr", clamp: true, label: "entry" },
            marks: [
                Plot.cell(cells, { fx: "panel", x: "j", y: "i", fill: "v", inset: 1 }),
                Plot.text(cells, { fx: "panel", x: "j", y: "i", text: "t", fontSize: 13, fill: "#111111",
                                   stroke: "white", strokeWidth: 3, paintOrder: "stroke" }),
            ],
        })
        """,
        variables={"cells": _cells},
        width=640,
        height=230,
    )
    if _failed is not None:
        _text = (f"Peel {_failed + 1} stops: its pivot is 0, and $C_{_failed + 1}$ would divide by it. "
                 "A row swap fixes this: section 2.")
    else:
        _ldiag = float(np.max(np.abs(np.tril(_L, -1)))) if _k else 0.0
        _text = (f"After {_k} of 3 peels the rest is zero outside its lower right {3 - _k} x {3 - _k} block. "
                 f"The largest multiplier in $L$ is {_ldiag:.2f}.")
        if _k == 3:
            _text += (rf" Now $M = L U$ exactly. The product of the diagonal of $U$ is $\det M = {np.prod(np.diag(_U)):.2f}$,"
                      rf" which equals $39 M_{{11}} - 42$.")
    mo.vstack([peeling, _plot, mo.md(_text)], gap=0.6)
    return


@app.cell(hide_code=True)
def _(mo, peeling):
    _a = float(peeling.values["a11"])
    _big = "" if abs(_a) < 1e-12 else f" With $M_{{11}} = {_a:.1f}$ the multipliers of the first column are $4 / M_{{11}} = {4 / _a:.2f}$ and $-2 / M_{{11}} = {-2 / _a:.2f}$."
    mo.md(rf"""
    **Analogy.** Peeling an onion: each layer is one row and one column. The rest is a smaller onion of the same kind.

    **Do.** Predict first, then drag to check:

    1. Set $k = 1$. Which entries of the rest are zero? Why exactly those?
    2. Drag $M_{{11}}$ toward 0. What happens to the first column of $L$?
    3. Set $M_{{11}} = 0$. Which peel stops, and why?

    **Observe.** Each peel zeros one more row and one more column of the rest.{_big}
    A small pivot gives large multipliers. Section 2 shows what that does to the digits of the answer.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_peel = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_peel])
    return (check_peel,)


@app.cell(hide_code=True)
def _(check_peel, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_peel.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Pivoting: why LU swaps rows

    Each peel of section 1 divides by a pivot. A zero pivot stops the peeling. What does a tiny pivot do?
    Take $\begin{bmatrix} \varepsilon & 1 \\ 1 & 1 \end{bmatrix} x = \begin{bmatrix} 1 \\ 2 \end{bmatrix}$ with a tiny $\varepsilon$.
    Its answer is close to $x = (1, 1)$, and the matrix is well conditioned.
    Without a swap, the multiplier is $1/\varepsilon$, and $U_{22} = 1 - 1/\varepsilon$ is huge.
    The computer keeps only about 16 digits (T3). It rounds $1 - 1/\varepsilon$ and loses the 1, so $x_1$ comes out wrong.
    How can we avoid the tiny pivot? Swapping two equations keeps every solution (T2).
    Partial pivoting first swaps the row with the largest entry of the column to the top. Then every multiplier has $|L_{ij}| \le 1$.
    Source: ROB 101 textbook, sections 5.6 to 5.8; Trefethen and Bau (1997), lecture 22.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, mo):
    pivot = mo.ui.anywidget(
        TangleLatex(
            latex=r"\varepsilon = 10^{-\note{pp}{\tangle{p}}}",
            parameters={
                "p": {"value": 6.0, "min_value": 1.0, "max_value": 20.0, "step": 0.5, "digits": 1, "color": MODEL},
            },
            notes={"pp": "how many decades below 1"},
            theme="light",
        )
    )
    return (pivot,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, pivot):
    _p, _p0 = float(pivot.values["p"]), float(pivot.committed_values["p"])
    _floor = 1e-18
    _grid = np.arange(1.0, 20.01, 0.5)
    _rows = []
    for _q in _grid:
        _plain, _swapped, _ = tiny_pivot_errors(_q)
        _rows += [{"p": float(_q), "e": max(_plain, _floor), "s": "no swap"},
                  {"p": float(_q), "e": max(_swapped, _floor), "s": "partial pivoting"}]
    _plain, _swapped, _growth = tiny_pivot_errors(_p)
    _now = [{"p": _p, "e": max(_plain, _floor)}, {"p": _p, "e": max(_swapped, _floor)}]
    _plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            marginLeft: 55,
            x: { domain: [1, 20], label: "p, with ε = 10^−p" },
            y: { type: "log", domain: [1e-18, 10], grid: true, label: "error of x (log scale)",
                 ticks: [1e-18, 1e-15, 1e-12, 1e-9, 1e-6, 1e-3, 1], tickFormat: (d) => "1e" + Math.round(Math.log10(d)) },
            color: { legend: true, domain: ["no swap", "partial pivoting"], range: ["#b45b1b", "#246bce"] },
            marks: [
                Plot.ruleX([before], { stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.ruleY([2.2e-16], { stroke: "#444444", strokeDasharray: "2,3" }),
                Plot.line(rows, { x: "p", y: "e", stroke: "s", strokeWidth: 2 }),
                Plot.dot(now, { x: "p", y: "e", fill: "#6f5cbd", r: 5 }),
            ],
        })
        """,
        variables={"rows": _rows, "now": _now, "before": _p0},
        width=560,
        height=320,
    )
    mo.vstack(
        [
            pivot,
            _plot,
            mo.md(
                rf"""
                The error of the computed $x$ against the exact answer, for every $p$. Errors below $10^{{-18}}$ sit on the bottom edge.
                The dotted line marks the rounding unit $2.2 \times 10^{{-16}}$ of double precision. The purple dots mark your $p$.
                While you drag, a dashed gray line marks the $p$ from before the drag.
                At $p = {_p:.1f}$: error without a swap ${_plain:.2g}$, with partial pivoting ${_swapped:.2g}$.
                Without a swap, the growth factor $\max|U| / \max|A|$ is ${_growth:.3g}$.
                """
            ),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo, pivot):
    _p = float(pivot.values["p"])
    _plain = tiny_pivot_errors(_p)[0]
    mo.md(rf"""
    **Analogy.** Weighing a feather by weighing a truck with and without it. The scale rounds the truck, and the feather vanishes.
    Pivoting weighs the feather on its own scale.

    **Do.** Predict first, then drag to check:

    1. How does the error without a swap grow with $p$? Predict the slope on the log plot.
    2. At which $p$ does the error without a swap reach 1, a wrong first digit?
    3. Does partial pivoting ever lose digits on this matrix?

    **Observe.** Without a swap, the error stays below the rounding unit times $1/\varepsilon$: here ${_plain:.2g}$.
    That bound grows by one decade per decade of $p$. From $p = 16$ on, the error is 1 or more.
    The matrix itself is harmless. Only the order of the rows makes the plain LU fail.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_pivot = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_pivot])
    return (check_pivot,)


@app.cell(hide_code=True)
def _(check_pivot, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_pivot.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Factor once, solve many: a robot crosses a truss bridge

    A delivery robot drives across a small truss bridge. At each position $s$ we want the force in every member.
    The bridge stands still, so every joint has zero net force (T4).
    Each joint gives two balance equations, so $A f = -P(s)$ with 18 equations and 18 unknowns.
    $f$ holds 15 member forces and 3 support reactions. Only the load $P(s)$ changes with the robot position.
    Why factor again at every $s$? The matrix stays the same.
    So we factor $P A = L U$ once (section 1), then solve two triangular systems for each $s$.
    The matrix has zeros on its diagonal, and plain LU stops at the second pivot. Partial pivoting handles it (section 2).
    Source: ROB 101 textbook, section 5.10, for the idea; Hibbeler, *Structural Analysis*, chapter 3, for the method of joints.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, STATE, TangleLatex, mo):
    bridge = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"A(h)\, f &= -P(s),\quad s = \note{ss}{\tangle{s}}\ \text{m} \\"
                r"W &= \note{ww}{\tangle{w}}\ \text{kN},\quad h = \note{hh}{\tangle{h}}\ \text{m}"
                r"\end{aligned}"
            ),
            parameters={
                "s": {"value": 3.0, "min_value": 0.0, "max_value": 8.0, "step": 0.1, "digits": 1, "color": STATE},
                "w": {"value": 10.0, "min_value": 1.0, "max_value": 20.0, "step": 0.5, "digits": 1, "color": DATA},
                "h": {"value": 1.5, "min_value": 0.5, "max_value": 3.0, "step": 0.1, "digits": 1, "color": MODEL},
            },
            notes={
                "ss": "robot position on the bridge",
                "ww": "robot weight",
                "hh": "height of the truss",
            },
            theme="light",
        )
    )
    return (bridge,)


@app.cell(hide_code=True)
def _(ObservablePlot, bridge, mo):
    _v, _v0 = bridge.values, bridge.committed_values
    _s, _w, _h = float(_v["s"]), float(_v["w"]), float(_v["h"])
    _joints, _members = truss(_h)
    _factors = lu_partial(truss_matrix(_h))                  # once per height
    _f = lu_solve(_factors, -robot_load(_s, _w))             # two triangular solves per position
    _fmax = max(float(np.max(np.abs(_f[:15]))), 1e-9)
    _bars = [{"x1": float(_joints[_a][0]), "y1": float(_joints[_a][1]), "x2": float(_joints[_b][0]), "y2": float(_joints[_b][1]),
              "kind": "tension" if _f[_m] > 0 else "compression", "w": 1.0 + 7.0 * abs(float(_f[_m])) / _fmax,
              "label": f"{_f[_m]:+.1f}", "mx": float((_joints[_a][0] + _joints[_b][0]) / 2),
              "my": float((_joints[_a][1] + _joints[_b][1]) / 2)} for _m, (_a, _b) in enumerate(_members)]
    _truss_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: [-0.5, 8.5], label: "x (m)" },
            y: { domain: [-1.2, 3.4], label: "y (m)" },
            color: { legend: true, domain: ["tension", "compression"], range: ["#246bce", "#444444"] },
            marks: [
                Plot.link(bars, { x1: "x1", y1: "y1", x2: "x2", y2: "y2", stroke: "kind", strokeWidth: "w" }),
                Plot.text(bars, { x: "mx", y: "my", text: "label", fontSize: 10, fill: "#111111", stroke: "white", strokeWidth: 3, paintOrder: "stroke" }),
                Plot.dot(supports, { x: "x", y: "y", symbol: "triangle", fill: "#888888", r: 7 }),
                Plot.dot(robot, { x: "x", y: "y", symbol: "square", fill: "#246bce", r: 8 }),
                Plot.dot(before, { x: "x", y: "y", symbol: "square", stroke: "#888888", strokeDasharray: "3,2", r: 8 }),
            ],
        })
        """,
        variables={"bars": _bars, "supports": [{"x": 0.0, "y": -0.25}, {"x": 8.0, "y": -0.25}],
                   "robot": [{"x": _s, "y": -0.55}], "before": [{"x": float(_v0["s"]), "y": -0.55}]},
        width=560,
        height=300,
    )
    _positions = np.linspace(0.0, 8.0, 41)
    _top, _bottom = [], []
    for _q in _positions:
        _g = lu_solve(_factors, -robot_load(float(_q), _w))  # the same factors for all 41 positions
        _top.append(float(np.max(np.abs(_g[4:7]))))
        _bottom.append(float(np.max(np.abs(_g[0:4]))))
    _curve = ([{"s": float(_q), "F": _t, "c": "top chord, largest |force|"} for _q, _t in zip(_positions, _top)]
              + [{"s": float(_q), "F": _b, "c": "bottom chord, largest |force|"} for _q, _b in zip(_positions, _bottom)])
    _sweep_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: [0, 8], label: "robot position s (m)" },
            y: { domain: [0, ymax], grid: true, label: "member force (kN)" },
            color: { legend: true, domain: ["top chord, largest |force|", "bottom chord, largest |force|"], range: ["#444444", "#246bce"] },
            marks: [
                Plot.ruleX([now], { stroke: "#246bce" }),
                Plot.line(curve, { x: "s", y: "F", stroke: "c", strokeWidth: 2, clip: true }),
            ],
        })
        """,
        variables={"curve": _curve, "now": _s, "ymax": 1.1 * max(max(_top), max(_bottom))},
        width=560,
        height=240,
    )
    _n = 18
    mo.vstack(
        [
            bridge,
            _truss_plot,
            _sweep_plot,
            mo.md(
                rf"""
                Top: the member forces in kN at the robot position (blue square). Positive values pull (tension), negative values push.
                Line width grows with the size of the force. Gray triangles: the pin at the left, the roller at the right.
                While you drag, a dashed gray square marks the robot from before the drag.
                Bottom: the largest chord forces for 41 robot positions, all from one factorization.
                The reactions are $R_{{0y}} = {_f[16]:.2f}$ kN and $R_{{4y}} = {_f[17]:.2f}$ kN. LU needed {_factors[3]} row swaps.
                """
            ),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(bridge, mo):
    _v = bridge.values
    _s, _w, _h = float(_v["s"]), float(_v["w"]), float(_v["h"])
    _f = lu_solve(lu_partial(truss_matrix(_h)), -robot_load(_s, _w))
    _n, _q = 18, 41
    _once = lu_flops(_n) + _q * 2 * _n * _n
    _each = _q * (lu_flops(_n) + 2 * _n * _n)
    mo.md(rf"""
    **Analogy.** A tailor takes your measurements once. After that, each new shirt only needs cutting, not a new fitting.

    **Do.** Predict first, then drag to check:

    1. Move the robot to the middle, $s = 4$. Which members carry the largest force?
    2. Double $W$. What happens to every member force?
    3. Halve $h$. Predict the change of the top chord force over the middle of the bridge.

    **Observe.** The top chord member over $x = 4$ m carries $f = {_f[5]:.2f}$ kN.
    The beam view predicts $-M(4)/h = {-bending_moment(4.0, _s, _w) / _h:.2f}$ kN, with the bending moment $M$ of a simple beam.
    All forces scale with $W$, because $A f = -P$ is linear in $P$. A lower truss needs larger chord forces.
    The {_q} positions cost {_once:,} flops with one factorization, against {_each:,} with a new one each time.
    A new $h$ changes $A$ itself. Then the factorization must run again.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_bridge = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_bridge])
    return (check_bridge,)


@app.cell(hide_code=True)
def _(check_bridge, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_bridge.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: why peeling gives L U": mo.md(r"""
            Why write a product as a sum? Peeling removes one piece at a time, so it needs the product in pieces.
            Write $A B = \sum_k a_k^{\text{col}} b_k^{\text{row}}$: entry $(i, j)$ of the sum is $\sum_k A_{ik} B_{kj}$, the usual product (T1).

            Why divide by $M_{11}$? The piece $C_1 R_1$ must copy row 1 and column 1 of $M$, and $M_{11}$ appears in both.
            Peel 1 sets $R_1$ = row 1 of $M$ and $C_1$ = column 1 of $M$ divided by $M_{11}$. Then $C_1 R_1$ matches $M$ in row 1 and column 1.
            So $M - C_1 R_1$ is zero there. Peel $k$ does the same on the rest, whose first $k - 1$ rows and columns are already zero.
            Why are the factors triangular? The zeros of the rest carry over into each new piece.
            So $C_k$ is zero above entry $k$ and holds a 1 at entry $k$. $R_k$ is zero left of entry $k$.
            Stacked, $L = [C_1 \cdots C_n]$ is unit lower triangular, and $U$ with the rows $R_k$ is upper triangular. $M = \sum_k C_k R_k = L U$.
            $\det M = \det L \det U = \prod_k U_{kk}$.

            Tests: `test_peeling_rebuilds_the_matrix`, `test_peeling_matches_the_doolittle_formulas`,
            `test_each_peel_zeros_one_more_row_and_column`, `test_determinant_from_the_peeled_diagonal`, `test_zero_pivot_stops_the_peeling`.
            Source: ROB 101 textbook, sections 4.5, 5.3 and 5.4.
            """),
            "Derivation: the tiny pivot": mo.md(r"""
            Why write out the factors? The rounding happens inside them, so we must see their entries.
            Without a swap: $L = \begin{bmatrix} 1 & 0 \\ 1/\varepsilon & 1 \end{bmatrix}$, $U = \begin{bmatrix} \varepsilon & 1 \\ 0 & 1 - 1/\varepsilon \end{bmatrix}$.

            Why does $U_{22}$ lose digits? It mixes the 1 with the huge $1/\varepsilon$, and only about 16 digits survive (T3).
            At $\varepsilon = 10^{-16}$, double precision rounds $1 - 1/\varepsilon$ to $-1/\varepsilon$.
            For a larger $\varepsilon$, $U_{22}$ carries a relative rounding error of at most $2.2 \times 10^{-16}$.
            Why does $x_1$ suffer most? Back substitution computes $x_1 = (1 - x_2)/\varepsilon$: it divides the small error of $x_2$ by $\varepsilon$.
            So the error of $x_1$ grows like $1/\varepsilon$. On the slider it stays below $2.2 \times 10^{-16} / \varepsilon$.

            Why does the swap help? It puts the 1 in the pivot place, and swapping keeps the solution (T2).
            With the swap, the pivot is 1 and the multiplier is $\varepsilon$. No entry grows, and the error stays at or below $2.2 \times 10^{-16}$.
            Partial pivoting keeps $|L_{ij}| \le 1$. The growth factor $\max |U| / \max |A|$ then stays small in practice.

            Tests: `test_tiny_pivot_destroys_the_plain_solve_but_not_the_swapped_one`, `test_partial_pivoting_factors_and_solves`.
            Source: Trefethen and Bau (1997), lectures 20 to 22.
            """),
            "Derivation: the truss checks and the cost": mo.md(r"""
            Why check the solve from outside? A bug in the joint equations would also hide in a check built from them.
            Global balance: the reactions carry the weight, $R_{0y} + R_{4y} = W$, and the moments about joint 0 cancel, $8 R_{4y} = W s$.
            Neither uses the joint equations, so they check the solve.

            Why cut the bridge? A cut through three members lets one moment equation pick out a single force.
            Method of sections: cut the bridge through the top chord member over $x = 4$ m, a diagonal and the bottom chord.
            The diagonal and the bottom chord meet at joint 2, at $(4, 0)$. Moments about joint 2 leave only the top chord, with the lever $h$.
            So $f_{\text{top}} = -M(4)/h$, with the moment $M$ of a simple beam under the same load.

            Why count flops? The count shows what factoring once saves.
            The LU factorization costs $\sum_{m=1}^{n-1} (m + 2m^2) \approx \tfrac23 n^3$ flops. Two triangular solves cost $2n^2$.

            Tests: `test_truss_matrix_needs_row_swaps`, `test_truss_solution_is_in_global_equilibrium`,
            `test_top_chord_force_is_the_beam_moment_over_the_height`, `test_truss_solve_matches_numpy`,
            `test_lu_flop_formula_matches_counted_loops`.
            Source: Hibbeler, *Structural Analysis*, chapter 3; Golub and Van Loan (2013), section 3.2.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _n, _q = 200, 1000
    mo.vstack(
        [
            mo.md(rf"""
            ## 4. Teach back

            **Teach back.** A robot solves $A x = b$ with the same $A$ of size {_n} for {_q} different $b$.
            How many flops does it save when it factors once? Why must its LU swap rows?
            Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(rf"""
            One factorization costs {lu_flops(_n):,} flops. Each pair of triangular solves costs {2 * _n * _n:,}.
            Factoring once: {lu_flops(_n) + _q * 2 * _n * _n:,} flops. Factoring for each $b$: {_q * (lu_flops(_n) + 2 * _n * _n):,} flops.
            That saves a factor of {(_q * (lu_flops(_n) + 2 * _n * _n)) / (lu_flops(_n) + _q * 2 * _n * _n):.0f}.
            Row swaps keep every multiplier at $|L_{{ij}}| \le 1$. A zero pivot would stop the factorization, and a tiny one would wipe out digits.
            """)}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread sections 2 and 3 and the derivation of the tiny pivot.
            Then read ROB 101 textbook, sections 5.3 to 5.8, and Trefethen and Bau (1997), lecture 21.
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
