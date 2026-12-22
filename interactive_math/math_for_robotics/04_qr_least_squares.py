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
def unit_roundoff():
    """Machine epsilon of float64: 2^-52, about 2.2e-16."""
    return float(np.finfo(float).eps)


@app.function
def conditioned_matrix(kappa, m=6, n=40, seed=0):
    """A = U diag(s) V^T with seeded random orthonormal U (n x n) and V (m x m).

    The singular values s fall in equal ratios from 1 to 1/kappa, so the condition number of A is kappa.
    Returns (A, U): column m of U is a unit vector orthogonal to the range of A.
    """
    rng = np.random.default_rng(seed)
    U = np.linalg.qr(rng.normal(size=(n, n)))[0]
    V = np.linalg.qr(rng.normal(size=(m, m)))[0]
    s = np.logspace(0.0, -math.log10(kappa), m)
    return (U[:, :m] * s) @ V.T, U


@app.function
def gram_schmidt_qr(A):
    """QR by Gram-Schmidt with normalization, in the modified order: A = Q R, R upper triangular.

    After q_k is known, its part is removed from all later columns at once (modified Gram-Schmidt).
    """
    n, m = A.shape
    V = np.array(A, dtype=float)
    Q, R = np.zeros((n, m)), np.zeros((m, m))
    for k in range(m):
        R[k, k] = np.linalg.norm(V[:, k])
        Q[:, k] = V[:, k] / R[k, k]
        R[k, k + 1:] = Q[:, k] @ V[:, k + 1:]
        V[:, k + 1:] -= np.outer(Q[:, k], R[k, k + 1:])
    return Q, R


@app.function
def back_substitute(R, z):
    """Solve R x = z for upper triangular R, from the last row up."""
    x = np.zeros(len(z))
    for i in range(len(z) - 1, -1, -1):
        x[i] = (z[i] - R[i, i + 1:] @ x[i + 1:]) / R[i, i]
    return x


@app.function
def solve_or_inf(M, z):
    """np.linalg.solve(M, z), or a vector of inf when M is singular in float64: that route then gives no answer."""
    try:
        return np.linalg.solve(M, z)
    except np.linalg.LinAlgError:
        return np.full(len(z), math.inf)


@app.function
def ls_solutions(A, b):
    """The least-squares answer by three routes.

    Normal equations: solve (A^T A) x = A^T b. Householder QR (numpy, LAPACK geqrf): R x = Q^T b.
    Gram-Schmidt QR: factor the extended matrix [A b]; its last column of R holds Q^T b (Björck, 1967).
    """
    m = A.shape[1]
    _, Rb = gram_schmidt_qr(np.column_stack([A, b]))
    Qh, Rh = np.linalg.qr(A)
    return {
        "normal equations": solve_or_inf(A.T @ A, A.T @ b),
        "Gram-Schmidt QR": back_substitute(Rb[:m, :m], Rb[:m, m]),
        "Householder QR": back_substitute(Rh, Qh.T @ b),
    }


@app.function
def ls_problem(kappa, resid, m=6, seed=0):
    """A test problem with a known answer x: b = A x + resid ||A x|| u, u a unit vector orthogonal to range(A).

    So resid = tan(theta), with theta the angle between b and the range of A.
    """
    A, U = conditioned_matrix(kappa, m, seed=seed)
    x = np.random.default_rng(seed + 100).normal(size=m)
    y = A @ x
    return A, y + resid * np.linalg.norm(y) * U[:, m], x


@app.function
def median_errors(qs, ps, m=6, seeds=range(5)):
    """Median relative error ||x_hat - x|| / ||x|| of each route, over seeds, for each pair (10^q, 10^p)."""
    names = ("normal equations", "Gram-Schmidt QR", "Householder QR")
    out = {k: [] for k in names}
    for q, p in zip(qs, ps):
        rows = []
        for seed in seeds:
            A, b, x = ls_problem(10.0 ** q, 0.0 if p is None else 10.0 ** p, m, seed)
            sol = ls_solutions(A, b)
            rows.append([np.linalg.norm(sol[k] - x) / np.linalg.norm(x) for k in names])
        for name, value in zip(names, np.median(rows, axis=0)):
            out[name].append(float(value))
    return out


@app.function
def sci(value, digits=2):
    """A number as LaTeX for the live text: plain for 0.001 <= |v| < 1000, else m \\times 10^{k}."""
    v = float(value)
    if not math.isfinite(v):
        return r"\infty"
    if v == 0.0:
        return "0"
    if 1e-3 <= abs(v) < 1e3:
        return f"{v:.{digits + 1}g}"
    mantissa, exponent = f"{v:.{digits - 1}e}".split("e")
    return rf"{mantissa} \times 10^{{{int(exponent)}}}"


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("What does the QR factorization of a tall matrix A with independent columns give?",
         "A = Q R with $Q^{\\top}$ Q = I (orthonormal columns) and R square, upper triangular and invertible. "
         "Gram-Schmidt with normalization builds both: $r_{jk}$ = <$A_{k}$, $q_{j}$>."),
        ("How does QR solve a least-squares problem?",
         "$A^{\\top}$ A x = $A^{\\top}$ b becomes $R^{\\top}$ R x = $R^{\\top}$ $Q^{\\top}$ b, so R x = $Q^{\\top}$ b. Back substitution solves it from the last row up."),
        ("How does QR give the minimum-norm solution of an underdetermined A x = b?",
         "Factor $A^{\\top}$ = Q R. Then x = $A^{\\top}$ (A $A^{\\top}$)${}^{-1}$ b = Q ($R^{\\top}$)${}^{-1}$ b: one triangular solve and one product."),
        ("Why do the normal equations lose about twice as many digits as QR?",
         "kappa($A^{\\top}$ A) = kappa(A)${}^{2}$, because $A^{\\top}$ A = V $\\Sigma^{2}$ $V^{\\top}$. Rounding errors grow with the condition number "
         "of the system that is solved."),
        ("What error does a stable QR solver give, as a function of kappa and the residual angle theta?",
         "About eps (kappa + $\\kappa^{2}$ tan theta). With a small residual QR keeps kappa eps; with a large one the $\\kappa^{2}$ "
         "term of the problem itself returns."),
        ("When does QR stop beating the normal equations?",
         "When tan theta is near 1: the residual is as large as the fit. Then both errors are about $\\kappa^{2}$ eps, "
         "and only better data or a better model help."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Orthonormal columns: QᵀQ = I",
         r"A matrix $Q$ has orthonormal columns exactly when $Q^\top Q = I$."),
        ("T2", "Every matrix has an SVD",
         r"Every real matrix is $A = U \Sigma V^\top$ with orthonormal $U$, $V$ and singular values $\sigma_i \ge 0$ on the diagonal of $\Sigma$."),
        ("T3", "κ bounds the growth of errors",
         r"For an invertible $M$ in $M x = z$, a relative change of $z$ changes $x$ by at most $\kappa(M)$ times that relative amount."),
        ("T4", "Floats round at 2.2e-16",
         r"A 64-bit float has the machine epsilon $\varepsilon = 2^{-52} \approx 2.2 \times 10^{-16}$: the gap from 1 to the next float."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("Q", "Gram-Schmidt gives A = QR", ["T1"]),
        ("N", "Triangular solve R x = Qᵀb", ["Q"]),
        ("S", "Normal equations square κ", ["T2", "T3"]),
        ("W", "QR keeps κε, not κ²ε", ["N", "S", "T4"]),
        ("R", "A large residual brings κ² back", ["W"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "Back substitution solves R x = z with R = [[2, 1], [0, 4]] and z = (5, 8). What is x?",
         "(1.5, 2)", ["(2.5, 2)", "(2, 1.5)"],
         r"Start at the last row: $x_2 = 8/4 = 2$. Then $x_1 = (5 - 1 \cdot 2)/2 = 1.5$. "
         r"The answer (2.5, 2) forgets to subtract the known $x_2$ term. "
         "If this was new, read [Linear systems](../linear_algebra/01_linear_systems.py), section 3."),
        ("footing", "Gram-Schmidt keeps q1 = (1, 0) and then takes a2 = (3, 4). What is the next unit vector q2?",
         "(0, 1)", ["(0.6, 0.8)", "(0, 4)"],
         r"Remove the part of $a_2$ along $q_1$: $(3, 4) - 3\,(1, 0) = (0, 4)$. Then scale to length 1. "
         "The answer (0.6, 0.8) scales a2 without the removal, so it is not orthogonal to q1. "
         "If this was new, read [Gram-Schmidt and QR](../linear_algebra/04_gram_schmidt_qr.py), section 1."),
        ("footing", "A has the singular values 10 and 0.001. What is its condition number κ(A)?",
         "10,000", ["10", "0.0001"],
         r"$\kappa = \sigma_{\max}/\sigma_{\min} = 10/0.001 = 10{,}000$. The answer 10 reads off the largest stretch alone. "
         "If this was new, read [Matrices as maps](../foundations/01_linear_maps.py), section 3, "
         "and [Least squares](../foundations/07_least_squares.py), section 3."),
        (1, "κ(A) = 10⁴. What is the condition number of AᵀA?",
         "10⁸", ["10⁴", "10²", "2 × 10⁴"],
         r"$A^\top A = V \Sigma^2 V^\top$ (T2). Every singular value is squared, and so is their ratio. "
         "Squaring doubles the exponent: 10⁴ becomes 10⁸. The answer 2 × 10⁴ doubles the value instead."),
        (1, "κ(A) = 10⁶ and the readings fit the model exactly. Which route keeps more correct digits, and by how many?",
         "QR, by about 6 digits",
         ["QR, by about 12 digits", "Neither, both keep the same"],
         r"QR errs at about $\kappa\varepsilon$, the normal equations at about $\kappa^2\varepsilon$. "
         r"The gap is one factor $\kappa$, so about $\log_{10}\kappa = 6$ digits. "
         "The answer 12 counts the digits of κ² as the gap."),
        (2, "κ(A) = 10⁶. Up to which residual tan θ does QR keep its small error?",
         "Up to about 10⁻⁶", ["Up to about 10⁻¹²", "Up to about 1"],
         r"The limit $\varepsilon(\kappa + \kappa^2\tan\theta)$ has two terms. They are equal at $\tan\theta = 1/\kappa$. "
         r"Above that point the $\kappa^2$ term rules. The answer $10^{-12}$ uses $1/\kappa^2$."),
        (2, "κ(A) = 10⁶ and tan θ = 1. Which change makes the answer most accurate?",
         "A model that fits the data better",
         ["Householder QR in place of the normal equations", "Gram-Schmidt QR in place of Householder QR"],
         r"At $\tan\theta = 1$ the $\kappa^2$ term belongs to the problem itself. "
         r"QR gains only about a factor 10 there. A smaller residual brings QR back to $\kappa\varepsilon$."),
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
def test_gram_schmidt_matches_householder_on_a_well_conditioned_matrix():
    A = conditioned_matrix(10.0, 6, seed=1)[0]
    Qg, Rg = gram_schmidt_qr(A)
    Qh, Rh = np.linalg.qr(A)
    signs = np.sign(np.diag(Rh))                       # LAPACK may flip the sign of a column
    assert np.allclose(Qg, Qh * signs, atol=1e-13) and np.allclose(Rg, signs[:, None] * Rh, atol=1e-13)


@app.function
def test_gram_schmidt_reproduces_a_with_triangular_r():
    for kappa in (10.0, 1e6, 1e9):
        A = conditioned_matrix(kappa, 7, seed=2)[0]
        Q, R = gram_schmidt_qr(A)
        assert np.allclose(np.tril(R, -1), 0.0) and np.all(np.diag(R) > 0)
        assert np.linalg.norm(A - Q @ R) <= 1e-14 * np.linalg.norm(A)


@app.function
def test_qr_least_squares_equals_the_normal_equations_on_a_good_problem():
    A, b, _ = ls_problem(10.0, 0.3, 6, seed=3)
    ref = np.linalg.lstsq(A, b, rcond=None)[0]
    for x in ls_solutions(A, b).values():
        assert np.allclose(x, ref, atol=1e-12)


@app.function
def test_minimum_norm_solution_from_the_qr_of_a_transpose():
    # Underdetermined A x = b with independent rows: x = Q (R^T)^-1 b, with A^T = Q R.
    rng = np.random.default_rng(4)
    A, b = rng.normal(size=(3, 7)), rng.normal(size=3)
    Q, R = np.linalg.qr(A.T)
    x = Q @ np.linalg.solve(R.T, b)
    assert np.allclose(A @ x, b, atol=1e-12) and np.allclose(x, np.linalg.pinv(A) @ b, atol=1e-12)


@app.function
def test_normal_equations_square_the_condition_number():
    for kappa in (1e2, 1e4, 1e6):
        A = conditioned_matrix(kappa, 6, seed=5)[0]
        assert abs(np.linalg.cond(A) / kappa - 1.0) < 1e-6
        assert abs(np.linalg.cond(A.T @ A) / kappa ** 2 - 1.0) < 1e-3


@app.function
def test_error_slopes_are_two_for_normal_equations_and_one_for_qr():
    # Zero residual, kappa from 10^2 to 10^8: fit log10(error) against log10(kappa). Seeded and deterministic.
    qs = np.arange(2.0, 8.5, 1.0)
    err = median_errors(qs, [None] * len(qs))
    slope = {k: np.polyfit(qs, np.log10(v), 1)[0] for k, v in err.items()}
    assert 1.6 < slope["normal equations"] < 2.4
    assert 0.6 < slope["Gram-Schmidt QR"] < 1.4 and 0.6 < slope["Householder QR"] < 1.4


@app.function
def test_a_large_residual_brings_back_the_kappa_squared_term():
    # kappa = 10^6. QR: 2e-10 level at tan(theta) = 1e-14, near 1e-7 at tan(theta) = 0.1. The normal equations stay near 1e-5.
    err = median_errors([6.0, 6.0], [-14.0, -1.0])
    assert err["Householder QR"][1] > 100 * err["Householder QR"][0]
    assert err["Gram-Schmidt QR"][1] > 100 * err["Gram-Schmidt QR"][0]
    assert err["normal equations"][1] < 10 * err["normal equations"][0]


@app.function
def test_qr_errors_stay_below_the_first_order_bound():
    # Seeded grid; the bound eps (kappa + kappa^2 tan theta) holds here with a factor below 1 (measured: about 0.1).
    eps = unit_roundoff()
    qs = [2.0, 4.0, 6.0, 8.0] * 4
    ps = [-12.0] * 4 + [-6.0] * 4 + [-2.0] * 4 + [0.0] * 4
    err = median_errors(qs, ps)
    for i, (q, p) in enumerate(zip(qs, ps)):
        bound = eps * (10.0 ** q + 10.0 ** (2 * q) * 10.0 ** p)
        assert err["Householder QR"][i] < bound and err["Gram-Schmidt QR"][i] < bound


@app.function
def test_a_singular_normal_matrix_gives_an_infinite_error():
    # kappa = 10^12, m = 2, seed 2: A^T A is singular in float64, so np.linalg.solve raises inside solve_or_inf.
    A, b, x = ls_problem(1e12, 0.0, 2, seed=2)
    sol = ls_solutions(A, b)
    assert np.all(np.isinf(sol["normal equations"]))
    assert np.linalg.norm(sol["Householder QR"] - x) < 1e-2 * np.linalg.norm(x)


@app.function
def test_back_substitution_matches_a_general_solver():
    rng = np.random.default_rng(6)
    R = np.triu(rng.normal(size=(8, 8))) + 4.0 * np.eye(8)
    z = rng.normal(size=8)
    assert np.allclose(back_substitute(R, z), np.linalg.solve(R, z), atol=1e-13)


@app.function
def test_quiz_answers():
    # Footing: back substitution, one Gram-Schmidt step, a condition number from singular values.
    assert np.allclose(back_substitute(np.array([[2.0, 1.0], [0.0, 4.0]]), np.array([5.0, 8.0])), [1.5, 2.0])
    Q, _ = gram_schmidt_qr(np.array([[1.0, 3.0], [0.0, 4.0]]))
    assert np.allclose(Q[:, 1], [0.0, 1.0], atol=1e-15)
    assert abs(np.linalg.cond(np.diag([10.0, 0.001])) - 1e4) < 1e-6
    # Section 1: kappa(A^T A) = 10^8 for kappa(A) = 10^4; at kappa = 10^6, QR keeps about 6 more digits.
    A = conditioned_matrix(1e4, 6, seed=0)[0]
    assert abs(np.linalg.cond(A.T @ A) / 1e8 - 1.0) < 1e-3
    err = {k: v[0] for k, v in median_errors([6.0], [None]).items()}
    gain = math.log10(err["normal equations"] / err["Householder QR"])
    assert 5.0 < gain < 7.0
    # Section 2 (kappa = 10^6): flat up to tan(theta) = 10^-6, then the kappa^2 term rules.
    err = median_errors([6.0] * 4, [-14.0, -6.0, -3.0, 0.0])["Householder QR"]
    assert err[1] < 3.0 * err[0] and err[2] > 30.0 * err[0]
    assert err[3] > 1e4 * err[1]
    ne = median_errors([6.0], [0.0])["normal equations"][0]
    assert 3.0 < ne / err[3] < 30.0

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
    DATA = {"light": "#147a68", "dark": "#5ed5bd"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    return DATA, MODEL, ObservablePlot, TangleLatex, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Least squares by QR: never square the condition number

    A robot calibrates its IMU during the warm-up. Temperature and time both rise, so two columns of the regressor matrix point almost the same way.
    A solver that forms $A^\top A$ then throws away about twice as many digits as needed.
    The QR factorization solves the same least-squares problem and keeps those digits.
    That holds as long as the model fits the data well.

    | Where this idea lives in the repository | File |
    |---|---|
    | Normal equations and their cost | [`foundations/07_least_squares.py`](../foundations/07_least_squares.py) |
    | Classical against modified Gram-Schmidt: which $Q$ stays orthonormal | [`linear_algebra/04_gram_schmidt_qr.py`](../linear_algebra/04_gram_schmidt_qr.py) |
    | Scale and shift fit between two depth maps | [`integrations/vipe/depth_align.py`](../../integrations/vipe/depth_align.py) |
    | Orthogonal bases of functions | [`01_projection_theorem.py`](01_projection_theorem.py) |

    Notation: $A$ has $n = 40$ rows (readings) and $m$ columns (unknowns). $\kappa(A) = \sigma_{\max}/\sigma_{\min}$ is its condition number.
    $\varepsilon = 2^{-52} \approx 2.2 \times 10^{-16}$ is the rounding unit of float64.
    Each test matrix is $A = U \Sigma V^\top$ with seeded random orthonormal $U$ and $V$.
    Its singular values fall in equal ratios from 1 to $1/\kappa$, so you can turn $\kappa$ like a dial.
    The true answer $x^\star$ is known. Each curve is the median over three to five seeds.

    Source: ROB 501, Mathematics for Robotics, University of Michigan ([course repository](https://github.com/michiganrobotics/rob501)).
    The textbook by J. Grizzle (2022) proves the QR factorization by Gram-Schmidt as Theorem 4.2 (page 70).
    Examples 4.4 and 4.5 (pages 70 and 71) solve over- and underdetermined systems with it.
    Lecture 16 of the 2018 notes covers the same material.
    The error rates come from Higham, Accuracy and Stability of Numerical Algorithms (2nd edition, 2002), chapters 19 and 20.
    This notebook copies no text, code or figure of the course. The words, numbers and code are our own.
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
    ## 1. QR turns the normal equations into a triangular system

    The normal equations $A^\top A\,\hat x = A^\top b$ form the matrix $A^\top A$. Is that harmless?
    Its singular values are the squares $\sigma_i^2$ (T2), so its condition number is $\kappa(A)^2$.
    A solve can grow the rounding $\varepsilon$ (T4) by that factor (T3). Can we skip $A^\top A$?
    Gram-Schmidt with normalization turns the columns of $A$ into orthonormal vectors, so $A = QR$ with $Q^\top Q = I$ (T1) and $R$ upper triangular.
    Insert this into the normal equations: $R^\top R\,\hat x = R^\top Q^\top b$, so $R\,\hat x = Q^\top b$.
    Back substitution solves this triangular system from the last row up, without an inverse.
    The point is what the computer never forms: $A^\top A$.
    The solver works with $R$ instead, and $\kappa(R) = \kappa(A)$.
    Here the readings fit the model exactly, so any error comes from rounding.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, TangleLatex, mo):
    exact = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\kappa(A) &= 10^{\note{qq}{\tangle{q}}} \\"
                r"A &\in \mathbb{R}^{40 \times \note{mm}{\tangle{m}}},\quad b = A x^\star"
                r"\end{aligned}"
            ),
            parameters={
                "q": {"value": 6.0, "min_value": 0.0, "max_value": 12.0, "step": 0.25, "digits": 2, "color": MODEL},
                "m": {"value": 6, "min_value": 2, "max_value": 10, "step": 1, "digits": 0, "color": DATA},
            },
            notes={"qq": "log10 of the condition number", "mm": "number of unknowns"},
            theme="light",
        )
    )
    return (exact,)


@app.cell(hide_code=True)
def _(ObservablePlot, exact, mo):
    _q, _m = exact.values["q"], int(round(exact.values["m"]))
    _q0, _m0 = exact.committed_values["q"], int(round(exact.committed_values["m"]))
    _eps = unit_roundoff()
    _qs = np.arange(0.0, 12.01, 0.5)
    _curve = median_errors(_qs, [None] * len(_qs), _m)
    err1 = {k: v[0] for k, v in median_errors([_q], [None], _m).items()}
    _power = 'const power = (d) => "10" + String(Math.round(Math.log10(d))).replace("-", "⁻").replace(/[0-9]/g, (c) => "⁰¹²³⁴⁵⁶⁷⁸⁹"[+c]);'
    _rows = [{"k": float(10.0 ** q), "e": float(np.clip(v, 1e-17, 100.0)), "method": name}
             for name, vals in _curve.items() for q, v in zip(_qs, vals)]
    _guide = [{"k": float(10.0 ** q), "e": float(np.clip(g, 1e-17, 100.0)), "rule": label}
              for q in _qs for label, g in (("κε", 10.0 ** q * _eps), ("κ²ε", 10.0 ** (2 * q) * _eps))]
    err_plot = ObservablePlot(
        _power + """
        return Plot.plot({
            width, height, marginLeft: 50,
            x: { type: "log", domain: [1, 1e12], ticks: [1, 1e3, 1e6, 1e9, 1e12], tickFormat: power, label: "condition number κ(A)" },
            y: { type: "log", domain: [1e-17, 100], ticks: [1e-16, 1e-12, 1e-8, 1e-4, 1], tickFormat: power, grid: true, label: "relative error of x̂" },
            color: { legend: true, domain: ["normal equations", "Gram-Schmidt QR", "Householder QR"], range: ["#b45b1b", "#246bce", "#222222"] },
            marks: [
                Plot.line(guide, { x: "k", y: "e", z: "rule", stroke: "#888888", strokeDasharray: "2,3" }),
                Plot.text(guide.filter((d) => d.k === 1e4), { x: "k", y: "e", text: "rule", dy: -8, fill: "#444444" }),
                Plot.ruleX([k0], { stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.ruleX([k], { stroke: "#6f5cbd", strokeWidth: 1.5 }),
                Plot.line(rows, { x: "k", y: "e", stroke: "method", strokeWidth: 2 }),
            ],
        });
        """,
        variables={"rows": _rows, "guide": _guide, "k": float(10.0 ** _q), "k0": float(10.0 ** _q0)},
        width=560,
        height=320,
    )
    _keep = {k: max(0.0, -math.log10(max(v, 1e-17))) for k, v in err1.items()}
    mo.vstack(
        [
            exact,
            err_plot,
            mo.md(
                rf"""
                At $\kappa = {sci(10.0 ** _q)}$ with $m = {_m}$ unknowns, the relative errors of $\hat x$ are:
                normal equations ${sci(err1["normal equations"])}$, Gram-Schmidt QR ${sci(err1["Gram-Schmidt QR"])}$, Householder QR ${sci(err1["Householder QR"])}$.
                That is about {_keep["normal equations"]:.0f}, {_keep["Gram-Schmidt QR"]:.0f} and {_keep["Householder QR"]:.0f} correct digits.
                The purple line is your $\kappa$; dashed gray is the value before your last drag. Errors above $10^2$ sit on the top edge.
                Dotted: the rates $\kappa\varepsilon$ and $\kappa^2\varepsilon$.
                """
            ),
        ],
        gap=0.6,
    )
    return (err1,)


@app.cell(hide_code=True)
def _(err1, exact, mo):
    _ratio = err1["normal equations"] / max(err1["Householder QR"], 1e-300)
    mo.md(rf"""
    **Analogy.** Squaring the condition number is like photocopying a photocopy. Each copy loses detail at the same rate, so two copies lose twice as much.

    **Do.** Predict first, then drag to check:

    1. Drag $\kappa$ to $10^6$. How many digits does each route keep?
    2. Find the $\kappa$ where the normal equations give no correct digit at all.
    3. Change the number of unknowns. Do the slopes change?

    **Observe.** Here the normal equations have ${sci(_ratio)}$ times the error of Householder QR.
    The QR curves follow the $\kappa\varepsilon$ rate; the normal equations follow $\kappa^2\varepsilon$ and reach 1 near $\kappa = 10^8$.
    So at $\kappa = 10^{{{exact.values["q"]:.2f}}}$ the normal equations waste about $\log_{{10}}\kappa$ digits that QR keeps.
    Gram-Schmidt QR on the extended matrix $[A\ b]$ is as good as Householder here, although its $Q$ alone is not orthonormal.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_qr = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_qr])
    return (check_qr,)


@app.cell(hide_code=True)
def _(check_qr, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_qr.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. A large residual brings the square back

    Section 1 used readings that fit the model exactly. Real readings do not. Does QR keep its advantage then?
    Let $\theta$ be the angle between $b$ and the range of $A$, so $\tan\theta = \|b - A x^\star\|/\|A x^\star\|$.
    Perturbation theory says that the problem itself amplifies a relative change $\varepsilon$ of the data by about $\kappa + \kappa^2\tan\theta$.
    A stable solver such as QR reaches this limit, and no solver beats it.
    So QR keeps its advantage only while $\tan\theta$ stays below about $1/\kappa$. Beyond that point, the data limit the answer, not the method.
    Source: Higham (2002), chapter 20, and Golub and Van Loan, Matrix Computations (4th edition, 2013), section 5.3.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, TangleLatex, mo):
    resid = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\kappa(A) &= 10^{\note{qs}{\tangle{q}}} \\"
                r"\tan\theta &= \|b - A x^\star\| / \|A x^\star\| = 10^{\note{pp}{\tangle{p}}}"
                r"\end{aligned}"
            ),
            parameters={
                "q": {"value": 6.0, "min_value": 1.0, "max_value": 8.0, "step": 0.25, "digits": 2, "color": MODEL},
                "p": {"value": -3.0, "min_value": -14.0, "max_value": 0.0, "step": 0.5, "digits": 1, "color": DATA},
            },
            notes={"qs": "log10 of the condition number", "pp": "log10 of the relative residual: how badly the model fits"},
            theme="light",
        )
    )
    return (resid,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, resid):
    _q, _p = resid.values["q"], resid.values["p"]
    _q0 = resid.committed_values["q"]
    _eps = unit_roundoff()
    _ps = np.arange(-14.0, 0.01, 0.5)
    _curve = median_errors([_q] * len(_ps), list(_ps), seeds=range(3))
    _curve0 = (_curve if _q0 == _q else median_errors([_q0] * len(_ps), list(_ps), seeds=range(3)))["Householder QR"]
    err2 = {k: v[0] for k, v in median_errors([_q], [_p]).items()}
    err2["bound"] = _eps * (10.0 ** _q + 10.0 ** (2 * _q + _p))
    err2["cross"] = -_q
    _power = 'const power = (d) => "10" + String(Math.round(Math.log10(d))).replace("-", "⁻").replace(/[0-9]/g, (c) => "⁰¹²³⁴⁵⁶⁷⁸⁹"[+c]);'
    _rows = [{"t": float(10.0 ** p), "e": float(np.clip(v, 1e-17, 100.0)), "method": name}
             for name, vals in _curve.items() for p, v in zip(_ps, vals)]
    _bound = [{"t": float(10.0 ** p), "e": float(np.clip(_eps * (10.0 ** _q + 10.0 ** (2 * _q + p)), 1e-17, 100.0))} for p in _ps]
    _before = [{"t": float(10.0 ** p), "e": float(np.clip(v, 1e-17, 100.0))} for p, v in zip(_ps, _curve0)]
    res_plot = ObservablePlot(
        _power + """
        return Plot.plot({
            width, height, marginLeft: 50,
            x: { type: "log", domain: [1e-14, 1], ticks: [1e-14, 1e-10, 1e-6, 1e-2], tickFormat: power, label: "tan θ = relative residual" },
            y: { type: "log", domain: [1e-17, 100], ticks: [1e-16, 1e-12, 1e-8, 1e-4, 1], tickFormat: power, grid: true, label: "relative error of x̂" },
            color: { legend: true, domain: ["normal equations", "Gram-Schmidt QR", "Householder QR", "ε(κ + κ² tan θ)"], range: ["#b45b1b", "#246bce", "#222222", "#888888"] },
            marks: [
                Plot.line(bound, { x: "t", y: "e", stroke: "#888888", strokeDasharray: "2,3", strokeWidth: 1.5 }),
                Plot.ruleX([cross], { stroke: "#444444", strokeDasharray: "1,4" }),
                Plot.line(before, { x: "t", y: "e", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(rows, { x: "t", y: "e", stroke: "method", strokeWidth: 2 }),
                Plot.ruleX([t], { stroke: "#147a68", strokeWidth: 1.5 }),
            ],
        });
        """,
        variables={"rows": _rows, "bound": _bound, "before": _before, "t": float(10.0 ** _p), "cross": float(10.0 ** (-_q))},
        width=560,
        height=320,
    )
    mo.vstack(
        [
            resid,
            res_plot,
            mo.md(
                rf"""
                At $\kappa = {sci(10.0 ** _q)}$ and $\tan\theta = {sci(10.0 ** _p)}$, the relative errors of $\hat x$ are:
                normal equations ${sci(err2["normal equations"])}$, Gram-Schmidt QR ${sci(err2["Gram-Schmidt QR"])}$, Householder QR ${sci(err2["Householder QR"])}$.
                The first-order limit $\varepsilon(\kappa + \kappa^2\tan\theta)$ is ${sci(err2["bound"])}$ (dotted gray).
                The teal line is your $\tan\theta$; the faint dotted line marks $\tan\theta = 1/\kappa$, where the $\kappa^2$ term takes over.
                Dashed gray: Householder QR for the $\kappa$ before your last drag.
                """
            ),
        ],
        gap=0.6,
    )
    return (err2,)


@app.cell(hide_code=True)
def _(err2, mo):
    _ratio = err2["normal equations"] / max(err2["Householder QR"], 1e-300)
    mo.md(rf"""
    **Analogy.** A precise ruler helps only while the part is straight. If the part is warped, a better ruler does not give a better length.

    **Do.** Predict first, then drag to check:

    1. Start at $\tan\theta = 10^{{-14}}$ and raise it slowly. Where does the QR error start to grow?
    2. Lower $\kappa$ by two decades. How far does that point move?
    3. Set $\tan\theta = 1$. How much better than the normal equations is QR now?

    **Observe.** Here the normal equations have ${sci(_ratio)}$ times the error of Householder QR.
    The QR curves stay flat at about $\kappa\varepsilon$ until $\tan\theta \approx 1/\kappa = 10^{{{err2["cross"]:.2f}}}$, then they rise with slope 1.
    The normal equations stay near $\kappa^2\varepsilon$ for every residual. At $\tan\theta = 1$ the two meet.
    So check the residual before you trust a fit: QR cannot rescue a model that does not fit.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_residual = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_residual])
    return (check_residual,)


@app.cell(hide_code=True)
def _(check_residual, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_residual.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Proof idea: Gram-Schmidt gives $A = QR$": mo.md(r"""
            Why induction over the columns? Gram-Schmidt builds $Q$ one column at a time, so the proof follows the same steps.
            Suppose $q_1, \dots, q_{k-1}$ are orthonormal and span the same space as $A_1, \dots, A_{k-1}$.
            Subtract from $A_k$ its projection on that space: $v = A_k - \sum_{j<k} \langle A_k, q_j\rangle q_j$.
            By the projection theorem, $v$ is orthogonal to every $q_j$. It is not zero, because $A_k$ is not in the span of the earlier columns.
            So $q_k = v/\|v\|$ extends the orthonormal set, and $A_k = \sum_{j \le k} r_{jk}\,q_j$ with $r_{kk} = \|v\| > 0$.
            The coefficients of column $k$ stop at row $k$: $R$ is upper triangular with a positive diagonal, hence invertible.
            Tests: `test_gram_schmidt_reproduces_a_with_triangular_r` and `test_gram_schmidt_matches_householder_on_a_well_conditioned_matrix`.
            Source: textbook Theorem 4.2 and its proof (page 70).
            """),
            "Derivation: QR solves over- and underdetermined systems": mo.md(r"""
            Why insert $A = QR$? The factor $Q^\top Q = I$ (T1) cancels, and only the triangular $R$ remains.
            Overdetermined, independent columns: insert $A = QR$ into $A^\top A\,\hat x = A^\top b$ to get $R^\top Q^\top Q R\,\hat x = R^\top Q^\top b$.
            With $Q^\top Q = I$ and $R^\top$ invertible, this is $R\,\hat x = Q^\top b$.
            Underdetermined, independent rows: the smallest solution is $\hat x = A^\top (A A^\top)^{-1} b$. Factor $A^\top = QR$.
            Then $A A^\top = R^\top R$ and $\hat x = Q R (R^\top R)^{-1} b = Q\,(R^\top)^{-1} b$.
            Tests: `test_qr_least_squares_equals_the_normal_equations_on_a_good_problem` and `test_minimum_norm_solution_from_the_qr_of_a_transpose`.
            Source: textbook Examples 4.4 and 4.5 (pages 70 and 71).
            """),
            "Derivation: the normal equations square the condition number": mo.md(r"""
            Why look at $A^\top A$? The normal equations solve a system with it, so its condition number decides the rounding (T3).
            Write the SVD $A = U \Sigma V^\top$ (T2). Then $A^\top A = V \Sigma^2 V^\top$, whose singular values are $\sigma_i^2$.
            So $\kappa(A^\top A) = \sigma_{\max}^2/\sigma_{\min}^2 = \kappa(A)^2$.
            A backward-stable solver for a system with matrix $M$ gives a relative error of about $\kappa(M)\,\varepsilon$.
            With $M = A^\top A$ that is $\kappa(A)^2\varepsilon$. QR works on $R$, and $\kappa(R) = \kappa(A)$.
            Tests: `test_normal_equations_square_the_condition_number` and `test_error_slopes_are_two_for_normal_equations_and_one_for_qr`.
            """),
            "Derivation: where the residual term comes from": mo.md(r"""
            Why perturb $A$? A backward-stable solver returns the exact answer of a nearby problem.
            So the error of the answer is the sensitivity of the problem to such a change.
            Change $A$ to $A + \delta A$ with $\|\delta A\| \le \varepsilon\|A\|$, and keep $b$. Differentiate the normal equations $A^\top A\,x = A^\top b$.
            To first order: $A^\top A\,\delta x = \delta A^\top r - A^\top \delta A\,x$, with the residual $r = b - Ax$.
            The second term gives $\delta x \approx -A^{+}\delta A\,x$, of size $\kappa\varepsilon\|x\|$.
            The first gives $\delta x \approx (A^\top A)^{-1}\delta A^\top r$, of size $\varepsilon\|A\|\,\|r\|/\sigma_{\min}^2$.
            With $\|r\| = \tan\theta\,\|Ax\|$ and $\|Ax\| \le \|A\|\,\|x\|$, that is $\kappa^2\tan\theta\,\varepsilon\,\|x\|$.
            A backward-stable method makes errors of this kind, so it inherits both terms.
            Tests: `test_a_large_residual_brings_back_the_kappa_squared_term` and `test_qr_errors_stay_below_the_first_order_bound`.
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

            **Teach back.** A teammate fits 12 calibration parameters with `np.linalg.solve(A.T @ A, A.T @ b)`. The fit is good, and $\kappa(A) = 10^7$.
            How many correct digits can the answer have, and what one change would help most?
            Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(r"""
            $\kappa(A^\top A) = 10^{14}$, so about $16 - 14 = 2$ digits survive.
            A QR route keeps about $16 - 7 = 9$ digits, if the residual is below $\tan\theta \approx 10^{-7}$.
            Use `np.linalg.lstsq` (an SVD solver) or a Householder QR with back substitution.
            Scaling the columns to equal norm often lowers $\kappa(A)$ as well.
            """)}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread section 1 and the third derivation.
            Then read Theorem 4.2 and Example 4.4 of the ROB 501 textbook (pages 70 and 71).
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
