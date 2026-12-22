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
def quadrature(tmax, n=80):
    """Gauss-Legendre nodes and weights on [0, tmax]. Exact for polynomials up to degree 2n - 1."""
    x, w = np.polynomial.legendre.leggauss(n)
    return (x + 1.0) * tmax / 2.0, w * tmax / 2.0


@app.function
def weight_fn(theta, a, tmax):
    """w(theta) = 1 + a theta / tmax: a > 0 makes errors near the end of the interval cost more."""
    return 1.0 + a * np.asarray(theta, dtype=float) / tmax


@app.function
def inner(f_vals, g_vals, nodes, qw, a, tmax):
    """<f, g>_w = integral of w f g over [0, tmax], from the values of f and g at the quadrature nodes."""
    return float(np.sum(qw * weight_fn(nodes, a, tmax) * f_vals * g_vals))


@app.function
def monomials(d, theta):
    """Rows 1, theta, ..., theta^d evaluated at theta: shape (d + 1, len(theta))."""
    theta = np.asarray(theta, dtype=float)
    return np.vstack([theta ** j for j in range(d + 1)])


@app.function
def best_polynomial(d, a, tmax=math.pi / 2):
    """The projection of sin onto span{1, theta, ..., theta^d} in <., .>_w: the normal equations G alpha = beta.

    Returns a dict: alpha, G, beta, the quadrature nodes and weights, and the error e = sin - f_hat at the nodes.
    """
    nodes, qw = quadrature(tmax)
    B = monomials(d, nodes)
    W = qw * weight_fn(nodes, a, tmax)
    G = (B * W) @ B.T
    beta = (B * W) @ np.sin(nodes)
    alpha = np.linalg.solve(G, beta)
    return {"alpha": alpha, "G": G, "beta": beta, "nodes": nodes, "qw": qw, "e": np.sin(nodes) - alpha @ B}


@app.function
def poly_eval(alpha, theta):
    """f(theta) = sum_j alpha_j theta^j."""
    return np.asarray(alpha) @ monomials(len(alpha) - 1, theta)


@app.function
def error_norm2(e_vals, nodes, qw, a, tmax):
    """||e||_w^2 from the values of e at the quadrature nodes."""
    return inner(e_vals, e_vals, nodes, qw, a, tmax)


@app.function
def sign_changes(values, tol=1e-14):
    """The number of sign changes of a sampled curve. Values with |v| <= tol * max |v| count as no sign."""
    v = np.asarray(values, dtype=float)
    s = np.sign(np.where(np.abs(v) > tol * np.max(np.abs(v)), v, 0.0))
    s = s[s != 0]
    return int(np.sum(s[1:] != s[:-1]))


@app.function
def shifted_legendre(n, theta, tmax):
    """Shifted Legendre polynomials P_j(2 theta / tmax - 1), j = 0..n, as rows. Orthogonal on [0, tmax] with w = 1."""
    u = 2.0 * np.asarray(theta, dtype=float) / tmax - 1.0
    return np.vstack([np.polynomial.legendre.legval(u, np.eye(n + 1)[j]) for j in range(n + 1)])


@app.function
def fit_errors(nmax, tmax):
    """For each degree n = 1..nmax: kappa(G) of the monomials, and ||sin - f_hat|| for two bases (w = 1).

    kappa(G) comes from the singular values of the weighted basis matrix: squaring them keeps it finite and accurate.

    Monomials: solve the normal equations G alpha = beta. Legendre: G is diagonal, so alpha_j = beta_j / G_jj.
    """
    nodes, qw = quadrature(tmax)
    f = np.sin(nodes)
    rows = []
    for n in range(1, nmax + 1):
        B = monomials(n, nodes)
        G = (B * qw) @ B.T
        e_mono = f - np.linalg.solve(G, (B * qw) @ f) @ B
        P = shifted_legendre(n, nodes, tmax)
        e_leg = f - (((P * qw) @ f) / np.sum(P * P * qw, axis=1)) @ P
        s = np.linalg.svd(B.T * np.sqrt(qw)[:, None], compute_uv=False)     # G = B W B^T, so kappa(G) = kappa(B W^1/2)^2
        rows.append({
            "n": n,
            "kappa": float((s[0] / s[-1]) ** 2),
            "mono": math.sqrt(max(error_norm2(e_mono, nodes, qw, 0.0, tmax), 0.0)),
            "legendre": math.sqrt(max(error_norm2(e_leg, nodes, qw, 0.0, tmax), 0.0)),
        })
    return rows


@app.function
def gram_schmidt_functions(n, nodes, qw, tmax):
    """Modified Gram-Schmidt on 1, theta, ..., theta^n in <., .> with w = 1. Returns orthonormal rows at the nodes."""
    V = monomials(n, nodes).astype(float)
    for k in range(n + 1):
        V[k] /= math.sqrt(inner(V[k], V[k], nodes, qw, 0.0, tmax))
        for j in range(k + 1, n + 1):
            V[j] -= inner(V[j], V[k], nodes, qw, 0.0, tmax) * V[k]
    return V


@app.function
def sci(value, digits=2):
    """A number as LaTeX for the live text: 0, plain for 0.001 <= |v| < 1000, else m \\times 10^{k}."""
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
        ("What does the projection theorem say about the best approximation of f in a subspace M?",
         "It exists and is unique when M has finite dimension. It is the one element $f_{\\mathrm{hat}}$ of M "
         "whose error f - $f_{\\mathrm{hat}}$ is orthogonal to every element of M."),
        ("How do the normal equations follow from the projection theorem?",
         "Write $f_{\\mathrm{hat}}$ = sum $\\alpha_{j}$ $y_{j}$. Orthogonality to each basis vector $y_{i}$ gives "
         "$\\sum_{j}$ $\\alpha_{j}$ <$y_{j}$, $y_{i}$> = <f, $y_{i}$>, that is G alpha = beta with the Gram matrix G."),
        ("Why can no rival m in M beat the projection $f_{\\mathrm{hat}}$?",
         "f - m = (f - $f_{\\mathrm{hat}}$) + ($f_{\\mathrm{hat}}$ - m), and the two parts are orthogonal. "
         "So ||f - m||${}^{2}$ = ||f - $f_{\\mathrm{hat}}$||${}^{2}$ + ||$f_{\\mathrm{hat}}$ - m||${}^{2}$."),
        ("What changes when you change the inner product, for example with a weight w(theta)?",
         "The meaning of 'closest'. The same normal equations give a different $f_{\\mathrm{hat}}$, "
         "with smaller errors where w is large."),
        ("Why do the monomials 1, theta, ..., $\\theta^{n}$ make a bad basis at a high degree?",
         "Their Gram matrix is close to a Hilbert matrix. On [0, pi/2] its condition number grows 20 to 45 times per degree, "
         "so the solve loses the digits of the fit."),
        ("Why does the error of the best polynomial of degree d change sign at least d + 1 times?",
         "With k <= d sign changes, a polynomial of degree k has the same signs. "
         "Its inner product with the error is then positive, but it must be zero."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Orthogonal: inner product zero",
         r"Two vectors $u$ and $v$ are orthogonal when $\langle u, v\rangle = 0$."),
        ("T2", "An inner product is linear",
         r"An inner product is linear in each slot: $\langle a u + b v, y\rangle = a\langle u, y\rangle + b\langle v, y\rangle$."),
        ("T3", "Length from the inner product",
         r"The squared length of a vector is its inner product with itself: $\lVert u\rVert^2 = \langle u, u\rangle$."),
        ("T4", "Floats round at 2.2e-16",
         r"A 64-bit float has the machine epsilon $\varepsilon = 2^{-52} \approx 2.2 \times 10^{-16}$: the gap from 1 to the next float."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("P", "Pythagoras for orthogonal parts", ["T1", "T2", "T3"]),
        ("B", "Orthogonal error is the shortest", ["P"]),
        ("N", "Normal equations from orthogonality", ["B", "T2"]),
        ("K", "Monomials make G ill conditioned", ["N", "T4"]),
        ("L", "Legendre basis keeps the digits", ["K"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "What is the dot product of u = (1, 2) and v = (2, -1)?",
         "0", ["4", "The vector (2, -2)"],
         r"Multiply entry by entry, then add: $1 \cdot 2 + 2 \cdot (-1) = 0$. So $u$ and $v$ are orthogonal. "
         "The vector (2, -2) stops before the sum, and 4 drops the sign. "
         "If this was new, read [Gram-Schmidt and QR](../linear_algebra/04_gram_schmidt_qr.py), section 1."),
        ("footing", "Least squares solves AᵀA x = Aᵀb. What does this say about the residual r = b - A x?",
         "It is orthogonal to every column of A",
         ["It is orthogonal to every row of A", "It is zero in every entry"],
         r"$A^\top r = 0$ lists the dot product of $r$ with each column of $A$. "
         "With more readings than unknowns, $r$ is not zero. "
         "If this was new, read [Least squares](../foundations/07_least_squares.py), section 1."),
        ("footing", "A symmetric matrix has the eigenvalues 100 and 0.01. What is its condition number?",
         "10,000", ["100", "99.99", "0.0001"],
         r"$\kappa = \lambda_{\max} / \lambda_{\min} = 100 / 0.01 = 10{,}000$. The answer 100 reads off the largest eigenvalue alone. "
         "If this was new, read [Least squares](../foundations/07_least_squares.py), section 3."),
        (1, "The best fit has the squared error 9. A rival m differs from it by a polynomial g of M "
            "with squared length 16. What is the squared error of m?",
         "25", ["49", "16", "7"],
         r"The polynomial $g$ lies in $M$, so it is orthogonal to the error $e$ (T1). "
         r"Pythagoras gives $9 + 16 = 25$. The answer 49 adds the lengths $3 + 4$ first, as if $e$ and $g$ pointed the same way."),
        (1, "You raise the weight a from 0 to 20 at degree 3. Where does the largest error of the best fit shrink?",
         "On the right half of the interval",
         ["On the left half of the interval", "Nowhere, the best fit stays the same"],
         r"A large $a$ makes errors at large angles cost more. The largest error on the right half falls from 0.00269 to 0.00177. "
         r"On the left half it grows from 0.00226 to 0.00505. "
         r"A new inner product means a new meaning of closest, so $\hat f$ changes."),
        (2, "Monomials and Legendre polynomials span the same M. In exact arithmetic, how do their best fits compare?",
         "They are the same polynomial",
         ["The Legendre fit is closer to sin", "The monomial fit is closer to sin"],
         r"The projection depends only on $M$ and the inner product (section 1). "
         r"The basis changes only $G$ and the arithmetic path. The Legendre route wins only in floating point."),
        (2, "You shorten the interval from pi/2 to 0.5 and keep the monomials. What happens to the condition number of G at degree 8?",
         "It grows", ["It shrinks", "It stays the same"],
         r"With $w = 1$, $G_{ij} = T^{i+j+1}/(i+j+1)$ on $[0, T]$. For a small $T$ these entries span many more powers of ten. "
         r"At degree 8, $\kappa(G)$ rises from $3.5 \times 10^{11}$ to $1.6 \times 10^{15}$. "
         "The answer 'It stays the same' assumes that the interval does not enter G."),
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
def test_quadrature_gram_matches_the_closed_form():
    # <theta^i, theta^j>_w with w = 1 + a theta / T is T^(i+j+1) / (i+j+1) + a T^(i+j+1) / (i+j+2). Exact, no chance.
    tmax, a = 1.3, 2.5
    G = best_polynomial(5, a, tmax)["G"]
    closed = np.array([[tmax ** (i + j + 1) / (i + j + 1) + a * tmax ** (i + j + 1) / (i + j + 2)
                        for j in range(6)] for i in range(6)])
    assert np.allclose(G, closed, rtol=1e-12, atol=0.0)


@app.function
def test_error_is_orthogonal_to_every_basis_function():
    for d, a in [(1, 0.0), (3, 4.0), (5, 10.0)]:
        fit = best_polynomial(d, a)
        nodes, qw = fit["nodes"], fit["qw"]
        for j in range(d + 1):
            assert abs(inner(fit["e"], nodes ** j, nodes, qw, a, math.pi / 2)) < 1e-13   # rounding of a sum of 80 terms


@app.function
def test_pythagoras_for_rivals():
    # Seeded rivals: the same 50 polynomials at every run, so the test cannot fail by chance.
    d, a, tmax = 3, 2.0, math.pi / 2
    fit = best_polynomial(d, a)
    nodes, qw = fit["nodes"], fit["qw"]
    best = error_norm2(fit["e"], nodes, qw, a, tmax)
    for shift in np.random.default_rng(5).normal(0.0, 0.01, (50, d + 1)):
        gap = shift @ monomials(d, nodes)                       # f_hat - m
        lhs = error_norm2(fit["e"] + gap, nodes, qw, a, tmax)   # ||f - m||^2
        assert abs(lhs - (best + error_norm2(gap, nodes, qw, a, tmax))) < 1e-15
        assert lhs > best


@app.function
def test_no_line_on_a_grid_beats_the_projection():
    # Brute force over 40,401 lines c0 + c1 theta, scored by a dense trapezoid sum (an independent integral).
    fit = best_polynomial(1, 0.0)
    theta = np.linspace(0.0, math.pi / 2, 4001)
    c0s, c1s = np.meshgrid(fit["alpha"][0] + np.linspace(-0.02, 0.02, 201), fit["alpha"][1] + np.linspace(-0.02, 0.02, 201))
    err = np.sin(theta) - c0s[..., None] - c1s[..., None] * theta
    cost = np.trapezoid(err ** 2, theta, axis=-1)
    i, j = np.unravel_index(np.argmin(cost), cost.shape)
    assert abs(c0s[i, j] - fit["alpha"][0]) < 2e-4 and abs(c1s[i, j] - fit["alpha"][1]) < 2e-4


@app.function
def test_projection_matches_a_dense_weighted_lstsq():
    # Independent route: least squares on 200,001 samples with sqrt(w) row weights (a Riemann sum of the integral).
    d, a, tmax = 4, 6.0, math.pi / 2
    theta = np.linspace(0.0, tmax, 200_001)
    root_w = np.sqrt(weight_fn(theta, a, tmax))
    coef = np.linalg.lstsq((monomials(d, theta) * root_w).T, np.sin(theta) * root_w, rcond=None)[0]
    assert np.allclose(coef, best_polynomial(d, a)["alpha"], atol=1e-6)


@app.function
def test_error_changes_sign_at_least_d_plus_1_times():
    theta = np.linspace(0.0, math.pi / 2, 20_001)
    for d in range(1, 7):
        for a in (0.0, 8.0):
            alpha = best_polynomial(d, a)["alpha"]
            assert sign_changes(np.sin(theta) - poly_eval(alpha, theta)) >= d + 1


@app.function
def test_gram_schmidt_on_monomials_gives_shifted_legendre():
    # Textbook Example 3.22: Gram-Schmidt on 1, t, t^2 in C[0, 1] gives multiples of the Legendre polynomials.
    tmax, n = 1.0, 5
    nodes, qw = quadrature(tmax)
    V = gram_schmidt_functions(n, nodes, qw, tmax)
    P = shifted_legendre(n, nodes, tmax)
    for j in range(n + 1):
        scale = P[j] @ V[j] / (P[j] @ P[j])
        assert np.allclose(V[j], scale * P[j], atol=1e-10)
        assert abs(abs(scale) - math.sqrt((2 * j + 1) / tmax)) < 1e-9


@app.function
def test_orthogonal_basis_keeps_digits_that_monomials_lose():
    rows = {r["n"]: r for r in fit_errors(14, math.pi / 2)}
    assert all(abs(rows[n]["mono"] / rows[n]["legendre"] - 1.0) < 1e-6 for n in range(1, 7))  # same f_hat at low n
    assert rows[14]["legendre"] < 1e-13 and rows[14]["mono"] > 1e-10                          # monomials stall
    assert rows[12]["kappa"] > 1e16 and rows[4]["kappa"] < 1e6
    assert all(20.0 < rows[n + 1]["kappa"] / rows[n]["kappa"] < 45.0 for n in range(2, 14))  # growth per degree


@app.function
def test_quiz_answers():
    # Footing: a dot product, the residual of least squares, a condition number.
    assert float(np.dot([1.0, 2.0], [2.0, -1.0])) == 0.0
    A = np.column_stack([np.ones(6), np.arange(6.0)])
    b = np.array([1.0, 2.5, 2.9, 4.2, 4.8, 6.3])
    r = b - A @ np.linalg.lstsq(A, b, rcond=None)[0]
    assert np.allclose(A.T @ r, 0.0, atol=1e-12) and np.linalg.norm(r) > 0.1
    assert abs(np.linalg.cond(np.diag([100.0, 0.01])) - 1e4) < 1e-6
    # Section 1: Pythagoras with the real error e (scaled to squared length 9) and a rival g of M (scaled to 16).
    tmax, a = math.pi / 2, 2.0
    fit = best_polynomial(3, a)
    nodes, qw = fit["nodes"], fit["qw"]
    e = 3.0 * fit["e"] / math.sqrt(error_norm2(fit["e"], nodes, qw, a, tmax))
    g = poly_eval([0.3, -1.0, 0.5, 0.2], nodes)
    g = 4.0 * g / math.sqrt(error_norm2(g, nodes, qw, a, tmax))
    assert abs(error_norm2(e - g, nodes, qw, a, tmax) - 25.0) < 1e-9
    # Section 1: the weight a = 20 moves error from the right half to the left half (degree 3).
    xs = np.linspace(0.0, tmax, 241)
    half = {}
    for w in (0.0, 20.0):
        err = np.abs(np.sin(xs) - poly_eval(best_polynomial(3, w)["alpha"], xs))
        half[w] = (float(np.max(err[xs <= tmax / 2])), float(np.max(err[xs > tmax / 2])))
    assert abs(half[0.0][1] - 0.00269) < 5e-6 and abs(half[20.0][1] - 0.00177) < 5e-6
    assert abs(half[0.0][0] - 0.00226) < 5e-6 and abs(half[20.0][0] - 0.00505) < 5e-6
    # Section 2: both bases give the same fit at low degree; a short interval raises kappa(G) at degree 8.
    rows = {r["n"]: r for r in fit_errors(6, tmax)}
    assert all(abs(rows[n]["mono"] / rows[n]["legendre"] - 1.0) < 1e-6 for n in range(1, 7))
    k_long, k_short = fit_errors(8, tmax)[-1]["kappa"], fit_errors(8, 0.5)[-1]["kappa"]
    assert abs(k_long / 3.5e11 - 1.0) < 0.02 and abs(k_short / 1.6e15 - 1.0) < 0.03
    # T4: machine epsilon of a 64-bit float.
    assert np.finfo(float).eps == 2.0 ** -52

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
    mo.md(r"""
    # The projection theorem: best approximation in any inner product space

    A motor controller computes $\sin\theta$ thousands of times per second. A short polynomial costs less than a library call.
    Which polynomial of degree $d$ is closest to $\sin$ on $[0, \pi/2]$?
    The projection theorem answers this question for functions, for data vectors and for random variables alike.

    | Where this idea lives in the repository | File |
    |---|---|
    | Fourier coefficients of a target density: projections on an orthogonal basis | [`fundamentals/ergodic_control/metric.py`](../../fundamentals/ergodic_control/metric.py) |
    | Least squares on data: the normal equations $A^\top A\,x = A^\top b$ | [`foundations/07_least_squares.py`](../foundations/07_least_squares.py) |
    | A weighted inner product: the information matrix of a pose graph | [`robotics/11_pose_graph.py`](../robotics/11_pose_graph.py) |
    | Least squares by QR: orthonormal bases in floating point | [`04_qr_least_squares.py`](04_qr_least_squares.py) |
    | Random variables as vectors: the minimum variance estimator | [`06_minimum_variance_estimator.py`](06_minimum_variance_estimator.py) |

    Notation: $\langle f, g\rangle_w = \int_0^{\theta_{\max}} w(\theta)\, f(\theta)\, g(\theta)\, d\theta$ and $\lVert f\rVert_w = \sqrt{\langle f, f\rangle_w}$.
    $M$ is the subspace of polynomials of degree $d$ or less, and $\hat f$ is the best element of $M$.

    Source: ROB 501, Mathematics for Robotics, University of Michigan ([course repository](https://github.com/michiganrobotics/rob501)).
    The textbook by J. Grizzle (2022) states the projection theorem as Theorem 3.36 on page 53.
    Lectures 8 to 10 of the 2018 notes cover inner products, the projection theorem and the normal equations.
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
    ## 1. The best approximation leaves an error orthogonal to $M$

    Which cubic is closest to $\sin$? The word "closest" needs a length for functions.
    The continuous functions on $[0, \pi/2]$ form a vector space, and $\langle \cdot, \cdot \rangle_w$ is an inner product on it.
    So lengths (T3) and right angles (T1) make sense for functions.
    On a table, the nearest point to a pencil tip is the foot of the perpendicular. Does the same hold for functions?
    It does. The projection theorem: for each $f$ there is exactly one closest $\hat f \in M$.
    It is the one element of $M$ whose error $e = f - \hat f$ is orthogonal to all of $M$.
    Pythagoras (T1 to T3) shows why: any other element adds an orthogonal part to the error.
    How do we find $\hat f$? Write $\hat f = \sum_j \alpha_j \theta^j$ and ask $\langle e, \theta^i \rangle_w = 0$ for each $i$.
    Linearity (T2) turns these conditions into the normal equations $G\,\alpha = \beta$.
    Here $G_{ij} = \langle \theta^i, \theta^j\rangle_w$ and $\beta_i = \langle \sin, \theta^i \rangle_w$.
    Source: textbook Lemma 3.29 (page 51), Theorem 3.36 (page 53) and Summary 3.42 (page 54).

    Drag the colored numbers sideways. Click a number to type a value.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, STATE, TangleLatex, WEIGHT, mo):
    approx = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\text{degree}\quad & d = \note{dd}{\tangle{d}} \\"
                r"\text{weight}\quad & w(\theta) = 1 + \note{aa}{\tangle{a}} \cdot \theta / \theta_{\max} \\"
                r"\text{rival}\quad & m = \hat f + \note{dl}{\tangle{delta}}\,\theta"
                r"\end{aligned}"
            ),
            parameters={
                "d": {"value": 3, "min_value": 1, "max_value": 6, "step": 1, "digits": 0, "color": MODEL},
                "a": {"value": 0.0, "min_value": 0.0, "max_value": 20.0, "step": 0.5, "digits": 1, "color": WEIGHT},
                "delta": {"value": 0.002, "min_value": -0.02, "max_value": 0.02, "step": 0.001, "digits": 3, "color": STATE},
            },
            notes={
                "dd": "highest power of the polynomial",
                "aa": "extra weight on large angles",
                "dl": "how far the rival leaves the best",
            },
            theme="light",
        )
    )
    return (approx,)


@app.cell(hide_code=True)
def _(ObservablePlot, approx, mo):
    _v, _v0 = approx.values, approx.committed_values
    _d, _a, _delta = int(round(_v["d"])), _v["a"], _v["delta"]
    _tmax = math.pi / 2
    fit1 = best_polynomial(_d, _a)
    _fit0 = best_polynomial(int(round(_v0["d"])), _v0["a"])
    _nodes, _qw = fit1["nodes"], fit1["qw"]
    _xs = np.linspace(0.0, _tmax, 241)
    _best = np.sin(_xs) - poly_eval(fit1["alpha"], _xs)
    _before = np.sin(_xs) - poly_eval(_fit0["alpha"], _xs)
    _rows = ([{"x": float(_x), "e": float(_e), "s": "error of the best f̂"} for _x, _e in zip(_xs, _best)]
             + [{"x": float(_x), "e": float(_e - _delta * _x), "s": "error of the rival m"} for _x, _e in zip(_xs, _best)])
    approx_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 70,
            x: { domain: [0, Math.PI / 2], label: "angle θ (rad)" },
            y: { grid: true, label: "error: sin θ minus the polynomial" },
            color: { legend: true, domain: ["error of the best f̂", "error of the rival m"], range: ["#222222", "#246bce"] },
            marks: [
                Plot.ruleY([0], { stroke: "#888888" }),
                Plot.line(before, { x: "x", y: "e", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(rows, { x: "x", y: "e", stroke: "s", strokeWidth: 2 }),
            ],
        })
        """,
        variables={"rows": _rows, "before": [{"x": float(_x), "e": float(_e)} for _x, _e in zip(_xs, _before)]},
        width=640,
        height=300,
    )
    pyth = {
        "best": error_norm2(fit1["e"], _nodes, _qw, _a, _tmax),
        "gap": _delta ** 2 * error_norm2(_nodes, _nodes, _qw, _a, _tmax),
        "rival": error_norm2(fit1["e"] - _delta * _nodes, _nodes, _qw, _a, _tmax),
        "ortho": max(abs(inner(fit1["e"], _nodes ** _j, _nodes, _qw, _a, _tmax)) for _j in range(_d + 1)),
        "changes": sign_changes(_best),
        "left": float(np.max(np.abs(_best[_xs <= _tmax / 2]))),
        "right": float(np.max(np.abs(_best[_xs > _tmax / 2]))),
    }
    _coef = r",\ ".join(f"{_c:.4f}" for _c in fit1["alpha"])
    mo.vstack(
        [
            approx,
            approx_plot,
            mo.md(
                rf"""
                The best polynomial has the coefficients $\alpha = ({_coef})$, from $G\,\alpha = \beta$.
                Its error has the length $\lVert e\rVert_w = {sci(math.sqrt(pyth["best"]))}$.
                The largest inner product $|\langle e, \theta^j\rangle_w|$ over $j = 0, \dots, {_d}$ is ${sci(pyth["ortho"])}$: zero up to rounding.
                For the rival, $\lVert f - m\rVert_w^2 = {sci(pyth["rival"], 4)}$
                and $\lVert e\rVert_w^2 + \lVert \hat f - m\rVert_w^2 = {sci(pyth["best"], 4)} + {sci(pyth["gap"], 4)}$.
                Black: the error of $\hat f$. Blue: the error of the rival. Dashed gray: the error of $\hat f$ before your last drag.
                """
            ),
        ],
        gap=0.6,
    )
    return fit1, pyth


@app.cell(hide_code=True)
def _(approx, fit1, mo, pyth):
    _d = int(round(approx.values["d"]))
    mo.md(rf"""
    **Analogy.** Hold a pencil above a table, with a lamp straight above it. The shadow of the tip is the nearest point of the table.
    The line from the tip to its shadow stands at right angles to the table. The error $e$ is that line.

    **Do.** Predict first, then drag to check:

    1. Drag $\delta$ through 0 to both sides. Can any rival beat $\hat f$?
    2. Raise $d$ by one. By about what factor does $\lVert e\rVert_w$ fall?
    3. Raise the weight $a$. Where does the error curve shrink, and where does it grow?

    **Observe.** The two sides of the Pythagoras identity agree for every $\delta$, so $\delta = 0$ is the only best rival.
    The error crosses zero {pyth["changes"]} times. The teach back in section 3 shows why that count is at least $d + 1 = {_d + 1}$.
    The largest error on the left half is ${sci(pyth["left"])}$ and on the right half ${sci(pyth["right"])}$.
    A larger $a$ moves error from the right half to the left half.
    The same normal equations hold for every inner product. Only $G$ and $\beta$ change, here to $G_{{00}} = {fit1["G"][0, 0]:.4f}$.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_projection = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_projection])
    return (check_projection,)


@app.cell(hide_code=True)
def _(check_projection, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_projection.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. The choice of basis decides the rounding

    Section 1 gives the normal equations for every basis of $M$. Which basis should the computer use?
    In exact arithmetic every basis gives the same $\hat f$. In 64-bit floating point they do not.
    A 64-bit float rounds at $\varepsilon \approx 2.2 \times 10^{-16}$ (T4), and the rounding depends on the basis.
    The Gram matrix $G$ depends on the basis.
    For the monomials $1, \theta, \dots, \theta^n$ the matrix $G$ is close to a Hilbert matrix.
    Its condition number $\kappa(G) = \lambda_{\max}/\lambda_{\min}$ grows fast with $n$, and the solve loses digits.
    Can a basis make $G$ easy? If the basis vectors are orthogonal (T1), every entry off the diagonal is zero.
    Gram-Schmidt turns the monomials into orthogonal polynomials: on an interval, the shifted Legendre polynomials.
    Then $G$ is diagonal, and each coefficient is one division: $\alpha_j = \beta_j / G_{jj}$.
    Source: textbook Example 3.22 (page 49) runs Gram-Schmidt on $1, t, t^2$ in $C[0, 1]$.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, mo):
    basis = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"M &= \operatorname{span}\{1, \theta, \dots, \theta^{n}\},\quad n = \note{nn}{\tangle{n}} \\"
                r"\theta &\in [0,\ \note{tt}{\tangle{tmax}}]"
                r"\end{aligned}"
            ),
            parameters={
                "n": {"value": 8, "min_value": 1, "max_value": 15, "step": 1, "digits": 0, "color": MODEL},
                "tmax": {"value": 1.57, "min_value": 0.5, "max_value": 3.0, "step": 0.01, "digits": 2, "color": MODEL},
            },
            notes={"nn": "highest power in the basis", "tt": "end of the angle interval (rad)"},
            theme="light",
        )
    )
    return (basis,)


@app.cell(hide_code=True)
def _(ObservablePlot, basis, mo):
    _n, _tmax = int(round(basis.values["n"])), basis.values["tmax"]
    _rows = fit_errors(15, _tmax)
    errs = {r["n"]: r for r in _rows}
    _power = 'const power = (d) => "10" + String(Math.round(Math.log10(d))).replace("-", "⁻").replace(/[0-9]/g, (c) => "⁰¹²³⁴⁵⁶⁷⁸⁹"[+c]);'
    kappa_plot = ObservablePlot(
        _power + """
        return Plot.plot({
            width, height, marginLeft: 50,
            x: { domain: [0.5, 15.5], label: "degree n" },
            y: { type: "log", domain: [1, 1e30], ticks: [1, 1e6, 1e12, 1e18, 1e24, 1e30], tickFormat: power, grid: true, label: "κ(G) of the monomials" },
            marks: [
                Plot.ruleY([1 / 2.22e-16], { stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(rows, { x: "n", y: "kappa", stroke: "#6f5cbd", strokeWidth: 2 }),
                Plot.dot(rows.filter((r) => r.n === now), { x: "n", y: "kappa", fill: "#6f5cbd", r: 6 }),
            ],
        });
        """,
        variables={"rows": [{"n": r["n"], "kappa": min(r["kappa"], 1e30)} for r in _rows], "now": _n},
        width=320,
        height=280,
    )
    fit_plot = ObservablePlot(
        _power + """
        return Plot.plot({
            width, height, marginLeft: 50,
            x: { domain: [0.5, 15.5], label: "degree n" },
            y: { type: "log", domain: [1e-18, 1], ticks: [1e-18, 1e-15, 1e-12, 1e-9, 1e-6, 1e-3, 1], tickFormat: power, grid: true, label: "‖sin − f̂‖" },
            color: { legend: true, domain: ["monomials, normal equations", "Legendre, diagonal G"], range: ["#b45b1b", "#246bce"] },
            marks: [
                Plot.line(rows, { x: "n", y: "e", stroke: "s", strokeWidth: 2 }),
                Plot.dot(rows.filter((r) => r.n === now), { x: "n", y: "e", fill: "s", r: 5 }),
            ],
        });
        """,
        variables={"rows": [{"n": r["n"], "e": max(r[k], 1e-18), "s": s} for r in _rows
                            for k, s in (("mono", "monomials, normal equations"), ("legendre", "Legendre, diagonal G"))],
                   "now": _n},
        width=360,
        height=280,
    )
    mo.vstack(
        [
            basis,
            mo.hstack([kappa_plot, fit_plot], justify="start", gap=1),
            mo.md(
                rf"""
                At $n = {_n}$ on $[0, {_tmax:.2f}]$: $\kappa(G) = {sci(errs[_n]["kappa"])}$.
                The monomial route gives $\lVert \sin - \hat f\rVert = {sci(errs[_n]["mono"])}$, the Legendre route ${sci(errs[_n]["legendre"])}$.
                Left: $\kappa(G)$ of the monomials; the dashed line is $1/\varepsilon$ for 64-bit floats.
                Right: the error of the fit for each degree, by both routes.
                """
            ),
        ],
        gap=0.6,
    )
    return (errs,)


@app.cell(hide_code=True)
def _(basis, errs, mo):
    _tmax = basis.values["tmax"]
    _stall = min(errs, key=lambda n: errs[n]["mono"])
    mo.md(rf"""
    **Analogy.** Two rulers that point almost the same way make a poor grid. A tiny slip of one ruler moves the crossing point far.
    High powers $\theta^{{n-1}}$ and $\theta^n$ look almost alike on the interval, like those two rulers.

    **Do.** Predict first, then drag to check:

    1. Raise $n$ one step at a time. At which degree does the orange curve stop falling?
    2. Shorten the interval to $\theta_{{\max}} = 0.5$. Does $\kappa(G)$ grow faster or slower?
    3. Lengthen it to 3.0. Which route needs a higher degree to reach the same error?

    **Observe.** On $[0, {_tmax:.2f}]$ the monomial route is best at $n = {_stall}$ with ${sci(errs[_stall]["mono"])}$.
    Above it, the solve loses more digits than the higher degree gains.
    The Legendre route reaches ${sci(errs[15]["legendre"])}$ at $n = 15$, the rounding level of the integrals.
    The projection is the same mathematical object. Only the arithmetic path to it differs.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_basis = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_basis])
    return (check_basis,)


@app.cell(hide_code=True)
def _(check_basis, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_basis.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Proof idea: the orthogonal error is the shortest one": mo.md(r"""
            Why split the error? We want to compare a rival with $\hat f$, so we isolate the part where they differ.
            Take any rival $m \in M$ and split its error: $f - m = (f - \hat f) + (\hat f - m)$.
            The second part lies in $M$, so it is orthogonal to $e = f - \hat f$ (T1).
            Why Pythagoras? Expand the square with T2 and T3: the cross term $2\langle e, \hat f - m\rangle$ is zero.
            Pythagoras gives $\lVert f - m\rVert^2 = \lVert e\rVert^2 + \lVert \hat f - m\rVert^2 \ge \lVert e\rVert^2$.
            Equality holds only for $m = \hat f$. So the orthogonal error is the unique shortest one.
            Why is orthogonality also necessary? An error with a part along some unit vector $u \in M$ is not the shortest.
            Move the candidate by that part, and the squared error falls by $\langle e, u\rangle^2$.
            Tests: `test_pythagoras_for_rivals` and `test_no_line_on_a_grid_beats_the_projection`.
            Source: textbook Lemma 3.29 with Claims 3.30 and 3.31 (pages 51 and 52).
            """),
            "Derivation: from orthogonality to the normal equations": mo.md(r"""
            Why test only the basis vectors? $M$ has infinitely many elements, but each one is a sum of basis vectors.
            By linearity (T2), an error orthogonal to each basis vector is orthogonal to every sum of them.
            Put $\hat f = \sum_j \alpha_j y_j$ for a basis $y_0, \dots, y_d$ of $M$.
            Orthogonality to $M$ then means orthogonality to each basis vector: $\langle f - \sum_j \alpha_j y_j,\ y_i\rangle = 0$.
            Pull the sum out of the inner product (T2): $\sum_j \alpha_j \langle y_j, y_i\rangle = \langle f, y_i\rangle$.
            That is $G\,\alpha = \beta$ with $G_{ij} = \langle y_i, y_j\rangle$ and $\beta_i = \langle f, y_i \rangle$.
            $G$ is invertible exactly when the $y_j$ are linearly independent (textbook Proposition 3.41, page 54).
            For monomials and $w = 1 + a\,\theta/\theta_{\max}$, each entry has a closed form.
            The test `test_quadrature_gram_matches_the_closed_form` checks it.
            The test `test_projection_matches_a_dense_weighted_lstsq` solves the same problem as least squares on 200,001 samples.
            """),
            "Derivation: Gram-Schmidt on the monomials": mo.md(r"""
            Why orthogonalize? An orthogonal basis makes $G$ diagonal (T1), so each coefficient needs one division and no solve.
            Gram-Schmidt keeps the span of the first $k$ vectors and makes them orthogonal, one vector at a time.
            Each new vector loses its parts along the vectors before it.
            On $[0, \theta_{\max}]$ with $w = 1$ the result is the shifted Legendre polynomials $P_j(2\theta/\theta_{\max} - 1)$.
            Normalized, they have $\lVert P_j \rVert^2 = \theta_{\max}/(2j + 1)$ before the scale.
            The test `test_gram_schmidt_on_monomials_gives_shifted_legendre` runs modified Gram-Schmidt and compares.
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

            **Teach back.** The best cubic for $\sin$ on $[0, \pi/2]$ has an error curve that crosses zero at least four times.
            Explain why, with the projection theorem only. Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(r"""
            The error $e$ is orthogonal to every polynomial of degree 3 or less.
            Suppose $e$ changed sign at only $k \le 3$ points $\theta_1, \dots, \theta_k$.
            Then $p(\theta) = \pm\prod_i (\theta - \theta_i)$ has degree $k$ and the same sign as $e$ everywhere.
            So $\langle e, p\rangle_w > 0$, but orthogonality says $\langle e, p\rangle_w = 0$.
            The test `test_error_changes_sign_at_least_d_plus_1_times` checks this for degrees 1 to 6 and two weights.
            """)}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread section 1 and the first proof idea.
            Then read Theorem 3.36 and Summary 3.42 of the ROB 501 textbook (pages 53 and 54).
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
