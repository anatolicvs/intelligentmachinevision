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
def numbers():
    """The fixed numbers of this notebook.

    The cart starts 1 m from its target, at rest: x0 = (1, 0). The input weight r = 1 and the time step
    dt = 0.2 s are the defaults of the sliders. The car of the lesson (fundamentals/gpu_mpc) also uses 0.2 s.
    Section 1 uses the time step dt_1 = 0.5 s, so that its short plans show the cart move.
    Section 2 uses the horizon n_2 = 60 and the grid dt_grid for its sweep.
    Section 3 counts the iterations until the error falls below eps_3 = 1e-6.
    Experiment E2 of the lesson uses the same number, as a tolerance on the residual.
    Each CG run stops when the relative error falls below floor, or after max_factor times the number of unknowns.
    """
    return {"x0": (1.0, 0.0), "r": 1.0, "dt": 0.2, "dt_1": 0.5, "n_2": 60, "eps_3": 1e-6, "floor": 1e-11, "max_factor": 4,
            "dt_grid": tuple(round(0.02 * i, 2) for i in range(1, 26))}


@app.function
def cart_model(dt):
    """The cart of 15_lqr.py: state x = (p, v), input u = push. Exact sampling with a held push over dt.

    Returns A and B of x_{k+1} = A x_k + B u_k.
    """
    return np.array([[1.0, dt], [0.0, 1.0]]), np.array([[0.5 * dt * dt], [dt]])


@app.function
def cart_problem(N, dt, r, x0=None):
    """One MPC solve of the cart as an LQ problem in changes of the guess (fundamentals/gpu_mpc/lq.py, LqProblem).

    The guess is zero. Q_k = I and R_k = r. The cost gradients q_k and r_k at the guess are zero.
    The guess breaks only the start equation: its defect is c_0 = 0 - x0. All other defects are zero.
    Returns a dict with the blocks Q (N+1, 2, 2), R (N, 1, 1), q, r, A (N, 2, 2), B (N, 2, 1) and c (N+1, 2).
    """
    A, B = cart_model(dt)
    start = np.asarray(numbers()["x0"] if x0 is None else x0, dtype=float)
    c = np.zeros((N + 1, 2))
    c[0] = -start
    return {"Q": np.tile(np.eye(2), (N + 1, 1, 1)), "R": np.full((N, 1, 1), float(r)),
            "q": np.zeros((N + 1, 2)), "r": np.zeros((N, 1)),
            "A": np.tile(A, (N, 1, 1)), "B": np.tile(B, (N, 1, 1)), "c": c}


@app.function
def random_problem(N, n, m, seed):
    """A random LQ problem with positive definite cost blocks, as random_problem in fundamentals/gpu_mpc/lq.py. Seeded."""
    rng = np.random.default_rng(seed)

    def spd(count, size):
        factor = rng.normal(size=(count, size, size))
        return factor @ factor.transpose(0, 2, 1) / size + np.eye(size)

    return {"Q": spd(N + 1, n), "R": spd(N, m), "q": rng.normal(size=(N + 1, n)), "r": rng.normal(size=(N, m)),
            "A": np.eye(n) + 0.3 * rng.normal(size=(N, n, n)), "B": rng.normal(size=(N, n, m)),
            "c": rng.normal(size=(N + 1, n))}


@app.function
def sizes(p):
    """(N, n, m): steps of the horizon, size of one state, size of one input."""
    return p["A"].shape[0], p["A"].shape[1], p["B"].shape[2]


@app.function
def kkt_matrices(p):
    """Dense G, C, g and c in the order z = (x_0, u_0, x_1, u_1, ..., x_N). Paper, equation 4.

    G holds the cost blocks Q_0, R_0, ..., Q_N on its diagonal. Block row 0 of C says dx_0 = -c_0.
    Block row k+1 says dx_{k+1} - A_k dx_k - B_k du_k = -c_{k+1}. The same as kkt_matrices in fundamentals/gpu_mpc/lq.py.
    """
    N, n, m = sizes(p)
    size, duals = (N + 1) * n + N * m, (N + 1) * n
    G, C, g = np.zeros((size, size)), np.zeros((duals, size)), np.zeros(size)
    for k in range(N + 1):
        i = k * (n + m)
        G[i:i + n, i:i + n] = p["Q"][k]
        g[i:i + n] = p["q"][k]
        C[k * n:(k + 1) * n, i:i + n] = np.eye(n)
        if k < N:
            G[i + n:i + n + m, i + n:i + n + m] = p["R"][k]
            g[i + n:i + n + m] = p["r"][k]
            C[(k + 1) * n:(k + 2) * n, i:i + n] = -p["A"][k]
            C[(k + 1) * n:(k + 2) * n, i + n:i + n + m] = -p["B"][k]
    return G, C, g, p["c"].reshape(-1).copy()


@app.function
def kkt_dense(p):
    """The full KKT matrix [[G, C'], [C, 0]] and its right side (g, c)."""
    G, C, g, c = kkt_matrices(p)
    K = np.block([[G, C.T], [C, np.zeros((C.shape[0], C.shape[0]))]])
    return K, np.concatenate((g, c))


@app.function
def kkt_solve(p):
    """Direct solve of the KKT system. Returns (dz, lambda). The slow and sure reference of the lesson."""
    K, rhs = kkt_dense(p)
    solution = np.linalg.solve(K, rhs)
    size = K.shape[0] - p["c"].size
    return -solution[:size], solution[size:]


@app.function
def schur_system(p):
    """The block rows of M lambda = b, with M = C G^-1 C' and b = C G^-1 g - c (paper, equations 5 to 7).

    Diagonal block 0 is Q_0^-1. Diagonal block k+1 is theta_k = A_k Q_k^-1 A_k' + B_k R_k^-1 B_k' + Q_{k+1}^-1.
    The block (k+1, k) below the diagonal is phi_k = -A_k Q_k^-1. As schur_system in fundamentals/gpu_mpc/schur.py.
    Returns a dict: diag (N+1, n, n), lower (N, n, n), rhs (N+1, n), Qinv, Rinv.
    """
    Qinv, Rinv = np.linalg.inv(p["Q"]), np.linalg.inv(p["R"])
    phi = -p["A"] @ Qinv[:-1]
    BRinv = p["B"] @ Rinv
    theta = -phi @ p["A"].transpose(0, 2, 1) + BRinv @ p["B"].transpose(0, 2, 1) + Qinv[1:]
    theta = 0.5 * (theta + theta.transpose(0, 2, 1))  # remove the rounding asymmetry, as the paper code does
    zeta = (np.einsum("kij,kj->ki", phi, p["q"][:-1]) - np.einsum("kij,kj->ki", BRinv, p["r"])
            + np.einsum("kij,kj->ki", Qinv[1:], p["q"][1:]))
    rhs = np.concatenate(((Qinv[0] @ p["q"][0])[None, :], zeta)) - p["c"]
    return {"diag": np.concatenate((Qinv[:1], theta)), "lower": phi, "rhs": rhs, "Qinv": Qinv, "Rinv": Rinv}


@app.function
def block_dense(diag, lower):
    """The full matrix of a symmetric block tridiagonal matrix. Block (k+1, k) is lower[k], block (k, k+1) its transpose."""
    K, n = diag.shape[0], diag.shape[1]
    out = np.zeros((K * n, K * n))
    for k in range(K):
        out[k * n:(k + 1) * n, k * n:(k + 1) * n] = diag[k]
        if k < K - 1:
            out[(k + 1) * n:(k + 2) * n, k * n:(k + 1) * n] = lower[k]
            out[k * n:(k + 1) * n, (k + 1) * n:(k + 2) * n] = lower[k].T
    return out


@app.function
def block_matvec(diag, lower, v):
    """M times v, block row by block row. Row k reads only the blocks k-1, k and k+1 of v.

    No block row needs the result of another one, so a GPU computes all rows at the same time.
    """
    K, n = diag.shape[0], diag.shape[1]
    w = np.asarray(v, dtype=float).reshape(K, n)
    out = np.einsum("kij,kj->ki", diag, w)
    out[1:] += np.einsum("kij,kj->ki", lower, w[:-1])
    out[:-1] += np.einsum("kji,kj->ki", lower, w[1:])
    return out.reshape(-1)


@app.function
def recover_step(p, system, lam):
    """The way back: dz = -G^-1 (g - C' lambda), knot by knot. As recover_step in fundamentals/gpu_mpc/schur.py."""
    N, n, m = sizes(p)
    lam = np.asarray(lam, dtype=float).reshape(N + 1, n)
    grad_x = p["q"] - lam
    grad_x[:-1] += np.einsum("kji,kj->ki", p["A"], lam[1:])
    grad_u = p["r"] + np.einsum("kji,kj->ki", p["B"], lam[1:])
    dx = -np.einsum("kij,kj->ki", system["Qinv"], grad_x)
    du = -np.einsum("kij,kj->ki", system["Rinv"], grad_u)
    parts = []
    for k in range(N):
        parts += [dx[k], du[k]]
    return np.concatenate(parts + [dx[N]])


@app.function
def block_jacobi(diag, lower):
    """P = D^-1: each diagonal block of M inverted by itself. Returns the blocks (diagonal, lower) of P."""
    return np.linalg.inv(diag), np.zeros_like(lower)


@app.function
def symmetric_stair(diag, lower):
    """P = D^-1 - D^-1 O D^-1 (paper, equation 8; Bu and Plancher, arXiv 2309.06427).

    Block (k+1, k) of P is -D_{k+1}^-1 M_{k+1,k} D_k^-1: it needs the inverse diagonal blocks of two neighbors only.
    """
    inverse = np.linalg.inv(diag)
    return inverse, -inverse[1:] @ lower @ inverse[:-1]


@app.function
def preconditioner(name, diag, lower):
    """The blocks of P for a name: "none" gives None, "Jacobi" block Jacobi, "stair" the symmetric stair."""
    return {"none": None, "Jacobi": block_jacobi(diag, lower), "stair": symmetric_stair(diag, lower)}[name]


@app.function
def pcg(matvec, b, pre=None, exact=None, floor=1e-11, max_iter=None):
    """Preconditioned conjugate gradient for M x = b from x = 0. Paper, algorithm 1; pcg in fundamentals/gpu_mpc/pcg.py.

    matvec  a function v -> M v, for example the block product of block_matvec.
    pre     a function v -> P v, or None for plain CG.
    exact   the solution, when it is known. Then the loop records |e_k|_M / |e_0|_M after each iteration,
            the relative error in the energy norm, and stops below floor. Without it, the loop records and tests
            the relative residual |b - M x| / |b|.
    Returns a dict: x, errors (one value before the loop and one after each iteration), iterations.
    """
    b = np.asarray(b, dtype=float).reshape(-1)
    max_iter = 4 * b.size if max_iter is None else max_iter
    apply = (lambda v: v) if pre is None else pre
    x, r = np.zeros_like(b), b.copy()
    z = apply(r)
    p = z.copy()
    eta = float(r @ z)
    if exact is None:
        scale = float(np.linalg.norm(b))

        def measure():
            return float(np.linalg.norm(r)) / scale
    else:
        exact = np.asarray(exact, dtype=float).reshape(-1)
        scale = math.sqrt(float(exact @ matvec(exact)))

        def measure():
            e = x - exact
            return math.sqrt(max(float(e @ matvec(e)), 0.0)) / scale

    errors = [measure()]
    for _ in range(max_iter):
        if errors[-1] < floor or eta <= 0.0:
            break
        upsilon = matvec(p)  # product 1: on a GPU, all block rows at once
        alpha = eta / float(p @ upsilon)  # sum 1
        x += alpha * p
        r -= alpha * upsilon
        z = apply(r)  # product 2
        eta_new = float(r @ z)  # sum 2
        errors.append(measure())
        p = z + (eta_new / eta) * p
        eta = eta_new
    return {"x": x, "errors": np.array(errors), "iterations": len(errors) - 1}


@app.function
def dense_product(A):
    """The function v -> A v. The UI uses dense products: for these small sizes they run faster in a browser.

    test_block_product_equals_the_dense_product shows that the block product gives the same numbers.
    """
    return lambda v: A @ v


@app.function
def first_below(errors, eps):
    """The first iteration k with errors[k] <= eps, or None if the run never gets there."""
    hits = np.flatnonzero(np.asarray(errors) <= eps)
    return int(hits[0]) if hits.size else None


@app.function
def spectrum(M, P=None):
    """Eigenvalues of P M, sorted. With P = L L' (Cholesky), P M is similar to the symmetric L' M L."""
    if P is None:
        return np.linalg.eigvalsh(M)
    L = np.linalg.cholesky(P)
    return np.linalg.eigvalsh(L.T @ M @ L)


@app.function
def condition(values):
    """kappa: the largest eigenvalue over the smallest one."""
    return float(values[-1] / values[0])


@app.function
def coupling(diag, lower):
    """mu: eigenvalues of D^-1/2 O D^-1/2, sorted. They measure how strongly neighbor knots couple."""
    w, V = np.linalg.eigh(diag)
    inv_root = (V / np.sqrt(w)[:, None, :]) @ V.transpose(0, 2, 1)
    return np.linalg.eigvalsh(block_dense(np.zeros_like(diag), inv_root[1:] @ lower @ inv_root[:-1]))


@app.function
def cg_bound(kappa, k):
    """2 ((sqrt(kappa) - 1) / (sqrt(kappa) + 1))^k: the bound on |e_k|_M / |e_0|_M (Nocedal and Wright, chapter 5)."""
    s = math.sqrt(kappa)
    return 2.0 * ((s - 1.0) / (s + 1.0)) ** np.asarray(k, dtype=float)


@app.function
def bound_iterations(kappa, eps):
    """The k where the bound reaches eps: ln(2/eps) / ln((sqrt(kappa) + 1) / (sqrt(kappa) - 1)). Not rounded."""
    if kappa <= 1.0 + 1e-12:
        return 1.0
    s = math.sqrt(kappa)
    return math.log(2.0 / eps) / math.log((s + 1.0) / (s - 1.0))


@app.function
def iteration_estimate(kappa, eps):
    """The short form of bound_iterations: k ~ (1/2) sqrt(kappa) ln(2/eps)."""
    return 0.5 * math.sqrt(kappa) * math.log(2.0 / eps)


@app.function
def section_1(N, r):
    """KKT system against Schur system for the cart with horizon N and input weight r, at the time step dt_1."""
    p = cart_problem(N, numbers()["dt_1"], r)
    K, _ = kkt_dense(p)
    dz_kkt, lam_kkt = kkt_solve(p)
    system = schur_system(p)
    M = block_dense(system["diag"], system["lower"])
    lam = np.linalg.solve(M, system["rhs"].reshape(-1))
    dz = recover_step(p, system, lam)
    eig_k, eig_m = np.linalg.eigvalsh(K), np.linalg.eigvalsh(M)
    G, _, _, _ = kkt_matrices(p)
    return {
        "K": K, "M": M, "G_size": G.shape[0], "eig_kkt": eig_k, "eig_m": eig_m,
        "negative": int(np.sum(eig_k < 0)), "nonzero_kkt": int(np.count_nonzero(K)), "nonzero_m": int(np.count_nonzero(M)),
        "diff_lam": float(np.max(np.abs(lam - lam_kkt))), "diff_dz": float(np.max(np.abs(dz - dz_kkt))),
        "plan_kkt": dz_kkt[0::3], "plan_schur": dz[0::3],
    }


@app.function
def section_2(dt, eps):
    """Plain CG on the Schur system of the cart with the horizon n_2 and the time step dt."""
    s = numbers()
    p = cart_problem(s["n_2"], dt, s["r"])
    system = schur_system(p)
    M = block_dense(system["diag"], system["lower"])
    b = system["rhs"].reshape(-1)
    run = pcg(dense_product(M), b, None, np.linalg.solve(M, b), s["floor"], s["max_factor"] * b.size)
    kappa = condition(spectrum(M))
    return {"errors": run["errors"], "kappa": kappa, "unknowns": b.size, "measured": first_below(run["errors"], eps),
            "bound": bound_iterations(kappa, eps), "estimate": iteration_estimate(kappa, eps)}


@app.function
def sweep_2():
    """Section 2 for each time step of dt_grid: kappa and the error curve of plain CG. The UI computes it once."""
    return [{"dt": dt, **section_2(dt, 1.0)} for dt in numbers()["dt_grid"]]


@app.function
def section_3(N, dt):
    """The three preconditioners on the Schur system of the cart: spectra of P M, kappa, CG error curves, mu."""
    s = numbers()
    p = cart_problem(N, dt, s["r"])
    system = schur_system(p)
    diag, lower = system["diag"], system["lower"]
    M = block_dense(diag, lower)
    b = system["rhs"].reshape(-1)
    exact = np.linalg.solve(M, b)
    out = {"unknowns": b.size, "mu": coupling(diag, lower)}
    for name in ("none", "Jacobi", "stair"):
        pre = preconditioner(name, diag, lower)
        P = None if pre is None else block_dense(*pre)
        values = spectrum(M, P)
        run = pcg(dense_product(M), b, None if P is None else dense_product(P), exact, s["floor"], s["max_factor"] * b.size)
        out[name] = {"eig": values, "kappa": condition(values), "errors": run["errors"],
                     "iterations": first_below(run["errors"], s["eps_3"])}
    return out


@app.function
def sweep_counts(sweep, eps):
    """For each time step of the sweep: the measured iterations to eps and the iterations of the bound."""
    return [{"dt": row["dt"], "measured": first_below(row["errors"], eps), "bound": bound_iterations(row["kappa"], eps)}
            for row in sweep]


@app.function
def nonzero_cells(A, part):
    """The entries of A that are not zero, as rows of a plot: row i, column j and the name part(i, j)."""
    rows, cols = np.nonzero(A)
    return [{"i": int(i), "j": int(j), "part": part(int(i), int(j))} for i, j in zip(rows, cols)]


@app.function
def tex_sci(x, digits=2):
    """x as LaTeX in the form a \\cdot 10^{k}, with 1 <= |a| < 10. Zero gives "0"."""
    if x == 0.0:
        return "0"
    k = math.floor(math.log10(abs(x)))
    a = round(x / 10.0**k, digits)
    if abs(a) >= 10.0:
        a, k = a / 10.0, k + 1
    return f"{a:.{digits}f} \\cdot 10^{{{k}}}"


@app.function
def power_of_ten(x):
    """10^k as LaTeX for a power of ten x."""
    return f"10^{{{round(math.log10(x))}}}"


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("Why can CG not solve the KKT system of one MPC step?",
         "The KKT matrix is indefinite: it has one negative eigenvalue for each multiplier. CG needs a symmetric positive definite matrix."),
        ("Write the Schur system of the KKT system [[G, C'], [C, 0]].",
         "M lambda = b with M = C $G^{-1}$ C' and b = C $G^{-1}$ g - c. The paper writes S lambda = gamma with S = -M and gamma = -b."),
        ("Why is M block tridiagonal?",
         "Model equation k+1 holds only $x_{k}$, $u_{k}$ and $x_{k+1}$. So block row k+1 of M touches only the knots k and k+1."),
        ("How many CG iterations does the kappa bound need for a relative error epsilon?",
         "About (1/2) sqrt(kappa) ln(2/epsilon). A spread 4 times smaller halves the count."),
        ("Write the block-Jacobi and the symmetric stair preconditioner for M = D + O.",
         "$P_{\\mathrm{Jacobi}}$ = $D^{-1}$ and $P_{\\mathrm{stair}}$ = $D^{-1}$ - $D^{-1}$ O $D^{-1}$. Their products P M have the eigenvalues 1 + mu and 1 - $\\mu^{2}$."),
        ("Which change makes the Schur system harder: a longer horizon or a finer time step?",
         "A finer time step: the coupling $\\mu_{\\mathrm{max}}$ moves towards 1 and kappa grows. "
         "After a point, a longer horizon at a fixed step adds almost nothing to kappa."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Model rows link neighbor knots",
         r"Every model equation $x_{k+1} = A_k x_k + B_k u_k$ holds the unknowns of the knots $k$ and $k+1$ only."),
        ("T2", "Positive definite means positive quadratic form",
         r"A symmetric matrix $M$ is positive definite exactly when $v^\top M v > 0$ for every vector $v \ne 0$."),
        ("T3", "CG error bound from kappa",
         r"For a symmetric positive definite $M$, CG obeys $\lVert e_k \rVert_M \le 2\,q^k\,\lVert e_0 \rVert_M$ "
         r"with $q = (\sqrt{\kappa} - 1)/(\sqrt{\kappa} + 1)$ (Nocedal and Wright, chapter 5)."),
        ("T4", "Eigenvalues pass through matrix polynomials",
         r"If $A v = \mu v$, then $(I + A)\,v = (1 + \mu)\,v$ and $(I - A^2)\,v = (1 - \mu^2)\,v$."),
        ("T5", "Similar matrices share eigenvalues",
         r"For every invertible $X$, the matrices $X^{-1} A X$ and $A$ have the same eigenvalues."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("S", "Schur matrix: tridiagonal, positive definite", ["T1", "T2"]),
        ("K", "CG count grows like root kappa", ["S", "T3"]),
        ("J", "Stair folds each pair of mu", ["S", "T4", "T5"]),
        ("H", "Stair form halves the CG count", ["K", "J"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "A symmetric 2x2 matrix M has the eigenvalues 4 and −1. Which signs can vᵀMv take?",
         "Both signs", ["Only positive", "Only negative"],
         r"Along the eigenvector of $-1$, $v^\top M v = -v^\top v < 0$. Along the eigenvector of 4 it is positive. "
         "So M is not positive definite (T2). The trap is to look only at the larger eigenvalue or at the trace 3. "
         "If this was new, read [Schur complements](../math_for_robotics/05_schur_complement.py), section 1."),
        ("footing", "A symmetric positive definite matrix has the eigenvalues 0.5, 2 and 8. What is its spread κ?",
         "16", ["4", "7.5", "8"],
         r"$\kappa = \lambda_{\max} / \lambda_{\min} = 8 / 0.5 = 16$. "
         "The answer 7.5 takes the difference, not the ratio. The answer 4 divides by the wrong eigenvalue. "
         "If this was new, read [Least squares](../foundations/07_least_squares.py), section 3."),
        ("footing", "A v = 0.5 v. What is (I − A²) v?",
         "0.75 v", ["0.25 v", "0.5 v", "1.25 v"],
         r"$A^2 v = A\,(0.5\,v) = 0.25\,v$, so $(I - A^2)\,v = v - 0.25\,v = 0.75\,v$ (T4). "
         "The answer 0.25 v forgets the identity. The answer 1.25 v flips the sign of the square. "
         "If this was new, read [Matrices as maps](../foundations/01_linear_maps.py), section 2."),
        (1, "The cart has n = 2 states and N = 10 steps. How many negative eigenvalues does the KKT matrix have?",
         "22", ["0", "20", "11"],
         r"One for each multiplier: $(N + 1)\,n = 11 \cdot 2 = 22$ (second derivation). "
         "The answer 20 forgets knot 0: block row 0 of C fixes the start state with its own multipliers. "
         "The answer 0 treats the KKT matrix like a cost matrix."),
        (1, "N = 10. How many blocks that are not zero does an inner block row of M hold?",
         "3", ["2", "1", "11"],
         r"Model row $k+1$ shares $x_k$ with row $k$ and $x_{k+1}$ with row $k+2$ (T1). "
         "Rows further apart share no unknown, so their block is zero. "
         r"The answer 11 expects $G^{-1}$ to fill $M$. But $G^{-1}$ is block diagonal, so it links nothing new."),
        (2, "You make the time step Δt smaller. What happens to the spread κ of M?",
         "It grows", ["It shrinks", "It stays the same"],
         r"A finer step couples neighbor knots more strongly, and $\mu_{\max}$ moves towards 1. "
         r"On the cart with $N = 60$, $\kappa$ grows from 66 at 0.5 s to about 7000 at 0.02 s. "
         "The trap is to read a smaller step as an easier problem."),
        (2, "κ = 100. You ask for 3 more digits: d goes from 6 to 9. How many more iterations does the estimate give?",
         "About 35", ["3", "About 15", "About 69"],
         r"$k_\epsilon \approx \tfrac{1}{2}\sqrt{\kappa}\,\ln(2/\epsilon)$. Three digits add "
         r"$\tfrac{1}{2} \cdot 10 \cdot \ln 10^3 \approx 34.5$. "
         "The answer 15 uses the logarithm to base 10 in place of ln. The answer 69 forgets the factor 1/2."),
        (3, "Block Jacobi gives PM the eigenvalues 1.9 and 0.1, from μ = ±0.9. What does the stair form give?",
         "0.19, twice", ["0.81, twice", "1.9 and 0.1"],
         r"The stair form gives $1 - \mu^2$ (T4). Both $+0.9$ and $-0.9$ give $1 - 0.81 = 0.19$: the pair folds into one value. "
         r"The answer 0.81 is $\mu^2$ and forgets the $1 -$. The answer 1.9 and 0.1 treats the stair form as block Jacobi."),
        (3, "Near $\\mu_{\\mathrm{max}}$ = 1, the stair form cuts κ by about 4. What does that do to the CG count?",
         "It halves", ["It falls to a quarter", "It stays the same"],
         r"The count grows like $\sqrt{\kappa}$ (section 2), and a quarter of $\kappa$ halves $\sqrt{\kappa}$. "
         "At the start values of section 3, PCG needs 52 iterations with block Jacobi and 26 with the stair form. "
         "The answer a quarter mixes up the spread with the count."),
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
def test_schur_blocks_equal_the_dense_definition():
    # The block formulas against C G^-1 C' and C G^-1 g - c from the dense matrices.
    # Seeded: the same 6 random problems at every run, so the test cannot fail by chance.
    for seed in range(6):
        p = random_problem(N=7, n=3, m=2, seed=seed)
        G, C, g, c = kkt_matrices(p)
        Ginv = np.linalg.inv(G)
        system = schur_system(p)
        assert np.allclose(block_dense(system["diag"], system["lower"]), C @ Ginv @ C.T, atol=1e-10)
        assert np.allclose(system["rhs"].reshape(-1), C @ Ginv @ g - c, atol=1e-10)


@app.function
def test_schur_path_equals_the_kkt_solve():
    # Schur system plus way back against numpy.linalg.solve on the full KKT system.
    # Seeded random problems and the cart: the same numbers at every run, so the test cannot fail by chance.
    problems = [random_problem(N=9, n=4, m=2, seed=s) for s in range(4)] + [cart_problem(12, 0.1, 0.3)]
    for p in problems:
        dz_kkt, lam_kkt = kkt_solve(p)
        system = schur_system(p)
        lam = np.linalg.solve(block_dense(system["diag"], system["lower"]), system["rhs"].reshape(-1))
        assert np.max(np.abs(lam - lam_kkt)) < 1e-9 * (1.0 + np.max(np.abs(lam_kkt)))
        assert np.max(np.abs(recover_step(p, system, lam) - dz_kkt)) < 1e-9 * (1.0 + np.max(np.abs(dz_kkt)))


@app.function
def test_kkt_has_one_negative_eigenvalue_for_each_multiplier():
    # Inertia: the KKT matrix is congruent to diag(G, -M), so it has exactly (N+1) n negative eigenvalues.
    # M itself has none. Seeded problems and cart settings, so the test cannot fail by chance.
    cases = [random_problem(N=6, n=3, m=2, seed=s) for s in range(3)]
    cases += [cart_problem(N, dt, r) for N, dt, r in [(2, 0.2, 1.0), (9, 0.05, 20.0), (16, 0.5, 0.05)]]
    for p in cases:
        N, n, _ = sizes(p)
        K, _ = kkt_dense(p)
        system = schur_system(p)
        assert int(np.sum(np.linalg.eigvalsh(K) < 0)) == (N + 1) * n
        assert np.linalg.eigvalsh(block_dense(system["diag"], system["lower"])).min() > 0


@app.function
def test_block_product_equals_the_dense_product():
    # block_matvec reads three blocks per row. The dense product reads all. Seeded, so it cannot fail by chance.
    rng = np.random.default_rng(20)
    system = schur_system(random_problem(N=11, n=3, m=2, seed=7))
    M = block_dense(system["diag"], system["lower"])
    for _ in range(5):
        v = rng.normal(size=M.shape[0])
        assert np.allclose(block_matvec(system["diag"], system["lower"], v), M @ v, atol=1e-12)


@app.function
def test_schur_plan_equals_the_riccati_plan():
    # Without a guess error elsewhere, the plan of the cart is the finite-horizon LQR plan of 15_lqr.py and 16_mpc.py:
    # the Riccati recursion from P_N = Q gives u_k = -K_k x_k. A second method, so it checks the whole chain.
    for N, dt, r in [(5, 0.2, 1.0), (20, 0.1, 0.2), (40, 0.5, 5.0)]:
        p = cart_problem(N, dt, r)
        system = schur_system(p)
        lam = np.linalg.solve(block_dense(system["diag"], system["lower"]), system["rhs"].reshape(-1))
        dz = recover_step(p, system, lam)
        A, B = cart_model(dt)
        P, gains = np.eye(2), []
        for _ in range(N):
            K = np.linalg.solve(r + B.T @ P @ B, B.T @ P @ A)
            P = np.eye(2) + A.T @ P @ (A - B @ K)
            gains.append(K)
        x = np.array(numbers()["x0"])
        for k, K in enumerate(reversed(gains)):
            u = float(-(K @ x)[0])
            assert abs(dz[3 * k + 2] - u) < 1e-9 and np.max(np.abs(dz[3 * k:3 * k + 2] - x)) < 1e-9
            x = A @ x + B[:, 0] * u


@app.function
def test_cg_solution_equals_numpy_solve():
    # Each preconditioner, run to a relative residual of 1e-12, against numpy.linalg.solve.
    # Seeded problems and cart settings, so the test cannot fail by chance.
    cases = [random_problem(N=10, n=4, m=2, seed=s) for s in range(3)] + [cart_problem(30, 0.1, 1.0)]
    for p in cases:
        system = schur_system(p)
        diag, lower, b = system["diag"], system["lower"], system["rhs"].reshape(-1)
        exact = np.linalg.solve(block_dense(diag, lower), b)
        for name in ("none", "Jacobi", "stair"):
            pre = preconditioner(name, diag, lower)
            run = pcg(lambda v: block_matvec(diag, lower, v), b,
                      None if pre is None else (lambda v, pre=pre: block_matvec(pre[0], pre[1], v)), floor=1e-12)
            assert run["errors"][-1] < 1e-12
            assert np.max(np.abs(run["x"] - exact)) < 1e-7 * np.max(np.abs(exact))


@app.function
def test_cg_error_stays_below_the_kappa_bound():
    # The measured |e_k|_M / |e_0|_M against 2 q^k at every iteration, for each preconditioner, on the cart.
    # The slack 1e-9 covers rounding. The grid covers the corners of the sliders of sections 2 and 3.
    for N, dt in [(5, 0.02), (25, 0.2), (60, 0.02), (60, 0.5), (40, 0.1)]:
        out = section_3(N, dt)
        for name in ("none", "Jacobi", "stair"):
            errors = out[name]["errors"]
            assert np.all(errors <= cg_bound(out[name]["kappa"], np.arange(errors.size)) * (1.0 + 1e-6) + 1e-9)
            measured = first_below(errors, numbers()["eps_3"])
            assert measured is not None and measured <= math.ceil(bound_iterations(out[name]["kappa"], numbers()["eps_3"]))


@app.function
def test_iteration_estimate_brackets_the_exact_count():
    # artanh(x) >= x and artanh(x) <= x / (1 - x^2) with x = 1/sqrt(kappa) give
    # estimate (1 - 1/kappa) <= exact <= estimate. Checked against the exact logarithm.
    for kappa in [1.5, 4.0, 10.0, 65.8, 1e3, 1e5, 1e7]:
        for eps in [1e-1, 1e-6, 1e-12]:
            exact, estimate = bound_iterations(kappa, eps), iteration_estimate(kappa, eps)
            assert estimate * (1.0 - 1.0 / kappa) - 1e-9 <= exact <= estimate + 1e-9
            assert abs(cg_bound(kappa, exact) - eps) < 1e-9 * eps


@app.function
def test_spectra_of_jacobi_and_stair():
    # P_J M = I + D^-1 O has the eigenvalues 1 + mu; P_S M = I - (D^-1 O)^2 has 1 - mu^2 (Bu and Plancher).
    # mu comes in pairs +mu and -mu, and the spread ratio follows. Seeded problems and the cart: no chance failure.
    cases = [random_problem(N=8, n=3, m=2, seed=s) for s in range(3)] + [cart_problem(25, 0.2, 1.0)]
    for p in cases:
        system = schur_system(p)
        diag, lower = system["diag"], system["lower"]
        M = block_dense(diag, lower)
        mu = coupling(diag, lower)
        assert np.allclose(mu, -mu[::-1], atol=1e-10) and np.abs(mu).max() < 1.0
        jacobi = spectrum(M, block_dense(*block_jacobi(diag, lower)))
        stair = spectrum(M, block_dense(*symmetric_stair(diag, lower)))
        assert np.allclose(jacobi, np.sort(1.0 + mu), atol=1e-9)
        assert np.allclose(stair, np.sort(1.0 - mu**2), atol=1e-9)
        assert stair.min() > 0.0 and stair.max() <= 1.0 + 1e-12
        mu_max, mu_min = np.abs(mu).max(), np.abs(mu).min()
        assert np.isclose(condition(jacobi) / condition(stair), (1.0 + mu_max) ** 2 / (1.0 - mu_min**2), rtol=1e-6)


@app.function
def test_stair_equals_its_definition():
    # The block form of the stair preconditioner against the dense D^-1 - D^-1 O D^-1. Seeded: no chance failure.
    system = schur_system(random_problem(N=9, n=3, m=2, seed=11))
    diag, lower = system["diag"], system["lower"]
    D = block_dense(diag, np.zeros_like(lower))
    Dinv = np.linalg.inv(D)
    O = block_dense(diag, lower) - D
    assert np.allclose(block_dense(*symmetric_stair(diag, lower)), Dinv - Dinv @ O @ Dinv, atol=1e-12)


@app.function
def test_stair_needs_about_half_the_jacobi_iterations():
    # The cart at the corners of the section 3 sliders. Each pair +mu, -mu of the Jacobi spectrum folds into one
    # value 1 - mu^2, so the stair count is about half of the Jacobi count, and stair never needs more.
    ratios = []
    for N, dt in [(5, 0.2), (25, 0.2), (60, 0.2), (25, 0.02), (60, 0.5), (40, 0.05)]:
        out = section_3(N, dt)
        assert out["stair"]["iterations"] <= out["Jacobi"]["iterations"] <= out["none"]["iterations"] + 1
        ratios.append(out["stair"]["iterations"] / out["Jacobi"]["iterations"])
    assert 0.4 < float(np.mean(ratios)) < 0.6


@app.function
def test_exact_preconditioner_needs_one_iteration():
    # With P = M^-1, P M = I has one eigenvalue, so CG ends after one iteration. Seeded: no chance failure.
    system = schur_system(random_problem(N=8, n=3, m=2, seed=5))
    diag, lower, b = system["diag"], system["lower"], system["rhs"].reshape(-1)
    M = block_dense(diag, lower)
    exact = np.linalg.solve(M, b)
    inverse = np.linalg.inv(M)
    run = pcg(dense_product(M), b, dense_product(inverse), exact, floor=1e-9)
    assert run["iterations"] == 1 and np.max(np.abs(run["x"] - exact)) < 1e-9 * np.max(np.abs(exact))


@app.function
def test_quiz_answers():
    # Footing: eigenvalues 4 and -1 give v'Mv both signs; the spread of 0.5, 2, 8 is 16; A v = 0.5 v gives
    # (I - A^2) v = 0.75 v. A fixed rotation hides the eigenvectors, so the test is deterministic.
    c, s = math.cos(0.7), math.sin(0.7)
    Rot = np.array([[c, -s], [s, c]])
    M = Rot @ np.diag([4.0, -1.0]) @ Rot.T
    assert np.allclose(spectrum(M), [-1.0, 4.0])
    assert Rot[:, 0] @ M @ Rot[:, 0] > 0.0 > Rot[:, 1] @ M @ Rot[:, 1]
    assert abs(condition(spectrum(np.diag([0.5, 2.0, 8.0]))) - 16.0) < 1e-12
    A = Rot @ np.diag([0.5, 3.0]) @ Rot.T
    assert np.allclose((np.eye(2) - A @ A) @ Rot[:, 0], 0.75 * Rot[:, 0])
    # Section 1: N = 10 gives 22 negative KKT eigenvalues; each inner block row of M holds 3 blocks, the ends 2.
    s1 = section_1(10, 1.0)
    assert s1["negative"] == 22
    blocks = (np.abs(s1["M"]).reshape(11, 2, 11, 2).sum(axis=(1, 3)) > 0).sum(axis=1)
    assert list(blocks) == [2] + [3] * 9 + [2]
    # Section 2: kappa grows as dt shrinks, from 66 at 0.5 s to about 7000 at 0.02 s, and mu_max moves towards 1.
    kappas = [row["kappa"] for row in sweep_2()]  # dt_grid runs from 0.02 s up to 0.5 s
    assert np.all(np.diff(kappas) < 0.0) and round(kappas[-1]) == 66 and abs(kappas[0] - 7000.0) < 100.0
    mu_max = [np.abs(coupling(sy["diag"], sy["lower"])).max()
              for sy in (schur_system(cart_problem(60, dt, numbers()["r"])) for dt in (0.02, 0.5))]
    assert mu_max[0] > mu_max[1]
    # Section 2: at kappa = 100, three more digits add 34.5 iterations; base 10 gives 15, no factor 1/2 gives 69.
    extra = iteration_estimate(100.0, 1e-9) - iteration_estimate(100.0, 1e-6)
    assert abs(extra - 34.54) < 0.01 and round(5.0 * math.log10(1e3)) == 15 and round(2.0 * extra) == 69
    # Section 3: mu = +-0.9 give the stair eigenvalue 0.19 twice; a quarter of kappa halves the estimate;
    # at the start values N = 25, dt = 0.2 the counts are 52 (block Jacobi) and 26 (stair).
    assert abs((1.0 - 0.9**2) - 0.19) < 1e-12 and abs((1.0 - (-0.9) ** 2) - 0.19) < 1e-12
    assert abs(iteration_estimate(25.0, 1e-6) / iteration_estimate(100.0, 1e-6) - 0.5) < 1e-12
    s3 = section_3(25, numbers()["dt"])
    assert s3["Jacobi"]["iterations"] == 52 and s3["stair"]["iterations"] == 26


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
    UNCERTAINTY = {"light": "#b45b1b", "dark": "#ffad66"}
    WEIGHT = {"light": "#a23b78", "dark": "#f08bc2"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    return MODEL, ObservablePlot, TangleLatex, UNCERTAINTY, WEIGHT, mo


@app.cell(hide_code=True)
def _(mo):
    _x0 = numbers()["x0"]
    mo.md(rf"""
    # The linear solve of MPC: Schur complement and preconditioned CG

    A model predictive controller solves one optimization problem in each control cycle.
    With a direct method, most of that time goes into a sparse linear system (MPCGPU paper, section I).
    MPCGPU (Adabag, Atal, Gerard and Plancher, ICRA 2024, [arXiv 2309.08079](https://arxiv.org/abs/2309.08079)) solves it on a GPU.
    It uses the Schur complement and preconditioned conjugate gradient (PCG).
    This notebook lets you move the numbers that make this solve fast or slow.

    | Where this idea lives in the repository | File |
    |---|---|
    | The lesson, stages 1 to 4 | [`fundamentals/gpu_mpc/README.md`](../../fundamentals/gpu_mpc/README.md) |
    | The KKT system: `kkt_matrices`, `solve_kkt_dense` | [`fundamentals/gpu_mpc/lq.py`](../../fundamentals/gpu_mpc/lq.py) |
    | The Schur system and the way back: `schur_system`, `recover_step` | [`fundamentals/gpu_mpc/schur.py`](../../fundamentals/gpu_mpc/schur.py) |
    | The CG loop and the preconditioners: `pcg`, `block_jacobi`, `symmetric_stair` | [`fundamentals/gpu_mpc/pcg.py`](../../fundamentals/gpu_mpc/pcg.py) |
    | Tests that compare each stage with a second method | [`fundamentals/gpu_mpc/tests/test_gpu_mpc.py`](../../fundamentals/gpu_mpc/tests/test_gpu_mpc.py) |
    | MPC with a horizon and input limits | [`16_mpc.py`](16_mpc.py) |

    Upstream code: `A2R-Lab/MPCGPU` at commit `3a55f78`, MIT license.
    [`include/common/kkt.cuh`](https://github.com/A2R-Lab/MPCGPU/blob/3a55f78f1c942b81130347290e4150591144ee22/include/common/kkt.cuh#L29) builds $G$, $C$, $g$ and $c$.
    [`include/pcg/linsys_setup.cuh`](https://github.com/A2R-Lab/MPCGPU/blob/3a55f78f1c942b81130347290e4150591144ee22/include/pcg/linsys_setup.cuh#L141) builds the Schur system.
    [Line 11 of the same file](https://github.com/A2R-Lab/MPCGPU/blob/3a55f78f1c942b81130347290e4150591144ee22/include/pcg/linsys_setup.cuh#L11) completes the stair preconditioner.
    The CG loop is [`include/pcg.cuh`](https://github.com/A2R-Lab/GBD-PCG/blob/f702a1a5193af659da02d76bf7db7e00ccdb7e75/include/pcg.cuh#L79) of the submodule `GBD-PCG`.
    The stair preconditioner comes from Bu and Plancher, [arXiv 2309.06427](https://arxiv.org/abs/2309.06427), version 2.

    Notation: the cart model comes from [`15_lqr.py`](15_lqr.py). Its state is $x = (p, v)$, position and speed.
    Its input $u$ is a push. One time step $\Delta t$ gives $x_{{k+1}} = A x_k + B u_k$ with

    $$A = \begin{{bmatrix}} 1 & \Delta t \\ 0 & 1 \end{{bmatrix}}, \qquad B = \begin{{bmatrix}} \Delta t^2/2 \\ \Delta t \end{{bmatrix}}.$$

    The cost has the blocks $Q_k = I$ and $R_k = r$. A plan has $N$ steps and $N+1$ knots.
    Each plan starts from the measured state $x_0 = ({_x0[0]:g}, {_x0[1]:g})$, and the guess of the solver is zero.
    The paper writes the Schur system as $S\lambda = \gamma$ with $S = -M$ and $\gamma = -b$.
    The lesson keeps the positive matrix $M$, and so does this notebook.
    The paper calls the preconditioner $\Phi^{{-1}}$, the lesson calls it $P$.
    Upstream stores $S$ and $\Phi^{{-1}}$ with the opposite signs of $M$ and $P$. So $\Phi^{{-1}} S = P M$.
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
    ## 1. From the KKT system to the Schur system

    One MPC solve asks one question. Which step $\delta z$ of all states and inputs lowers the cost and keeps the model true?
    For a quadratic cost and a linear model, the answer is one linear system: the KKT system (paper, equation 4).
    $G$ holds the cost blocks, and $C$ holds the model equations. This matrix has negative eigenvalues.
    CG needs a positive definite matrix (T2, T3), so CG cannot solve it. Can a smaller system get rid of the negative eigenvalues?

    $G$ is block diagonal, so $G^{-1}$ is cheap. Solve the first block row for $\delta z$ and put it into the second row.
    Only the multipliers $\lambda$ stay (paper, equation 5):

    $$M\lambda = b, \qquad M = C\, G^{-1} C^\top, \qquad b = C\, G^{-1} g - c.$$

    $M$ is symmetric, positive definite (T2, second derivation) and block tridiagonal.
    Each model equation holds two neighbor knots (T1).
    So block row $k+1$ touches only the knots $k$ and $k+1$ (paper, equations 6 and 7):

    $$\theta_k = A\, Q_k^{-1} A^\top + B\, R_k^{-1} B^\top + Q_{k+1}^{-1}, \qquad \phi_k = -A\, Q_k^{-1}.$$

    The way back $\delta z = -G^{-1}(g - C^\top \lambda)$ then gives the plan, knot by knot.

    Drag the colored numbers sideways. Click a number to type a value.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, WEIGHT, mo):
    kkt_widget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"&\begin{bmatrix} G & C^\top \\ C & 0 \end{bmatrix}"
                r"\begin{bmatrix} -\delta z \\ \lambda \end{bmatrix} = \begin{bmatrix} g \\ c \end{bmatrix} \\[6pt]"
                r"&C\, G^{-1} C^\top \lambda = C\, G^{-1} g - c \\[6pt]"
                r"&N = \note{hor}{\tangle{N}}, \quad R_k = \note{eff}{\tangle{r}}"
                r"\end{aligned}"
            ),
            parameters={
                "N": {"value": 6, "min_value": 2, "max_value": 16, "step": 1, "digits": 0, "color": MODEL},
                "r": {"value": numbers()["r"], "min_value": 0.05, "max_value": 20, "step": 0.05, "digits": 2,
                      "color": WEIGHT},
            },
            notes={"hor": "steps of the horizon", "eff": "price of the push"},
            theme="light",
        )
    )
    return (kkt_widget,)


@app.cell(hide_code=True)
def _(ObservablePlot, kkt_widget, mo):
    _v, _v0 = kkt_widget.values, kkt_widget.committed_values
    _n = int(round(_v["N"]))
    s1 = section_1(_n, _v["r"])
    _before = section_1(int(round(_v0["N"])), _v0["r"])
    _g = s1["G_size"]
    _kkt_cells = nonzero_cells(s1["K"], lambda i, j: "G: cost blocks" if i < _g and j < _g else "C and C': model")
    _m_cells = nonzero_cells(s1["M"], lambda i, j: "D: diagonal blocks" if i // 2 == j // 2 else "O: neighbor blocks")
    _pattern_code = """
        return Plot.plot({
            width, height, marginLeft: 8, marginRight: 8, marginTop: 30, marginBottom: 8,
            x: { domain: [0, size], axis: null },
            y: { domain: [size, 0], axis: null },
            color: { legend: true, domain: names, range: colors },
            marks: [
                Plot.frame({ stroke: "#bbbbbb" }),
                Plot.rect(cells, { x1: "j", x2: d => d.j + 1, y1: "i", y2: d => d.i + 1, fill: "part", inset: 0.1 }),
            ],
        });
    """
    _kkt_plot = ObservablePlot(
        _pattern_code,
        variables={"cells": _kkt_cells, "size": int(s1["K"].shape[0]),
                   "names": ["G: cost blocks", "C and C': model"], "colors": ["#a23b78", "#6f5cbd"]},
        width=330, height=360,
    )
    _m_plot = ObservablePlot(
        _pattern_code,
        variables={"cells": _m_cells, "size": int(s1["M"].shape[0]),
                   "names": ["D: diagonal blocks", "O: neighbor blocks"], "colors": ["#6f5cbd", "#444444"]},
        width=330, height=360,
    )
    _eig_rows = [{"ev": float(e), "matrix": "KKT matrix", "sign": "negative" if e < 0 else "positive"} for e in s1["eig_kkt"]]
    _eig_rows += [{"ev": float(e), "matrix": "Schur matrix M", "sign": "positive" if e > 0 else "negative"} for e in s1["eig_m"]]
    _eig_plot = ObservablePlot(
        """
        return Plot.plot({
            width, height, marginLeft: 110, marginBottom: 40,
            x: { type: "symlog", label: "eigenvalue (symlog scale)", grid: true },
            y: { domain: ["KKT matrix", "Schur matrix M"], label: null },
            color: { legend: true, domain: ["negative", "positive"], range: ["#b45b1b", "#246bce"] },
            marks: [
                Plot.ruleX([0], { stroke: "#222222", strokeWidth: 1.5 }),
                Plot.dot(rows, { x: "ev", y: "matrix", fill: "sign", r: 3.5, fillOpacity: 0.75 }),
            ],
        });
        """,
        variables={"rows": _eig_rows},
        width=400, height=190,
    )
    _dt = numbers()["dt_1"]
    _plan_rows = [{"t": _dt * k, "p": float(p), "s": "KKT solve"} for k, p in enumerate(s1["plan_kkt"])]
    _dot_rows = [{"t": _dt * k, "p": float(p), "s": "Schur path"} for k, p in enumerate(s1["plan_schur"])]
    _old_rows = [{"t": _dt * k, "p": float(p)} for k, p in enumerate(_before["plan_kkt"])]
    _plan_plot = ObservablePlot(
        """
        return Plot.plot({
            width, height, marginBottom: 40,
            x: { label: "time t [s]" },
            y: { label: "planned position p", domain: [ylo, 1.05], grid: true },
            color: { legend: true, domain: ["KKT solve", "Schur path"], range: ["#444444", "#246bce"] },
            marks: [
                Plot.ruleY([0], { stroke: "#147a68", strokeWidth: 1.5 }),
                Plot.line(old, { x: "t", y: "p", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(plan, { x: "t", y: "p", stroke: "s", strokeWidth: 2 }),
                Plot.dot(dots, { x: "t", y: "p", fill: "s", r: 3.5 }),
            ],
        });
        """,
        variables={"plan": _plan_rows, "dots": _dot_rows, "old": _old_rows,
                   "ylo": min(-0.1, float(np.min(s1["plan_kkt"])) - 0.05, float(np.min(_before["plan_kkt"])) - 0.05)},
        width=320, height=190,
    )
    mo.vstack(
        [
            kkt_widget,
            mo.hstack([_kkt_plot, _m_plot], justify="start", gap=1),
            mo.hstack([_eig_plot, _plan_plot], justify="start", gap=1),
            mo.md(
                rf"""
                Top left: the entries of the KKT matrix that are not zero, for $N = {_n}$ and $\Delta t = {_dt:g}$ s.
                Pink: the cost blocks of $G$. Purple: the model blocks of $C$ and $C^\top$.
                Top right: the Schur matrix $M$. Purple: the diagonal blocks. Dark gray: the neighbor blocks.
                Bottom left: the eigenvalues of both matrices. Bottom right: the planned position from the KKT solve
                and from the Schur path. The teal line is the target. The dashed gray line is the plan before your last drag.
                """
            ),
        ],
        gap=0.6,
    )
    return (s1,)


@app.cell(hide_code=True)
def _(kkt_widget, mo, s1):
    _n = int(round(kkt_widget.values["N"]))
    _k_rows, _m_rows = s1["K"].shape[0], s1["M"].shape[0]
    mo.md(rf"""
    **Analogy.** A street of shops needs one price for each shop. The price of a shop depends only on its two neighbors.
    So the shops first agree on all prices: that is $M\lambda = b$. Then each shop sets its stock alone: that is the way back.

    **Do.** Predict first, then drag to check:

    1. Predict the size of $M$ for $N = 10$. Then drag $N$ to check.
    2. Predict the number of negative eigenvalues of the KKT matrix. Does $r$ change that number?
    3. Drag $r$ up. Does the plan reach the target sooner or later?

    **Observe.** Now the KKT matrix has {_k_rows} rows and {s1["nonzero_kkt"]} entries that are not zero, of {_k_rows * _k_rows}.
    It has {s1["negative"]} negative eigenvalues, one for each multiplier: $(N+1)\,n = {_n + 1} \cdot 2$.
    The Schur matrix $M$ has {_m_rows} rows and {s1["nonzero_m"]} entries that are not zero.
    Its smallest eigenvalue is ${tex_sci(s1["eig_m"][0])}$, so $M$ is positive definite.
    The multipliers of the Schur path and of the KKT solve differ by at most ${tex_sci(s1["diff_lam"], 1)}$.
    The plans differ by at most ${tex_sci(s1["diff_dz"], 1)}$.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_schur = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_schur])
    return (check_schur,)


@app.cell(hide_code=True)
def _(check_schur, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_schur.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    _s = numbers()
    _dim = 2 * (_s["n_2"] + 1)
    mo.md(rf"""
    ## 2. Conjugate gradient and the spread $\kappa$

    Section 1 left a positive definite system with block rows. How fast can a GPU solve it?
    Conjugate gradient (CG) never changes the matrix. Each iteration needs one product $M p$ and two sums over all entries
    (paper, algorithm 1). The product has the block form, so all knots compute their rows at the same time.
    So the number of iterations decides the solve time.

    The spread $\kappa = \lambda_{{\max}} / \lambda_{{\min}}$ of the eigenvalues of $M$ gives a bound on the error (T3).
    The source of the bound is Nocedal and Wright, *Numerical Optimization*, 2006, chapter 5.
    Set the bound equal to $\epsilon$ and solve for $k$: that gives the estimate in the second line.
    The derivation below shows the step. In exact arithmetic, CG also ends after at most one iteration for each unknown (lesson, stage 3).

    Here the cart plans $N = {_s["n_2"]}$ steps, so $M$ has {_dim} unknowns.
    The error after $k$ iterations is $e_k = \lambda_k - \lambda^\star$, and $\|e\|_M = \sqrt{{e^\top M e}}$.
    The loop itself sees only the residual. This notebook knows the exact $\lambda^\star$, so it shows the error.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, UNCERTAINTY, mo):
    cg_widget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\frac{\|e_k\|_M}{\|e_0\|_M} &\le 2\left(\frac{\sqrt{\kappa} - 1}{\sqrt{\kappa} + 1}\right)^{k} \\[6pt]"
                r"k_\epsilon &\approx \tfrac{1}{2}\sqrt{\kappa}\,\ln(2/\epsilon), \quad \epsilon = 10^{-d} \\[6pt]"
                r"\Delta t &= \note{step}{\tangle{dt}}\ \text{s}, \quad d = \note{digits}{\tangle{d}}"
                r"\end{aligned}"
            ),
            parameters={
                "dt": {"value": numbers()["dt"], "min_value": 0.02, "max_value": 0.5, "step": 0.01, "digits": 2,
                       "color": MODEL},
                "d": {"value": 6, "min_value": 1, "max_value": 10, "step": 1, "digits": 0, "color": UNCERTAINTY},
            },
            notes={"step": "time step of the cart model", "digits": "digits of accuracy to reach"},
            theme="light",
        )
    )
    return (cg_widget,)


@app.cell(hide_code=True)
def _():
    sweep = sweep_2()
    return (sweep,)


@app.cell(hide_code=True)
def _(ObservablePlot, cg_widget, mo, sweep):
    _v, _v0 = cg_widget.values, cg_widget.committed_values
    _d = int(round(_v["d"]))
    _eps = 10.0 ** (-_d)
    s2 = section_2(_v["dt"], _eps)
    _old = section_2(_v0["dt"], _eps)
    _kmax = max(int(s2["errors"].size), int(_old["errors"].size), s2["unknowns"] + 8)
    _ks = np.arange(_kmax + 1)
    _bound = cg_bound(s2["kappa"], _ks)
    _error_plot = ObservablePlot(
        """
        const power = (d) => "10" + String(Math.round(Math.log10(d))).replace("-", "⁻").replace(/[0-9]/g, (c) => "⁰¹²³⁴⁵⁶⁷⁸⁹"[+c]);
        return Plot.plot({
            width, height, marginBottom: 40,
            x: { label: "iteration k", domain: [0, kmax] },
            y: { type: "log", domain: [1e-12, 3], ticks: [1e-12, 1e-9, 1e-6, 1e-3, 1], tickFormat: power,
                 grid: true, label: "relative error |e_k|/|e_0| in the M norm" },
            marks: [
                Plot.ruleY([eps], { stroke: "#147a68", strokeWidth: 1.5 }),
                Plot.ruleX([unknowns], { stroke: "#6f5cbd", strokeDasharray: "2,3" }),
                Plot.text([{ k: unknowns, e: 1 }], { x: "k", y: "e", text: () => "unknowns", dx: -4, textAnchor: "end", fill: "#6f5cbd" }),
                Plot.line(old, { x: "k", y: "e", stroke: "#888888", strokeDasharray: "4,4", clip: true }),
                Plot.line(bound, { x: "k", y: "e", stroke: "#444444", strokeWidth: 1.5, clip: true }),
                Plot.text([bound[Math.floor(bound.length / 2)]], { x: "k", y: "e", text: () => "bound", dx: 4, dy: -10, textAnchor: "start", fill: "#444444" }),
                Plot.line(cg, { x: "k", y: "e", stroke: "#b45b1b", strokeWidth: 2.5, clip: true }),
            ],
        });
        """,
        variables={
            # The plot clips at 1e-12. A floor of 1e-16 keeps the last step of each curve on the log scale.
            "cg": [{"k": k, "e": max(float(e), 1e-16)} for k, e in enumerate(s2["errors"])],
            "old": [{"k": k, "e": max(float(e), 1e-16)} for k, e in enumerate(_old["errors"])],
            "bound": [{"k": int(k), "e": max(float(e), 1e-16)} for k, e in zip(_ks, _bound) if e >= 1e-13],
            "eps": _eps, "unknowns": s2["unknowns"], "kmax": _kmax,
        },
        width=420, height=330,
    )
    _counts = sweep_counts(sweep, _eps)
    _count_plot = ObservablePlot(
        """
        return Plot.plot({
            width, height, marginBottom: 40, marginTop: 30,
            x: { label: "time step Δt [s]", domain: [0, 0.52] },
            y: { type: "log", domain: [5, 2000], ticks: [10, 30, 100, 300, 1000], tickFormat: "d", grid: true, label: "iterations to ε" },
            color: { legend: true, domain: ["measured", "bound"], range: ["#b45b1b", "#444444"] },
            marks: [
                Plot.ruleY([unknowns], { stroke: "#6f5cbd", strokeDasharray: "2,3" }),
                Plot.line(rows, { x: "dt", y: "bound", stroke: () => "bound", strokeWidth: 1.5 }),
                Plot.line(rows.filter(d => d.measured !== null), { x: "dt", y: "measured", stroke: () => "measured", strokeWidth: 2 }),
                Plot.dot(rows.filter(d => d.measured !== null), { x: "dt", y: "measured", fill: () => "measured", r: 2.5 }),
                Plot.dot([now], { x: "dt", y: "k", r: 7, stroke: "#6f5cbd", strokeWidth: 2.5 }),
            ],
        });
        """,
        variables={"rows": _counts, "unknowns": s2["unknowns"],
                   "now": {"dt": _v["dt"], "k": s2["measured"] if s2["measured"] is not None else s2["bound"]}},
        width=300, height=330,
    )
    mo.vstack(
        [
            cg_widget,
            mo.hstack([_error_plot, _count_plot], justify="start", gap=1),
            mo.md(
                rf"""
                Left: the relative error of plain CG at each iteration (orange) and the bound (dark gray).
                The teal line marks $\epsilon = 10^{{-{_d}}}$. The dotted purple line marks the {s2["unknowns"]} unknowns.
                The dashed gray curve is the error before your last drag.
                Right: the iterations to $\epsilon$ for each time step, measured (orange) and from the bound (dark gray).
                The purple ring marks your $\Delta t$.
                """
            ),
        ],
        gap=0.6,
    )
    return (s2,)


@app.cell(hide_code=True)
def _(cg_widget, mo, s2):
    _d = int(round(cg_widget.values["d"]))
    if s2["measured"] is None:
        _measured = r"CG does not reach $\epsilon$ in this run."
    else:
        _measured = f"CG needs {s2['measured']} iterations."
        if s2["measured"] >= 0.9 * s2["unknowns"]:
            _measured += (f" That is close to the {s2['unknowns']} unknowns."
                          " Here the limit of one iteration for each unknown acts before the bound.")
    mo.md(rf"""
    **Analogy.** You walk down a long, narrow valley in fog. A walker that always goes straight downhill zigzags between the walls.
    CG remembers its earlier directions, so it never walks one direction twice. Still, a narrower valley costs more turns.
    $\kappa$ measures how narrow the valley is.

    **Do.** Predict first, then drag to check:

    1. Drag $\Delta t$ down. Does $\kappa$ grow or shrink? Does the measured count follow the bound?
    2. Raise $d$ by 3. The estimate predicts about $\tfrac{{1}}{{2}}\sqrt{{\kappa}} \ln 10^3$ more iterations. Check it.
    3. Find a $\Delta t$ where the bound and the measured count come close.

    **Observe.** Now $\kappa = {s2["kappa"]:.1f}$, so $\sqrt{{\kappa}} = {math.sqrt(s2["kappa"]):.1f}$.
    The bound reaches $\epsilon = 10^{{-{_d}}}$ after {s2["bound"]:.1f} iterations, and the estimate gives {s2["estimate"]:.1f}.
    {_measured}
    The bound uses only $\kappa$. CG uses all eigenvalues, so it is often faster than the bound.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_cg = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_cg])
    return (check_cg,)


@app.cell(hide_code=True)
def _(check_cg, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_cg.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Preconditioners: block Jacobi and the symmetric stair

    Section 2 showed that the iteration count grows like $\sqrt{\kappa}$. A fine time step makes $\kappa$ large.
    Can we shrink $\kappa$ and keep the solution?
    A preconditioner $P$ is a cheap matrix close to $M^{-1}$. PCG works on $P M$, so the spread $\kappa(PM)$ counts.
    On a GPU, the product with $P$ must be parallel-friendly too (paper, section IV-A).
    Split $M = D + O$: $D$ holds the diagonal blocks and $O$ the neighbor blocks (Bu and Plancher, section IV; paper, equation 8).

    Let $\mu$ be an eigenvalue of $D^{-1/2} O D^{-1/2}$. It measures how strongly neighbor knots couple, and $|\mu| < 1$.
    Block Jacobi gives $P M$ the eigenvalues $1 + \mu$. The stair form gives $1 - \mu^2$ (T4, T5).
    The values $\mu$ come in pairs $+\mu$ and $-\mu$, so the stair form folds each pair into one value.
    The spread falls by the factor $(1 + \mu_{\max})^2 / (1 - \mu_{\min}^2)$.
    Here $\mu_{\max}$ and $\mu_{\min}$ are the largest and the smallest $|\mu|$.
    The factor is close to 4 when $\mu_{\max}$ is close to 1 and $\mu_{\min}$ is close to 0.
    CG needs about $\sqrt{\kappa}$ iterations, so the count falls by about half.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, mo):
    pre_widget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"M &= D + O, \qquad P_{\text{Jacobi}} = D^{-1} \\[6pt]"
                r"P_{\text{stair}} &= D^{-1} - D^{-1} O\, D^{-1} \\[6pt]"
                r"N &= \note{hor}{\tangle{N}}, \quad \Delta t = \note{step}{\tangle{dt}}\ \text{s}"
                r"\end{aligned}"
            ),
            parameters={
                "N": {"value": 25, "min_value": 5, "max_value": 60, "step": 1, "digits": 0, "color": MODEL},
                "dt": {"value": numbers()["dt"], "min_value": 0.02, "max_value": 0.5, "step": 0.01, "digits": 2,
                       "color": MODEL},
            },
            notes={"hor": "steps of the horizon", "step": "time step of the cart model"},
            theme="light",
        )
    )
    return (pre_widget,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, pre_widget):
    _v = pre_widget.values
    s3 = section_3(int(round(_v["N"])), _v["dt"])
    _names = ["none", "Jacobi", "stair"]
    _labels = {"none": "none", "Jacobi": "block Jacobi", "stair": "stair"}
    _eig_rows = []
    for _name in _names:
        _ev = s3[_name]["eig"]
        _eig_rows += [{"ev": float(e / _ev[-1]), "method": _labels[_name]} for e in _ev]
    _colors = ["#b45b1b", "#6f5cbd", "#246bce"]
    _spectrum_plot = ObservablePlot(
        """
        const power = (d) => "10" + String(Math.round(Math.log10(d))).replace("-", "⁻").replace(/[0-9]/g, (c) => "⁰¹²³⁴⁵⁶⁷⁸⁹"[+c]);
        return Plot.plot({
            width, height, marginLeft: 95, marginBottom: 40,
            x: { type: "log", domain: [1e-4, 1.5], ticks: [1e-4, 1e-3, 1e-2, 1e-1, 1], tickFormat: power,
                 label: "eigenvalue of P M / largest one", grid: true },
            y: { domain: labels, label: null },
            color: { domain: labels, range: colors },
            marks: [
                Plot.dot(rows, { x: "ev", y: "method", stroke: "method", r: 4, strokeOpacity: 0.7 }),
            ],
        });
        """,
        variables={"rows": _eig_rows, "labels": [_labels[n] for n in _names], "colors": _colors},
        width=330, height=300,
    )
    _err_rows = []
    for _name in _names:
        _err_rows += [{"k": k, "e": max(float(e), 1e-16), "method": _labels[_name]} for k, e in enumerate(s3[_name]["errors"])]
    _error_plot = ObservablePlot(
        """
        const power = (d) => "10" + String(Math.round(Math.log10(d))).replace("-", "⁻").replace(/[0-9]/g, (c) => "⁰¹²³⁴⁵⁶⁷⁸⁹"[+c]);
        return Plot.plot({
            width, height, marginBottom: 40,
            x: { label: "iteration k" },
            y: { type: "log", domain: [1e-12, 3], ticks: [1e-12, 1e-9, 1e-6, 1e-3, 1], tickFormat: power,
                 grid: true, label: "relative error in the M norm" },
            color: { legend: true, domain: labels, range: colors },
            marks: [
                Plot.ruleY([eps], { stroke: "#147a68", strokeWidth: 1.5 }),
                Plot.line(rows, { x: "k", y: "e", stroke: "method", strokeWidth: 2, clip: true }),
            ],
        });
        """,
        variables={"rows": _err_rows, "labels": [_labels[n] for n in _names], "colors": _colors,
                   "eps": numbers()["eps_3"]},
        width=390, height=300,
    )
    mo.vstack(
        [
            pre_widget,
            mo.hstack([_spectrum_plot, _error_plot], justify="start", gap=1),
            mo.md(
                rf"""
                Left: the eigenvalues of $P M$, divided by the largest one, on a log scale. The width of each row is $\kappa$.
                Right: the relative error of PCG at each iteration. The teal line marks $\epsilon = {power_of_ten(numbers()["eps_3"])}$.
                Orange: no preconditioner. Purple: block Jacobi. Blue: the symmetric stair.
                """
            ),
        ],
        gap=0.6,
    )
    return (s3,)


@app.cell(hide_code=True)
def _(mo, pre_widget, s3):
    _v = pre_widget.values
    _mu = np.abs(s3["mu"])
    _k_j, _k_s = s3["Jacobi"]["kappa"], s3["stair"]["kappa"]
    _counts = [s3[n]["iterations"] for n in ("none", "Jacobi", "stair")]
    _pct = 100.0 * _counts[2] / _counts[1]
    _half = s3["unknowns"] // 2
    _extra = ""
    if _counts[2] <= _half + 1:
        _extra += (f" Here the stair count is at most {_half}, half of the {s3['unknowns']} unknowns."
                   " Each eigenvalue of its $P M$ comes twice. CG ends after at most one iteration"
                   " for each distinct eigenvalue (Nocedal and Wright, chapter 5).")
    if s3["none"]["kappa"] < 2.0 * _k_j:
        _extra += (" Block Jacobi helps little here. All diagonal blocks of the cart are equal, except the first."
                   " So $D^{-1}$ treats all knots the same way, and the coupling along the chain stays.")
    mo.md(rf"""
    **Analogy.** A map with a wrong scale in one direction shows a round hill as a long ridge.
    A walker on that ridge zigzags. Stretch the map back, and the hill is round again. A preconditioner is that stretch.

    **Do.** Predict first, then drag to check:

    1. Predict the ratio of the stair count to the Jacobi count. Check it for three values of $N$.
    2. Drag $\Delta t$ down. Which spread grows fastest?
    3. Drag $N$ up at $\Delta t = {numbers()["dt"]:g}$ s. Does the stair count keep growing?

    **Observe.** Now the horizon is $N \Delta t = {int(round(_v["N"])) * _v["dt"]:.1f}$ s, and $\mu_{{\max}} = {_mu.max():.4f}$.
    The spread falls from {_k_j:.1f} with block Jacobi to {_k_s:.1f} with the stair form: a factor {_k_j / _k_s:.2f}.
    The formula $(1 + \mu_{{\max}})^2 / (1 - \mu_{{\min}}^2)$ gives {(1 + _mu.max()) ** 2 / (1 - _mu.min() ** 2):.2f}.
    Without a preconditioner, $\kappa = {s3["none"]["kappa"]:.1f}$.
    PCG needs {_counts[0]}, {_counts[1]} and {_counts[2]} iterations: the stair form needs {_pct:.0f} % of the Jacobi count.{_extra}
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_stair = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_stair])
    return (check_stair,)


@app.cell(hide_code=True)
def _(check_stair, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_stair.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: the Schur system and its blocks": mo.md(r"""
            Why eliminate $\delta z$? $G$ is block diagonal, so $G^{-1}$ needs only one small inverse for each knot.
            The KKT system has two block rows: $-G\,\delta z + C^\top \lambda = g$ and $-C\,\delta z = c$.
            The first row gives the way back, $\delta z = -G^{-1}(g - C^\top \lambda)$.
            Put it into the second row: $C\, G^{-1} (g - C^\top \lambda) = c$. Thus

            $$C\, G^{-1} C^\top \lambda = C\, G^{-1} g - c.$$

            Why only neighbor blocks? Each model equation holds two neighbor knots (T1).
            Block row $k+1$ of $C$ holds $-A_k$ at $x_k$, $-B_k$ at $u_k$ and $I$ at $x_{k+1}$. Block row 0 holds $I$ at $x_0$.
            $G^{-1}$ has the blocks $Q_k^{-1}$ and $R_k^{-1}$. Multiply two block rows of $C$ through $G^{-1}$:
            row $k+1$ with itself gives $\theta_k = A_k Q_k^{-1} A_k^\top + B_k R_k^{-1} B_k^\top + Q_{k+1}^{-1}$.
            Row $k+1$ with row $k$ shares only $x_k$, so it gives $\phi_k = -A_k Q_k^{-1}$.
            Rows further apart share no unknown, so their block is zero. This is the block tridiagonal form.
            The test `test_schur_blocks_equal_the_dense_definition` compares the blocks with $C G^{-1} C^\top$.
            The test `test_schur_path_equals_the_kkt_solve` compares $\lambda$ and $\delta z$ with a direct solve of the KKT system.
            The test `test_schur_plan_equals_the_riccati_plan` compares the plan with the Riccati recursion of the LQR notebook.
            """),
            "Derivation: why M is positive definite and the KKT matrix is not": mo.md(r"""
            Why look at $v^\top M v$? Positive definite means $v^\top M v > 0$ for every $v \ne 0$ (T2).
            For any vector $v \ne 0$: $v^\top M v = \| G^{-1/2} C^\top v \|^2 \ge 0$.
            The value is zero only if $C^\top v = 0$. The rows of $C$ are independent, because each block row
            holds an identity block at its own knot. So $M$ is positive definite.

            Why factor the KKT matrix? A factored form shows its eigenvalue signs without computing them.
            The KKT matrix factors as $L\, \operatorname{diag}(G, -M)\, L^\top$ with $L = \begin{bmatrix} I & 0 \\ C G^{-1} & I \end{bmatrix}$.
            Multiply it out to check. Sylvester's law of inertia says: such a product keeps the number of negative eigenvalues.
            $-M$ has $(N+1)\,n$ of them, one for each multiplier. So the KKT matrix has exactly as many.
            The test `test_kkt_has_one_negative_eigenvalue_for_each_multiplier` counts them.
            """),
            "Derivation: the iteration estimate from the bound": mo.md(r"""
            Why solve the bound for $k$? The iteration count, not the error, sets the solve time (T3, section 2).
            Write $q = (\sqrt{\kappa} - 1)/(\sqrt{\kappa} + 1)$ and $x = 1/\sqrt{\kappa}$. The bound $2 q^k$ reaches $\epsilon$ at

            $$k_\epsilon = \frac{\ln(2/\epsilon)}{\ln(1/q)}, \qquad \ln\frac{1}{q} = \ln\frac{1 + x}{1 - x} = 2 \operatorname{artanh} x.$$

            The series $\operatorname{artanh} x = x + x^3/3 + x^5/5 + \dots$ gives $x \le \operatorname{artanh} x \le x/(1 - x^2)$. Thus

            $$\tfrac{1}{2}\sqrt{\kappa}\,\ln(2/\epsilon)\,(1 - 1/\kappa) \;\le\; k_\epsilon \;\le\; \tfrac{1}{2}\sqrt{\kappa}\,\ln(2/\epsilon).$$

            For large $\kappa$ the estimate is sharp. A spread 4 times smaller halves $\sqrt{\kappa}$ and so halves the count.
            This derivation is ours. The test `test_iteration_estimate_brackets_the_exact_count` checks both sides.
            The test `test_cg_error_stays_below_the_kappa_bound` checks the bound itself on the cart, for each preconditioner.
            """),
            "Derivation: the spectra of block Jacobi and of the stair form": mo.md(r"""
            Why multiply $P$ by $M$? PCG works on $P M$, so the eigenvalues of $P M$ set the count.
            With $M = D + O$: $P_{\text{Jacobi}} M = I + D^{-1} O$.
            For the stair form, $P_{\text{stair}} M = (D^{-1} - D^{-1} O D^{-1})(D + O) = I - (D^{-1} O)^2$.
            $D^{-1} O = D^{-1/2} \big(D^{-1/2} O D^{-1/2}\big) D^{1/2}$ has the same eigenvalues $\mu$ as $D^{-1/2} O D^{-1/2}$ (T5).
            So the two spectra are $1 + \mu$ and $1 - \mu^2$ (T4).

            Why do the values come in pairs? Flip the sign of every second block of a vector. This keeps $D$ and turns $O$ into $-O$.
            The flip is its own inverse, so $\mu$ and $-\mu$ are both eigenvalues (T5), and $1 - \mu^2$ comes twice.
            $M$ is positive definite, so $1 + \mu > 0$ for all $\mu$, and thus $|\mu| < 1$.
            So the stair spectrum lies between 0 and 1 (Bu and Plancher, theorem 4.3).
            Let $\mu_{\max}$ and $\mu_{\min}$ be the largest and the smallest $|\mu|$.
            The spreads are $\kappa_{\text{Jacobi}} = (1 + \mu_{\max})/(1 - \mu_{\max})$ and
            $\kappa_{\text{stair}} = (1 - \mu_{\min}^2)/(1 - \mu_{\max}^2)$. Their ratio is
            $(1 + \mu_{\max})^2 / (1 - \mu_{\min}^2)$. We derived these lines.
            The lesson gives the factor $(1 + \mu_{\max})^2$, the case $\mu_{\min} = 0$.
            The test `test_spectra_of_jacobi_and_stair` checks the spectra and the ratio.
            The test `test_stair_needs_about_half_the_jacobi_iterations` checks the counts on the cart.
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

            **Teach back.** Explain to a friend in three sentences. Why does MPCGPU solve $M\lambda = b$ and not the KKT system?
            Why does the stair preconditioner halve the number of CG iterations? Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(r"""
            The KKT matrix is indefinite: it has one negative eigenvalue for each multiplier, and CG needs a positive definite matrix.
            $M = C G^{-1} C^\top$ is positive definite and block tridiagonal, so each knot computes its block row at the same time.
            The stair form folds each pair $\pm\mu$ into one eigenvalue $1 - \mu^2$. This divides $\kappa$ by about 4,
            and CG needs about $\sqrt{\kappa}$ iterations.
            """)}),
            mo.md(r"""
            **Gap check.** If the first part did not come, reread section 1 and the second derivation.
            If the second part did not come, reread section 3 and the last derivation.
            Then read stages 2 to 4 of the lesson `fundamentals/gpu_mpc/README.md`.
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
