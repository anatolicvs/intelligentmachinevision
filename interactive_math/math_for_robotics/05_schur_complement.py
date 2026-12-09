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
def schur(M, n):
    """Schur complement of the top-left n x n block A in M = [[A, B], [B^T, C]]: C - B^T A^-1 B."""
    A, B, C = M[:n, :n], M[:n, n:], M[n:, n:]
    return C - B.T @ np.linalg.solve(A, B)


@app.function
def is_pd(M, tol=0.0):
    """Positive definite: every eigenvalue of the symmetric part above tol."""
    return bool(np.min(np.linalg.eigvalsh(0.5 * (M + M.T))) > tol)


@app.function
def schur_test(M, n):
    """Statement (b) of the Schur theorem: A > 0 and C - B^T A^-1 B > 0."""
    return is_pd(M[:n, :n]) and is_pd(schur(M, n))


@app.function
def quad_grid(a, b, c, lim=2.0, k=41):
    """Values of q(x) = a x1^2 + 2 b x1 x2 + c x2^2 on a k x k grid over [-lim, lim]^2."""
    g = np.linspace(-lim, lim, k)
    X1, X2 = np.meshgrid(g, g, indexing="ij")
    return g, a * X1 ** 2 + 2.0 * b * X1 * X2 + c * X2 ** 2


@app.function
def prior():
    """Robot x-position and landmark x-position (m): means and standard deviations."""
    return {"mu1": 0.0, "mu2": 5.0, "s1": 1.0, "s2": 0.5}


@app.function
def joint_cov(rho):
    """Covariance of (robot, landmark) for correlation rho."""
    p = prior()
    return np.array([[p["s1"] ** 2, rho * p["s1"] * p["s2"]], [rho * p["s1"] * p["s2"], p["s2"] ** 2]])


@app.function
def condition(mu, S, n, x2):
    """Gaussian conditioning: x1 | x2 for x = (x1, x2) ~ N(mu, S), with x1 the first n entries.

    Mean mu1 + S12 S22^-1 (x2 - mu2); covariance S11 - S12 S22^-1 S21, the Schur complement of S22.
    """
    S11, S12, S22 = S[:n, :n], S[:n, n:], S[n:, n:]
    gain = np.linalg.solve(S22, S12.T).T
    return mu[:n] + gain @ (np.atleast_1d(x2) - mu[n:]), S11 - gain @ S12.T


@app.function
def band_samples(rho, x2, half=0.02, n=200_000, seed=0):
    """Seeded joint samples, and the robot positions of the samples whose landmark lies within x2 +- half."""
    p = prior()
    X = np.random.default_rng(seed).multivariate_normal([p["mu1"], p["mu2"]], joint_cov(rho), size=n)
    return X, X[np.abs(X[:, 1] - x2) < half, 0]


@app.function
def schur_solve(H, g, n):
    """Solve H z = g by eliminating the last block first (as bundle adjustment eliminates the points).

    Reduced system: (A - B C^-1 B^T) z1 = g1 - B C^-1 g2, then z2 = C^-1 (g2 - B^T z1).
    """
    A, B, C = H[:n, :n], H[:n, n:], H[n:, n:]
    Ci_Bt, Ci_g2 = np.linalg.solve(C, B.T), np.linalg.solve(C, g[n:])
    z1 = np.linalg.solve(A - B @ Ci_Bt, g[:n] - B @ Ci_g2)
    return np.concatenate([z1, Ci_g2 - Ci_Bt @ z1])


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
        ("State the Schur complement test for M = [[A, B], [B^T, C]] > 0.",
         "M > 0 exactly when A > 0 and C - B^T A^-1 B > 0. Equally: C > 0 and A - B C^-1 B^T > 0."),
        ("Where does the Schur complement come from?",
         "Completing the square: minimizing x^T M x over the first block x1 leaves x2^T (C - B^T A^-1 B) x2, "
         "at x1 = -A^-1 B x2."),
        ("Condition a Gaussian (x1, x2) on x2. What are the mean and the covariance?",
         "Mean mu1 + S12 S22^-1 (x2 - mu2). Covariance S11 - S12 S22^-1 S21: the Schur complement of S22. "
         "The covariance does not depend on the observed value."),
        ("In the information form Lambda = Sigma^-1, how do conditioning and marginalizing look?",
         "Swapped: conditioning reads the block Lambda11; marginalizing x2 out takes the Schur complement "
         "Lambda11 - Lambda12 Lambda22^-1 Lambda21."),
        ("Why does bundle adjustment use the Schur complement?",
         "The point block of the Hessian is block diagonal and cheap to invert. Eliminating it leaves a small "
         "reduced camera system; the points follow by back substitution."),
        ("What is fill-in when a sliding-window estimator marginalizes an old pose?",
         "The Schur complement adds B C^-1 B^T: every pair of variables linked to the removed pose gets a new direct link."),
    ]


@app.function
def test_schur_test_agrees_with_the_eigenvalues():
    # 3,000 seeded random symmetric matrices with blocks of size 3 and 2; about a third are positive definite.
    rng = np.random.default_rng(1)
    hits = 0
    for _ in range(3000):
        G = rng.normal(size=(5, 5))
        M = G @ G.T - rng.uniform(0.0, 0.3) * np.eye(5)
        if abs(np.min(np.linalg.eigvalsh(M))) < 1e-9:
            continue                                   # too close to the boundary for a strict test
        pd = is_pd(M)
        hits += pd
        assert schur_test(M, 3) == pd
        assert (is_pd(M[3:, 3:]) and is_pd(M[:3, :3] - M[:3, 3:] @ np.linalg.solve(M[3:, 3:], M[3:, :3]))) == pd
    assert 600 < hits < 2400


@app.function
def test_completing_the_square():
    rng = np.random.default_rng(2)
    G = rng.normal(size=(5, 5))
    M = G @ G.T + 0.5 * np.eye(5)
    A, B = M[:3, :3], M[:3, 3:]
    for _ in range(20):
        x2 = rng.normal(size=2)
        x1 = -np.linalg.solve(A, B @ x2)
        x = np.concatenate([x1, x2])
        assert abs(x @ M @ x - x2 @ schur(M, 3) @ x2) < 1e-12
        assert np.allclose((M @ x)[:3], 0.0, atol=1e-12)            # zero gradient in x1: the minimum
        other = x + np.concatenate([rng.normal(size=3), np.zeros(2)])
        assert other @ M @ other > x @ M @ x


@app.function
def test_determinant_factors_through_the_schur_complement():
    rng = np.random.default_rng(3)
    G = rng.normal(size=(6, 6))
    M = G @ G.T + np.eye(6)
    assert abs(np.linalg.det(M) - np.linalg.det(M[:4, :4]) * np.linalg.det(schur(M, 4))) < 1e-9 * np.linalg.det(M)


@app.function
def test_conditional_gaussian_matches_monte_carlo():
    # 200,000 seeded samples; about 2,000 fall in the band. The tolerances are about 5 standard errors.
    for rho, x2 in [(0.8, 5.4), (-0.5, 4.7), (0.0, 5.2)]:
        p = prior()
        m, S = condition(np.array([p["mu1"], p["mu2"]]), joint_cov(rho), 1, x2)
        _, xs = band_samples(rho, x2, half=0.02)
        sd = math.sqrt(S[0, 0])
        assert abs(np.mean(xs) - m[0]) < 5 * sd / math.sqrt(len(xs)) + 0.02
        assert abs(np.std(xs) / sd - 1.0) < 0.08


@app.function
def test_information_form_swaps_the_roles():
    rng = np.random.default_rng(4)
    G = rng.normal(size=(5, 5))
    S = G @ G.T + np.eye(5)
    L = np.linalg.inv(S)
    mu = rng.normal(size=5)
    _, S_cond = condition(mu, S, 2, rng.normal(size=3))
    assert np.allclose(np.linalg.inv(S_cond), L[:2, :2], atol=1e-10)          # conditioning: read a block of Lambda
    assert np.allclose(np.linalg.inv(S[:2, :2]), L[:2, :2] - L[:2, 2:] @ np.linalg.solve(L[2:, 2:], L[2:, :2]), atol=1e-10)


@app.function
def test_schur_solve_matches_a_full_solve():
    rng = np.random.default_rng(5)
    G = rng.normal(size=(9, 9))
    H = G @ G.T + np.eye(9)
    g = rng.normal(size=9)
    assert np.allclose(schur_solve(H, g, 3), np.linalg.solve(H, g), atol=1e-10)


@app.function
def test_marginalizing_a_pose_links_its_neighbours():
    # Information matrix over (l1, l2, x0): the old pose x0 sees both landmarks, the landmarks share no factor.
    L = np.array([[2.0, 0.0, -1.0], [0.0, 3.0, -1.5], [-1.0, -1.5, 4.0]])
    assert L[0, 1] == 0.0
    reduced = schur(L[[2, 0, 1]][:, [2, 0, 1]], 1)                  # put x0 first and eliminate it
    assert abs(reduced[0, 1]) > 0.3 and is_pd(reduced)


@app.cell
def _():
    import marimo as mo
    from wigglystuff import ObservablePlot, TangleLatex

    # Role palette of interactive_math/curriculum.json: one color for each role, in every notebook.
    UNCERTAINTY = {"light": "#b45b1b", "dark": "#ffad66"}
    DATA = {"light": "#147a68", "dark": "#5ed5bd"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    return DATA, MODEL, ObservablePlot, TangleLatex, UNCERTAINTY, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Schur complements: positive definite blocks and Gaussian conditioning

    A robot carries one joint Gaussian over its own position and the position of a landmark. The two estimates are correlated.
    A survey map then fixes the landmark. How much does the robot learn about itself?
    The answer is a Schur complement. The same matrix decides whether a block covariance is valid, and it drives bundle adjustment.

    | Where this idea lives in the repository | File |
    |---|---|
    | Joint robot and landmark Gaussian | [`fundamentals/landmark_slam/ekf_slam.py`](../../fundamentals/landmark_slam/ekf_slam.py) |
    | Bundle adjustment eliminates the depths first | [`integrations/vipe/ba.py`](../../integrations/vipe/ba.py) |
    | The Schur system of a GPU model predictive controller | [`fundamentals/gpu_mpc/schur.py`](../../fundamentals/gpu_mpc/schur.py) |
    | Covariance, correlation and linear maps of Gaussians | [`foundations/05_gaussians.py`](../foundations/05_gaussians.py) |

    Notation: $M = \begin{bmatrix} A & B \\ B^\top & C \end{bmatrix}$ is symmetric. $M > 0$ means positive definite: $x^\top M x > 0$ for every $x \neq 0$.
    $C - B^\top A^{-1} B$ is the Schur complement of $A$ in $M$.

    Source: ROB 501, Mathematics for Robotics, University of Michigan ([course repository](https://github.com/michiganrobotics/rob501)).
    The textbook by J. Grizzle (2022) proves the Schur complement test as Theorem 3.87 (page 61) and names it in Definition 3.88 (page 62).
    Conditional Gaussians are Key Fact 1 in section 5.6 (page 103). Remark 5.28 (page 97) links the estimation error to a Schur complement.
    Lectures 12 and 19 of the 2018 notes cover the same material.
    This notebook copies no text, code or figure of the course. The words, numbers and code are our own.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. The Schur complement decides positive definiteness

    Take the quadratic form $q(x) = x^\top M x$ and fix the second block $x_2$. As a function of $x_1$ it is a bowl when $A > 0$.
    Its lowest point is $x_1 = -A^{-1}B\,x_2$, and the value there is $x_2^\top (C - B^\top A^{-1}B)\,x_2$.
    So $q$ is positive everywhere exactly when the bowl opens upward ($A > 0$) and its floor rises in every direction ($C - B^\top A^{-1}B > 0$).
    The picture below uses scalar blocks $a$, $b$, $c$. The theorem holds for blocks of any size; the tests use blocks of size 3 and 2.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, mo):
    blocks = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"M = \begin{bmatrix} \note{aa}{\tangle{a}} & \note{bb}{\tangle{b}} \\ b & \note{cc}{\tangle{c}} \end{bmatrix}"
            ),
            parameters={
                "a": {"value": 1.0, "min_value": -1.0, "max_value": 3.0, "step": 0.05, "digits": 2, "color": MODEL},
                "b": {"value": 0.8, "min_value": -2.0, "max_value": 2.0, "step": 0.05, "digits": 2, "color": MODEL},
                "c": {"value": 1.0, "min_value": -1.0, "max_value": 3.0, "step": 0.05, "digits": 2, "color": MODEL},
            },
            notes={"aa": "block A", "bb": "coupling B", "cc": "block C"},
            theme="light",
        )
    )
    return (blocks,)


@app.cell(hide_code=True)
def _(ObservablePlot, blocks, mo):
    _a, _b, _c = (blocks.values[k] for k in ("a", "b", "c"))
    _b0, _c0, _a0 = (blocks.committed_values[k] for k in ("b", "c", "a"))
    _g, _Q = quad_grid(_a, _b, _c)
    _h = 0.5 * (_g[1] - _g[0])
    _cells = [{"a1": float(_g[i] - _h), "a2": float(_g[i] + _h), "b1": float(_g[j] - _h), "b2": float(_g[j] + _h),
               "q": float(np.clip(_Q[i, j], -6.0, 6.0))} for i in range(len(_g)) for j in range(len(_g))]
    _lam = np.linalg.eigvalsh(np.array([[_a, _b], [_b, _c]]))
    _xs = np.linspace(-2.0, 2.0, 81)
    _valley = [] if _a <= 0 else [{"x1": float(-_b / _a * t), "x2": float(t)} for t in _xs if abs(_b / _a * t) <= 2.0]
    pd1 = {"a": _a, "S": (_c - _b * _b / _a) if _a != 0 else math.nan, "lam": _lam, "det": _a * _c - _b * _b,
           "pd": bool(_lam[0] > 0), "schur_ok": bool(_a > 0 and _c - _b * _b / _a > 0)}
    _S0 = (_c0 - _b0 * _b0 / _a0) if _a0 > 0 else None
    heat_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 40,
            x: { domain: [-2, 2], label: "x₁" },
            y: { domain: [-2, 2], label: "x₂" },
            color: { type: "diverging", domain: [-6, 6], scheme: "puor", legend: true, label: "q(x) = xᵀMx" },
            marks: [
                Plot.rect(cells, { x1: "a1", x2: "a2", y1: "b1", y2: "b2", fill: "q" }),
                Plot.line(valley, { x: "x1", y: "x2", stroke: "#222222", strokeWidth: 2 }),
                Plot.dot([{ x1: 0, x2: 0 }], { x: "x1", y: "x2", fill: "#222222", r: 3 }),
            ],
        })
        """,
        variables={"cells": _cells, "valley": _valley},
        width=330,
        height=330,
    )
    _floor = [] if _a <= 0 else [{"x2": float(t), "q": float(pd1["S"] * t * t), "curve": "floor of the valley"} for t in _xs]
    _axis = [{"x2": float(t), "q": float(_c * t * t), "curve": "along x₁ = 0"} for t in _xs]
    _before = [] if _S0 is None else [{"x2": float(t), "q": float(_S0 * t * t)} for t in _xs]
    floor_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 40,
            x: { domain: [-2, 2], label: "x₂" },
            y: { domain: [-6, 6], grid: true, label: "q along a line" },
            color: { legend: true, domain: ["floor of the valley", "along x₁ = 0"], range: ["#222222", "#6f5cbd"] },
            marks: [
                Plot.ruleY([0], { stroke: "#444444" }),
                Plot.line(before, { x: "x2", y: "q", stroke: "#888888", strokeDasharray: "4,4", clip: true }),
                Plot.line(axis, { x: "x2", y: "q", stroke: "#6f5cbd", strokeWidth: 1.5, clip: true }),
                Plot.line(floor, { x: "x2", y: "q", stroke: "#222222", strokeWidth: 2.5, clip: true }),
            ],
        })
        """,
        variables={"floor": _floor, "axis": _axis, "before": _before},
        width=330,
        height=330,
    )
    _verdict = "positive definite" if pd1["pd"] else "not positive definite"
    _s_text = (rf"$c - b^2/a = {pd1['S']:.3f}$" if _a > 0
               else r"no valley floor, because $a \le 0$: the bowl in $x_1$ opens downward or is flat")
    mo.vstack(
        [
            blocks,
            mo.hstack([heat_plot, floor_plot], justify="start", gap=1),
            mo.md(
                rf"""
                Eigenvalues of $M$: ${_lam[0]:.3f}$ and ${_lam[1]:.3f}$, so $M$ is {_verdict}. Schur complement: {_s_text}.
                $\det M = a\,(c - b^2/a) = {pd1["det"]:.3f}$.
                Left: $q(x)$ on a grid (orange positive, purple negative) and the valley $x_1 = -(b/a)\,x_2$ (black line).
                Right: $q$ along the valley floor, which is $(c - b^2/a)\,x_2^2$, and along the axis $x_1 = 0$.
                Dashed gray: the floor before your last drag.
                """
            ),
        ],
        gap=0.6,
    )
    return (pd1,)


@app.cell(hide_code=True)
def _(mo, pd1):
    _agree = "agrees" if pd1["pd"] == pd1["schur_ok"] else "disagrees"
    mo.md(rf"""
    **Analogy.** A tent must stand in every direction. First check the front pole ($a > 0$).
    Then walk along the ridge that the front pole leaves; the ridge must also rise ($c - b^2/a > 0$).

    **Do.** Predict first, then drag to check:

    1. Raise the coupling $b$ until the valley floor goes flat. What is $b^2$ then, compared with $a\,c$?
    2. Make $a$ negative while $c$ stays positive. Can $M$ still be positive definite?
    3. Find a setting where $c > 0$ but the valley floor points down.

    **Observe.** The Schur test {_agree} with the eigenvalues here, and it agrees for every setting.
    The floor never lies above the axis curve: $c - b^2/a \le c$ whenever $a > 0$. Coupling always lowers the floor.
    So a positive diagonal is not enough. A strong coupling $b$ can make an indefinite matrix out of two positive blocks.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Conditioning a Gaussian is a Schur complement

    Let $x = (x_1, x_2)$ be jointly Gaussian with mean $(\mu_1, \mu_2)$ and covariance $\begin{bmatrix} \Sigma_{11} & \Sigma_{12} \\ \Sigma_{21} & \Sigma_{22} \end{bmatrix}$.
    If we learn $x_2$, then $x_1$ stays Gaussian with mean $\mu_1 + \Sigma_{12}\Sigma_{22}^{-1}(x_2 - \mu_2)$.
    Its covariance is $\Sigma_{11} - \Sigma_{12}\Sigma_{22}^{-1}\Sigma_{21}$: the Schur complement of $\Sigma_{22}$.
    Here $x_1$ is the robot position, with prior std 1 m.
    $x_2$ is the landmark position, with prior mean 5 m and std 0.5 m.
    Their correlation $\rho$ comes from earlier readings: the robot measured the landmark from where it thought it was.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, TangleLatex, UNCERTAINTY, mo):
    cond = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\rho &= \note{rr}{\tangle{rho}} \\"
                r"x_2 &= \note{xx}{\tangle{x2}}\ \text{m (from the survey map)}"
                r"\end{aligned}"
            ),
            parameters={
                "rho": {"value": 0.8, "min_value": -0.95, "max_value": 0.95, "step": 0.05, "digits": 2, "color": UNCERTAINTY},
                "x2": {"value": 5.4, "min_value": 4.0, "max_value": 6.0, "step": 0.05, "digits": 2, "color": DATA},
            },
            notes={"rr": "correlation of robot and landmark", "xx": "true landmark position"},
            theme="light",
        )
    )
    return (cond,)


@app.cell(hide_code=True)
def _(ObservablePlot, cond, mo):
    _rho, _x2 = cond.values["rho"], cond.values["x2"]
    _rho0, _x20 = cond.committed_values["rho"], cond.committed_values["x2"]
    _p = prior()
    _mu = np.array([_p["mu1"], _p["mu2"]])
    _m, _S = condition(_mu, joint_cov(_rho), 1, _x2)
    _m0, _S0 = condition(_mu, joint_cov(_rho0), 1, _x20)
    _X, _xs = band_samples(_rho, _x2)
    _sd = math.sqrt(_S[0, 0])
    cond2 = {"m": float(_m[0]), "sd": _sd, "mc_m": float(np.mean(_xs)), "mc_sd": float(np.std(_xs)), "n": len(_xs),
             "gain": _rho * _p["s1"] / _p["s2"], "shrink": _sd / _p["s1"]}
    _show = _X[:1500]
    _line = np.linspace(3.5, 6.5, 2)
    _slope = cond2["gain"]
    scatter_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 40,
            x: { domain: [3.5, 6.5], label: "landmark position x₂ (m)" },
            y: { domain: [-4, 4], grid: true, label: "robot position x₁ (m)" },
            marks: [
                Plot.dot(pts, { x: "x2", y: "x1", r: 1.4, fill: "#888888", fillOpacity: 0.45 }),
                Plot.line(mean, { x: "x2", y: "m", stroke: "#246bce", strokeWidth: 2, clip: true }),
                Plot.line(hi, { x: "x2", y: "m", stroke: "#b45b1b", strokeDasharray: "3,3", clip: true }),
                Plot.line(lo, { x: "x2", y: "m", stroke: "#b45b1b", strokeDasharray: "3,3", clip: true }),
                Plot.ruleX([x2], { stroke: "#147a68", strokeWidth: 2 }),
                Plot.dot([now], { x: "x2", y: "m", fill: "#246bce", r: 6 }),
            ],
        })
        """,
        variables={
            "pts": [{"x2": float(a), "x1": float(b)} for b, a in _show],
            "mean": [{"x2": float(t), "m": float(_slope * (t - _p["mu2"]))} for t in _line],
            "hi": [{"x2": float(t), "m": float(_slope * (t - _p["mu2"]) + 2 * _sd)} for t in _line],
            "lo": [{"x2": float(t), "m": float(_slope * (t - _p["mu2"]) - 2 * _sd)} for t in _line],
            "x2": _x2,
            "now": {"x2": _x2, "m": cond2["m"]},
        },
        width=360,
        height=320,
    )
    _counts, _edges = np.histogram(_xs, bins=30, range=(-4.0, 4.0), density=True)
    _grid = np.linspace(-4.0, 4.0, 161)
    _pdf = lambda m, s: np.exp(-0.5 * ((_grid - m) / s) ** 2) / (s * math.sqrt(2.0 * math.pi))
    hist_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 40,
            x: { domain: [-4, 4], label: "robot position x₁ (m)" },
            y: { domain: [0, 2.2], grid: true, label: "density" },
            marks: [
                Plot.rectY(bars, { x1: "x1", x2: "x2", y: "d", fill: "#147a68", fillOpacity: 0.45 }),
                Plot.line(prior, { x: "x", y: "p", stroke: "#444444", strokeDasharray: "2,3" }),
                Plot.line(before, { x: "x", y: "p", stroke: "#888888", strokeDasharray: "4,4", clip: true }),
                Plot.line(post, { x: "x", y: "p", stroke: "#246bce", strokeWidth: 2, clip: true }),
            ],
        })
        """,
        variables={
            "bars": [{"x1": float(_edges[i]), "x2": float(_edges[i + 1]), "d": float(_counts[i])} for i in range(len(_counts))],
            "prior": [{"x": float(a), "p": float(b)} for a, b in zip(_grid, _pdf(0.0, _p["s1"]))],
            "post": [{"x": float(a), "p": float(b)} for a, b in zip(_grid, _pdf(cond2["m"], _sd))],
            "before": [{"x": float(a), "p": float(b)} for a, b in zip(_grid, _pdf(float(_m0[0]), math.sqrt(_S0[0, 0])))],
        },
        width=330,
        height=320,
    )
    mo.vstack(
        [
            cond,
            mo.hstack([scatter_plot, hist_plot], justify="start", gap=1),
            mo.md(
                rf"""
                Formula: $x_1 \mid x_2 \sim \mathcal{{N}}({cond2["m"]:.3f},\ {_sd:.3f}^2)$ m.
                Monte Carlo: the {cond2["n"]} of 200,000 seeded samples with $|x_2 - {_x2:.2f}| < 0.02$ m have mean ${cond2["mc_m"]:.3f}$ and std ${cond2["mc_sd"]:.3f}$ m.
                Left: 1,500 samples, the conditional mean line (blue) with $\pm 2\sigma$ (orange) and your $x_2$ (teal).
                Right: the robot positions in the teal band (bars), the formula (blue) and the prior (dotted).
                Dashed gray: the formula before your last drag.
                """
            ),
        ],
        gap=0.6,
    )
    return (cond2,)


@app.cell(hide_code=True)
def _(cond2, mo):
    mo.md(rf"""
    **Analogy.** You and a friend walked into a hall together, and you know she stood about one step to your left.
    When someone tells you where she stands, you learn where you stand too. A strong link teaches more.

    **Do.** Predict first, then drag to check:

    1. Set $\rho = 0$. Does the survey teach the robot anything?
    2. Move the landmark by $0.5$ m. How far does the robot estimate move?
    3. Change $x_2$ at fixed $\rho$. Does the width of the blue curve change?

    **Observe.** The robot estimate moves by $\rho\,\sigma_1/\sigma_2 = {cond2["gain"]:.2f}$ m per meter of landmark offset.
    Its std shrinks to {100 * cond2["shrink"]:.0f} % of the prior, which is $\sqrt{{1 - \rho^2}}$.
    The width does not depend on the observed value: the Schur complement uses only covariances.
    With $\rho = 0$ the Schur complement is $\Sigma_{{11}}$ itself, so the reading teaches nothing.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Proof idea: the Schur complement test": mo.md(r"""
            Complete the square. For $A > 0$, write $x_1 = u - A^{-1}B\,x_2$. Then $x^\top M x = u^\top A u + x_2^\top (C - B^\top A^{-1} B)\,x_2$.
            If $A > 0$ and the Schur complement $S > 0$, both terms are positive unless $u = 0$ and $x_2 = 0$, so $M > 0$.
            If $M > 0$, then $A > 0$ (take $x_2 = 0$). Take $u = 0$: $x_2^\top S\,x_2 = x^\top M x > 0$ for $x_2 \ne 0$, so $S > 0$.
            In matrix form this is a block factorization: $M = L\,\operatorname{diag}(A, S)\,L^\top$ with $L$ lower block triangular and unit diagonal.
            So also $\det M = \det A \cdot \det S$.
            Tests: `test_schur_test_agrees_with_the_eigenvalues`, `test_completing_the_square`, `test_determinant_factors_through_the_schur_complement`.
            Source: textbook Theorem 3.87 (page 61).
            """),
            "Derivation: the conditional Gaussian": mo.md(r"""
            Put $e = x_1 - \mu_1 - \Sigma_{12}\Sigma_{22}^{-1}(x_2 - \mu_2)$. A direct product shows $\operatorname{cov}(e, x_2) = \Sigma_{12} - \Sigma_{12}\Sigma_{22}^{-1}\Sigma_{22} = 0$.
            Jointly Gaussian and uncorrelated means independent. So knowing $x_2$ does not change the distribution of $e$.
            Then $x_1 = \mu_1 + \Sigma_{12}\Sigma_{22}^{-1}(x_2 - \mu_2) + e$, with $\operatorname{cov}(e) = \Sigma_{11} - \Sigma_{12}\Sigma_{22}^{-1}\Sigma_{21}$.
            Test: `test_conditional_gaussian_matches_monte_carlo`. Source: textbook section 5.6, Key Fact 1 (page 103).
            """),
            "Derivation: the information form and bundle adjustment": mo.md(r"""
            The block inverse formula gives $(\Sigma^{-1})_{11} = (\Sigma_{11} - \Sigma_{12}\Sigma_{22}^{-1}\Sigma_{21})^{-1}$.
            So in the information form $\Lambda = \Sigma^{-1}$, conditioning on $x_2$ only reads the block $\Lambda_{11}$.
            Marginalizing $x_2$ out is the Schur complement $\Lambda_{11} - \Lambda_{12}\Lambda_{22}^{-1}\Lambda_{21}$. The two forms swap the roles.
            Bundle adjustment solves $H z = g$ with a huge point block $C$ that is block diagonal. It eliminates the points first:
            $(A - B C^{-1} B^\top)\,z_1 = g_1 - B C^{-1} g_2$, a small system in the cameras. The points follow by back substitution.
            Tests: `test_information_form_swaps_the_roles` and `test_schur_solve_matches_a_full_solve`.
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

            **Teach back.** A sliding-window estimator drops its oldest pose by marginalization. That pose saw two landmarks that share no factor.
            After the step, the information matrix links the two landmarks directly. Explain where the link comes from.
            Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(r"""
            Marginalizing the pose $x_0$ out takes the Schur complement $\Lambda_{ll} - \Lambda_{l0}\Lambda_{00}^{-1}\Lambda_{0l}$.
            The product $\Lambda_{l0}\Lambda_{00}^{-1}\Lambda_{0l}$ is nonzero for every pair of landmarks that $x_0$ saw. That is fill-in.
            The information about the old pose survives as a correlation between its neighbours.
            Test: `test_marginalizing_a_pose_links_its_neighbours`.
            """)}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread the third derivation.
            Then read Theorem 3.87 and Key Fact 1 of the ROB 501 textbook (pages 61 and 103).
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
