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
def near_dependent_columns(q):
    """A 5 x 3 matrix with the columns v1, v2 and v3 = v1 + v2 + delta w, delta = 10^-q. Seeded, fixed."""
    rng = np.random.default_rng(2)
    v1, v2, w = rng.normal(size=5), rng.normal(size=5), rng.normal(size=5)
    return np.column_stack([v1, v2, v1 + v2 + 10.0 ** (-q) * w])


@app.function
def lu_pivots(M):
    """|diagonal of U| from LU with partial pivoting of a square M (the ROB 101 test runs it on A^T A)."""
    rest = np.array(M, dtype=float)
    n = len(rest)
    pivots = np.zeros(n)
    for i in range(n):
        p = i + int(np.argmax(np.abs(rest[i:, i])))
        rest[[i, p]] = rest[[p, i]]
        pivots[i] = abs(rest[i, i])
        if rest[i, i] != 0.0:
            rest[i + 1:, i:] -= np.outer(rest[i + 1:, i] / rest[i, i], rest[i, i:])
    return pivots


@app.function
def independence_tests(A):
    """Two numerical tests of the independence of the columns of A.

    Normal-matrix test (ROB 101 pro tip): LU of A^T A; count pivots above max pivot * m * eps.
    SVD test (numpy.linalg.matrix_rank): count singular values above sigma_max * max(n, m) * eps.
    Returns a dict with the two indicators (smallest over largest) and the two counts.
    """
    eps = np.finfo(float).eps
    n, m = A.shape
    piv = lu_pivots(A.T @ A)
    s = np.linalg.svd(A, compute_uv=False)
    return {
        "ata_ratio": float(piv.min() / piv.max()),
        "ata_count": int(np.sum(piv > piv.max() * m * eps)),
        "svd_ratio": float(s.min() / s.max()),
        "svd_count": int(np.sum(s > s.max() * max(n, m) * eps)),
    }


@app.function
def arm_lengths():
    """Link lengths (m) of the planar three-link arm of sections 2 and 3."""
    return np.array([1.0, 0.8, 0.6])


@app.function
def arm_points(q, lengths=None):
    """The base, the two elbows and the hand of the arm at joint angles q (rad): an array (4, 2)."""
    lengths = arm_lengths() if lengths is None else lengths
    angles = np.cumsum(q)
    steps = lengths[:, None] * np.column_stack([np.cos(angles), np.sin(angles)])
    return np.vstack([np.zeros(2), np.cumsum(steps, axis=0)])


@app.function
def arm_jacobian(q, lengths=None):
    """J = d(hand)/dq, 2 x 3. Column j is the hand position seen from joint j, turned by 90 degrees."""
    pts = arm_points(q, lengths)
    r = pts[-1] - pts[:-1]
    return np.vstack([-r[:, 1], r[:, 0]])


@app.function
def rank_and_null(J, tol=None):
    """(singular values, rank, null-space basis as columns, U of the SVD) of J. tol: as numpy.linalg.matrix_rank."""
    U, s, Vt = np.linalg.svd(J)
    tol = s.max() * max(J.shape) * np.finfo(float).eps if tol is None else tol
    r = int(np.sum(s > tol))
    return s, r, Vt[r:].T, U


@app.function
def column_space_residual(J, v):
    """|J dq - v| for the least-squares joint speed dq: 0 when v lies in the column space of J."""
    dq = np.linalg.lstsq(J, v, rcond=None)[0]
    return float(np.linalg.norm(J @ dq - v)), dq


@app.function
def self_motion_posture(p, phi, elbow=1.0, lengths=None):
    """The posture with the hand at p and the last link at the angle phi (rad), or None if out of reach.

    The wrist must sit at w = p - l3 (cos phi, sin phi). Two links reach w by the law of cosines.
    elbow = +1 or -1 picks the sign of q2.
    """
    l1, l2, l3 = arm_lengths() if lengths is None else lengths
    w = np.asarray(p, dtype=float) - l3 * np.array([math.cos(phi), math.sin(phi)])
    c2 = (w @ w - l1 * l1 - l2 * l2) / (2.0 * l1 * l2)
    if abs(c2) > 1.0:
        return None
    q2 = elbow * math.acos(c2)
    q1 = math.atan2(w[1], w[0]) - math.atan2(l2 * math.sin(q2), l1 + l2 * math.cos(q2))
    return np.array([q1, q2, phi - q1 - q2])


@app.function
def wrap_deg(x):
    """An angle in degrees, wrapped to (-180, 180]."""
    return -((-x + 180.0) % 360.0 - 180.0)


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("What is the ROB 101 test for linear independence of the columns of A?",
         "The columns are independent exactly when AᵀA is invertible: LU of AᵀA has no zero on the diagonal of U."),
        ("Why does the AᵀA test fail first in floating point?",
         "AᵀA squares the singular values. A column that is 10⁻¹⁰ away from dependent gives 10⁻²⁰ in AᵀA, below rounding. "
         "The SVD of A itself still sees 10⁻¹⁰."),
        ("What is the rank, and what is the nullity?",
         "Rank: the number of independent columns, the dimension of the column space. Nullity: the dimension of the null space. "
         "Rank + nullity = number of columns."),
        ("When does the Jacobian of a planar three-link arm lose rank?",
         "When all three links lie on one line (each of q₂, q₃ is 0 or 180°). Then every column is perpendicular to that line, "
         "and the rank drops from 2 to 1."),
        ("What does a null-space vector of the arm Jacobian do?",
         "Joint speeds along it leave the hand still, to first order: J n = 0. The arm changes its shape but not its hand position."),
        ("When does J dq = v have a solution?",
         "When v lies in the column space of J: rank [J v] = rank J. At a stretched arm no joint speed moves the hand along the arm."),
    ]


@app.function
def test_both_tests_agree_on_clear_cases():
    clear = independence_tests(near_dependent_columns(0.0))
    assert clear["ata_count"] == 3 and clear["svd_count"] == 3
    A = near_dependent_columns(0.0)
    A[:, 2] = A[:, 0] + A[:, 1]                               # exactly dependent
    exact = independence_tests(A)
    assert exact["ata_count"] == 2 and exact["svd_count"] == 2
    assert np.linalg.matrix_rank(A) == 2


@app.function
def test_normal_matrix_squares_the_singular_values():
    A = near_dependent_columns(3.0)
    s = np.linalg.svd(A, compute_uv=False)
    assert np.allclose(np.sort(np.linalg.eigvalsh(A.T @ A)), np.sort(s ** 2), rtol=1e-8)
    # The smallest pivot ratio falls 100-fold per decade of delta, the singular-value ratio 10-fold.
    r3, r4 = independence_tests(near_dependent_columns(3.0)), independence_tests(near_dependent_columns(4.0))
    assert abs(r3["ata_ratio"] / r4["ata_ratio"] / 100.0 - 1.0) < 0.01
    assert abs(r3["svd_ratio"] / r4["svd_ratio"] / 10.0 - 1.0) < 0.01


@app.function
def test_svd_sees_independence_where_the_normal_matrix_fails():
    t = independence_tests(near_dependent_columns(10.0))
    assert t["svd_count"] == 3 and t["ata_count"] < 3
    assert np.linalg.matrix_rank(near_dependent_columns(10.0)) == 3   # numpy agrees with our SVD count


@app.function
def test_lu_pivots_give_the_determinant():
    rng = np.random.default_rng(4)
    for n in (2, 3, 6):
        M = rng.normal(size=(n, n))
        assert abs(np.prod(lu_pivots(M)) - abs(np.linalg.det(M))) < 1e-10 * max(1.0, abs(np.linalg.det(M)))


@app.function
def test_jacobian_matches_finite_differences():
    rng = np.random.default_rng(8)
    for _ in range(20):
        q, h = rng.uniform(-math.pi, math.pi, 3), 1e-6
        fd = np.column_stack([(arm_points(q + h * e)[-1] - arm_points(q - h * e)[-1]) / (2 * h) for e in np.eye(3)])
        assert np.allclose(arm_jacobian(q), fd, atol=1e-8)


@app.function
def test_rank_drops_only_when_all_links_align():
    # A grid of 15-degree steps for q2 and q3: the rank is 1 exactly when both are 0 or 180 degrees.
    for q2 in range(-180, 181, 15):
        for q3 in range(-180, 181, 15):
            r = rank_and_null(arm_jacobian(np.radians([20.0, q2, q3])))[1]
            aligned = q2 % 180 == 0 and q3 % 180 == 0
            assert r == (1 if aligned else 2)


@app.function
def test_rank_plus_nullity_is_the_number_of_columns():
    for q in (np.radians([20, 40, -60]), np.radians([20, 0, 0]), np.radians([0, 180, 0])):
        s, r, N, _ = rank_and_null(arm_jacobian(q))
        assert r + N.shape[1] == 3
        assert np.allclose(arm_jacobian(q) @ N, 0.0, atol=1e-12)


@app.function
def test_null_motion_moves_the_hand_only_to_second_order():
    q = np.radians([20.0, 40.0, -60.0])
    n = rank_and_null(arm_jacobian(q))[2][:, 0]
    drift = [np.linalg.norm(arm_points(q + h * n)[-1] - arm_points(q)[-1]) for h in (1e-2, 5e-3)]
    assert abs(drift[0] / drift[1] - 4.0) < 0.05                        # halving the step quarters the drift


@app.function
def test_self_motion_postures_reach_the_target():
    p = np.array([1.2, 0.8])
    for phi in np.radians(np.arange(-180, 180, 7)):
        for elbow in (1.0, -1.0):
            q = self_motion_posture(p, phi, elbow)
            if q is not None:
                assert np.allclose(arm_points(q)[-1], p, atol=1e-12)


@app.function
def test_self_motion_tangent_is_the_null_vector():
    p, h = np.array([1.2, 0.8]), 1e-6
    for phi in np.radians([-60.0, 0.0, 60.0, 120.0]):                    # inside the reachable range -80 to 150 degrees
        q0 = self_motion_posture(p, phi)
        tangent = (self_motion_posture(p, phi + h) - self_motion_posture(p, phi - h)) / (2 * h)
        n = rank_and_null(arm_jacobian(q0))[2][:, 0]
        assert abs(abs(tangent @ n) / np.linalg.norm(tangent) - 1.0) < 1e-8


@app.function
def test_velocity_along_a_stretched_arm_is_out_of_reach():
    J = arm_jacobian(np.radians([20.0, 0.0, 0.0]))
    along = np.array([math.cos(math.radians(20.0)), math.sin(math.radians(20.0))])
    across = np.array([-along[1], along[0]])
    assert column_space_residual(J, along)[0] > 0.99                   # the least-squares residual is |v| = 1
    assert column_space_residual(J, across)[0] < 1e-12
    # rank [J v] against rank J: the existence test of ROB 101, section 7.8.
    assert np.linalg.matrix_rank(np.column_stack([J, along])) == 2 and np.linalg.matrix_rank(J) == 1


@app.cell(hide_code=True)
def _():
    import marimo as mo
    from wigglystuff import ObservablePlot, TangleLatex

    # Role palette of interactive_math/curriculum.json: one color for each role, in every notebook.
    STATE = {"light": "#246bce", "dark": "#75a7ff"}
    DATA = {"light": "#147a68", "dark": "#5ed5bd"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    return DATA, MODEL, ObservablePlot, STATE, TangleLatex, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Linear independence, rank and null space

    Are the columns of a matrix independent? For a robot arm, the columns of the Jacobian are the hand motions of its joints.
    When they stop being independent, the arm loses a direction of motion.
    When there are more columns than independent directions, the arm can move without moving its hand.

    | Where this idea lives in the repository | File |
    |---|---|
    | LU with row swaps: the tool of the ROB 101 independence test | [`02_lu_factorization.py`](02_lu_factorization.py) |
    | Eigenvectors and singular values of a 2 x 2 map | [`01_linear_maps.py`](../foundations/01_linear_maps.py) |
    | The two-link arm: Jacobian, manipulability, damped least squares | [`02_arm_kinematics.py`](../robotics/02_arm_kinematics.py) |
    | The normal equations square the condition number | [`07_least_squares.py`](../foundations/07_least_squares.py) |
    | Minimum-norm joint speeds for a redundant arm: the solutions of section 3 | [`05_minimum_norm_mpc.py`](05_minimum_norm_mpc.py) |

    | Source | Formulas in this notebook |
    |---|---|
    | ROB 101 textbook (Grizzle 2021), sections 7.5 and 7.6; ROB 101 Julia homework 5 | independence through $A^\top A$ and its LU factorization |
    | ROB 101 textbook, sections 7.8, 9.4, 10.4 and 10.5; ROB 101 Julia homework 7 | existence of solutions, null space, rank and nullity |
    | ROB 101 textbook, appendix A.4.3 | numerical linear independence with the SVD |
    | Golub and Van Loan, *Matrix Computations* (2013), section 5.4.1 | the numerical rank and its tolerance |
    | Siciliano, Sciavicco, Villani and Oriolo, *Robotics* (2009), section 3.5 | the null space of a redundant arm |

    The ROB 101 material is GPL-3.0 code and CC BY-NC 4.0 text. This notebook copies none of it: the examples and the code are our own.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Testing independence: through $A^\top A$ or through the SVD

    The columns of $A$ are independent when $A x = 0$ has only the solution $x = 0$.
    ROB 101 tests this with $A^\top A$: the columns are independent exactly when $A^\top A$ is invertible.
    LU of $A^\top A$ then has no zero on the diagonal of $U$. With exact numbers, a zero pivot appears exactly when the columns are dependent.
    On a computer, nothing is exactly zero, so each test needs a tolerance.
    Here $v_3 = v_1 + v_2 + \delta w$: drag $\delta$ toward 0, and the third column becomes nearly dependent.
    Source: ROB 101 textbook, sections 7.5.4 and 7.6, and appendix A.4.3.

    Drag the colored numbers sideways. Click a number to type a value.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, mo):
    independence = mo.ui.anywidget(
        TangleLatex(
            latex=r"v_3 = v_1 + v_2 + \delta\, w,\quad \delta = 10^{-\note{qq}{\tangle{q}}}",
            parameters={
                "q": {"value": 4.0, "min_value": 0.0, "max_value": 16.0, "step": 0.5, "digits": 1, "color": MODEL},
            },
            notes={"qq": "decades below an independent column"},
            theme="light",
        )
    )
    return (independence,)


@app.cell(hide_code=True)
def _(ObservablePlot, independence, mo):
    _q, _q0 = float(independence.values["q"]), float(independence.committed_values["q"])
    _floor = 1e-24
    _rows = []
    for _x in np.arange(0.0, 16.01, 0.5):
        _t = independence_tests(near_dependent_columns(_x))
        _rows += [{"q": float(_x), "r": max(_t["svd_ratio"], _floor), "s": "SVD of A: σmin / σmax"},
                  {"q": float(_x), "r": max(_t["ata_ratio"], _floor), "s": "LU of AᵀA: smallest / largest pivot"}]
    _t = independence_tests(near_dependent_columns(_q))
    _eps = float(np.finfo(float).eps)
    _plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            marginLeft: 55,
            x: { domain: [0, 16], label: "q, with δ = 10^−q" },
            y: { type: "log", domain: [1e-24, 3], grid: true, label: "smallest / largest (log scale)",
                 ticks: [1e-24, 1e-20, 1e-16, 1e-12, 1e-8, 1e-4, 1], tickFormat: (d) => "1e" + Math.round(Math.log10(d)) },
            color: { legend: true, domain: ["SVD of A: σmin / σmax", "LU of AᵀA: smallest / largest pivot"], range: ["#246bce", "#444444"] },
            marks: [
                Plot.ruleY([tol], { stroke: "#b45b1b", strokeDasharray: "4,4" }),
                Plot.ruleX([before], { stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(rows, { x: "q", y: "r", stroke: "s", strokeWidth: 2 }),
                Plot.dot(now, { x: "q", y: "r", fill: "#6f5cbd", r: 5 }),
            ],
        })
        """,
        variables={"rows": _rows, "tol": 5 * _eps, "before": _q0,
                   "now": [{"q": _q, "r": max(_t["svd_ratio"], _floor)}, {"q": _q, "r": max(_t["ata_ratio"], _floor)}]},
        width=560,
        height=320,
    )
    _say = {3: "independent", 2: "dependent"}
    mo.vstack(
        [
            independence,
            _plot,
            mo.md(
                rf"""
                Both ratios against $q$. Values below $10^{{-24}}$ sit on the bottom edge. The dashed orange line marks the tolerance, about $5 \times 2.2 \times 10^{{-16}}$.
                While you drag, a dashed gray line marks the $q$ from before the drag.
                At $\delta = 10^{{-{_q:.1f}}}$: the SVD ratio is ${_t["svd_ratio"]:.2g}$, so the SVD test counts {_t["svd_count"]} independent columns.
                The LU pivot ratio of $A^\top A$ is ${_t["ata_ratio"]:.2g}$, so that test counts {_t["ata_count"]}.
                The SVD test calls the columns {_say.get(_t["svd_count"], "dependent")}. The $A^\top A$ test calls them {_say.get(_t["ata_count"], "dependent")}.
                """
            ),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(independence, mo):
    _q = float(independence.values["q"])
    _t = independence_tests(near_dependent_columns(_q))
    if _t["svd_count"] != _t["ata_count"]:
        _verdict = (f"Here the two tests disagree. The third column is $10^{{-{_q:.1f}}}$ away from dependent. "
                    "The SVD resolves that, but $A^\\top A$ squares it below the rounding unit.")
    elif _t["svd_count"] == 3:
        _verdict = "Here both tests see three independent columns."
    else:
        _verdict = "Here both tests see only two independent columns: $\\delta$ is below the rounding unit, so the computer cannot tell."
    mo.md(rf"""
    **Analogy.** Measuring a hair with a ruler. The SVD measures the hair. $A^\top A$ measures the area of a square of hair width, and that area is far smaller than the ruler marks.

    **Do.** Predict first, then drag to check:

    1. One decade of $\delta$: by how many decades does each ratio fall? Read the slopes.
    2. At which $q$ does the $A^\top A$ test first call the columns dependent?
    3. At which $q$ does the SVD test give up?

    **Observe.** {_verdict}
    $A^\top A$ has the eigenvalues $\sigma_i^2$, so its ratio is the square of the SVD ratio.
    With exact numbers the ROB 101 test is right. In floating point it loses half of the digits.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Rank and nullity of an arm Jacobian

    A planar arm with three links moves its hand in the plane: $\dot p = J \dot q$, with a $2 \times 3$ Jacobian $J$.
    Column $j$ of $J$ is the hand velocity that joint $j$ makes alone.
    The rank of $J$ is the number of independent hand directions. The nullity is the dimension of the null space: joint motions that leave the hand still.
    The rank-nullity theorem says rank + nullity = 3, the number of columns.
    A hand velocity $v$ is possible only if it lies in the column space of $J$: rank $[J\ v]$ = rank $J$.
    Source: ROB 101 textbook, sections 7.8, 10.4 and 10.5; Siciliano et al. (2009), section 3.5.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, STATE, TangleLatex, mo):
    jacobian = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"q &= (20^\circ,\ \note{q2}{\tangle{q2}}^\circ,\ \note{q3}{\tangle{q3}}^\circ) \\"
                r"v &= (\cos\psi, \sin\psi),\quad \psi = \note{psi}{\tangle{psi}}^\circ"
                r"\end{aligned}"
            ),
            parameters={
                "q2": {"value": 40, "min_value": -180, "max_value": 180, "step": 1, "digits": 0, "color": STATE},
                "q3": {"value": -60, "min_value": -180, "max_value": 180, "step": 1, "digits": 0, "color": STATE},
                "psi": {"value": 20, "min_value": 0, "max_value": 180, "step": 1, "digits": 0, "color": DATA},
            },
            notes={
                "q2": "elbow 1 angle",
                "q3": "elbow 2 angle",
                "psi": "wanted hand direction",
            },
            theme="light",
        )
    )
    return (jacobian,)


@app.cell(hide_code=True)
def _(ObservablePlot, jacobian, mo):
    _v, _v0 = jacobian.values, jacobian.committed_values
    _q = np.radians([20.0, _v["q2"], _v["q3"]])
    _J = arm_jacobian(_q)
    _s, _rank, _N, _U = rank_and_null(_J)
    _pts = arm_points(_q)
    _hand = _pts[-1]
    _ghosts = []
    for _k in range(_N.shape[1]):
        for _sign in (-1.0, 1.0):
            _g = arm_points(_q + _sign * 0.35 * _N[:, _k])
            _ghosts += [{"x": float(_x), "y": float(_y), "id": f"{_k}{_sign}"} for _x, _y in _g]
    _t = np.linspace(0.0, 2.0 * math.pi, 121)
    _scale = 0.3                                         # the ellipse of hand speeds for |dq| = 1, shown at 30 %
    _ell = [{"x": float(_hand[0] + _scale * (_s[0] * math.cos(_a) * _U[0, 0] + _s[1] * math.sin(_a) * _U[0, 1])),
             "y": float(_hand[1] + _scale * (_s[0] * math.cos(_a) * _U[1, 0] + _s[1] * math.sin(_a) * _U[1, 1]))} for _a in _t]
    _want = np.array([math.cos(math.radians(_v["psi"])), math.sin(math.radians(_v["psi"]))])
    _res, _dq = column_space_residual(_J, _want)
    _got = _J @ _dq
    _before = arm_points(np.radians([20.0, _v0["q2"], _v0["q3"]]))
    _plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: [-2.6, 2.6], label: "x (m)" },
            y: { domain: [-1.6, 2.8], grid: true, label: "y (m)" },
            marks: [
                Plot.line(before, { x: "x", y: "y", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(ghosts, { x: "x", y: "y", z: "id", stroke: "#6f5cbd", strokeOpacity: 0.6, strokeDasharray: "5,3" }),
                Plot.line(ell, { x: "x", y: "y", stroke: "#444444", strokeWidth: 1 }),
                Plot.line(arm, { x: "x", y: "y", stroke: "#246bce", strokeWidth: 4 }),
                Plot.dot(arm, { x: "x", y: "y", fill: "#246bce", r: 4 }),
                Plot.arrow(want, { x1: "x1", y1: "y1", x2: "x2", y2: "y2", stroke: "#147a68", strokeWidth: 2 }),
                Plot.arrow(got, { x1: "x1", y1: "y1", x2: "x2", y2: "y2", stroke: "#222222", strokeWidth: 1.5, strokeDasharray: "4,3" }),
            ],
        })
        """,
        variables={
            "arm": [{"x": float(_x), "y": float(_y)} for _x, _y in _pts],
            "ghosts": _ghosts,
            "ell": _ell,
            "before": [{"x": float(_x), "y": float(_y)} for _x, _y in _before],
            "want": [{"x1": float(_hand[0]), "y1": float(_hand[1]), "x2": float(_hand[0] + 0.5 * _want[0]), "y2": float(_hand[1] + 0.5 * _want[1])}],
            "got": [{"x1": float(_hand[0]), "y1": float(_hand[1]), "x2": float(_hand[0] + 0.5 * _got[0]), "y2": float(_hand[1] + 0.5 * _got[1])}],
        },
        width=480,
        height=410,
    )
    _nullity = 3 - _rank
    _basis = "; ".join("(" + ", ".join(f"{_c:.2f}" for _c in _N[:, _k]) + ")" for _k in range(_N.shape[1]))
    mo.vstack(
        [
            jacobian,
            _plot,
            mo.md(
                rf"""
                Blue: the arm. Dashed purple: the arm moved by $\pm 0.35$ rad along each null-space vector. The hand stays almost still.
                Gray: the hand speeds of all joint speeds with $\lVert \dot q \rVert = 1$, at 30 % size. Green: the wanted direction $v$.
                Dashed black: the best hand velocity that the joints can make, from least squares.
                While you drag, a dashed gray arm shows the posture from before the drag.
                The singular values of $J$ are $\sigma_1 = {_s[0]:.3f}$ and $\sigma_2 = {_s[1]:.3g}$.
                So rank $J$ = {_rank} and nullity = {_nullity}. The null-space basis: {_basis}.
                """
            ),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(jacobian, mo):
    _v = jacobian.values
    _q = np.radians([20.0, _v["q2"], _v["q3"]])
    _J = arm_jacobian(_q)
    _rank = rank_and_null(_J)[1]
    _want = np.array([math.cos(math.radians(_v["psi"])), math.sin(math.radians(_v["psi"]))])
    _res = column_space_residual(_J, _want)[0]
    if _rank == 2:
        _obs = (f"Rank 2: the gray ellipse is a true ellipse, so every hand direction is possible. "
                f"The least-squares residual for $v$ is ${_res:.1e}$.")
    else:
        _obs = (f"Rank 1: all links lie on one line, and the gray ellipse collapses to a segment. "
                f"Only hand motion across the arm is possible. For $v$ the residual is {_res:.3f}: "
                "rank $[J\\ v]$ = 2 > rank $J$, unless $v$ points across the arm.")
    mo.md(rf"""
    **Analogy.** A fishing rod held straight out. Each joint can swing it sideways, but no joint can push the tip outward along the rod.

    **Do.** Predict first, then drag to check:

    1. Set $q_2 = 0$ and $q_3 = 0$. What happens to the gray ellipse, the rank and the nullity?
    2. In that posture, drag $\psi$. For which direction is the residual zero?
    3. Set $q_2 = 180$ and $q_3 = 0$: the arm folds back. Is that posture singular too?

    **Observe.** {_obs}
    Rank + nullity stays 3 in every posture. When the rank drops, the null space gains the lost dimension.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Self-motion: the null space as a family of postures

    The arm has three joints but its hand has only two coordinates, so nullity is at least 1.
    The postures that put the hand at one point $p$ form a curve in joint space. Its tangent is the null-space vector.
    Name each posture by the angle $\varphi = q_1 + q_2 + q_3$ of the last link.
    Then the wrist must sit at $w = p - l_3 (\cos\varphi, \sin\varphi)$, and the first two links reach $w$ by the law of cosines.
    Source: Siciliano et al. (2009), section 3.5; ROB 101 textbook, section 10.4, for the null space.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, STATE, TangleLatex, mo):
    selfmotion = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"p &= (\note{px}{\tangle{px}},\ \note{py}{\tangle{py}}) \\"
                r"\varphi &= q_1 + q_2 + q_3 = \note{phi}{\tangle{phi}}^\circ"
                r"\end{aligned}"
            ),
            parameters={
                "px": {"value": 1.2, "min_value": -2.0, "max_value": 2.0, "step": 0.05, "digits": 2, "color": DATA},
                "py": {"value": 0.8, "min_value": -2.0, "max_value": 2.0, "step": 0.05, "digits": 2, "color": DATA},
                "phi": {"value": -30, "min_value": -180, "max_value": 180, "step": 1, "digits": 0, "color": STATE},
            },
            notes={
                "px": "hand target x (m)",
                "py": "hand target y (m)",
                "phi": "angle of the last link",
            },
            theme="light",
        )
    )
    return (selfmotion,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, selfmotion):
    _v, _v0 = selfmotion.values, selfmotion.committed_values
    _p = np.array([_v["px"], _v["py"]])
    _family, _angles = [], []
    for _deg in range(-180, 180, 4):
        _qq = self_motion_posture(_p, math.radians(_deg))
        if _qq is not None:
            if _deg % 20 == 0:
                _family += [{"x": float(_x), "y": float(_y), "id": _deg} for _x, _y in arm_points(_qq)]
            _angles += [{"phi": _deg, "a": wrap_deg(math.degrees(_qq[_j])), "j": f"q{_j + 1}"} for _j in range(3)]
    _q = self_motion_posture(_p, math.radians(_v["phi"]))
    _q0 = self_motion_posture(np.array([_v0["px"], _v0["py"]]), math.radians(_v0["phi"]))
    _arm = [] if _q is None else [{"x": float(_x), "y": float(_y)} for _x, _y in arm_points(_q)]
    _before = [] if _q0 is None else [{"x": float(_x), "y": float(_y)} for _x, _y in arm_points(_q0)]
    _arm_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: [-2.6, 2.6], label: "x (m)" },
            y: { domain: [-2.6, 2.6], grid: true, label: "y (m)" },
            marks: [
                Plot.line(family, { x: "x", y: "y", z: "id", stroke: "#bbbbbb" }),
                Plot.line(before, { x: "x", y: "y", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(arm, { x: "x", y: "y", stroke: "#246bce", strokeWidth: 4 }),
                Plot.dot(arm, { x: "x", y: "y", fill: "#246bce", r: 4 }),
                Plot.dot(target, { x: "x", y: "y", symbol: "times", stroke: "#147a68", r: 8, strokeWidth: 2.5 }),
            ],
        })
        """,
        variables={"family": _family, "arm": _arm, "before": _before, "target": [{"x": float(_p[0]), "y": float(_p[1])}]},
        width=380,
        height=380,
    )
    _angle_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: [-180, 180], label: "φ: angle of the last link (degrees)" },
            y: { domain: [-180, 180], grid: true, label: "joint angle (degrees)" },
            color: { legend: true, domain: ["q1", "q2", "q3"], range: ["#246bce", "#6f5cbd", "#147a68"] },
            marks: [
                Plot.ruleX([now], { stroke: "#246bce" }),
                Plot.dot(angles, { x: "phi", y: "a", fill: "j", r: 2 }),
            ],
        })
        """,
        variables={"angles": _angles, "now": float(_v["phi"])},
        width=360,
        height=380,
    )
    if _q is None:
        _text = (f"At $\\varphi = {_v['phi']:.0f}°$ the wrist lies out of reach of the first two links: no posture exists. "
                 "Drag $\\varphi$ into a range where the right plot has dots.")
    else:
        _h = 1e-6
        _tangent = (self_motion_posture(_p, math.radians(_v["phi"]) + _h) - self_motion_posture(_p, math.radians(_v["phi"]) - _h)) / (2 * _h)
        _n = rank_and_null(arm_jacobian(_q))[2][:, 0]
        _cos = abs(float(_tangent @ _n)) / float(np.linalg.norm(_tangent))
        _err = float(np.linalg.norm(arm_points(_q)[-1] - _p))
        _text = (f"The posture $q = ({math.degrees(_q[0]):.1f}°, {math.degrees(_q[1]):.1f}°, {math.degrees(_q[2]):.1f}°)$ puts the hand "
                 f"${_err:.1e}$ m from $p$. The tangent of the curve and the null-space vector of $J$ have $|\\cos| = {_cos:.9f}$.")
    mo.vstack(
        [
            selfmotion,
            mo.hstack([_arm_plot, _angle_plot], justify="start", gap=1),
            mo.md(
                rf"""
                Left: gray postures every 20° of $\varphi$, all with the hand on the green cross. Blue: the posture at your $\varphi$.
                While you drag, a dashed gray arm shows the posture from before the drag.
                Right: the three joint angles of every posture, against $\varphi$, with the elbow pointing to the left ($q_2 > 0$).
                {_text}
                """
            ),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo, selfmotion):
    _v = selfmotion.values
    _p = np.array([_v["px"], _v["py"]])
    _reach = [_d for _d in range(-180, 180) if self_motion_posture(_p, math.radians(_d)) is not None]
    _share = len(_reach) / 360.0
    mo.md(rf"""
    **Analogy.** Hold a door handle and keep your hand on it. Your elbow and shoulder can still move: that freedom is the null space of your arm.

    **Do.** Predict first, then drag to check:

    1. Drag $\varphi$ through its range. Does the hand ever leave the green cross?
    2. Move the target $p$ close to the base. What happens to the range of reachable $\varphi$?
    3. Move $p$ to the edge of reach, $|p| = 2.4$ m. How many postures remain?

    **Observe.** For this target, {100 * _share:.0f} % of all angles $\varphi$ give a posture.
    The joint angles change smoothly with $\varphi$: one degree of freedom, as nullity = 1 predicts.
    A controller can use this freedom, for example to move an elbow away from an obstacle. The next notebooks use it.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: why A^T A squares the ratio": mo.md(r"""
            $A^\top A x = 0$ gives $x^\top A^\top A x = \lVert A x \rVert^2 = 0$, so $A x = 0$. The converse is clear.
            So $A^\top A$ is invertible exactly when the columns of $A$ are independent (ROB 101, section 7.5.4).

            With the SVD $A = U \Sigma V^\top$: $A^\top A = V \Sigma^2 V^\top$. Its eigenvalues are $\sigma_i^2$.
            So the ratio smallest over largest of $A^\top A$ is the square of the ratio of $A$.
            Rounding perturbs $A^\top A$ by about $2.2 \times 10^{-16}$ times its size. Rounding erases a ratio below that.
            The SVD works on $A$ itself and loses the ratio only near $10^{-16}$.

            Tests: `test_both_tests_agree_on_clear_cases`, `test_normal_matrix_squares_the_singular_values`,
            `test_svd_sees_independence_where_the_normal_matrix_fails`, `test_lu_pivots_give_the_determinant`.
            Source: ROB 101 textbook, sections 7.5 and 7.6, appendix A.4.3; Golub and Van Loan (2013), section 5.4.1.
            """),
            "Derivation: the arm Jacobian and its rank": mo.md(r"""
            The hand is $p = \sum_k l_k (\cos\theta_k, \sin\theta_k)$ with $\theta_k = q_1 + \dots + q_k$.
            Joint $j$ turns every link from $j$ on, so column $j$ of $J$ is $r_j$ turned by $90^\circ$. Here $r_j$ points from joint $j$ to the hand.

            Two columns are parallel when their $r_j$ are parallel. All three are parallel when all links lie on one line.
            That needs $\sin q_2 = 0$ and $\sin q_3 = 0$: each of $q_2, q_3$ is $0^\circ$ or $180^\circ$.
            There the rank is 1. Elsewhere at least two columns are independent, so the rank is 2.

            A null-space vector $n$ has $J n = 0$. So $p(q + h n) = p(q) + O(h^2)$: halving $h$ quarters the drift.
            $v$ lies in the column space of $J$ exactly when rank $[J\ v]$ = rank $J$ (ROB 101, section 7.8).

            Tests: `test_jacobian_matches_finite_differences`, `test_rank_drops_only_when_all_links_align`,
            `test_rank_plus_nullity_is_the_number_of_columns`, `test_null_motion_moves_the_hand_only_to_second_order`,
            `test_velocity_along_a_stretched_arm_is_out_of_reach`.
            Source: ROB 101 textbook, sections 10.4 and 10.5; Siciliano et al. (2009), section 3.5.
            """),
            "Derivation: the self-motion curve": mo.md(r"""
            Fix the angle $\varphi$ of the last link. Then the wrist is at $w = p - l_3 (\cos\varphi, \sin\varphi)$.
            The law of cosines gives $\cos q_2 = (\lVert w \rVert^2 - l_1^2 - l_2^2) / (2 l_1 l_2)$, and $q_1$ follows from the angle of $w$.
            Then $q_3 = \varphi - q_1 - q_2$. A posture exists when $|\cos q_2| \le 1$.

            Along the curve $q(\varphi)$ the hand stays at $p$, so $J\, dq/d\varphi = 0$.
            With nullity 1, $dq/d\varphi$ must be a multiple of the null-space vector.

            Tests: `test_self_motion_postures_reach_the_target`, `test_self_motion_tangent_is_the_null_vector`.
            Source: Siciliano et al. (2009), sections 2.12 and 3.5.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _J = arm_jacobian(np.radians([20.0, 0.0, 0.0]))
    _s = np.linalg.svd(_J, compute_uv=False)
    mo.vstack(
        [
            mo.md(r"""
            ## 4. Teach back

            **Teach back.** A planar arm with three links holds all links on one line. What are the rank and the nullity of its Jacobian?
            Which hand velocities can it make, and what do the null-space joint motions do?
            Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(rf"""
            Rank 1 and nullity 2. The singular values are {_s[0]:.2f} and {_s[1]:.1e}.
            Every column of $J$ is perpendicular to the line of the links. So the hand can only move across the arm.
            A velocity along the arm is not in the column space, so no joint speed makes it.
            The two null-space directions move the joints without moving the hand, to first order.
            """)}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread section 2 and the derivation of the arm Jacobian.
            Then read ROB 101 textbook, sections 10.4 and 10.5, and Siciliano et al. (2009), section 3.5.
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
