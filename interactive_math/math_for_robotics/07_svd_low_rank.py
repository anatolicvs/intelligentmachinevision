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
def wall_frame(tilt_deg):
    """Unit normal n and in-plane axes (e1, e2) of a patch tilted by tilt_deg about the y axis.

    tilt 0: a floor (normal along z). tilt 90: a wall (normal along x).
    """
    a = math.radians(tilt_deg)
    n = np.array([math.sin(a), 0.0, math.cos(a)])
    e1 = np.array([math.cos(a), 0.0, -math.sin(a)])
    return n, e1, np.array([0.0, 1.0, 0.0])


@app.function
def lidar_patch(tilt_deg, sigma, n_pts=150, seed=0):
    """Seeded lidar points on a 1 m x 1 m patch around (2, 0, 1) m, with noise of std sigma along the normal."""
    rng = np.random.default_rng(seed)
    n, e1, e2 = wall_frame(tilt_deg)
    uv = rng.uniform(-0.5, 0.5, size=(n_pts, 2))
    return np.array([2.0, 0.0, 1.0]) + uv[:, :1] * e1 + uv[:, 1:] * e2 + sigma * rng.normal(size=(n_pts, 1)) * n


@app.function
def tls_plane(P):
    """Total least squares: centroid c and unit normal v3 from the SVD of the centered points. Also the singular values."""
    c = P.mean(axis=0)
    _, s, Vt = np.linalg.svd(P - c, full_matrices=False)
    return c, Vt[2], s


@app.function
def ols_plane(P):
    """Ordinary least squares z = a x + b y + d (vertical errors only). Returns the unit normal (-a, -b, 1)/norm."""
    A = np.column_stack([P[:, 0], P[:, 1], np.ones(len(P))])
    a, b, _ = np.linalg.lstsq(A, P[:, 2], rcond=None)[0]
    v = np.array([-a, -b, 1.0])
    return v / np.linalg.norm(v)


@app.function
def angle_deg(u, v):
    """Angle between two lines with directions u and v, in degrees (the sign of a normal does not matter)."""
    c = abs(float(u @ v)) / (np.linalg.norm(u) * np.linalg.norm(v))
    return math.degrees(math.acos(min(1.0, c)))


@app.function
def normal_errors(tilts, sigma, seeds=range(5)):
    """Median normal error (deg) of the TLS and the OLS plane over seeded patches, for each tilt."""
    out = {"TLS (SVD)": [], "OLS (z on x, y)": []}
    for t in tilts:
        n = wall_frame(t)[0]
        rows = [[angle_deg(tls_plane(P)[1], n), angle_deg(ols_plane(P), n)]
                for P in (lidar_patch(t, sigma, seed=s) for s in seeds)]
        med = np.median(rows, axis=0)
        out["TLS (SVD)"].append(float(med[0]))
        out["OLS (z on x, y)"].append(float(med[1]))
    return out


@app.function
def imu_matrix(s3, seed=0):
    """A 3 x 3 calibration matrix U diag(1, 0.6, s3) V^T with seeded random orthogonal U and V."""
    rng = np.random.default_rng(seed)
    U = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    V = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    return (U * np.array([1.0, 0.6, s3])) @ V.T


@app.function
def unit_perturbations(k, seed=1):
    """k seeded random 3 x 3 directions E with ||E||_2 = 1."""
    E = np.random.default_rng(seed).normal(size=(k, 3, 3))
    return E / np.linalg.norm(E, ord=2, axis=(1, 2))[:, None, None]


@app.function
def worst_perturbation(A, t):
    """The perturbation -t u3 v3^T: norm t, aimed at the smallest singular direction of A."""
    U, _, Vt = np.linalg.svd(A)
    return -t * np.outer(U[:, 2], Vt[2])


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
        ("Write the SVD of A as a sum, and say what the best rank-k approximation is.",
         "A = $\\sum_{i}$ $\\sigma_{i}$ $u_{i}$ $v_{i}^{\\top}$. Keep the k largest terms: $A_{k}$. No rank-k matrix is closer, in the 2-norm "
         "(error $\\sigma_{k+1}$) or in the Frobenius norm (error sqrt(sum_(i>k) $\\sigma_{i}^{2}$))."),
        ("How does the SVD fit a plane to lidar points?",
         "Center the points at their mean and take the SVD. The last right singular vector v3 is the normal. "
         "The sum of squared distances to that plane is $\\sigma_{3}^{2}$, the smallest possible."),
        ("Why does z = a x + b y + d fail for a wall?",
         "It measures errors along z only. For a vertical plane z does not depend on x, so the fit is ill-posed. "
         "Total least squares measures distances along the normal and has no preferred axis."),
        ("What is the distance from an invertible A to the nearest singular matrix?",
         "$\\sigma_{\\mathrm{min}}$(A), in the 2-norm. The perturbation E = -$\\sigma_{\\mathrm{min}}$ $u_{\\mathrm{min}}$ $v_{\\mathrm{min}}^{\\top}$ reaches it."),
        ("Why can no perturbation with ||E|| < $\\sigma_{r}$ lower the rank of A below r?",
         "Weyl: each singular value moves by at most ||E||. So $\\sigma_{r}$(A + E) >= $\\sigma_{r}$ - ||E|| > 0."),
        ("What is the numerical rank of a matrix?",
         "The number of singular values above a threshold delta set by the noise or the rounding level. "
         "A voxel of lidar points is a plane when one singular value is below that threshold."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Every matrix has an SVD",
         r"Every real matrix is $A = U \Sigma V^\top = \sum_i \sigma_i u_i v_i^\top$ with orthonormal $U$, $V$ and $\sigma_1 \ge \sigma_2 \ge \dots \ge 0$."),
        ("T2", "Orthogonal maps keep lengths",
         r"Every orthogonal matrix $V$ keeps lengths: $\lVert V^\top w\rVert = \lVert w\rVert$ for every vector $w$."),
        ("T3", "Triangle inequality",
         r"For all vectors $a$ and $b$: $\lVert a + b\rVert \ge \lVert a\rVert - \lVert b\rVert$."),
        ("T4", "Plane distance is a dot product",
         r"The distance from a point $x$ to the plane through 0 with unit normal $n$ is $\lvert n^\top x\rvert$."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("S", "Squared distances weigh σ² by w²", ["T1", "T2", "T4"]),
        ("N", "Normal v3 with cost σ3 squared", ["S"]),
        ("A", "Aimed error σ3 drops the rank", ["T1"]),
        ("W", "Weyl: smaller errors keep rank", ["T3"]),
        ("G", "Smallest singular value: fit and margin", ["N", "A", "W"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "A maps the unit circle to an ellipse with the half-axes 3 and 0.5. What are the singular values of A?",
         "3 and 0.5", ["9 and 0.25", "6 and 1"],
         r"The singular values are the half-axes of the image of the unit circle. "
         r"The answer 9 and 0.25 gives the eigenvalues of $A^\top A$, the squares. The answer 6 and 1 uses the full axes. "
         "If this was new, read [Matrices as maps](../foundations/01_linear_maps.py), section 3."),
        ("footing", "Ordinary least squares fits y = a x + b. Along which direction does it measure the errors?",
         "Along y only", ["Along the normal of the line", "Along x only"],
         "Ordinary least squares compares each reading y with the line at the same x. So its errors are vertical. "
         "If this was new, read [Least squares](../foundations/07_least_squares.py), section 1."),
        ("footing", "A 3 × 3 matrix has the singular values 2, 1 and 0. What is its rank?",
         "2", ["3", "1"],
         "The rank is the number of nonzero singular values. The answer 3 counts the size of the matrix. "
         "If this was new, read [Rank and null space](../linear_algebra/03_rank_null_space.py), section 1."),
        (1, "You tilt the patch from a floor to a wall at a fixed noise. What happens to the normal error of the SVD plane?",
         "It stays the same", ["It grows towards the wall", "It shrinks towards the wall"],
         r"The SVD has no preferred axis. With the same seeds the error is 0.430° at 0°, 45° and 89.5°. "
         "The answer 'grows' describes the OLS plane, which reaches 20.8° at 89.5°."),
        (1, "Which plane has the smaller sum of squared distances to the centered points?",
         "The SVD plane, at every tilt",
         ["The OLS plane, at every tilt", "The OLS plane on a floor, the SVD plane on a wall"],
         r"$\sigma_3^2$ is the minimum of $\lVert Xn\rVert^2$ over all unit normals (first proof). No plane goes below it. "
         r"On a floor the two planes almost agree: 0.056770 against 0.056770 m², with OLS a hair above."),
        (2, "σ3(A) = 0.2. What is the smallest model error ‖E‖₂ that can make A + E singular?",
         "0.2", ["0.04", "0.6", "1"],
         r"The aimed error $-\sigma_3 u_3 v_3^\top$ has the norm 0.2 and removes one axis. "
         r"Weyl's bound keeps every smaller error away from singular. The answer 0.04 squares $\sigma_3$."),
        (2, "σ3 = 0.2 and ‖E‖₂ = 0.15. You try 40 random directions of E. How low does σmin(A + E) get?",
         "Not below 0.05", ["Down to 0", "Not below 0.2"],
         r"Weyl: $\sigma_{\min}(A + E) \ge 0.2 - 0.15 = 0.05$. Here the random errors stay at 0.082 or above. "
         "The answer 'Not below 0.2' assumes that an error cannot lower a singular value at all."),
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
def test_svd_is_a_sum_of_rank_one_pieces():
    rng = np.random.default_rng(2)
    A = rng.normal(size=(6, 4))
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    assert np.allclose(sum(s[i] * np.outer(U[:, i], Vt[i]) for i in range(4)), A, atol=1e-12)
    assert np.allclose(U.T @ U, np.eye(4), atol=1e-12) and np.allclose(Vt @ Vt.T, np.eye(4), atol=1e-12)


@app.function
def test_tls_normal_minimizes_the_squared_distances():
    # Brute force over 40,000 normals on the half sphere: none beats v3, and v3 gives sigma_3^2.
    P = lidar_patch(35.0, 0.02, seed=3)
    c, v3, s = tls_plane(P)
    X = P - c
    th, ph = np.meshgrid(np.linspace(0.0, math.pi / 2, 200), np.linspace(0.0, 2 * math.pi, 200), indexing="ij")
    N = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], axis=-1).reshape(-1, 3)
    cost = np.sum((X @ N.T) ** 2, axis=0)
    assert abs(np.sum((X @ v3) ** 2) - s[2] ** 2) < 1e-12
    assert np.min(cost) >= s[2] ** 2 - 1e-12


@app.function
def test_eckart_young_beats_random_low_rank_fits():
    rng = np.random.default_rng(4)
    A = rng.normal(size=(8, 5))
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    A2 = (U[:, :2] * s[:2]) @ Vt[:2]
    assert abs(np.linalg.norm(A - A2, 2) - s[2]) < 1e-12
    assert abs(np.linalg.norm(A - A2, "fro") ** 2 - np.sum(s[2:] ** 2)) < 1e-10
    for _ in range(200):
        Qs = np.linalg.qr(rng.normal(size=(8, 2)))[0]          # a random 2-D column space
        B = Qs @ (Qs.T @ A)                                   # the best fit inside that space
        assert np.linalg.norm(A - B, "fro") >= np.linalg.norm(A - A2, "fro") - 1e-12


@app.function
def test_ols_fails_for_a_vertical_wall_and_tls_does_not():
    err = normal_errors([0.0, 89.5], 0.02)
    assert err["TLS (SVD)"][0] < 2.0 and err["OLS (z on x, y)"][0] < 2.0
    assert err["TLS (SVD)"][1] < 2.0 and err["OLS (z on x, y)"][1] > 20.0


@app.function
def test_the_worst_perturbation_makes_a_singular():
    A = imu_matrix(0.2)
    E = worst_perturbation(A, 0.2)
    assert abs(np.linalg.norm(E, 2) - 0.2) < 1e-12
    assert np.linalg.matrix_rank(A + E) == 2


@app.function
def test_smaller_perturbations_keep_full_rank():
    # Weyl: sigma_min(A + E) >= sigma_min(A) - ||E||. 2,000 seeded random directions at 90 % of sigma_min.
    A = imu_matrix(0.2)
    for E in unit_perturbations(2000, seed=5):
        smin = np.linalg.svd(A + 0.18 * E, compute_uv=False)[-1]
        assert smin >= 0.2 - 0.18 - 1e-12


@app.function
def test_singular_values_move_at_most_by_the_norm_of_e():
    A = imu_matrix(0.3)
    s = np.linalg.svd(A, compute_uv=False)
    for E in unit_perturbations(500, seed=6):
        assert np.all(np.abs(np.linalg.svd(A + 0.25 * E, compute_uv=False) - s) <= 0.25 + 1e-12)


@app.function
def test_quiz_answers():
    # Footing: half-axes are singular values; OLS minimizes vertical errors; rank = count of nonzero singular values.
    R = np.array([[math.cos(0.4), -math.sin(0.4)], [math.sin(0.4), math.cos(0.4)]])
    assert np.allclose(np.linalg.svd(R @ np.diag([3.0, 0.5]) @ R.T, compute_uv=False), [3.0, 0.5], atol=1e-12)
    P = lidar_patch(45.0, 0.02)
    c, v3, _ = tls_plane(P)
    A = np.column_stack([P[:, 0], P[:, 1], np.ones(len(P))])
    ols_vertical = np.sum((A @ np.linalg.lstsq(A, P[:, 2], rcond=None)[0] - P[:, 2]) ** 2)
    tls_vertical = np.sum(((P - c) @ v3 / v3[2]) ** 2)               # vertical gaps to the TLS plane
    assert ols_vertical <= tls_vertical
    assert np.linalg.matrix_rank(np.diag([2.0, 1.0, 0.0])) == 2
    # Section 1: the TLS error is 0.430 deg at every tilt; OLS reaches 20.8 deg at 89.5 deg; no plane beats sigma_3^2.
    err = normal_errors([0.0, 45.0, 89.5], 0.02)
    assert all(abs(e - 0.430) < 5e-4 for e in err["TLS (SVD)"]) and abs(err["OLS (z on x, y)"][2] - 20.8) < 0.05
    for tilt in (0.0, 45.0, 89.5):
        P = lidar_patch(tilt, 0.02)
        c, v3, _ = tls_plane(P)
        X = P - c
        assert np.sum((X @ ols_plane(P)) ** 2) >= np.sum((X @ v3) ** 2)
    P = lidar_patch(0.0, 0.02)
    c, v3, _ = tls_plane(P)
    assert abs(np.sum(((P - c) @ v3) ** 2) - 0.056770) < 1e-6 and abs(np.sum(((P - c) @ ols_plane(P)) ** 2) - 0.056770) < 1e-6
    # Section 2: the aimed error of norm 0.2 makes A singular; 40 random errors of norm 0.15 keep sigma_min >= 0.082.
    A = imu_matrix(0.2)
    assert np.linalg.matrix_rank(A + worst_perturbation(A, 0.2)) == 2
    low = min(np.linalg.svd(A + 0.15 * E, compute_uv=False)[-1] for E in unit_perturbations(40))
    assert low >= 0.082 and abs(low - 0.0826) < 5e-5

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
    UNCERTAINTY = {"light": "#b45b1b", "dark": "#ffad66"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    return MODEL, ObservablePlot, STATE, TangleLatex, UNCERTAINTY, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # The SVD: best low-rank fits and the distance to a singular matrix

    A lidar odometry pipeline cuts its map into voxels and asks of each one: is this a plane? If yes, what is its normal?
    The singular value decomposition (SVD) answers both. The same tool tells how far a calibration matrix is from losing an axis.

    | Where this idea lives in the repository | File |
    |---|---|
    | Plane voxels of a lidar map, by eigenvalues of the point scatter | [`fundamentals/lidar_inertial_odometry/voxel_map.py`](../../fundamentals/lidar_inertial_odometry/voxel_map.py) |
    | A plane through 3D points with the SVD | [`integrations/drone_mujoco/splat/align.py`](../../integrations/drone_mujoco/splat/align.py) |
    | Singular values of an arm Jacobian as the axes of the velocity ellipse | [`robotics/02_arm_kinematics.py`](../robotics/02_arm_kinematics.py) |
    | Rank and null space through the SVD | [`linear_algebra/03_rank_null_space.py`](../linear_algebra/03_rank_null_space.py) |

    Notation: every real $n \times m$ matrix factors as $A = U \Sigma V^\top = \sum_i \sigma_i\,u_i v_i^\top$.
    $U$ and $V$ are orthogonal, and $\sigma_1 \ge \sigma_2 \ge \dots \ge 0$ are the singular values. $\|A\|_2 = \sigma_1$.

    Source: ROB 501, Mathematics for Robotics, University of Michigan ([course repository](https://github.com/michiganrobotics/rob501)).
    The textbook by J. Grizzle (2022) states the SVD as Theorem 4.7 (page 72).
    Remark 4.11 (page 74) writes it as a sum of rank-one terms.
    The numerical-rank facts and the distance to the nearest singular matrix are on pages 76 and 77. Lecture 20 of the 2018 notes covers the same material.
    The best low-rank approximation in the Frobenius norm is due to Eckart and Young (Psychometrika 1, 1936).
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
    ## 1. A plane is the best rank-2 fit of the centered points

    Is this voxel a plane, and what is its normal? We want the plane with the smallest squared distances to the points.
    Stack the lidar points, minus their mean, as the rows of $X \in \mathbb{R}^{N \times 3}$.
    A distance to a plane is a dot product with its unit normal $n$ (T4). So the squared distances are $\|X n\|^2$.
    Write $X = U\Sigma V^\top$ (T1). With the unit vector $w = V^\top n$ (T2), $\|Xn\|^2 = \sum_i \sigma_i^2 w_i^2$.
    The smallest value over all unit $n$ is $\sigma_3^2$, at $n = v_3$, the last right singular vector.
    Projecting the points on that plane gives $X_2 = \sigma_1 u_1 v_1^\top + \sigma_2 u_2 v_2^\top$, the best rank-2 approximation of $X$.
    This is total least squares: it measures errors along the normal. Ordinary least squares $z = ax + by + d$ measures them along $z$ only.
    The ratio $\sigma_3/\sigma_2$ says how flat the patch is.
    The voxel map of the repository puts a threshold on the smallest eigenvalue of the point scatter, $\sigma_3^2/N$.
    """)
    return


@app.cell(hide_code=True)
def _(STATE, TangleLatex, UNCERTAINTY, mo):
    patch = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"n &= (\sin\alpha, 0, \cos\alpha),\quad \alpha = \note{al}{\tangle{tilt}}^\circ \\"
                r"\sigma_{\text{lidar}} &= \note{sg}{\tangle{sigma}}\ \text{m}"
                r"\end{aligned}"
            ),
            parameters={
                "tilt": {"value": 60.0, "min_value": 0.0, "max_value": 90.0, "step": 1.0, "digits": 0, "color": STATE},
                "sigma": {"value": 0.02, "min_value": 0.0, "max_value": 0.2, "step": 0.005, "digits": 3, "color": UNCERTAINTY},
            },
            notes={"al": "tilt of the surface: 0 floor, 90 wall", "sg": "range noise along the normal"},
            theme="light",
        )
    )
    return (patch,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, patch):
    _t, _sg = patch.values["tilt"], patch.values["sigma"]
    _t0 = patch.committed_values["tilt"]
    _P = lidar_patch(_t, _sg)
    _c, _v3, _s = tls_plane(_P)
    _no = ols_plane(_P)
    _n = wall_frame(_t)[0]
    _X = _P - _c
    fit1 = {"s": _s, "tls": angle_deg(_v3, _n), "ols": angle_deg(_no, _n),
            "d_tls": float(np.sum((_X @ _v3) ** 2)), "d_ols": float(np.sum((_X @ _no) ** 2))}
    _tilts = np.arange(0.0, 90.01, 2.5)
    _curve = normal_errors(_tilts, _sg, seeds=range(3))

    def _trace(normal):
        # The plane seen from the side (along y): the line through the centroid, perpendicular to (n_x, n_z).
        d = np.array([normal[2], -normal[0]])
        d = d / (np.linalg.norm(d) + 1e-300)
        return [{"x": float(_c[0] + k * d[0]), "z": float(_c[2] + k * d[1])} for k in (-0.9, 0.9)]

    _lines = ([dict(r, fit="truth") for r in _trace(_n)] + [dict(r, fit="TLS (SVD)") for r in _trace(_v3)]
              + [dict(r, fit="OLS (z on x, y)") for r in _trace(_no)])
    side_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, inset: 6,
            x: { domain: [1.0, 3.0], label: "x (m)" },
            y: { domain: [0.0, 2.0], grid: true, label: "z (m)" },
            color: { legend: true, domain: ["truth", "TLS (SVD)", "OLS (z on x, y)"], range: ["#888888", "#246bce", "#b45b1b"] },
            marks: [
                Plot.dot(pts, { x: "x", z: "z", y: "z", r: 1.6, fill: "#147a68", fillOpacity: 0.6 }),
                Plot.line(lines, { x: "x", y: "z", z: "fit", stroke: "fit", strokeWidth: 2, clip: true }),
            ],
        })
        """,
        variables={"pts": [{"x": float(a), "z": float(b)} for a, b in _P[:, [0, 2]]], "lines": _lines},
        width=320,
        height=320,
    )
    _rows = [{"t": float(t), "e": float(max(v, 1e-3)), "fit": name} for name, vals in _curve.items() for t, v in zip(_tilts, vals)]
    err_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 45,
            x: { domain: [0, 90], ticks: [0, 15, 30, 45, 60, 75, 90], label: "tilt α (deg)" },
            y: { type: "log", domain: [1e-3, 100], ticks: [0.001, 0.01, 0.1, 1, 10, 100], tickFormat: (d) => String(d), grid: true, label: "normal error (deg)" },
            color: { legend: true, domain: ["TLS (SVD)", "OLS (z on x, y)"], range: ["#246bce", "#b45b1b"] },
            marks: [
                Plot.ruleX([t0], { stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.ruleX([t], { stroke: "#246bce", strokeWidth: 1.5 }),
                Plot.line(rows, { x: "t", y: "e", stroke: "fit", strokeWidth: 2 }),
            ],
        })
        """,
        variables={"rows": _rows, "t": _t, "t0": _t0},
        width=340,
        height=320,
    )
    mo.vstack(
        [
            patch,
            mo.hstack([side_plot, err_plot], justify="start", gap=1),
            mo.md(
                rf"""
                Singular values of the centered points: $\sigma_1 = {_s[0]:.3f}$, $\sigma_2 = {_s[1]:.3f}$, $\sigma_3 = {sci(_s[2])}$ m.
                Normal error: TLS ${fit1["tls"]:.3f}°$, OLS ${fit1["ols"]:.3f}°$.
                Squared distances to the plane: TLS $\sigma_3^2 = {sci(fit1["d_tls"])}$ m², OLS plane ${sci(fit1["d_ols"])}$ m².
                Left: 150 seeded points seen from the side, with the true plane and the two fits. Right: the median normal error over three patches against the tilt.
                The blue line is your tilt; dashed gray is the tilt before your last drag. Errors below 0.001° sit on the bottom edge.
                """
            ),
        ],
        gap=0.6,
    )
    return (fit1,)


@app.cell(hide_code=True)
def _(fit1, mo):
    _flat = fit1["s"][2] / fit1["s"][1]
    mo.md(rf"""
    **Analogy.** To check whether a table top is flat, you lay a straightedge across it in any direction. You do not measure only the height above the floor.

    **Do.** Predict first, then drag to check:

    1. Tilt the patch from a floor to a wall. Which fit breaks, and from which angle on?
    2. Set the noise to zero. What is $\sigma_3$ then?
    3. Raise the noise. Does the TLS normal error grow with it?

    **Observe.** The flatness ratio $\sigma_3/\sigma_2$ is ${sci(_flat)}$ here.
    The TLS error does not depend on the tilt: the SVD has no preferred axis.
    For a floor, OLS does as well, because its error axis $z$ is the normal.
    The OLS fit lets $z$ carry all the error. Near a wall, $z$ hardly depends on $x$, so the OLS normal swings away.
    The squared distance of the OLS plane is never below $\sigma_3^2$: no plane beats the SVD plane.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_plane = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_plane])
    return (check_plane,)


@app.cell(hide_code=True)
def _(check_plane, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_plane.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. $\sigma_{\min}$ is the distance to the nearest singular matrix

    Section 1 read $\sigma_3$ as the thickness of a point cloud. The same number also measures how safe a matrix is.
    A 3-axis IMU maps its raw readings to body axes with a calibration matrix $A$. If $A$ becomes singular, two axes merge and one direction is lost.
    How large must a model error $E$ be to cause this? The answer is $\sigma_3$, in the 2-norm.
    No perturbation with $\|E\|_2 < \sigma_3$ can do it. The triangle inequality (T3) shows why: each singular value moves by at most $\|E\|_2$ (Weyl's inequality).
    The perturbation $E = -\sigma_3 u_3 v_3^\top$ removes one term of the sum (T1). It does it with $\|E\|_2 = \sigma_3$ exactly. So $\sigma_3$ is a guaranteed margin.
    Below, $A = U \operatorname{diag}(1, 0.6, \sigma_3) V^\top$, and the cloud shows $\sigma_{\min}(A + E)$ for 40 random $E$ of each size.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, UNCERTAINTY, mo):
    margin = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\sigma_3(A) &= \note{s3}{\tangle{s3}} \\"
                r"\|E\|_2 &= \note{tt}{\tangle{t}}"
                r"\end{aligned}"
            ),
            parameters={
                "s3": {"value": 0.2, "min_value": 0.02, "max_value": 0.6, "step": 0.01, "digits": 2, "color": MODEL},
                "t": {"value": 0.15, "min_value": 0.0, "max_value": 0.8, "step": 0.01, "digits": 2, "color": UNCERTAINTY},
            },
            notes={"s3": "smallest singular value of the calibration", "tt": "size of the model error"},
            theme="light",
        )
    )
    return (margin,)


@app.cell(hide_code=True)
def _(ObservablePlot, margin, mo):
    _s3, _t = margin.values["s3"], margin.values["t"]
    _s30 = margin.committed_values["s3"]
    _A = imu_matrix(_s3)
    _dirs = unit_perturbations(40)
    _ts = np.linspace(0.0, 0.8, 17)
    _cloud = [{"t": float(t), "s": float(np.linalg.svd(_A + t * E, compute_uv=False)[-1])} for t in _ts for E in _dirs]
    _now = np.array([np.linalg.svd(_A + _t * E, compute_uv=False)[-1] for E in _dirs])
    _worst = float(np.linalg.svd(_A + worst_perturbation(_A, min(_t, _s3)), compute_uv=False)[-1])
    marg2 = {"worst": _worst, "min_rand": float(np.min(_now)), "frac": float(np.mean(_now < 0.5 * _s3)), "s3": _s3, "t": _t}
    margin_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 50,
            x: { domain: [0, 0.8], label: "size of the model error ‖E‖₂" },
            y: { domain: [0, 1.0], grid: true, label: "σ_min(A + E)" },
            marks: [
                Plot.dot(cloud, { x: "t", y: "s", r: 1.8, fill: "#888888", fillOpacity: 0.5 }),
                Plot.line(lo, { x: "t", y: "s", stroke: "#b45b1b", strokeWidth: 2 }),
                Plot.line(hi, { x: "t", y: "s", stroke: "#444444", strokeDasharray: "2,3" }),
                Plot.line(lo0, { x: "t", y: "s", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.ruleX([t], { stroke: "#b45b1b", strokeOpacity: 0.5 }),
                Plot.dot([worst], { x: "t", y: "s", fill: "#b45b1b", r: 6 }),
            ],
        })
        """,
        variables={
            "cloud": _cloud,
            "lo": [{"t": float(t), "s": float(max(_s3 - t, 0.0))} for t in _ts],
            "hi": [{"t": float(t), "s": float(_s3 + t)} for t in _ts],
            "lo0": [{"t": float(t), "s": float(max(_s30 - t, 0.0))} for t in _ts],
            "t": _t,
            "worst": {"t": _t, "s": _worst},
        },
        width=560,
        height=300,
    )
    mo.vstack(
        [
            margin,
            margin_plot,
            mo.md(
                rf"""
                At $\|E\|_2 = {_t:.2f}$: the aimed perturbation gives $\sigma_{{\min}}(A + E) = {sci(_worst)}$ (orange dot); the 40 random ones give at least ${marg2["min_rand"]:.3f}$.
                Orange line: the Weyl bound $\max(\sigma_3 - \|E\|_2, 0)$, which the aimed perturbation reaches. Dotted: $\sigma_3 + \|E\|_2$.
                Gray dots: random directions. Dashed gray: the bound before your last drag.
                """
            ),
        ],
        gap=0.6,
    )
    return (marg2,)


@app.cell(hide_code=True)
def _(marg2, mo):
    _state = ("singular: the aimed error removes one axis" if marg2["t"] >= marg2["s3"]
              else f"still invertible, with a margin of {marg2['s3'] - marg2['t']:.2f}")
    mo.md(rf"""
    **Analogy.** A table with one short leg rocks only when you push in one direction. Random pushes rarely find it, but a careful push does.

    **Do.** Predict first, then drag to check:

    1. Raise $\|E\|_2$ until it equals $\sigma_3$. Where is the orange dot?
    2. Make $\sigma_3$ small. How small an error now merges two axes?
    3. Compare the gray cloud with the orange line. Do random errors ever reach it?

    **Observe.** With $\|E\|_2 = {marg2["t"]:.2f}$ and $\sigma_3 = {marg2["s3"]:.2f}$, the aimed error leaves $A + E$ {_state}.
    Of the random errors, {100 * marg2["frac"]:.0f} % push $\sigma_{{\min}}$ below half of $\sigma_3$.
    No point lies below the orange line: that is Weyl's inequality. Random errors rarely reach it, so a margin test must use $\sigma_3$, not samples.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_margin = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_margin])
    return (check_margin,)


@app.cell(hide_code=True)
def _(check_margin, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_margin.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Proof idea: the SVD plane minimizes the squared distances": mo.md(r"""
            Why rotate by $V$? In the basis of the right singular vectors, $X^\top X$ is diagonal (T1), so the cost becomes a weighted sum.
            For a unit normal $n$, the squared distances are $\|Xn\|^2 = n^\top X^\top X\,n$. Write $X^\top X = V \Sigma^2 V^\top$.
            With $w = V^\top n$, also a unit vector (T2), $\|Xn\|^2 = \sum_i \sigma_i^2 w_i^2 \ge \sigma_3^2 \sum_i w_i^2 = \sigma_3^2$.
            Equality holds for $w = e_3$, that is $n = v_3$. The best offset is the mean: the derivative of the sum of squared offsets is zero there.
            The projection $X(I - v_3 v_3^\top) = \sigma_1 u_1 v_1^\top + \sigma_2 u_2 v_2^\top$ is the truncated SVD.
            Tests: `test_tls_normal_minimizes_the_squared_distances`, `test_eckart_young_beats_random_low_rank_fits`, `test_ols_fails_for_a_vertical_wall_and_tls_does_not`.
            Source: textbook Remark 4.11 (page 74); Eckart and Young (1936).
            """),
            r"Proof idea: $\sigma_{\min}$ is the distance to singularity": mo.md(r"""
            Why aim at $u_r v_r^\top$? Removing one term of the sum (T1) removes one direction of the range.
            The aimed perturbation: $A - \sigma_r u_r v_r^\top = \sum_{i \ne r} \sigma_i u_i v_i^\top$ has one term less, so its rank drops by one.
            Its 2-norm is $\sigma_r$, because $u_r v_r^\top$ has norm 1.
            Why the triangle inequality? It bounds how far any error can pull $\|Ax\|$ down (T3).
            The lower bound: for any $E$ and unit $x$, $\|(A + E)x\| \ge \|Ax\| - \|E\|_2$. Minimize over $x$: $\sigma_{\min}(A + E) \ge \sigma_{\min}(A) - \|E\|_2$.
            So $\|E\|_2 < \sigma_{\min}(A)$ keeps $A + E$ invertible.
            Tests: `test_the_worst_perturbation_makes_a_singular`, `test_smaller_perturbations_keep_full_rank`, `test_singular_values_move_at_most_by_the_norm_of_e`.
            Source: textbook, numerical rank facts (i) to (iii) and the corollary on page 76.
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

            **Teach back.** A voxel holds 200 lidar points with singular values 0.40, 0.35 and 0.15 m after centering. The range noise is 0.01 m.
            Is the voxel a plane, a line or neither? Which vector is the useful direction?
            Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(r"""
            Compare each singular value with the noise. Noise of std $\sigma$ adds about $\sigma\sqrt{N} = 0.01 \cdot \sqrt{200} \approx 0.14$ m along any axis.
            $\sigma_3 = 0.15$ m sits at that level, while $\sigma_1$ and $\sigma_2$ lie well above it. The numerical rank is 2: a plane.
            The useful direction is $v_3$, the normal. For a line, such as a pole, $\sigma_2$ would also sit at the noise level.
            """)}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread section 1.
            Then read the numerical rank facts on page 77 of the ROB 501 textbook.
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
