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
def mat(a, b, c, d):
    """The 2x2 matrix [[a, b], [c, d]] as a NumPy array."""
    return np.array([[a, b], [c, d]], dtype=float)


@app.function
def apply_map(A, points):
    """y = A x for each row x of `points` (shape (n, 2)). Returns the rows y, shape (n, 2)."""
    return np.asarray(points, dtype=float) @ np.asarray(A, dtype=float).T


@app.function
def det2(a, b, c, d):
    """det [[a, b], [c, d]] = a d - b c: the factor by which the map scales signed areas."""
    return a * d - b * c


@app.function
def shoelace_area(polygon):
    """Signed area of a polygon whose corners (shape (n, 2)) come in order.

    Shoelace formula: 1/2 sum_i (x_i y_{i+1} - x_{i+1} y_i). Positive for counter-clockwise corners.
    """
    p = np.asarray(polygon, dtype=float)
    x, y = p[:, 0], p[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


@app.function
def rot(theta):
    """Rotation matrix R(theta) = [[cos, -sin], [sin, cos]], theta in radians (the block of se2 in sheet 01)."""
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -s], [s, c]])


@app.function
def eigenvalues_2x2(a, b, c, d):
    """The two roots of det(A - lambda I) = lambda^2 - (a + d) lambda + (a d - b c) = 0, as complex numbers.

    lambda = tr/2 +- sqrt(tr^2/4 - det). A negative root term gives a complex pair: no real eigenvector.
    """
    tr, det = a + d, a * d - b * c
    disc = 0.25 * tr * tr - det
    root = complex(math.sqrt(disc), 0.0) if disc >= 0.0 else complex(0.0, math.sqrt(-disc))
    return 0.5 * tr + root, 0.5 * tr - root


@app.function
def sym_eigen(a, b, d):
    """Eigenvalues lam1 >= lam2 and the eigenvector angle of the symmetric matrix [[a, b], [b, d]].

    lam = (a + d)/2 +- sqrt(((a - d)/2)^2 + b^2), always real.
    The eigenvector of lam1 points along theta1 = atan2(2 b, a - d) / 2 (radians).
    The eigenvector of lam2 is perpendicular to it. Returns (lam1, lam2, theta1).
    """
    mean, radius = 0.5 * (a + d), math.hypot(0.5 * (a - d), b)
    return mean + radius, mean - radius, 0.5 * math.atan2(2.0 * b, a - d)


@app.function
def probe(a, b, d, phi_deg):
    """The test arrow v = (cos phi, sin phi) and its image A v for A = [[a, b], [b, d]].

    Returns (v, A v, turn, stretch). The turn is the angle from v to A v in degrees, in (-180, 180].
    It is 0 or 180 exactly when v is an eigenvector. The stretch v . A v then equals the eigenvalue.
    """
    phi = math.radians(phi_deg)
    v = np.array([math.cos(phi), math.sin(phi)])
    av = mat(a, b, b, d) @ v
    turn = math.degrees(math.atan2(v[0] * av[1] - v[1] * av[0], float(v @ av)))
    return v, av, turn, float(v @ av)


@app.function
def from_svd(theta_u_deg, s1, s2, theta_v_deg):
    """A = U Sigma V^T with U = R(theta_u), Sigma = diag(s1, s2) and V = R(theta_v), angles in degrees."""
    return rot(math.radians(theta_u_deg)) @ np.diag([s1, s2]) @ rot(math.radians(theta_v_deg)).T


@app.function
def svd_stages(theta_u_deg, s1, s2, theta_v_deg, points):
    """The points (n, 2) after each move of A = U Sigma V^T: [start, after V^T, after Sigma, after U]."""
    start = np.asarray(points, dtype=float)
    after_vt = apply_map(rot(math.radians(theta_v_deg)).T, start)
    after_sigma = apply_map(np.diag([s1, s2]), after_vt)
    return [start, after_vt, after_sigma, apply_map(rot(math.radians(theta_u_deg)), after_sigma)]


@app.function
def singular_values_2x2(A):
    """sigma1 >= sigma2 >= 0 of a 2x2 matrix in closed form.

    sigma1^2 + sigma2^2 = S, the sum of the squared entries, and sigma1 sigma2 = |det A|.
    So sigma1^2 = (S + sqrt(S^2 - 4 det^2)) / 2, and sigma2 = |det A| / sigma1 (no cancellation).
    """
    A = np.asarray(A, dtype=float)
    s = float(np.sum(A * A))
    det = det2(*A.ravel())
    s1 = math.sqrt(0.5 * (s + math.sqrt(max(s * s - 4.0 * det * det, 0.0))))
    return s1, (abs(det) / s1 if s1 > 0.0 else 0.0)


@app.function
def nearest_rotation_angle(A):
    """Angle (radians) of the rotation R closest to A: the smallest sum of squared entries of A - R.

    R(t) maximizes trace(R^T A) = cos t (A11 + A22) + sin t (A21 - A12), so t = atan2(A21 - A12, A11 + A22).
    For det A > 0 this R equals U V^T of the SVD: the rotation that ICP keeps (sheet 10).
    """
    A = np.asarray(A, dtype=float)
    return math.atan2(A[1, 0] - A[0, 1], A[0, 0] + A[1, 1])


@app.function
def unit_square():
    """Corners of the unit square, counter-clockwise: (0, 0), (1, 0), (1, 1), (0, 1)."""
    return np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])


@app.function
def letter_f():
    """Two strokes of the letter F inside the unit square. A mirror map shows it reversed."""
    return [np.array([[0.3, 0.15], [0.3, 0.85], [0.75, 0.85]]), np.array([[0.3, 0.5], [0.62, 0.5]])]


@app.function
def unit_circle(n=181):
    """n points on the unit circle; the last point repeats the first."""
    t = np.linspace(0.0, 2.0 * math.pi, n)
    return np.stack([np.cos(t), np.sin(t)], axis=1)


@app.function
def rows(points, **tags):
    """Rows {x, y, **tags} for Observable Plot from points (n, 2)."""
    return [{"x": float(x), "y": float(y), **tags} for x, y in np.asarray(points, dtype=float)]


@app.function
def num(x, digits=2, paren=False):
    """x with `digits` decimals for a formula, without a "-0.00".

    paren=True puts a negative factor or term in parentheses, so a - (-0.5) reads right.
    """
    x = float(x)
    if abs(x) < 0.5 * 10.0 ** (-digits):
        x = 0.0
    text = f"{x:.{digits}f}"
    return f"({text})" if paren and x < 0.0 else text


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("What do the two columns of a 2x2 matrix A tell you?",
         "Where the unit vectors land: column 1 is A(1, 0), column 2 is A(0, 1). A x mixes the columns with weights x1, x2."),
        ("What does det A = ad - bc measure, and what does its sign mean?",
         "The factor by which A scales every area. A negative sign means A mirrors the plane. det A = 0 means A squashes it flat."),
        ("How do you find the eigenvalues of a 2x2 matrix, and what are their sum and product?",
         "Solve det(A - lambda I) = lambda^2 - (a + d) lambda + (ad - bc) = 0. The sum is the trace a + d, the product is det A."),
        ("Why does a rotation by 90 degrees have no real eigenvector?",
         "It turns every direction by 90 degrees, so no line stays put. lambda^2 + 1 = 0 has no real root."),
        ("What does A = U Sigma V^T do to the unit circle?",
         "V^T turns it, and Sigma stretches it along the axes. U turns the ellipse. Its half-axes are sigma1 and sigma2."),
        ("Which part of the SVD does ICP keep, and what does the determinant guard do?",
         "ICP keeps R = U V^T, the rotation closest to W, the matrix of the point pairs. If det(U V^T) = -1, R mirrors. "
         "Then ICP flips the last singular direction."),
    ]


@app.function
def test_columns_are_where_the_axes_land():
    # Independent route: the row formulas y1 = a x1 + b x2 and y2 = c x1 + d x2, written out by hand.
    rng = np.random.default_rng(0)
    for a, b, c, d in rng.uniform(-2.0, 2.0, size=(20, 4)):
        A = mat(a, b, c, d)
        assert np.allclose(apply_map(A, [[1.0, 0.0], [0.0, 1.0]]), [[a, c], [b, d]], atol=1e-15)
        x = rng.uniform(-3.0, 3.0, size=(30, 2))
        by_hand = np.stack([a * x[:, 0] + b * x[:, 1], c * x[:, 0] + d * x[:, 1]], axis=1)
        assert np.allclose(apply_map(A, x), by_hand, atol=1e-12)


@app.function
def test_determinant_is_the_area_of_the_image_square():
    # Monte Carlo: 400,000 uniform points in the bounding box, counted inside the image square by an
    # even-odd ray test (no determinant). Each area estimate has a standard error below 0.004, so the
    # 0.04 tolerance (10 standard errors) fails a correct formula with a probability below 1e-20.
    rng = np.random.default_rng(1)
    for a, b, c, d in [(1.5, 0.5, 0.0, 1.0), (0.3, -1.2, 1.1, 0.4), (-1.0, 0.5, 0.7, 1.3), (2.0, 1.9, 1.0, 1.0)]:
        corners = apply_map(mat(a, b, c, d), unit_square())
        lo, hi = corners.min(axis=0), corners.max(axis=0)
        p = lo + (hi - lo) * rng.random((400_000, 2))
        inside = np.zeros(len(p), dtype=bool)
        for (x1, y1), (x2, y2) in zip(corners, np.roll(corners, -1, axis=0)):
            crosses = (y1 > p[:, 1]) != (y2 > p[:, 1])
            with np.errstate(divide="ignore", invalid="ignore"):
                x_cross = x1 + (p[:, 1] - y1) * (x2 - x1) / (y2 - y1)
            inside ^= crosses & (p[:, 0] < x_cross)
        area = float(np.prod(hi - lo)) * inside.mean()
        assert abs(area - abs(det2(a, b, c, d))) < 0.04


@app.function
def test_shoelace_area_matches_the_determinant():
    # The signed area keeps the orientation: a mirror map turns the counter-clockwise square clockwise.
    rng = np.random.default_rng(2)
    for a, b, c, d in rng.uniform(-2.0, 2.0, size=(50, 4)):
        assert abs(shoelace_area(apply_map(mat(a, b, c, d), unit_square())) - det2(a, b, c, d)) < 1e-12


@app.function
def test_area_factors_multiply():
    rng = np.random.default_rng(3)
    for A, B in rng.uniform(-2.0, 2.0, size=(50, 2, 2, 2)):
        assert abs(det2(*(A @ B).ravel()) - det2(*A.ravel()) * det2(*B.ravel())) < 1e-12


@app.function
def test_rotation_keeps_area_and_its_transpose_undoes_it():
    # Textbook values (deck 01-transformations p2-3): det R = +1 and R^T R = I.
    for theta in np.linspace(-math.pi, math.pi, 37):
        R = rot(theta)
        assert abs(det2(*R.ravel()) - 1.0) < 1e-12
        assert np.allclose(R.T @ R, np.eye(2), atol=1e-12)


@app.function
def test_eigen_closed_form_matches_a_brute_force_scan():
    # Scan 200,001 directions. v is an eigenvector where v and A v are parallel: cross(v, A v) = 0.
    phi = np.linspace(0.0, math.pi, 200_001)
    v = np.stack([np.cos(phi), np.sin(phi)], axis=1)
    for a, b, d in [(2.5, 1.0, 1.0), (1.0, -1.2, -0.5), (-1.0, 0.3, 2.0), (0.5, 1.5, 0.6)]:
        av = apply_map(mat(a, b, b, d), v)
        cross = v[:, 0] * av[:, 1] - v[:, 1] * av[:, 0]
        hits = np.flatnonzero(np.sign(cross[:-1]) != np.sign(cross[1:]))
        lam1, lam2, theta1 = sym_eigen(a, b, d)
        assert len(hits) == 2
        expected = np.sort(np.mod([theta1, theta1 + 0.5 * math.pi], math.pi))
        assert np.allclose(phi[hits], expected, atol=1e-4)
        along = np.sum(v[hits] * av[hits], axis=1)            # v . A v at the two hits
        assert np.allclose(np.sort(along), [lam2, lam1], atol=1e-6)
        _, _, turn, along_1 = probe(a, b, d, math.degrees(theta1))
        assert abs(turn) < 1e-9 and abs(along_1 - lam1) < 1e-12


@app.function
def test_eigenvalues_match_numpy():
    # numpy calls LAPACK, an independent algorithm. Sum = trace and product = determinant.
    rng = np.random.default_rng(4)
    for a, b, c, d in rng.uniform(-2.0, 2.0, size=(200, 4)):
        lam = np.sort_complex(np.array(eigenvalues_2x2(a, b, c, d)))
        ref = np.sort_complex(np.linalg.eigvals(mat(a, b, c, d)).astype(complex))
        assert np.allclose(lam, ref, atol=1e-8)
        assert abs(lam.sum() - (a + d)) < 1e-9 and abs(lam.prod() - det2(a, b, c, d)) < 1e-9
        lam1, lam2, _ = sym_eigen(a, b, d)
        assert np.allclose([lam2, lam1], np.linalg.eigvalsh(mat(a, b, b, d)), atol=1e-12)


@app.function
def test_rotation_has_no_real_eigenvector():
    phi = np.linspace(0.0, 2.0 * math.pi, 10_001)
    v = np.stack([np.cos(phi), np.sin(phi)], axis=1)
    for theta in [0.3, 1.0, 0.5 * math.pi, 2.5]:
        R = rot(theta)
        lam1, _ = eigenvalues_2x2(*R.ravel())
        assert abs(lam1.imag) > 1e-3 and abs(abs(lam1) - 1.0) < 1e-12
        rv = apply_map(R, v)
        assert np.allclose(v[:, 0] * rv[:, 1] - v[:, 1] * rv[:, 0], math.sin(theta), atol=1e-12)


@app.function
def test_power_iteration_finds_the_top_eigenvector():
    # Apply A again and again: the direction turns towards the eigenvector of the largest |lambda|.
    a, b, d = 2.5, 1.0, 1.0
    lam1, _, theta1 = sym_eigen(a, b, d)
    v = np.array([0.0, 1.0])
    for _ in range(60):
        v = mat(a, b, b, d) @ v
        v /= np.linalg.norm(v)
    assert abs(abs(v @ np.array([math.cos(theta1), math.sin(theta1)])) - 1.0) < 1e-12
    assert abs(v @ mat(a, b, b, d) @ v - lam1) < 1e-12


@app.function
def test_singular_values_are_the_longest_and_shortest_stretch():
    # Brute force: the length |A v| for 200,001 unit vectors v.
    phi = np.linspace(0.0, math.pi, 200_001)
    v = np.stack([np.cos(phi), np.sin(phi)], axis=1)
    for a, b, c, d in [(1.5, 0.5, 0.0, 1.0), (0.3, -1.2, 1.1, 0.4), (-1.0, 0.5, 0.7, 1.3), (2.0, 1.9, 1.0, 1.0)]:
        lengths = np.linalg.norm(apply_map(mat(a, b, c, d), v), axis=1)
        s1, s2 = singular_values_2x2(mat(a, b, c, d))
        assert abs(lengths.max() - s1) < 1e-6 and abs(lengths.min() - s2) < 1e-6


@app.function
def test_closed_form_singular_values_match_numpy():
    rng = np.random.default_rng(5)
    for A in rng.uniform(-2.0, 2.0, size=(200, 2, 2)):
        assert np.allclose(singular_values_2x2(A), np.linalg.svd(A, compute_uv=False), atol=1e-9)


@app.function
def test_nearest_rotation_is_u_v_transpose():
    # Brute force over 360,001 rotation angles, then the SVD route of sheet 10 (R = U V^T).
    t = np.linspace(-math.pi, math.pi, 360_001)
    for tu, s1, s2, tv in [(75.0, 2.0, 0.5, 30.0), (-120.0, 1.3, 0.2, 40.0), (10.0, 3.0, 1.0, -170.0)]:
        A = from_svd(tu, s1, s2, tv)
        cost = (A[0, 0] - np.cos(t)) ** 2 + (A[0, 1] + np.sin(t)) ** 2 + (A[1, 0] - np.sin(t)) ** 2 + (A[1, 1] - np.cos(t)) ** 2
        expected = math.radians(tu - tv)
        assert abs(math.remainder(t[np.argmin(cost)] - expected, 2.0 * math.pi)) < 1e-4
        assert abs(math.remainder(nearest_rotation_angle(A) - expected, 2.0 * math.pi)) < 1e-12
        U, _, Vt = np.linalg.svd(A)
        R = U @ Vt
        assert abs(math.remainder(math.atan2(R[1, 0], R[0, 0]) - expected, 2.0 * math.pi)) < 1e-12


@app.function
def test_svd_of_the_built_matrix_returns_its_parts():
    for tu, s1, s2, tv in [(75.0, 2.0, 0.5, 30.0), (-120.0, 1.3, 0.2, 40.0), (10.0, 3.0, 1.0, -170.0)]:
        A = from_svd(tu, s1, s2, tv)
        U, S, Vt = np.linalg.svd(A)
        assert np.allclose(S, [s1, s2], atol=1e-12)
        assert np.allclose(U @ np.diag(S) @ Vt, A, atol=1e-12)
        v1 = np.array([math.cos(math.radians(tv)), math.sin(math.radians(tv))])
        assert abs(abs(Vt[0] @ v1) - 1.0) < 1e-12                 # v1 = first right singular vector, up to sign
        assert abs(det2(*A.ravel()) - s1 * s2) < 1e-12


@app.function
def test_three_moves_give_the_map():
    circle = unit_circle(37)
    for tu, s1, s2, tv in [(75.0, 2.0, 0.5, 30.0), (-120.0, 1.3, 0.2, 40.0)]:
        assert np.allclose(svd_stages(tu, s1, s2, tv, circle)[3], apply_map(from_svd(tu, s1, s2, tv), circle), atol=1e-12)
        v1 = [[math.cos(math.radians(tv)), math.sin(math.radians(tv))]]
        assert np.allclose(svd_stages(tu, s1, s2, tv, v1)[1], [[1.0, 0.0]], atol=1e-12)   # V^T puts v1 on the x axis


@app.function
def test_teach_back_numbers():
    lam1, lam2, theta1 = sym_eigen(3.0, 1.0, 3.0)
    assert det2(3.0, 1.0, 1.0, 3.0) == 8.0
    assert abs(lam1 - 4.0) < 1e-12 and abs(lam2 - 2.0) < 1e-12 and abs(math.degrees(theta1) - 45.0) < 1e-12
    assert np.allclose(singular_values_2x2(mat(3.0, 1.0, 1.0, 3.0)), [4.0, 2.0], atol=1e-12)


@app.cell
def _():
    import marimo as mo
    from wigglystuff import ObservablePlot, TangleLatex

    # Role palette of interactive_math/curriculum.json: one color for each role, in every notebook.
    STATE = {"light": "#246bce", "dark": "#75a7ff"}
    WEIGHT = {"light": "#a23b78", "dark": "#f08bc2"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    return MODEL, ObservablePlot, STATE, TangleLatex, WEIGHT, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Matrices as maps: determinant, eigenvectors, singular values

    A robot moves laser points between frames with rotation matrices.
    It reads the direction of a wall from the spread of the wall points. It aligns two scans with one matrix factorization.
    Each of these jobs asks what a matrix does to the plane. This notebook answers that question for 2×2 matrices.

    | Where this idea lives in the repository | File |
    |---|---|
    | Rotation matrices move scan points between frames, Freiburg sheet 01 | [`mobile_robotics/sheet01_transforms/`](../../mobile_robotics/sheet01_transforms/README.md) |
    | `se2` builds $R(\theta)$, and `invert` uses $R^\top$ as its inverse | [`sheet01_transforms/solution.py`](../../mobile_robotics/sheet01_transforms/solution.py) |
    | ICP lesson, Freiburg sheet 10 | [`mobile_robotics/sheet10_icp/`](../../mobile_robotics/sheet10_icp/) |
    | `rigid_transform_svd`: $R = U V^\top$ with the determinant guard | [`sheet10_icp/solution.py`](../../mobile_robotics/sheet10_icp/solution.py) |
    | `estimate_normals`: the wall normal is the eigenvector of the smallest eigenvalue | [`sheet10_icp/helpers.py`](../../mobile_robotics/sheet10_icp/helpers.py) |

    Notation: $A = \begin{pmatrix} a & b \\ c & d \end{pmatrix}$ maps the point $x = (x_1, x_2)$ to $y = (y_1, y_2)$.
    Angles in the formulas are in degrees.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. A matrix moves every point: $y = A\,x$ and $\det A = ad - bc$

    A 2×2 matrix $A$ moves each point $x = (x_1, x_2)$ of the plane to $y = A\,x$.
    Each new coordinate mixes both old ones: $y_1 = a\,x_1 + b\,x_2$ and $y_2 = c\,x_1 + d\,x_2$.
    So the first column $(a, c)$ shows where $(1, 0)$ lands. The second column $(b, d)$ shows where $(0, 1)$ lands.
    The unit square becomes the parallelogram with these two columns as sides.
    Its area is $|\det A|$, with $\det A = ad - bc$. A negative $\det A$ means that the map also mirrors the plane.
    Strang's *Introduction to Linear Algebra* (5th edition) covers this in sections 2.1 and 5.3.

    Drag the colored numbers sideways. Click a number to type a value.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, mo):
    _entry = {"min_value": -2, "max_value": 2, "step": 0.1, "digits": 1, "color": MODEL}
    entries = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"y = A\,x, \qquad A &= \begin{pmatrix} \note{na}{\tangle{a}} & \note{nb}{\tangle{b}} \\"
                r" \tangle{c} & \tangle{d} \end{pmatrix} \\[6pt]"
                r"\det A &= \tangle{a} \cdot \note{nd}{\tangle{d}} - \tangle{b} \cdot \note{nc}{\tangle{c}}"
                r"\end{aligned}"
            ),
            parameters={
                "a": {"value": 1.5, **_entry},
                "b": {"value": 0.5, **_entry},
                "c": {"value": 0.0, **_entry},
                "d": {"value": 1.0, **_entry},
            },
            notes={
                "na": {"text": "change of $y_1$ per unit $x_1$", "side": "top"},
                "nb": {"text": "change of $y_1$ per unit $x_2$", "side": "top"},
                "nc": {"text": "change of $y_2$ per unit $x_1$", "side": "bottom"},
                "nd": {"text": "change of $y_2$ per unit $x_2$", "side": "bottom"},
            },
            theme="light",
        )
    )
    return (entries,)


@app.cell(hide_code=True)
def _(ObservablePlot, entries, mo):
    _v, _v0 = entries.values, entries.committed_values
    map_a = mat(_v["a"], _v["b"], _v["c"], _v["d"])
    det_a = det2(_v["a"], _v["b"], _v["c"], _v["d"])
    _corners = apply_map(map_a, unit_square())
    signed_area = shoelace_area(_corners)
    _before = apply_map(mat(_v0["a"], _v0["b"], _v0["c"], _v0["d"]), unit_square())
    _grid = []
    for _k in range(-3, 4):
        _grid += rows(apply_map(map_a, [[_k, -3.0], [_k, 3.0]]), id=f"v{_k}")
        _grid += rows(apply_map(map_a, [[-3.0, _k], [3.0, _k]]), id=f"h{_k}")
    _letter, _letter_in = [], []
    for _i, _stroke in enumerate(letter_f()):
        _letter += rows(apply_map(map_a, _stroke), id=f"f{_i}")
        _letter_in += rows(_stroke, id=f"f{_i}")
    _cols = [{"x": float(map_a[0, j]), "y": float(map_a[1, j]), "label": name}
             for j, name in enumerate(["A(1,0)", "A(0,1)"]) if np.hypot(map_a[0, j], map_a[1, j]) > 1e-9]
    _tags = []
    for _c in _cols:                     # each label sits a little beyond its arrow tip, inside the plot
        _out = 1.0 + 0.55 / math.hypot(_c["x"], _c["y"])
        _tags.append({"x": float(np.clip(_c["x"] * _out, -3.8, 3.8)), "y": float(np.clip(_c["y"] * _out, -3.9, 3.9)),
                      "label": _c["label"]})
    _plot = ObservablePlot(
        """
        Plot.plot({
            width: 430,
            aspectRatio: 1,
            x: { domain: [-4.2, 4.2], grid: true, label: null },
            y: { domain: [-4.2, 4.2], grid: true, label: null },
            marks: [
                Plot.ruleX([0], { stroke: "#bbbbbb" }),
                Plot.ruleY([0], { stroke: "#bbbbbb" }),
                Plot.line(grid, { x: "x", y: "y", z: "id", stroke: "#6f5cbd", strokeOpacity: 0.25, clip: true }),
                Plot.line(unit, { x: "x", y: "y", stroke: "#aaaaaa", strokeWidth: 1.5 }),
                Plot.line(letterIn, { x: "x", y: "y", z: "id", stroke: "#aaaaaa", strokeWidth: 2.5 }),
                Plot.line(before, { x: "x", y: "y", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(square, { x: "x", y: "y", stroke: "#6f5cbd", strokeWidth: 2, fill: "#6f5cbd", fillOpacity: 0.12 }),
                Plot.line(letter, { x: "x", y: "y", z: "id", stroke: "#222222", strokeWidth: 3 }),
                Plot.arrow(cols, { x1: 0, y1: 0, x2: "x", y2: "y", stroke: "#6f5cbd", strokeWidth: 2.5 }),
                Plot.text(tags, { x: "x", y: "y", text: "label", fill: "#6f5cbd", fontWeight: "bold",
                                  stroke: "white", strokeWidth: 4, paintOrder: "stroke" }),
            ],
        })
        """,
        variables={
            "tags": _tags,
            "grid": _grid,
            "unit": rows(np.vstack([unit_square(), unit_square()[:1]])),
            "letterIn": _letter_in,
            "before": rows(np.vstack([_before, _before[:1]])),
            "square": rows(np.vstack([_corners, _corners[:1]])),
            "letter": _letter,
            "cols": _cols,
        },
        width=430,
        height=430,
    )
    if det_a > 1e-9:
        _flip = "The F reads normally, so $A$ keeps the orientation."
    elif det_a < -1e-9:
        _flip = "The F reads mirrored, so $A$ flips the orientation."
    else:
        _flip = "The F collapses onto a line, so $A$ squashes the plane flat."
    mo.vstack(
        [
            entries,
            mo.hstack(
                [
                    _plot,
                    mo.md(
                        rf"""
                        $\det A = {num(_v["a"], 1, True)} \cdot {num(_v["d"], 1, True)} - {num(_v["b"], 1, True)} \cdot {num(_v["c"], 1, True)} = {num(det_a)}$.

                        The unit square has area ${shoelace_area(unit_square()):.0f}$. Its purple image has area $|\det A| = {abs(det_a):.2f}$.
                        The shoelace formula on the four purple corners gives the signed area ${num(signed_area)}$.
                        {_flip}

                        Purple: the columns of $A$, the image square and the moved grid. Black: the F after the map.
                        Light gray: the square and the F before the map. Dashed gray: the image square before your last drag.
                        """
                    ),
                ],
                align="center",
                gap=1.5,
                widths=[1, 1.15],
            ),
        ],
        gap=0.6,
    )
    return det_a, map_a


@app.cell(hide_code=True)
def _(det_a, map_a, mo):
    _corner = apply_map(map_a, [[1.0, 1.0]])[0]
    _sum = map_a[:, 0] + map_a[:, 1]
    mo.md(rf"""
    **Analogy.** Draw a grid on a sheet of rubber and pin the sheet at the origin.
    Move the points $(1, 0)$ and $(0, 1)$ to new places. The whole grid follows them.
    Straight lines stay straight, and parallel lines stay parallel.

    **Do.** Predict first, then drag to check:

    1. Set $b = 0$ and $c = 0$. What area does the square get?
    2. Make the second column twice the first: $a = 1$, $c = 0.5$, $b = 2$, $d = 1$. What area remains?
    3. With $b = c = 0$, drag $a$ below zero. What happens to the letter F?

    **Observe.** Now $\det A = {num(det_a)}$. The corner $(1, 1)$ lands at $({_corner[0]:.2f}, {_corner[1]:.2f})$.
    That point is the sum of the two columns, $({_sum[0]:.2f}, {_sum[1]:.2f})$, because $A$ keeps sums and multiples.
    The area factor $|\det A| = {abs(det_a):.2f}$ holds for every shape, not only for the square.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Directions that only stretch: $A\,v = \lambda\,v$

    Most directions turn when $A$ acts on them. A few special directions only stretch: $A\,v = \lambda\,v$.
    Such a $v$ is an eigenvector, and its stretch factor $\lambda$ is the eigenvalue.
    A negative $\lambda$ flips the arrow but keeps it on its line.
    Here $A$ is symmetric, $c = b$, as every covariance matrix is. Then the two eigenvectors are perpendicular.
    The sheet 10 helper `estimate_normals` uses this idea on the spread of wall points.
    The eigenvector of the smaller eigenvalue is the wall normal. Strang covers eigenvalues in sections 6.1 and 6.4.

    Drag $\varphi$ to turn the test arrow $v$. Watch the angle between $v$ and $A\,v$.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, STATE, TangleLatex, mo):
    _diag = {"min_value": -1.5, "max_value": 2.5, "step": 0.1, "digits": 1, "color": MODEL}
    stretch = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"A\,v \overset{?}{=} \lambda\,v, \quad "
                r"A = \begin{pmatrix} \note{na}{\tangle{a}} & \note{nb}{\tangle{b}} \\ \tangle{b} & \note{nd}{\tangle{d}} \end{pmatrix},"
                r"\quad v = \begin{pmatrix} \cos \tangle{phi}^\circ \\ \sin \note{nphi}{\tangle{phi}}^\circ \end{pmatrix}"
            ),
            parameters={
                "a": {"value": 2.5, **_diag},
                "b": {"value": 1.0, "min_value": -1.5, "max_value": 1.5, "step": 0.1, "digits": 1, "color": MODEL},
                "d": {"value": 1.0, **_diag},
                "phi": {"value": 0, "min_value": 0, "max_value": 180, "step": 1, "digits": 0, "color": STATE},
            },
            notes={
                "na": {"text": "stretch along $x$ when $b = 0$", "side": "top"},
                "nb": {"text": "tilts the two eigenvectors", "side": "top"},
                "nd": {"text": "stretch along $y$ when $b = 0$", "side": "bottom"},
                "nphi": {"text": "direction of the test arrow $v$", "side": "bottom"},
            },
            theme="light",
        )
    )
    return (stretch,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, stretch):
    _s, _s0 = stretch.values, stretch.committed_values
    eig = sym_eigen(_s["a"], _s["b"], _s["d"])
    _vec, _image, _turn, _rq = probe(_s["a"], _s["b"], _s["d"], _s["phi"])
    _lines, _dots = [], []
    for _j, (_lam, _theta) in enumerate([(eig[0], eig[2]), (eig[1], eig[2] + 0.5 * math.pi)]):
        _dir = np.array([math.cos(_theta), math.sin(_theta)])
        _lines += rows([-6.0 * _dir, 6.0 * _dir], id=f"e{_j}")
        _dots += rows([_lam * _dir], label="λ₁" if _j == 0 else "λ₂")
    _t1 = math.degrees(eig[2]) % 180.0
    _t2 = (_t1 + 90.0) % 180.0
    _plot = ObservablePlot(
        """
        Plot.plot({
            width: 430,
            aspectRatio: 1,
            x: { domain: [-4.2, 4.2], grid: true, label: null },
            y: { domain: [-4.2, 4.2], grid: true, label: null },
            marks: [
                Plot.ruleX([0], { stroke: "#bbbbbb" }),
                Plot.ruleY([0], { stroke: "#bbbbbb" }),
                Plot.line(lines, { x: "x", y: "y", z: "id", stroke: "#a23b78", strokeOpacity: 0.45, strokeWidth: 1.5, clip: true }),
                Plot.line(circle, { x: "x", y: "y", stroke: "#aaaaaa", strokeWidth: 1.5 }),
                Plot.line(before, { x: "x", y: "y", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(ellipse, { x: "x", y: "y", stroke: "#6f5cbd", strokeWidth: 2 }),
                Plot.dot(dots, { x: "x", y: "y", fill: "#a23b78", r: 4.5 }),
                Plot.text(dots, { x: "x", y: "y", text: "label", fill: "#a23b78", dx: 11, dy: -11, fontSize: 14, fontWeight: "bold",
                                  stroke: "white", strokeWidth: 4, paintOrder: "stroke" }),
                Plot.arrow(image, { x1: 0, y1: 0, x2: "x", y2: "y", stroke: "#222222", strokeWidth: 2.5 }),
                Plot.arrow(probe, { x1: 0, y1: 0, x2: "x", y2: "y", stroke: "#246bce", strokeWidth: 3 }),
            ],
        })
        """,
        variables={
            "lines": _lines,
            "circle": rows(unit_circle()),
            "before": rows(apply_map(mat(_s0["a"], _s0["b"], _s0["b"], _s0["d"]), unit_circle())),
            "ellipse": rows(apply_map(mat(_s["a"], _s["b"], _s["b"], _s["d"]), unit_circle())),
            "dots": _dots,
            "image": rows([_image]) if np.hypot(*_image) > 1e-9 else [],
            "probe": rows([_vec]),
        },
        width=430,
        height=430,
    )
    if abs(_turn) < 0.5:
        _status = rf"So $v$ is almost an eigenvector: $A\,v \approx {num(_rq)}\,v$."
    elif abs(_turn) > 179.5:
        _status = rf"So $v$ is almost an eigenvector with a negative eigenvalue: $A\,v \approx {num(_rq)}\,v$."
    else:
        _status = "So $A$ turns $v$, and this $v$ is no eigenvector."
    mo.vstack(
        [
            stretch,
            mo.hstack(
                [
                    _plot,
                    mo.md(
                        rf"""
                        $v = ({num(_vec[0])}, {num(_vec[1])})$ and $A\,v = ({num(_image[0])}, {num(_image[1])})$.
                        The angle from $v$ to $A\,v$ is ${_turn:.1f}^\circ$. {_status}

                        Eigenvector 1 points along ${_t1:.1f}^\circ$, with $\lambda_1 = {num(eig[0])}$.
                        Eigenvector 2 points along ${_t2:.1f}^\circ$, with $\lambda_2 = {num(eig[1])}$.

                        Gray: the unit circle. Purple: its image under $A$. Blue: $v$. Black: $A\,v$.
                        Pink: the eigenvector lines, with dots at $\lambda_1$ and $\lambda_2$ times the unit eigenvectors.
                        Dashed gray: the image before your last drag.
                        """
                    ),
                ],
                align="center",
                gap=1.5,
                widths=[1, 1.15],
            ),
        ],
        gap=0.6,
    )
    return (eig,)


@app.cell(hide_code=True)
def _(eig, mo, stretch):
    _s = stretch.values
    _det = det2(_s["a"], _s["b"], _s["b"], _s["d"])
    if eig[1] > 1e-9:
        _cov = (rf"Both are positive, as for a covariance matrix. `estimate_normals` would report the flatness "
                rf"$\lambda_2 / \lambda_1 = {eig[1] / eig[0]:.2f}$. A value near 0 means a straight wall.")
    else:
        _cov = r"One eigenvalue is zero or negative, so this $A$ cannot be a covariance matrix."
    mo.md(rf"""
    **Analogy.** Pull a sheet of rubber with both hands. A line along your pull only gets longer.
    A line across the pull only gets shorter. A line at a slant also turns towards the pull.

    **Do.** Predict first, then drag to check:

    1. Predict the angle at which $A\,v$ lines up with $v$. Then drag $\varphi$ until the turn reads $0^\circ$.
    2. Set $b = 0$. Which directions keep their line now, and what are their $\lambda$?
    3. Set $d = 0.5$ and $b = 1.5$, so that $b^2 > a\,d$. Predict the signs of $\lambda_2$ and of $\det A$.

    **Observe.** The eigenvalues add up to the trace: ${num(eig[0], 2, True)} + {num(eig[1], 2, True)} = a + d = {num(_s["a"] + _s["d"])}$.
    Their product is the determinant: ${num(eig[0], 2, True)} \cdot {num(eig[1], 2, True)} = ad - b^2 = {num(_det)}$.
    {_cov}
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Every matrix turns, stretches, turns: $A = U\,\Sigma\,V^\top$

    Any matrix, symmetric or not, maps the unit circle to an ellipse, perhaps a flat one.
    The singular value decomposition $A = U\,\Sigma\,V^\top$ says how.
    First $V^\top$ turns the plane, so the input direction $v_1$ lands on the $x$ axis.
    Then $\Sigma = \operatorname{diag}(\sigma_1, \sigma_2)$ stretches along the two axes.
    Last, $U$ turns the result, so the ellipse axes point along $u_1$ and $u_2$.
    The singular values $\sigma_1 \ge \sigma_2 \ge 0$ are the half-axes of the ellipse.
    Here you build $A$ from its parts, with $U = R(\theta_U)$, $V = R(\theta_V)$ and the rotation matrix $R$ of sheet 01.
    The ranges of the two stretches never overlap, so $\sigma_1 \ge \sigma_2$ always holds.
    Two rotations only build maps with $\det A > 0$. A mirror map needs a reflection in $U$ or $V$.
    ICP in sheet 10 goes the other way. It takes the SVD of a matrix from data and keeps $R = U\,V^\top$.
    Strang covers the SVD in chapter 7. Deck `18-icp` pages 9 and 10 and Arun, Huang and Blostein (1987) show the ICP use.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, WEIGHT, mo):
    _angle = {"min_value": -180, "max_value": 180, "step": 5, "digits": 0, "color": MODEL}
    parts = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"A = U\,\Sigma\,V^\top = R(\note{nu}{\tangle{tu}}^\circ)\,"
                r"\begin{pmatrix} \note{ns1}{\tangle{s1}} & 0 \\ 0 & \note{ns2}{\tangle{s2}} \end{pmatrix}"
                r"\,R(\note{nv}{\tangle{tv}}^\circ)^\top"
            ),
            parameters={
                "tu": {"value": 75, **_angle},
                "s1": {"value": 2.0, "min_value": 1.0, "max_value": 3.0, "step": 0.1, "digits": 1, "color": WEIGHT},
                "s2": {"value": 0.5, "min_value": 0.1, "max_value": 1.0, "step": 0.05, "digits": 2, "color": WEIGHT},
                "tv": {"value": 30, **_angle},
            },
            notes={
                "nu": {"text": "turn of $U$: where $u_1$ points", "side": "top"},
                "ns1": {"text": "longest stretch, along $v_1$", "side": "top"},
                "ns2": {"text": "shortest stretch, along $v_2$", "side": "bottom"},
                "nv": {"text": "turn of $V$: where $v_1$ points", "side": "bottom"},
            },
            theme="light",
        )
    )
    return (parts,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, parts):
    _p, _p0 = parts.values, parts.committed_values
    built = from_svd(_p["tu"], _p["s1"], _p["s2"], _p["tv"])
    sigmas = singular_values_2x2(built)
    _tv = math.radians(_p["tv"])
    _shapes = svd_stages(_p["tu"], _p["s1"], _p["s2"], _p["tv"], unit_circle())
    _arrows = svd_stages(_p["tu"], _p["s1"], _p["s2"], _p["tv"],
                         [[math.cos(_tv), math.sin(_tv)], [-math.sin(_tv), math.cos(_tv)]])
    _before = svd_stages(_p0["tu"], _p0["s1"], _p0["s2"], _p0["tv"], unit_circle())[3]
    _stages = ["1. unit circle", "2. after Vᵀ", "3. after Σ", "4. after U"]
    _names = [("v₁", "v₂"), ("e₁", "e₂"), ("σ₁e₁", "σ₂e₂"), ("σ₁u₁", "σ₂u₂")]
    _shape_rows, _first, _second, _labels = [], [], [], []
    for _k, _stage in enumerate(_stages):
        _shape_rows += rows(_shapes[_k], stage=_stage)
        _first += rows(_arrows[_k][:1], stage=_stage)
        _second += rows(_arrows[_k][1:], stage=_stage)
        for _tip, _name in zip(_arrows[_k], _names[_k]):     # label a little beyond the arrow tip
            _spot = np.clip(_tip * (1.0 + 0.5 / np.linalg.norm(_tip)), -2.9, 2.9)
            _labels += rows([_spot], stage=_stage, label=_name)
    _plot = ObservablePlot(
        """
        Plot.plot({
            width: 900,
            aspectRatio: 1,
            x: { domain: [-3.3, 3.3], grid: true, label: null, ticks: 5 },
            y: { domain: [-3.3, 3.3], grid: true, label: null, ticks: 5 },
            fx: { domain: stages, label: null },
            marks: [
                Plot.frame({ stroke: "#dddddd" }),
                Plot.ruleX([0], { stroke: "#cccccc" }),
                Plot.ruleY([0], { stroke: "#cccccc" }),
                Plot.line(before, { fx: "stage", x: "x", y: "y", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(shapes, { fx: "stage", x: "x", y: "y", stroke: "#444444", strokeWidth: 1.5 }),
                Plot.arrow(first, { fx: "stage", x1: 0, y1: 0, x2: "x", y2: "y", stroke: "#a23b78", strokeWidth: 3 }),
                Plot.arrow(second, { fx: "stage", x1: 0, y1: 0, x2: "x", y2: "y", stroke: "#a23b78", strokeWidth: 1.5 }),
                Plot.text(labels, { fx: "stage", x: "x", y: "y", text: "label", fill: "#a23b78", fontSize: 12, fontWeight: "bold",
                                    stroke: "white", strokeWidth: 4, paintOrder: "stroke" }),
            ],
        })
        """,
        variables={
            "stages": _stages,
            "shapes": _shape_rows,
            "before": rows(_before, stage=_stages[3]),
            "first": _first,
            "second": _second,
            "labels": _labels,
        },
        width=900,
        height=260,
    )
    mo.vstack(
        [
            parts,
            _plot,
            mo.md(
                rf"""
                $A = \begin{{pmatrix}} {num(built[0, 0])} & {num(built[0, 1])} \\ {num(built[1, 0])} & {num(built[1, 1])} \end{{pmatrix}}$
                comes from your three parts. Derivation 3 takes this $A$ apart again: $\sigma_1 = {sigmas[0]:.3f}$ and $\sigma_2 = {sigmas[1]:.3f}$.
                $R({num(math.degrees(nearest_rotation_angle(built)), 0)}^\circ) = U\,V^\top$ is the rotation closest to $A$. ICP keeps this part.

                Panels from left to right: the unit circle, then the shape after $V^\top$, after $\Sigma$ and after $U$.
                Dark gray: the circle and its images. Pink: the two singular directions, thick for the first.
                Dashed gray in panel 4: the ellipse before your last drag.
                """
            ),
        ],
        gap=0.6,
    )
    return built, sigmas


@app.cell(hide_code=True)
def _(built, mo, sigmas):
    _det = det2(*built.ravel())
    _gap = built[0, 1] - built[1, 0]
    if abs(_gap) < 1e-9:
        _l1, _l2, _ = sym_eigen(built[0, 0], built[0, 1], built[1, 1])
        _sym = rf"$A$ is symmetric now. Its eigenvalues ${num(_l1)}$ and ${num(_l2)}$ equal the singular values up to their sign."
    else:
        _sym = rf"$A_{{12}} - A_{{21}} = {num(_gap)}$, so $A$ is not symmetric. Its singular directions are no eigenvectors."
    mo.md(rf"""
    **Analogy.** A baker turns the dough, rolls it out along the table, and turns it again on the plate.
    Every 2×2 matrix does these three moves to the plane.

    **Do.** Predict first, then drag to check:

    1. Set $\sigma_1 = \sigma_2 = 1$. What kind of map is $A$ now?
    2. Set $\theta_U = \theta_V$. Which directions keep their line, and with which $\lambda$?
    3. Drag $\sigma_2$ to its smallest value. What happens to $\det A$ and to the ellipse?

    **Observe.** Now $\det A = {num(_det, 3)}$ and $\sigma_1 \sigma_2 = {sigmas[0] * sigmas[1]:.3f}$. The area factor is the product of the two stretches.
    The ratio $\sigma_1 / \sigma_2 = {sigmas[0] / sigmas[1]:.1f}$ says how flat the ellipse is.
    {_sym}
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation 1: the determinant is the signed area": mo.md(r"""
            1. The map sends the unit square to the parallelogram with the sides $(a, c)$ and $(b, d)$.
               `test_columns_are_where_the_axes_land` checks the two sides.
            2. Write each side with its length and angle: $(a, c) = r_1(\cos\alpha, \sin\alpha)$ and $(b, d) = r_2(\cos\beta, \sin\beta)$.
            3. Multiply out:

            $$ad - bc = r_1 r_2\,(\cos\alpha \sin\beta - \sin\alpha \cos\beta) = r_1 r_2 \sin(\beta - \alpha).$$

            4. Base times height is $r_1 r_2\,|\sin(\beta - \alpha)|$, so $|ad - bc|$ is the area.
               `test_determinant_is_the_area_of_the_image_square` counts random points inside the image square.
            5. The sign is positive when the second side lies counter-clockwise from the first. Then the map keeps the orientation.
               `test_shoelace_area_matches_the_determinant` checks the sign with the shoelace formula.
            6. A map that first does $B$ and then $A$ scales areas twice, so $\det(AB) = \det A \cdot \det B$.
               `test_area_factors_multiply` checks this product rule.
            """),
            "Derivation 2: eigenvalues from det(A - λI) = 0": mo.md(r"""
            1. $A\,v = \lambda\,v$ means $(A - \lambda I)\,v = 0$ for some $v \neq 0$.
            2. So $A - \lambda I$ squashes a whole direction to zero. Its area factor must be zero:

            $$\det(A - \lambda I) = (a - \lambda)(d - \lambda) - bc = \lambda^2 - (a + d)\,\lambda + (ad - bc) = 0.$$

            3. The roots are $\lambda = \tfrac{1}{2}\operatorname{tr} A \pm \sqrt{\tfrac{1}{4}(\operatorname{tr} A)^2 - \det A}$, with $\operatorname{tr} A = a + d$.
               Their sum is $\operatorname{tr} A$, and their product is $\det A$. `test_eigenvalues_match_numpy` checks both.
            4. For a symmetric matrix ($c = b$) the root term is $\tfrac{1}{4}(a - d)^2 + b^2 \ge 0$. So both eigenvalues are real.
            5. Write $A = R(\theta)\operatorname{diag}(\lambda_1, \lambda_2)R(\theta)^\top$ and compare the entries:
               $a - d = (\lambda_1 - \lambda_2)\cos 2\theta$ and $2b = (\lambda_1 - \lambda_2)\sin 2\theta$.
               So the eigenvector of $\lambda_1$ has the angle $\theta_1 = \tfrac{1}{2}\operatorname{atan2}(2b,\ a - d)$, and the second one is perpendicular.
               `test_eigen_closed_form_matches_a_brute_force_scan` scans 200,001 directions for $A\,v \parallel v$.
            6. A rotation $R(\theta)$ has $\operatorname{tr} = 2\cos\theta$ and $\det = 1$, so the root term is $-\sin^2\theta$.
               For $\theta \neq 0, \pi$ the term is negative: no real eigenvector. `test_rotation_has_no_real_eigenvector` checks this.
            7. Apply $A$ again and again. Almost every start direction turns towards the eigenvector of the largest $|\lambda|$.
               `test_power_iteration_finds_the_top_eigenvector` checks this.
            """),
            "Derivation 3: the SVD of a 2×2 matrix": mo.md(r"""
            1. $A^\top A$ is symmetric, and $A = U\,\Sigma\,V^\top$ gives $A^\top A = V\,\Sigma^2\,V^\top$.
               So the columns of $V$ are the eigenvectors of $A^\top A$, and $\sigma_1^2, \sigma_2^2$ are its eigenvalues.
            2. Two facts give them without a solver:

            $$\sigma_1^2 + \sigma_2^2 = \operatorname{tr}(A^\top A) = a^2 + b^2 + c^2 + d^2 = S, \qquad \sigma_1 \sigma_2 = |\det A|.$$

            3. So $\sigma_1^2 = \tfrac{1}{2}\big(S + \sqrt{S^2 - 4 \det^2 A}\big)$ and $\sigma_2 = |\det A| / \sigma_1$.
               `test_closed_form_singular_values_match_numpy` compares them with LAPACK.
            4. The length $|A\,v|$ of a unit vector $v$ runs from $\sigma_2$ to $\sigma_1$. These are the half-axes of the ellipse.
               `test_singular_values_are_the_longest_and_shortest_stretch` measures $|A\,v|$ for 200,001 directions.
            5. For a rotation $R$, $\lVert A - R \rVert^2 = \lVert A \rVert^2 + 2 - 2\operatorname{tr}(R^\top A)$.
               So the closest rotation makes $\operatorname{tr}(R^\top A) = \operatorname{tr}(V^\top R^\top U\,\Sigma)$ as large as possible.
            6. With $V^\top R^\top U = R(\psi)$ this trace is $(\sigma_1 + \sigma_2)\cos\psi$. It peaks at $\psi = 0$, so $R = U\,V^\top$.
               Arun, Huang and Blostein (1987) use this step for point sets. `test_nearest_rotation_is_u_v_transpose` searches 360,001 angles.
            7. If $\det(U\,V^\top) = -1$, this $R$ mirrors. Sheet 10 then flips the last singular direction (Umeyama, 1991).
            8. `test_svd_of_the_built_matrix_returns_its_parts` and `test_three_moves_give_the_map` check the three moves of section 3.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _a, _b, _d = 3.0, 1.0, 3.0
    _l1, _l2, _t1 = sym_eigen(_a, _b, _d)
    _s1, _s2 = singular_values_2x2(mat(_a, _b, _b, _d))
    _det = det2(_a, _b, _b, _d)
    mo.vstack(
        [
            mo.md(rf"""
            ## 4. Teach back

            **Teach back.** A robot meets the matrix $A = \begin{{pmatrix}} {_a:g} & {_b:g} \\ {_b:g} & {_d:g} \end{{pmatrix}}$.
            What area does the unit square get? Which directions keep their line, and with which $\lambda$?
            What are $\sigma_1$ and $\sigma_2$? Answer aloud before you open the answer.
            """),
            mo.accordion(
                {
                    "Answer": mo.md(rf"""
                    $\det A = {_a:g} \cdot {_d:g} - {_b:g} \cdot {_b:g} = {_det:g}$, so the square gets the area ${_det:g}$.
                    The directions at ${math.degrees(_t1):g}^\circ$ and ${math.degrees(_t1) + 90.0:g}^\circ$ keep their line, with $\lambda_1 = {_l1:g}$ and $\lambda_2 = {_l2:g}$.
                    $A$ is symmetric with positive eigenvalues, so $U = V$ and $\sigma_1 = {_s1:g}$, $\sigma_2 = {_s2:g}$.
                    Check: $\lambda_1 \lambda_2 = {_l1 * _l2:g} = \det A$. `test_teach_back_numbers` checks every number here.
                    """)
                }
            ),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread sections 1 and 2 and derivation 2.
            Then read Strang, *Introduction to Linear Algebra* (5th edition), sections 5.3, 6.1 and 6.4.
            For the rotation matrix, read deck `01-transformations` pages 2 to 4 of the Freiburg course (private copy).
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
