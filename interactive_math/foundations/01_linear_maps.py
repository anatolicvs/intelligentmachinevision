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

    Shoelace formula (O'Rourke, Computational Geometry in C, section 1.3):
    1/2 sum_i (x_i y_{i+1} - x_{i+1} y_i). Positive for counter-clockwise corners.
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
def eigenvector_angle(a, b, c, d, lam):
    """Angle in degrees, in [0, 180), of the eigenvector line of [[a, b], [c, d]] for the real eigenvalue lam.

    The first row of (A - lam I) v = 0 gives v = (b, lam - a). If that row is zero, the second row gives v = (lam - d, c).
    """
    v = (b, lam - a) if math.hypot(b, lam - a) > 1e-12 else (lam - d, c)
    return math.degrees(math.atan2(v[1], v[0])) % 180.0


@app.function
def sym_eigen(a, b, d):
    """Eigenvalues lam1 >= lam2 and the eigenvector angle of the symmetric matrix [[a, b], [b, d]].

    lam = (a + d)/2 +- sqrt(((a - d)/2)^2 + b^2), always real.
    If lam1 > lam2, the eigenvector of lam1 points along theta1 = atan2(2 b, a - d) / 2 (radians),
    and the eigenvector of lam2 is perpendicular to it. If lam1 = lam2, then A = lam1 I: every direction
    is an eigenvector, and theta1 = 0 is one choice. Returns (lam1, lam2, theta1).
    """
    mean, radius = 0.5 * (a + d), math.hypot(0.5 * (a - d), b)
    return mean + radius, mean - radius, 0.5 * math.atan2(2.0 * b, a - d)


@app.function
def probe(a, b, d, phi_deg):
    """The test arrow v = (cos phi, sin phi) and its image A v for A = [[a, b], [b, d]].

    Returns (v, A v, turn, stretch). The turn is the angle from v to A v in degrees, in (-180, 180].
    At an eigenvector the turn is 0 for lambda > 0 and 180 for lambda < 0.
    For lambda = 0, A v = 0 and the turn is undefined: probe returns nan.
    The stretch v . A v equals lambda at an eigenvector, also for lambda <= 0.
    """
    phi = math.radians(phi_deg)
    v = np.array([math.cos(phi), math.sin(phi)])
    av = mat(a, b, b, d) @ v
    stretch = float(v @ av)
    if math.hypot(av[0], av[1]) <= 1e-12 * max(1.0, abs(a) + abs(b) + abs(d)):
        return v, av, math.nan, stretch
    turn = math.degrees(math.atan2(v[0] * av[1] - v[1] * av[0], stretch))
    return v, av, (180.0 if turn <= -180.0 else turn), stretch


@app.function
def eigen_verdict(a, b, d, phi_deg, tol_deg=0.5):
    """Does the test arrow at phi_deg lie on an eigenvector line of A = [[a, b], [b, d]]?

    Returns (kind, k, lam, gap). kind "all": lam1 = lam2, so A = lam I and every direction is an eigenvector.
    Else gap is the angle in degrees from v to the nearest eigenvector line k (1 or 2), whose eigenvalue is lam.
    kind is "on" for gap <= tol_deg (half a step of phi on the slider) and "off" otherwise.
    The verdict uses gap, not the turn of probe(): near the line of the smaller |lambda| the turn
    changes |lambda1 / lambda2| times faster (turn_rates), and for lambda = 0 the turn is undefined.
    """
    lam1, lam2, theta1 = sym_eigen(a, b, d)
    if lam1 - lam2 <= 1e-9:
        return "all", 0, lam1, 0.0
    t1 = math.degrees(theta1)
    gap1 = abs(math.remainder(phi_deg - t1, 180.0))
    gap2 = abs(math.remainder(phi_deg - t1 - 90.0, 180.0))
    k, lam, gap = (1, lam1, gap1) if gap1 <= gap2 else (2, lam2, gap2)
    return ("on" if gap <= tol_deg else "off"), k, lam, gap


@app.function
def turn_rates(a, b, d):
    """How fast the turn from v to A v changes with phi at the two eigenvector lines of A = [[a, b], [b, d]].

    Put v at the small angle e from the line of lam_k, with the unit eigenvectors q_k and q_j.
    Then A v = lam_k cos(e) q_k + lam_j sin(e) q_j, so the turn is about (lam_j / lam_k - 1) e.
    Returns (rate at line 1, rate at line 2) in degrees per degree. A rate is inf where its eigenvalue is 0.
    """
    lam1, lam2, _ = sym_eigen(a, b, d)
    rate1 = lam2 / lam1 - 1.0 if abs(lam1) > 1e-12 else math.inf
    rate2 = lam1 / lam2 - 1.0 if abs(lam2) > 1e-12 else math.inf
    return rate1, rate2


@app.function
def covariance_kind(lam1, lam2, tol=1e-9):
    """Which point set has a covariance matrix with the eigenvalues lam1 >= lam2?

    The eigenvalue of the unit eigenvector u is u^T C u, the mean square of the spread along u. So it is never negative.
    Returns "spread" (both > 0: points spread in two directions), "line" (lam2 = 0 < lam1: points on one
    straight line, a perfect wall), "point" (both 0: all points at one spot) or "none" (lam2 < 0: no covariance matrix).
    """
    if lam2 < -tol:
        return "none"
    if lam1 <= tol:
        return "point"
    return "line" if lam2 <= tol else "spread"


@app.function
def from_svd(theta_u_deg, s1, s2, theta_v_deg):
    """A = U Sigma V^T with U = R(theta_u), Sigma = diag(s1, s2) and V = R(theta_v), angles in degrees."""
    return rot(math.radians(theta_u_deg)) @ np.diag([s1, s2]) @ rot(math.radians(theta_v_deg)).T


@app.function
def svd_symmetry(theta_u_deg, theta_v_deg):
    """Is A = R(theta_u) diag(s1, s2) R(theta_v)^T symmetric? Valid for any s1 + s2 > 0.

    Put delta = theta_u - theta_v. A^T = A requires sin(delta) (s1 + s2) = 0, so delta is a multiple of 180 degrees.
    Returns "same" for delta = 0 (U = V, so A v1 = s1 v1 and A v2 = s2 v2), "flipped" for delta = 180
    (U = -V, so A v1 = -s1 v1 and A v2 = -s2 v2), and None if A is not symmetric.
    """
    delta = math.remainder(theta_u_deg - theta_v_deg, 360.0)
    if abs(delta) < 1e-9:
        return "same"
    return "flipped" if abs(abs(delta) - 180.0) < 1e-9 else None


@app.function
def svd_stages(theta_u_deg, s1, s2, theta_v_deg, points):
    """The points (n, 2) after each move of A = U Sigma V^T: [start, after V^T, after Sigma, after U]."""
    start = np.asarray(points, dtype=float)
    after_vt = apply_map(rot(math.radians(theta_v_deg)).T, start)
    after_sigma = apply_map(np.diag([s1, s2]), after_vt)
    return [start, after_vt, after_sigma, apply_map(rot(math.radians(theta_u_deg)), after_sigma)]


@app.function
def singular_values_2x2(A):
    """sigma1 >= sigma2 >= 0 of a 2x2 matrix [[a, b], [c, d]] in closed form.

    sigma1^2 + sigma2^2 = S, the sum of the squared entries, and sigma1 sigma2 = |det A|.
    So sigma1^2 = (S + sqrt(S^2 - 4 det^2)) / 2. Near sigma1 = sigma2 this root subtracts two close numbers.
    The factors S - 2 det = (a - d)^2 + (b + c)^2 and S + 2 det = (a + d)^2 + (b - c)^2 avoid that:
    sigma1 = (|(a + d, b - c)| + |(a - d, b + c)|) / 2. Then sigma2 = |det A| / sigma1.
    """
    a, b, c, d = np.asarray(A, dtype=float).ravel()
    s1 = 0.5 * (math.hypot(a + d, b - c) + math.hypot(a - d, b + c))
    return s1, (abs(det2(a, b, c, d)) / s1 if s1 > 0.0 else 0.0)


@app.function
def nearest_rotation_angle(A):
    """Angle (radians) of the rotation R closest to A: the smallest sum of squared entries of A - R.

    R(t) maximizes trace(R^T A) = cos t (A11 + A22) + sin t (A21 - A12), so t = atan2(A21 - A12, A11 + A22).
    For det A > 0 this R equals U V^T of the SVD: the rotation that ICP keeps (sheet 10).
    """
    A = np.asarray(A, dtype=float)
    return math.atan2(A[1, 0] - A[0, 1], A[0, 0] + A[1, 1])


@app.function
def fold_normalization(W, b, mean, std):
    """Fold the input normalization x_hat = (x - mean) / std into the layer y = W x_hat + b.

    With D = diag(1 / std): y = W D (x - mean) + b = (W D) x + (b - W D mean).
    Column j of W D is column j of W divided by std_j. Returns (W', b') with W' = W D and b' = b - W' mean.
    """
    W_fold = np.asarray(W, dtype=float) / np.asarray(std, dtype=float)[None, :]
    return W_fold, np.asarray(b, dtype=float) - W_fold @ np.asarray(mean, dtype=float)


@app.function
def fold_action_scale(W, b, scale, default):
    """Fold the joint target q = default + scale * a into the last layer a = W h + b.

    q = (diag(scale) W) h + (default + scale * b): row i of W and entry i of b are multiplied by scale_i.
    Returns (W', b').
    """
    s = np.asarray(scale, dtype=float)
    return s[:, None] * np.asarray(W, dtype=float), np.asarray(default, dtype=float) + s * np.asarray(b, dtype=float)


@app.function
def small_policy():
    """A policy with two sensors, two hidden units and two joints (ours), for derivation 4.

    Sensor 1 is a joint angle in rad, sensor 2 a joint speed in rad/s: their spreads differ by a factor of 15.
    """
    return {
        "mean": np.array([0.1, 0.0]), "std": np.array([0.2, 3.0]),
        "W1": mat(1.2, -0.4, 0.5, 0.9), "b1": np.array([0.1, -0.2]),
        "W2": mat(0.8, -0.3, 0.2, 1.1), "b2": np.array([0.05, 0.0]),
        "scale": np.array([0.25, 0.5]), "default": np.array([0.3, -0.6]),
        "x": np.array([0.35, 1.5]),
    }


@app.function
def run_policy(p, x, folded=False):
    """Joint targets of the policy p for the sensor vector x.

    folded=False: normalize, layer 1, tanh, layer 2, then q = default + scale * a (three steps around the network).
    folded=True: the same network with fold_normalization and fold_action_scale applied to its two matrices.
    """
    x = np.asarray(x, dtype=float)
    if folded:
        W1, b1 = fold_normalization(p["W1"], p["b1"], p["mean"], p["std"])
        W2, b2 = fold_action_scale(p["W2"], p["b2"], p["scale"], p["default"])
        return W2 @ np.tanh(W1 @ x + b1) + b2
    a = p["W2"] @ np.tanh(p["W1"] @ ((x - p["mean"]) / p["std"]) + p["b1"]) + p["b2"]
    return p["default"] + p["scale"] * a


@app.function
def inertia_of_points(points, masses):
    """Inertia tensor about the centre of mass: I = sum_i m_i (|r_i|^2 1 - r_i r_i^T), r_i measured from the centre.

    Landau and Lifshitz, Mechanics (3rd edition), section 32.
    """
    p = np.asarray(points, dtype=float)
    m = np.asarray(masses, dtype=float)
    r = p - (m @ p) / m.sum()
    return np.sum(m * np.sum(r * r, axis=1)) * np.eye(3) - (m[:, None] * r).T @ r


@app.function
def mass_spread(I):
    """The mass spread C = sum_i m_i r_i r_i^T behind an inertia tensor: C = tr(I)/2 1 - I.

    I = tr(C) 1 - C, so tr(I) = 2 tr(C). C is a covariance matrix times the mass.
    """
    I = np.asarray(I, dtype=float)
    return 0.5 * np.trace(I) * np.eye(3) - I


@app.function
def inertia_verdict(I, rel_tol=1e-9):
    """Principal moments, mass spreads along the principal axes and a verdict for a symmetric 3x3 matrix I.

    The principal moments are the eigenvalues of I, ascending. The spread along principal axis k is
    c_k = (I_i + I_j - I_k) / 2, an eigenvalue of mass_spread(I). Verdict, in the order of the rp1 model audit
    (integrations/rp1/audit_models.py, _inertia_problem): "not positive definite" if the smallest moment is <= 0,
    "triangle rule broken" if I_1 + I_2 < I_3 (1 - rel_tol), else "flat" if the smallest spread is about 0, else "valid".
    """
    moments = np.linalg.eigvalsh(np.asarray(I, dtype=float))
    spreads = 0.5 * moments.sum() - moments
    if moments[0] <= 0.0:
        return moments, spreads, "not positive definite"
    if moments[0] + moments[1] < moments[2] * (1.0 - rel_tol):
        return moments, spreads, "triangle rule broken"
    return moments, spreads, ("flat" if spreads.min() <= rel_tol * moments[2] else "valid")


@app.function
def box_inertia(m, a, b, c):
    """Inertia of a solid box of mass m with the side lengths a, b, c about its centre: m/12 diag(b²+c², a²+c², a²+b²)."""
    return m / 12.0 * np.diag([b * b + c * c, a * a + c * c, a * a + b * b])


@app.function
def inertia_examples():
    """The bodies of derivation 5 (ours): (mass kg, sides m) of a box and a plate, the turn in degrees, a hand-typed tensor."""
    return {"box": (2.0, 0.3, 0.2, 0.1), "turn": (35.0, 50.0), "plate": (1.0, 0.4, 0.3, 0.0), "typed": (0.010, 0.012, 0.030)}


@app.function
def turned_3d(I, yaw_deg, pitch_deg):
    """R I R^T for R = R_z(yaw) R_y(pitch): the same body, turned. Its diagonal changes; its eigenvalues do not."""
    y, t = math.radians(yaw_deg), math.radians(pitch_deg)
    rz = np.array([[math.cos(y), -math.sin(y), 0.0], [math.sin(y), math.cos(y), 0.0], [0.0, 0.0, 1.0]])
    ry = np.array([[math.cos(t), 0.0, math.sin(t)], [0.0, 1.0, 0.0], [-math.sin(t), 0.0, math.cos(t)]])
    R = rz @ ry
    return R @ np.asarray(I, dtype=float) @ R.T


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
         "|det A| is the factor by which A scales every area. A negative sign means A mirrors the plane. "
         "det A = 0 means A squashes it flat."),
        ("How do you find the eigenvalues of a 2x2 matrix, and what are their sum and product?",
         "Solve det(A - lambda I) = $\\lambda^{2}$ - (a + d) lambda + (ad - bc) = 0. The sum is the trace a + d, the product is det A."),
        ("Why does a rotation by 90 degrees have no real eigenvector?",
         "It turns every direction by 90 degrees, so no line stays put. $\\lambda^{2}$ + 1 = 0 has no real root."),
        ("What does A = U Sigma $V^{\\top}$ do to the unit circle?",
         "$V^{\\top}$ turns it, and Sigma stretches it along the axes. U turns the ellipse. Its half-axes are sigma1 and sigma2. "
         "A mirror map (det A < 0) also flips once, in U or in V."),
        ("Which part of the SVD does ICP keep, and what does the determinant guard do?",
         "ICP keeps R = U $V^{\\top}$, the rotation closest to W, the matrix of the point pairs. If det(U $V^{\\top}$) = -1, R mirrors. "
         "Then ICP flips the last singular direction."),
        ("A policy computes W (x - mu) / sigma + b. Which single layer W' x + b' gives the same output?",
         "W' = W diag(1/sigma): column j of W divided by $\\sigma_{j}$. b' = b - W' mu. "
         "The joint target q = q0 + s * a folds into the last layer the same way: row i times $s_{i}$."),
        ("Why must the principal moments of an inertia tensor satisfy I1 + I2 >= I3?",
         "I = tr(C) 1 - C, with the mass spread C = sum m r $r^{\\top}$. So I1 + I2 - I3 = 2 c3. "
         "c3 is a mass times a mean square spread, so it is never negative."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Matrix times vector, by definition",
         r"By definition, $y = A\,x$ has the entries $y_1 = a\,x_1 + b\,x_2$ and $y_2 = c\,x_1 + d\,x_2$."),
        ("T2", "Parallelogram area: base times height",
         "The area of every parallelogram is its base times its height."),
        ("T3", "Eigenvector: a direction A keeps",
         r"An eigenvector of $A$ is a vector $v \neq 0$ with $A\,v = \lambda\,v$. The number $\lambda$ is its eigenvalue."),
        ("T4", "Rotations keep lengths and angles",
         "Every rotation keeps the length of every vector and the angle between every two vectors."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("C", "Columns: where the axes land", ["T1"]),
        ("D", "Determinant: the area factor", ["C", "T2"]),
        ("E", "Eigenvalues: roots of a quadratic", ["D", "T3"]),
        ("S", "Any matrix: turn, stretch, turn", ["E", "T4"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "A = [[2, 1], [0, 3]] and x = (1, 2). What is A x?",
         "(4, 6)", ["(2, 7)", "(2, 6)"],
         r"Row 1 gives $2 \cdot 1 + 1 \cdot 2 = 4$, row 2 gives $0 \cdot 1 + 3 \cdot 2 = 6$ (T1). "
         "The answer (2, 7) reads the columns as rows. The answer (2, 6) drops the entry b. "
         "If this was new, read Strang, *Introduction to Linear Algebra* (5th edition), section 2.1."),
        ("footing", "A parallelogram has the sides (3, 0) and (1, 2). What is its area?",
         "6", ["6.7", "3"],
         "The base is 3 and the height is 2, so the area is 6 (T2). "
         r"The product of the side lengths, $3 \cdot \sqrt{5} \approx 6.7$, fits only a rectangle. 3 is the area of a triangle. "
         "If this was new, read Euclid, *Elements*, book I, propositions 35 and 41."),
        ("footing", "The rotation R(30°) turns x = (3, 4). How long is R x?",
         "5", ["4.33", "7"],
         r"A rotation keeps every length (T4): $\sqrt{3^2 + 4^2} = 5$ before and after the turn. "
         r"$5 \cos 30^\circ \approx 4.33$ is the shadow of $R\,x$ on $x$, not its length. "
         "If this was new, read [Rotations and transforms](02_rotations_transforms.py), section 1."),
        (1, "You set c = 0 and drag b. What happens to the area of the purple square?",
         "It stays the same", ["It grows with b", "It shrinks with b"],
         r"With $c = 0$, $\det A = a\,d - b \cdot 0 = a\,d$: $b$ drops out. "
         "The square leans over, but its base and height stay (T2). "
         "The answer 'grows' takes the slanted side for the height."),
        (1, "det A = 2 and det B = 3. By which factor does the map A B scale areas?",
         "6", ["5", "3"],
         r"$A\,B$ does $B$ first, then $A$. $B$ scales every area by 3, then $A$ by 2: $3 \cdot 2 = 6$. "
         "Derivation 1, step 6, proves this product rule. "
         "The answer 5 adds the factors, as if the two maps acted side by side."),
        (2, "A symmetric A has the trace a + d = 3 and det A = 2. What are its eigenvalues?",
         "2 and 1", ["3 and 2", "1.5 and 1.5"],
         "The eigenvalues add up to the trace and multiply to the determinant. Here 2 + 1 = 3 and 2 · 1 = 2. "
         "The answer 3 and 2 takes the trace and the determinant themselves. "
         "The answer 1.5 and 1.5 halves the trace but breaks the product."),
        (2, "Wall points spread far along the x axis and little along y. Which eigenvector is the wall normal?",
         "The one of the smaller eigenvalue", ["The one of the larger eigenvalue", "The sum of the two eigenvectors"],
         "The eigenvalue along a unit eigenvector is the mean square spread in that direction. "
         "The small spread lies across the wall: that is the normal, as in `estimate_normals`. "
         "The larger eigenvalue belongs to the direction along the wall."),
        (3, "You set σ1 = σ2 = 1 in section 3. What kind of map is A?",
         "A rotation", ["The identity", "A mirror"],
         r"With $\Sigma = I$, $A = U\,V^\top = R(\theta_U - \theta_V)$: two turns make one turn. "
         r"It is the identity only for $\theta_U = \theta_V$. "
         r"No mirror appears: here $U$ and $V$ are rotations, so $\det A = 1$."),
        (3, "In section 3, σ1 = 2 and σ2 = 0.5. By which factor does A scale areas?",
         "1", ["2.5", "4"],
         r"The rotations $U$ and $V$ keep every area (T4). Only $\Sigma$ scales it: $2 \cdot 0.5 = 1 = \det A$. "
         r"The ratio $\sigma_1 / \sigma_2 = 4$ says how flat the ellipse is, not how large."),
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
def test_probe_turn_and_stretch_match_the_complex_ratio():
    # Independent route: as complex numbers, (A v) / v = (v . A v) + i (v x A v) for |v| = 1.
    # numpy.angle gives its argument. This checks the sign and the wrap of the turn and the sign of the stretch.
    rng = np.random.default_rng(6)
    low, high = [-1.5, -1.5, -1.5, 0.0], [2.5, 1.5, 2.5, 180.0]
    for a, b, d, phi in rng.uniform(low, high, size=(2000, 4)):
        _, av, turn, stretch = probe(a, b, d, phi)
        ratio = complex(*av) / complex(math.cos(math.radians(phi)), math.sin(math.radians(phi)))
        assert -180.0 < turn <= 180.0
        assert abs(math.remainder(turn - math.degrees(np.angle(ratio)), 360.0)) < 1e-9
        assert abs(stretch - ratio.real) < 1e-12


@app.function
def test_probe_and_verdict_at_zero_and_negative_eigenvalues():
    # lambda = 0 at these slider settings: A v = 0 = 0 v. The turn is undefined, but v is an eigenvector.
    for a, b, d, phi in [(1.0, 1.0, 1.0, 135), (2.5, 0.0, 0.0, 90), (1.0, -1.0, 1.0, 45), (0.0, 0.0, 1.0, 180)]:
        _, av, turn, stretch = probe(a, b, d, phi)
        kind, _, lam, gap = eigen_verdict(a, b, d, phi)
        assert np.linalg.norm(av) < 1e-12 and math.isnan(turn) and abs(stretch) < 1e-12
        assert kind == "on" and abs(lam) < 1e-12 and gap < 1e-9
    # lambda < 0: A = -1.5 [[1, 1], [1, 1]] sends v at 45 degrees to -3 v. The turn is 180, the stretch is -3.
    v, av, turn, stretch = probe(-1.5, -1.5, -1.5, 45)
    assert np.allclose(av, -3.0 * v, atol=1e-12) and -180.0 < turn <= 180.0 and abs(turn - 180.0) < 1e-9
    assert abs(stretch + 3.0) < 1e-12 and eigen_verdict(-1.5, -1.5, -1.5, 45)[:2] == ("on", 2)
    # Section 2, Do task 3: a = 2.5, b = 1.5, d = 0.5. At phi = 118 the verdict finds the negative lambda2.
    kind, k, lam, _ = eigen_verdict(2.5, 1.5, 0.5, 118)
    assert (kind, k) == ("on", 2) and lam < 0.0
    assert abs(lam - np.linalg.eigvalsh(mat(2.5, 1.5, 1.5, 0.5))[0]) < 1e-12


@app.function
def test_eigen_verdict_matches_the_residual():
    # Independent route: LAPACK (eigvalsh) gives lambda1 >= lambda2. At the angle g from the line of lambda_k,
    # |A v - lambda_k v| = |lambda1 - lambda2| |sin g|. So "on" must hold exactly when the smaller of the two
    # scaled residuals is below sin(0.5 degrees). Every integer phi is tried, as on the slider.
    limit = math.sin(math.radians(0.5))
    phis = np.arange(181)
    v = np.stack([np.cos(np.radians(phis)), np.sin(np.radians(phis))], axis=1)
    diagonal = [-1.5, -0.5, 0.0, 0.5, 1.0, 2.5]
    for a in diagonal:
        for b in [-1.5, -1.0, -0.3, 0.0, 1.0, 1.5]:
            for d in diagonal:
                A = mat(a, b, b, d)
                low, high = np.linalg.eigvalsh(A)
                av = apply_map(A, v)
                verdicts = [eigen_verdict(a, b, d, phi) for phi in phis]
                if high - low < 1e-9:
                    assert all(kind == "all" for kind, _, _, _ in verdicts) and np.allclose(av, high * v, atol=1e-12)
                    continue
                res = np.stack([np.linalg.norm(av - ref * v, axis=1) for ref in (high, low)], axis=1) / (high - low)
                found = set()
                for (kind, k, lam, _), (r1, r2) in zip(verdicts, res):
                    assert abs(lam - (high, low)[k - 1]) < 1e-12
                    if abs(r1 - r2) > 1e-9:
                        assert k == (1 if r1 < r2 else 2)
                    if abs(min(r1, r2) - limit) > 1e-9:
                        assert (kind == "on") == (min(r1, r2) < limit)
                    if kind == "on":
                        found.add(k)
                assert found == {1, 2}                            # the slider reaches both lines


@app.function
def test_turn_rates_match_a_finite_difference():
    # Central difference of the turn of probe() across each eigenvector line, with a step of 0.001 degrees.
    h = 1e-3
    for a, b, d in [(2.5, 1.0, 1.0), (2.5, 1.5, 0.5), (-1.0, 0.3, 2.0), (0.5, 1.2, -0.5), (-1.5, 0.4, -0.2)]:
        _, _, theta1 = sym_eigen(a, b, d)
        for t, rate in zip([math.degrees(theta1), math.degrees(theta1) + 90.0], turn_rates(a, b, d)):
            up, down = probe(a, b, d, t + h)[2], probe(a, b, d, t - h)[2]
            slope = math.remainder(up - down, 360.0) / (2.0 * h)
            assert abs(slope - rate) < 1e-4 * max(1.0, abs(rate))
    rate1, rate2 = turn_rates(2.5, 1.0, 1.0)                    # the defaults: lambda1 / lambda2 = 3 / 0.5
    assert abs(abs(rate2 / rate1) - 6.0) < 1e-12


@app.function
def test_covariance_kind_of_point_sets():
    # Independent route: numpy.cov of real point sets.
    rng = np.random.default_rng(7)
    t = rng.normal(size=500)
    for points, kind in [(np.stack([t, 0.5 * t], axis=1), "line"),              # a perfectly straight wall
                         (rng.normal(size=(500, 2)) * [2.0, 0.3], "spread"),      # a noisy wall
                         (np.ones((500, 2)), "point")]:                            # all points at one spot
        low, high = np.linalg.eigvalsh(np.cov(points.T))
        assert covariance_kind(high, low) == kind
    # The smallest eigenvalue is a mean square of the spread along its eigenvector, so it is never negative.
    for _ in range(100):
        points = rng.normal(size=(20, 2)) @ rng.normal(size=(2, 2))
        w, u = np.linalg.eigh(np.cov(points.T))
        along = (points - points.mean(axis=0)) @ u[:, 0]
        assert abs(w[0] - along @ along / (len(points) - 1)) < 1e-9 and w[0] > -1e-12
    # Settings of section 2, with the slider limits.
    for (a, b, d), kind in [((2.5, 1.0, 1.0), "spread"), ((2.5, 1.5, 2.5), "spread"), ((1.0, 1.0, 1.0), "line"),
                            ((2.5, 0.0, 0.0), "line"), ((0.0, 0.0, 0.5), "line"), ((0.0, 0.0, 0.0), "point"),
                            ((2.5, 1.5, 0.5), "none"), ((-1.5, -1.5, -1.5), "none"), ((-1.5, 0.0, -0.5), "none")]:
        lam1, lam2, _ = sym_eigen(a, b, d)
        assert covariance_kind(lam1, lam2) == kind


@app.function
def test_eigenvalues_match_numpy():
    # numpy calls LAPACK, an independent algorithm. Its eigenvalues have the sum tr A and the product det A.
    # atol 1e-8: near a double root, the closed form and LAPACK both lose about half of the digits.
    rng = np.random.default_rng(4)
    for a, b, c, d in rng.uniform(-2.0, 2.0, size=(200, 4)):
        lam = np.sort_complex(np.array(eigenvalues_2x2(a, b, c, d)))
        ref = np.sort_complex(np.linalg.eigvals(mat(a, b, c, d)).astype(complex))
        assert np.allclose(lam, ref, atol=1e-8)
        assert abs(ref.sum() - (a + d)) < 1e-9 and abs(ref.prod() - det2(a, b, c, d)) < 1e-9
        lam1, lam2, _ = sym_eigen(a, b, d)
        assert np.allclose([lam2, lam1], np.linalg.eigvalsh(mat(a, b, b, d)), atol=1e-12)


@app.function
def test_eigenvector_angle_solves_a_v_equals_lambda_v():
    rng = np.random.default_rng(8)
    cases = [(1.5, 0.5, 0.0, 1.0), (2.0, 0.0, 0.0, -1.0), (0.0, 1.0, -2.0, -3.0), (2.0, 1.0, 1.0, 2.0)]
    cases += [tuple(m) for m in rng.uniform(-2.0, 2.0, size=(200, 4))]
    for a, b, c, d in cases:
        lam1, lam2 = eigenvalues_2x2(a, b, c, d)
        if abs(lam1.imag) > 0.0 or abs(lam1 - lam2) < 0.1:       # a complex pair, or almost one double root
            continue
        for lam in (lam1.real, lam2.real):
            t = math.radians(eigenvector_angle(a, b, c, d, lam))
            v = np.array([math.cos(t), math.sin(t)])
            assert np.linalg.norm(mat(a, b, c, d) @ v - lam * v) < 1e-9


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
    # lambda = +1 and -1: no |lambda| is the largest, so the direction jumps between two lines forever.
    A = mat(0.0, 1.0, 1.0, 0.0)
    v = np.array([0.6, 0.8])
    for _ in range(200):
        v = A @ v / np.linalg.norm(A @ v)
    w = A @ v / np.linalg.norm(A @ v)
    assert abs(abs(v @ w) - 1.0) > 0.01 and np.allclose(A @ w / np.linalg.norm(A @ w), v, atol=1e-12)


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
    # LAPACK is the reference. The factored form subtracts no two close numbers, so it keeps all digits
    # also at sigma1 = sigma2. There the root of derivation 3, step 3, loses about half of the digits.
    rng = np.random.default_rng(5)
    for A in rng.uniform(-2.0, 2.0, size=(200, 2, 2)):
        assert np.allclose(singular_values_2x2(A), np.linalg.svd(A, compute_uv=False), atol=1e-12)
    for tu in range(-180, 181, 5):
        for tv in range(-180, 181, 35):
            for s in (0.5, 1.0, 2.0):
                assert np.allclose(singular_values_2x2(from_svd(tu, s, s, tv)), [s, s], atol=1e-12)
    assert np.allclose(singular_values_2x2(from_svd(-175, 1.0, 1.0, 115)), [1.0, 1.0], atol=1e-13)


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
def test_svd_symmetry_matches_the_entries():
    # Independent route: the entries A12 and A21 of the built matrix, and A x = lambda x for the columns of V.
    for tu in range(-180, 181, 15):
        for tv in range(-180, 181, 15):
            for s1, s2 in [(2.0, 0.5), (1.0, 1.0), (3.0, 0.1)]:
                A = from_svd(tu, s1, s2, tv)
                kind = svd_symmetry(tu, tv)
                assert (kind is not None) == (abs(A[0, 1] - A[1, 0]) < 1e-9)
                sign = {"same": 1.0, "flipped": -1.0}.get(kind)
                if sign is not None:
                    v1 = np.array([math.cos(math.radians(tv)), math.sin(math.radians(tv))])
                    v2 = np.array([-v1[1], v1[0]])
                    assert np.allclose(A @ v1, sign * s1 * v1, atol=1e-12)
                    assert np.allclose(A @ v2, sign * s2 * v2, atol=1e-12)


@app.function
def test_folded_layers_give_the_same_actions():
    # Independent route: the three steps of run_policy written out with explicit loops over the entries.
    p = small_policy()
    assert np.allclose(run_policy(p, p["x"], folded=True), run_policy(p, p["x"]), atol=1e-14)
    rng = np.random.default_rng(9)
    for n_in, n_hid, n_out in [(2, 2, 2), (5, 4, 3), (7, 16, 4)]:
        q = {"mean": rng.normal(size=n_in), "std": rng.uniform(0.05, 5.0, n_in),
             "W1": rng.normal(size=(n_hid, n_in)), "b1": rng.normal(size=n_hid),
             "W2": rng.normal(size=(n_out, n_hid)), "b2": rng.normal(size=n_out),
             "scale": rng.uniform(0.1, 2.0, n_out), "default": rng.normal(size=n_out)}
        for x in rng.normal(size=(20, n_in)) * 3.0:
            x_hat = [(x[j] - q["mean"][j]) / q["std"][j] for j in range(n_in)]
            h = [math.tanh(sum(q["W1"][i, j] * x_hat[j] for j in range(n_in)) + q["b1"][i]) for i in range(n_hid)]
            a = [sum(q["W2"][i, j] * h[j] for j in range(n_hid)) + q["b2"][i] for i in range(n_out)]
            by_hand = [q["default"][i] + q["scale"][i] * a[i] for i in range(n_out)]
            assert np.allclose(run_policy(q, x), by_hand, atol=1e-12)
            assert np.allclose(run_policy(q, x, folded=True), by_hand, atol=1e-10)
    # Section 1: column j of W D is column j of W over std_j, and the area factors multiply.
    W1f, _ = fold_normalization(p["W1"], p["b1"], p["mean"], p["std"])
    assert np.allclose(W1f[:, 1], p["W1"][:, 1] / p["std"][1], atol=1e-15)
    assert abs(det2(*W1f.ravel()) - det2(*p["W1"].ravel()) / (p["std"][0] * p["std"][1])) < 1e-12


@app.function
def test_inertia_is_the_trace_of_the_spread_minus_the_spread():
    # Independent route: I = sum m [r]_x^T [r]_x with the cross-product matrix [r]_x, for random point clouds.
    rng = np.random.default_rng(10)
    for _ in range(200):
        pts, m = rng.normal(size=(12, 3)) @ rng.normal(size=(3, 3)), rng.uniform(0.1, 2.0, 12)
        r = pts - (m @ pts) / m.sum()
        cross = np.zeros((3, 3))
        for mi, (x, y, z) in zip(m, r):
            k = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
            cross += mi * k.T @ k
        I = inertia_of_points(pts, m)
        assert np.allclose(I, cross, atol=1e-10)
        assert np.allclose(mass_spread(I), (m[:, None] * r).T @ r, atol=1e-10)
        moments, spreads, kind = inertia_verdict(I)
        assert np.allclose(np.sort(spreads), np.linalg.eigvalsh(mass_spread(I)), atol=1e-10)
        assert kind == "valid" and spreads.min() > 0.0                # every real body passes the triangle rule


@app.function
def test_box_inertia_matches_sampled_points():
    # 200,000 uniform points of equal mass in a box. Each diagonal entry is a mean of (y^2 + z^2) / 12-type terms;
    # its relative standard error is below 0.2 %, so the 1.5 % tolerance is more than 7 standard errors (false failure < 1e-12).
    rng = np.random.default_rng(12)
    m, a, b, c = 2.0, 0.3, 0.2, 0.1
    pts = (rng.random((200_000, 3)) - 0.5) * [a, b, c]
    sampled = inertia_of_points(pts, np.full(len(pts), m / len(pts)))
    assert np.allclose(np.diag(sampled), np.diag(box_inertia(m, a, b, c)), rtol=0.015)
    assert np.abs(sampled - np.diag(np.diag(sampled))).max() < 2e-4


@app.function
def test_inertia_verdict_matches_the_rp1_audit_rule_and_ignores_turns():
    I = box_inertia(2.0, 0.3, 0.2, 0.1)
    moments, spreads, kind = inertia_verdict(I)
    assert kind == "valid" and np.allclose(np.sort(spreads), 2.0 / 12.0 * np.array([0.01, 0.04, 0.09]), atol=1e-15)
    turned = turned_3d(I, 35.0, 50.0)
    assert np.abs(turned - np.diag(np.diag(turned))).max() > 1e-3        # a full tensor: the diagonal is not the moments
    assert np.allclose(inertia_verdict(turned)[0], moments, atol=1e-15)
    plate = box_inertia(1.0, 0.4, 0.3, 0.0)                              # zero thickness: I_z = I_x + I_y
    assert inertia_verdict(plate)[2] == "flat" and abs(plate[2, 2] - plate[0, 0] - plate[1, 1]) < 1e-15
    assert inertia_verdict(np.diag([0.01, 0.012, 0.03]))[2] == "triangle rule broken"
    assert inertia_verdict(np.diag([-0.01, 0.02, 0.025]))[2] == "not positive definite"
    # The rule of integrations/rp1/audit_models.py on diagonal tensors, written out.
    rng = np.random.default_rng(11)
    for d in rng.uniform(-0.2, 1.0, size=(500, 3)):
        v = np.sort(d)
        audit = "not positive definite" if v[0] <= 0 else ("triangle rule broken" if v[0] + v[1] < v[2] * (1 - 1e-9) else "ok")
        assert (inertia_verdict(np.diag(d))[2] in ("valid", "flat")) == (audit == "ok")


@app.function
def test_teach_back_numbers():
    lam1, lam2, theta1 = sym_eigen(3.0, 1.0, 3.0)
    assert det2(3.0, 1.0, 1.0, 3.0) == 8.0
    assert abs(lam1 - 4.0) < 1e-12 and abs(lam2 - 2.0) < 1e-12 and abs(math.degrees(theta1) - 45.0) < 1e-12
    assert np.allclose(singular_values_2x2(mat(3.0, 1.0, 1.0, 3.0)), [4.0, 2.0], atol=1e-12)
    # The shear B of section 1: eigenvalues 1.5 and 1 on lines at 0 and 135 degrees, which are not perpendicular.
    B = (1.5, 0.5, 0.0, 1.0)
    assert np.allclose(sorted(lam.real for lam in eigenvalues_2x2(*B)), [1.0, 1.5], atol=1e-12)
    assert abs(eigenvector_angle(*B, 1.5)) < 1e-12 and abs(eigenvector_angle(*B, 1.0) - 135.0) < 1e-12
    s1, s2 = singular_values_2x2(mat(*B))
    assert np.allclose([s1, s2], np.linalg.svd(mat(*B), compute_uv=False), atol=1e-12)
    assert (f"{s1:.2f}", f"{s2:.2f}") == ("1.63", "0.92") and abs(s1 * s2 - det2(*B)) < 1e-12


@app.function
def test_quiz_answers():
    # Footing: A x by the row formula, and the two misreadings (columns as rows, entry b dropped).
    assert np.allclose(apply_map(mat(2.0, 1.0, 0.0, 3.0), [[1.0, 2.0]]), [[4.0, 6.0]], atol=1e-15)
    assert np.allclose(apply_map(mat(2.0, 0.0, 1.0, 3.0), [[1.0, 2.0]]), [[2.0, 7.0]], atol=1e-15)
    assert np.allclose(apply_map(mat(2.0, 0.0, 0.0, 3.0), [[1.0, 2.0]]), [[2.0, 6.0]], atol=1e-15)
    # Footing: the parallelogram with the sides (3, 0) and (1, 2), its side lengths and the triangle on the same sides.
    sides = np.array([[0.0, 0.0], [3.0, 0.0], [4.0, 2.0], [1.0, 2.0]])
    assert abs(shoelace_area(sides) - 6.0) < 1e-12 and abs(det2(3.0, 1.0, 0.0, 2.0) - 6.0) < 1e-12
    assert f"{3.0 * math.hypot(1.0, 2.0):.1f}" == "6.7" and abs(shoelace_area(sides[[0, 1, 3]]) - 3.0) < 1e-12
    # Footing: R(30 degrees) keeps the length 5 of (3, 4); 5 cos 30 degrees is 4.33, the sum of the coordinates is 7.
    turned = rot(math.radians(30.0)) @ np.array([3.0, 4.0])
    assert abs(np.linalg.norm(turned) - 5.0) < 1e-12 and f"{5.0 * math.cos(math.radians(30.0)):.2f}" == "4.33"
    # Section 1: with c = 0 the area factor does not depend on b; the product rule gives 2 * 3 = 6.
    assert all(abs(det2(1.5, b, 0.0, 1.0) - 1.5) < 1e-12 for b in np.linspace(-2.0, 2.0, 41))
    A, B = mat(2.0, 0.7, 0.0, 1.0), mat(1.0, 0.0, -0.4, 3.0)
    assert abs(det2(*A.ravel()) - 2.0) < 1e-12 and abs(det2(*B.ravel()) - 3.0) < 1e-12
    assert abs(det2(*(A @ B).ravel()) - 6.0) < 1e-12
    # Section 2: trace 3 and determinant 2 give the eigenvalues 2 and 1.
    lam1, lam2, _ = sym_eigen(1.5, 0.5, 1.5)
    assert abs(1.5 + 1.5 - 3.0) < 1e-12 and abs(det2(1.5, 0.5, 0.5, 1.5) - 2.0) < 1e-12
    assert abs(lam1 - 2.0) < 1e-12 and abs(lam2 - 1.0) < 1e-12
    # Section 2: points along the x axis. The eigenvector of the smaller eigenvalue is perpendicular to the wall.
    # Seeded. Over seeds, the tilt of line 1 has a standard deviation of about 0.0009 rad; the bound 0.01 is
    # more than 10 of them, so a correct claim fails with a probability far below 1e-12.
    rng = np.random.default_rng(13)
    wall = np.stack([rng.uniform(-2.0, 2.0, 400), rng.normal(0.0, 0.02, 400)], axis=1)
    C = np.cov(wall.T)
    big, small, theta1 = sym_eigen(C[0, 0], C[0, 1], C[1, 1])
    assert big > 100.0 * small and abs(math.sin(theta1)) < 0.01     # line 1 along the wall, line 2 its normal
    # Section 3: sigma1 = sigma2 = 1 gives the rotation R(theta_U - theta_V); sigma1 = 2, sigma2 = 0.5 give det A = 1.
    assert np.allclose(from_svd(75.0, 1.0, 1.0, 30.0), rot(math.radians(45.0)), atol=1e-12)
    assert abs(det2(*from_svd(75.0, 2.0, 0.5, 30.0).ravel()) - 1.0) < 1e-12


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
    # Matrices as maps: determinant, eigenvectors, singular values

    A robot moves laser points between frames with rotation matrices.
    It reads the direction of a wall from the spread of the wall points. It aligns two scans with one matrix factorization.
    Each of these jobs asks what a matrix does to the plane. This notebook answers that question for 2×2 matrices.

    | Where this idea lives in the repository | File |
    |---|---|
    | Rotation matrices move scan points between frames, Freiburg sheet 01 | [`mobile_robotics/sheet01_transforms/`](../../mobile_robotics/sheet01_transforms/README.md) |
    | Your own `se2` builds $R(\theta)$, and your `invert` uses $R^\top$; `run.py --target exercise` runs them | [`sheet01_transforms/exercise.py`](../../mobile_robotics/sheet01_transforms/exercise.py), [`run.py`](../../mobile_robotics/sheet01_transforms/run.py) |
    | The reference solution of sheet 01, to read after your attempt | [`sheet01_transforms/solution.py`](../../mobile_robotics/sheet01_transforms/solution.py) |
    | ICP lesson, Freiburg sheet 10 | [`mobile_robotics/sheet10_icp/`](../../mobile_robotics/sheet10_icp/README.md) |
    | Your own `rigid_transform_svd`: $R = U V^\top$ with the determinant guard | [`sheet10_icp/exercise.py`](../../mobile_robotics/sheet10_icp/exercise.py), [`run.py`](../../mobile_robotics/sheet10_icp/run.py) |
    | Our `rigid_transform_svd`, to read after your attempt | [`sheet10_icp/solution.py`](../../mobile_robotics/sheet10_icp/solution.py) |
    | `estimate_normals`: the wall normal is the eigenvector of the smallest eigenvalue | [`sheet10_icp/helpers.py`](../../mobile_robotics/sheet10_icp/helpers.py) |
    | One exported policy file holds the input normalization and the action scale (derivation 4) | [`integrations/exploy/README.md`](../../integrations/exploy/README.md) |
    | A humanoid model audit checks each inertia tensor: positive moments, triangle rule (derivation 5) | [`integrations/rp1/audit_models.py`](../../integrations/rp1/audit_models.py) |

    Notation: $A = \begin{pmatrix} a & b \\ c & d \end{pmatrix}$ maps the point $x = (x_1, x_2)$ to $y = (y_1, y_2)$.
    Angles in the formulas are in degrees.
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
            A wrong answer names the text to read first.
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
    ## 1. A matrix moves every point: $y = A\,x$ and $\det A = ad - bc$

    A robot must move thousands of scan points into another frame. Can four numbers say where every point lands?
    A 2×2 matrix $A$ moves each point $x = (x_1, x_2)$ of the plane to $y = A\,x$.
    Each new coordinate mixes both old ones: $y_1 = a\,x_1 + b\,x_2$ and $y_2 = c\,x_1 + d\,x_2$ (T1).
    Put in $x = (1, 0)$: the first column $(a, c)$ shows where it lands. The second column $(b, d)$ shows where $(0, 1)$ lands.
    So the unit square becomes the parallelogram with these two columns as sides.
    How much does the map stretch areas? Base times height (T2) gives the area $|\det A|$, with $\det A = ad - bc$.
    A negative $\det A$ means that the map also mirrors the plane.
    Two maps in a row act as one map, with the product of the two matrices.
    Derivation 4 uses this to fold the input scaling of a robot policy into its first layer.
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
                r"y = A\,x, \qquad A = \begin{pmatrix} \note{na}{\tangle{a}} & \note{nb}{\tangle{b}} \\"
                r" \note{nc}{\tangle{c}} & \note{nd}{\tangle{d}} \end{pmatrix}, \qquad \det A = a\,d - b\,c"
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
    elif np.abs(map_a).max() > 1e-9:
        _flip = "The F collapses onto a line, so $A$ squashes the plane flat."
    else:
        _flip = "The F collapses onto the origin, so $A = 0$ squashes the whole plane to one point."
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
                        O'Rourke's *Computational Geometry in C*, section 1.3, derives this formula. {_flip}

                        Purple: the columns of $A$, the image square and the moved grid. Black: the F after the map.
                        Light gray: the square and the F before the map. Dashed gray, while you drag: the image square from before the drag.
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
    **Analogy.** Pin an evenly stretchy rubber grid at the origin, and move the points $(1, 0)$ and $(0, 1)$.
    Every square of the grid becomes the same parallelogram, and a negative $\det A$ turns the grid over.

    **Do.** Predict first, then drag to check:

    1. Set $c = 0$ and drag $b$. The square leans over. Does its area change?
    2. Make the second column twice the first: $a = 1$, $c = 0.5$, $b = 2$, $d = 1$. What area remains?
    3. With $b = c = 0$, drag $a$ below zero. What happens to the letter F?

    **Observe.** Now $\det A = {num(det_a)}$. The corner $(1, 1)$ lands at $({num(_corner[0])}, {num(_corner[1])})$.
    That point is the sum of the two columns, $({num(_sum[0])}, {num(_sum[1])})$, because $A$ keeps sums and multiples.
    Any shape is a set of tiny grid squares, and $A$ scales each of them by $|\det A| = {abs(det_a):.2f}$.
    So this area factor holds for every shape, not only for the square.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_area = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_area])
    return (check_area,)


@app.cell(hide_code=True)
def _(check_area, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_area.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Directions that only stretch: $A\,v = \lambda\,v$

    A robot sees the points of a wall and needs the direction of the wall. Which direction does a matrix single out?
    Section 1 showed that a matrix turns most arrows. A few special directions only stretch: $A\,v = \lambda\,v$.
    Such a $v$ is an eigenvector, and its stretch factor $\lambda$ is the eigenvalue (T3).
    How do you find them? $A - \lambda I$ squashes $v$ to zero, so its area factor $\det(A - \lambda I)$ is 0 (section 1).
    A negative $\lambda$ flips the arrow but keeps it on its line.
    Here $A$ is symmetric, $c = b$, like every covariance matrix.
    If $\lambda_1 \neq \lambda_2$, its two eigenvectors are perpendicular. For $A = \lambda I$, every direction is an eigenvector.
    For wall points, $a$ and $d$ are the spreads along $x$ and $y$. The entry $b$ says how $x$ and $y$ change together.
    The points spread far along the wall and little across it.
    So the eigenvector of the smaller eigenvalue is the wall normal, as in the sheet 10 helper `estimate_normals`.
    The inertia tensor of a rigid body comes from the same kind of spread, the spread of its mass.
    Derivation 5 shows why its eigenvalues must obey a triangle rule.
    Strang covers eigenvalues in sections 6.1 and 6.4.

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
                "phi": {"value": 0, "min_value": 0, "max_value": 180, "step": 1, "digits": 0, "color": STATE,
                        "pixels_per_step": 3},
            },
            notes={
                "na": {"text": "change of $(A v)_1$ per unit $v_1$", "side": "top"},
                "nb": {"text": "change of $(A v)_1$ per unit $v_2$", "side": "top"},
                "nd": {"text": "change of $(A v)_2$ per unit $v_2$", "side": "bottom"},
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
    _kind, _k, _lam, _gap = eigen_verdict(_s["a"], _s["b"], _s["d"], _s["phi"])
    _lines, _dots = [], []
    for _j, (_l, _theta) in enumerate([(eig[0], eig[2]), (eig[1], eig[2] + 0.5 * math.pi)]):
        _dir = np.array([math.cos(_theta), math.sin(_theta)])
        _lines += rows([-6.0 * _dir, 6.0 * _dir], id=f"e{_j}")
        _dots += rows([_l * _dir], label="λ₁" if _j == 0 else "λ₂")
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
    if math.isnan(_turn):
        _angle = r"$A\,v = 0$, so the angle from $v$ to $A\,v$ is undefined."
    elif _kind == "on" and abs(_lam) <= 1e-9:
        _angle = r"$A\,v$ is almost $0$, so the angle from $v$ to $A\,v$ carries no meaning."
    else:
        _angle = rf"The angle from $v$ to $A\,v$ is ${num(_turn, 1)}^\circ$."
    if _kind == "all":
        _status = rf"Here $A = {num(_lam)}\,I$, so every direction is an eigenvector with $\lambda = {num(_lam)}$."
        _eigen_lines = (rf"$\lambda_1 = \lambda_2 = {num(eig[0])}$, so any two perpendicular lines are eigenvector lines. "
                        r"The pink lines show one such pair.")
    else:
        _near = rf"Eigenvector line {_k} is ${num(_gap, 1)}^\circ$ from $v$."
        _almost = "" if _gap < 1e-6 else "almost "
        if _kind == "off":
            _status = _near + r" So $A$ turns $v$, and this $v$ is no eigenvector."
        elif _lam > 1e-9:
            _status = _near + rf" So $v$ is {_almost}an eigenvector: $A\,v \approx {num(_lam)}\,v$."
        elif _lam < -1e-9:
            _status = _near + rf" So $v$ is {_almost}an eigenvector, and $A\,v \approx {num(_lam)}\,v$ points backwards."
        else:
            _status = _near + rf" So $v$ is {_almost}an eigenvector with $\lambda = 0$: $A$ squashes this line to the origin."
        _eigen_lines = (rf"Eigenvector line 1 points along ${num(_t1, 1)}^\circ$, with $\lambda_1 = {num(eig[0])}$. "
                        rf"Eigenvector line 2 points along ${num(_t2, 1)}^\circ$, with $\lambda_2 = {num(eig[1])}$.")
    mo.vstack(
        [
            stretch,
            mo.hstack(
                [
                    _plot,
                    mo.md(
                        rf"""
                        $v = ({num(_vec[0])}, {num(_vec[1])})$ and $A\,v = ({num(_image[0])}, {num(_image[1])})$. {_angle}
                        {_status}

                        {_eigen_lines}

                        Gray: the unit circle. Purple: its image under $A$. Blue: $v$. Black: $A\,v$.
                        Pink: the eigenvector lines, with dots at $\lambda_1$ and $\lambda_2$ times the unit eigenvectors.
                        Dashed gray, while you drag: the image from before the drag.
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
    _spread = covariance_kind(eig[0], eig[1])
    if _spread == "spread":
        _cov = (rf"Both are positive, as for points that spread in two directions. `estimate_normals` would report the flatness "
                rf"$\lambda_2 / \lambda_1 = {num(eig[1] / eig[0])}$. A value near 0 means a straight wall.")
    elif _spread == "line":
        _cov = (rf"$\lambda_2 = 0$: this $A$ is the covariance of points on one straight line, a perfect wall. "
                rf"`estimate_normals` would report the flatness ${num(eig[1] / eig[0])}$.")
    elif _spread == "point":
        _cov = r"Both eigenvalues are 0: this $A$ is the covariance of points that all sit at one spot."
    else:
        _cov = (r"$\lambda_2 < 0$, so this $A$ cannot be a covariance matrix. "
                r"The spread along a line is a mean of squares, so it is never negative.")
    _r1, _r2 = turn_rates(_s["a"], _s["b"], _s["d"])
    if eig[0] - eig[1] > 1e-9 and math.isfinite(_r1) and math.isfinite(_r2):
        _rates = (rf"Near line 1, one degree of $\varphi$ changes the angle from $v$ to $A\,v$ by ${abs(_r1):.2f}^\circ$. "
                  rf"Near line 2 it changes it by ${abs(_r2):.2f}^\circ$, {abs(_r2 / _r1):.1f} times as much.")
    else:
        _rates = ""
    mo.md(rf"""
    **Analogy.** Pull a rubber sheet with both hands.
    Lines along the pull and across it keep their direction, but a slanted line turns towards the pull.

    **Do.** Predict first, then drag to check:

    1. Predict the angle from $v$ to $A\,v$ when $v$ lies on a pink line. Drag $\varphi$ onto each pink line to check.
    2. Set $b = 0$. Which directions keep their line now, and what are their $\lambda$?
    3. Set $d = 0.5$ and $b = 1.5$, so that $b^2 > a\,d$. Predict the signs of $\lambda_2$ and of $\det A$. Then drag $\varphi$ onto line 2.

    **Observe.** The eigenvalues add up to the trace: ${num(eig[0], 2, True)} + {num(eig[1], 2, True)} = a + d = {num(_s["a"] + _s["d"])}$.
    Their product is the determinant: ${num(eig[0], 2, True)} \cdot {num(eig[1], 2, True)} = ad - b^2 = {num(_det)}$.
    {_rates}
    {_cov}
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_eigen = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_eigen])
    return (check_eigen,)


@app.cell(hide_code=True)
def _(check_eigen, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_eigen.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Every matrix turns, stretches, turns, and perhaps mirrors: $A = U\,\Sigma\,V^\top$

    Section 2 found two perpendicular eigenvectors for a symmetric matrix. The shear of section 1 is not symmetric.
    Its eigenvector lines are not perpendicular (teach back). What does such a matrix do to the plane?
    Any matrix, symmetric or not, maps the unit circle to an ellipse, perhaps a flat one.
    The singular value decomposition $A = U\,\Sigma\,V^\top$ says how, in three moves.
    First $V^\top$ turns the plane, so the input direction $v_1$ lands on the $x$ axis.
    Then $\Sigma = \operatorname{diag}(\sigma_1, \sigma_2)$ stretches along the axes by the half-axes $\sigma_1 \ge \sigma_2 \ge 0$ of the ellipse.
    Last, $U$ turns the result, so the ellipse axes point along $u_1$ and $u_2$.
    A mirror map, with $\det A < 0$, needs a reflection in $U$ or $V$.
    ICP in sheet 10 takes the SVD of a matrix from point pairs and keeps the rotation $R = U\,V^\top$.
    Strang covers the SVD in chapter 7. Deck `18-icp` pages 9 and 10 and Arun, Huang and Blostein (1987) show the ICP use.

    Here $U = R(\theta_U)$ and $V = R(\theta_V)$ are rotations, with the matrix $R$ of sheet 01. So $\det A = \sigma_1 \sigma_2 > 0$.
    The rotations keep every length (T4), so only $\Sigma$ changes the shape of the circle.
    The ranges of $\sigma_1$ and $\sigma_2$ meet only at 1, so $\sigma_1 \ge \sigma_2$ always holds.
    """)
    return


@app.cell(hide_code=True)
def _(STATE, TangleLatex, WEIGHT, mo):
    _angle = {"min_value": -180, "max_value": 180, "step": 5, "digits": 0, "color": STATE}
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
        for _tip, _name in zip(_arrows[_k], _names[_k]):
            # Each label sits beside its arrow tip, on the side away from the axes, so it hides no arrowhead.
            _shift = [0.75 if _tip[0] >= -1e-9 else -0.75, 0.3 if _tip[1] >= -1e-9 else -0.3]
            _spot = np.clip(_tip + np.array(_shift), [-2.75, -3.0], [2.75, 3.0])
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
                Dashed gray in panel 4, while you drag: the ellipse from before the drag.
                """
            ),
        ],
        gap=0.6,
    )
    return built, sigmas


@app.cell(hide_code=True)
def _(built, mo, parts, sigmas):
    _p = parts.values
    _det = det2(*built.ravel())
    _kind = svd_symmetry(_p["tu"], _p["tv"])
    _round = abs(sigmas[0] - sigmas[1]) < 1e-9
    _line1, _line2 = num(_p["tv"] % 180.0, 0), num((_p["tv"] + 90.0) % 180.0, 0)
    if _kind is None:
        _sym = (rf"$A_{{12}} - A_{{21}} = {num(built[0, 1] - built[1, 0])}$, so $A$ is not symmetric. "
                r"Its singular directions are no eigenvectors.")
    elif _round:
        _lam = sigmas[0] if _kind == "same" else -sigmas[0]
        _sym = rf"$A = {num(_lam)}\,I$ now, so every direction keeps its line, with $\lambda = {num(_lam)}$."
    elif _kind == "same":
        _sym = (rf"$A$ is symmetric now, with $U = V$. The directions at ${_line1}^\circ$ and ${_line2}^\circ$ keep their line. "
                rf"Their eigenvalues are the singular values ${num(sigmas[0])}$ and ${num(sigmas[1])}$.")
    else:
        _sym = (rf"$A$ is symmetric now, with $U = -V$. The directions at ${_line1}^\circ$ and ${_line2}^\circ$ keep their line but flip. "
                rf"Their eigenvalues are ${num(-sigmas[0])}$ and ${num(-sigmas[1])}$, the singular values with a minus sign.")
    _circle = (r"Here $\sigma_1 = \sigma_2$: the ellipse is a circle, and every direction is a singular direction."
               if _round else "")
    mo.md(rf"""
    **Analogy.** A baker turns the dough, rolls it out along the table, and turns it again on the plate.
    A mirror map, with $\det A < 0$, also flips the dough over once.

    **Do.** Predict first, then drag to check:

    1. Set $\sigma_1 = \sigma_2 = 1$. What kind of map is $A$ now?
    2. Set $\theta_U = \theta_V$. Which directions keep their line, and with which $\lambda$?
    3. Drag $\sigma_2$ to its smallest value. What happens to $\det A$ and to the ellipse?

    **Observe.** Now $\det A = {num(_det, 3)}$ and $\sigma_1 \sigma_2 = {sigmas[0] * sigmas[1]:.3f}$. The area factor is the product of the two stretches.
    The ratio $\sigma_1 / \sigma_2 = {sigmas[0] / sigmas[1]:.1f}$ says how flat the ellipse is. {_circle}
    {_sym}
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_svd = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_svd])
    return (check_svd,)


@app.cell(hide_code=True)
def _(check_svd, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_svd.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    def _pm(M, k=2):
        return r"\begin{pmatrix} " + r" \\ ".join(" & ".join(num(v, k) for v in row) for row in M) + r" \end{pmatrix}"

    _p = small_policy()
    _W1f, _b1f = fold_normalization(_p["W1"], _p["b1"], _p["mean"], _p["std"])
    _q, _q_fold = run_policy(_p, _p["x"]), run_policy(_p, _p["x"], folded=True)
    _gap = float(np.abs(_q - _q_fold).max())
    _agree = "The two results agree in every bit." if _gap == 0.0 else f"They differ by {_gap:.1e} rad, a rounding error."
    _ex = inertia_examples()

    def _cm(sides):
        return " × ".join(f"{100.0 * v:.0f}" for v in sides) + " cm"

    _box = box_inertia(*_ex["box"])
    _turned = turned_3d(_box, *_ex["turn"])
    _bodies = [
        (f"Solid box, {_ex['box'][0]:g} kg, {_cm(_ex['box'][1:])}", _box),
        (f"The same box, turned by {_ex['turn'][0]:g}° and {_ex['turn'][1]:g}°. Diagonal: "
         + ", ".join(f"{v:.4f}" for v in np.diag(_turned)), _turned),
        (f"Plate, {_ex['plate'][0]:g} kg, {_cm(_ex['plate'][1:3])}, no thickness", box_inertia(*_ex["plate"])),
        ("diag(" + ", ".join(f"{v:.3f}" for v in _ex["typed"]) + "), typed by hand", np.diag(_ex["typed"])),
    ]
    _rows = []
    for _name, _I in _bodies:
        _mom, _spr, _kind = inertia_verdict(_I)
        _rows.append(f"| {_name} | {', '.join(f'{v:.4f}' for v in _mom)} | {', '.join(f'{v:.4f}' for v in _spr)} | {_kind} |")
    _inertia_table = ("\n" + " " * 12).join(_rows)  # the indent of the text below, so mo.md can dedent it
    mo.accordion(
        {
            "Derivation 1: the determinant is the signed area": mo.md(r"""
            1. Why look at one square? Every shape is a set of tiny grid squares, and $A$ moves each the same way.
               The map sends the unit square to the parallelogram with the sides $(a, c)$ and $(b, d)$ (T1).
               `test_columns_are_where_the_axes_land` checks the two sides.
            2. Why lengths and angles? Base times height (T2) needs the side lengths and the angle between the sides.
               Write each side with its length and angle: $(a, c) = r_1(\cos\alpha, \sin\alpha)$ and $(b, d) = r_2(\cos\beta, \sin\beta)$.
            3. Multiply out, and the sine of the angle between the sides appears:

            $$ad - bc = r_1 r_2\,(\cos\alpha \sin\beta - \sin\alpha \cos\beta) = r_1 r_2 \sin(\beta - \alpha).$$

            4. Now use T2: base times height is $r_1 r_2\,|\sin(\beta - \alpha)|$, so $|ad - bc|$ is the area.
               `test_determinant_is_the_area_of_the_image_square` counts random points inside the image square.
            5. Why keep the sign? It tells whether the map mirrors.
               The sign is positive when the second side lies counter-clockwise from the first. Then the map keeps the orientation.
               `test_shoelace_area_matches_the_determinant` checks the sign with the shoelace formula.
               O'Rourke, *Computational Geometry in C*, section 1.3, derives that formula.
            6. Why do area factors multiply? A map that first does $B$ and then $A$ scales areas first by $\det B$ and then by $\det A$.
               So $\det(AB) = \det A \cdot \det B$. `test_area_factors_multiply` checks this product rule.
            """),
            r"Derivation 2: eigenvalues from $\det(A - \lambda I) = 0$": mo.md(r"""
            1. Why move $\lambda\,v$ to the left? Then the eigenvector question (T3) is a question about one matrix.
               $A\,v = \lambda\,v$ means $(A - \lambda I)\,v = 0$ for some $v \neq 0$.
            2. So $A - \lambda I$ squashes a whole direction to zero. Its area factor must be zero (section 1):

            $$\det(A - \lambda I) = (a - \lambda)(d - \lambda) - bc = \lambda^2 - (a + d)\,\lambda + (ad - bc) = 0.$$

            3. This is a quadratic in $\lambda$, so the quadratic formula gives its two roots:
               $\lambda = \tfrac{1}{2}\operatorname{tr} A \pm \sqrt{\tfrac{1}{4}(\operatorname{tr} A)^2 - \det A}$, with $\operatorname{tr} A = a + d$.
               Their sum is $\operatorname{tr} A$, and their product is $\det A$. `test_eigenvalues_match_numpy` checks both.
            4. Why are the eigenvalues of section 2 real? For a symmetric matrix ($c = b$) the root term is $\tfrac{1}{4}(a - d)^2 + b^2 \ge 0$.
               So both eigenvalues are real.
            5. Where do the eigenvectors point? Write $A = R(\theta)\operatorname{diag}(\lambda_1, \lambda_2)R(\theta)^\top$ and compare the entries:
               $a - d = (\lambda_1 - \lambda_2)\cos 2\theta$ and $2b = (\lambda_1 - \lambda_2)\sin 2\theta$.
               If $\lambda_1 \neq \lambda_2$, the eigenvector of $\lambda_1$ has the angle $\theta_1 = \tfrac{1}{2}\operatorname{atan2}(2b,\ a - d)$.
               The second eigenvector is perpendicular to it. If $\lambda_1 = \lambda_2$, then $A = \lambda_1 I$, and every direction is an eigenvector.
               `test_eigen_closed_form_matches_a_brute_force_scan` scans 200,001 directions for $A\,v \parallel v$.
            6. Why does section 2 not judge by the turn alone? Look at the turn near an eigenvector line.
               Put $v$ at a small angle $\varepsilon$ from the line of $\lambda_k$, and let $\lambda_j$ be the other eigenvalue.
               Then $A\,v = \lambda_k \cos\varepsilon\,q_k + \lambda_j \sin\varepsilon\,q_j$ for the unit eigenvectors $q_k$ and $q_j$.
               So the angle from $v$ to $A\,v$ is about $(\lambda_j / \lambda_k - 1)\,\varepsilon$.
               It changes fastest near the line of the smaller $|\lambda|$, and at $\lambda = 0$ it has no meaning.
               So section 2 measures the angle from $v$ to the nearest eigenvector line instead.
               `test_turn_rates_match_a_finite_difference` and `test_eigen_verdict_matches_the_residual` check both steps.
            7. Why has a rotation no eigenvector? It turns every direction, and step 3 shows why.
               A rotation $R(\theta)$ has $\operatorname{tr} = 2\cos\theta$ and $\det = 1$, so the root term is $-\sin^2\theta$.
               For $\theta \neq 0^\circ, 180^\circ$ the term is negative: no real eigenvector. `test_rotation_has_no_real_eigenvector` checks this.
            8. How does a solver find an eigenvector without step 3? Apply $A$ again and again.
               If one $|\lambda|$ is strictly the largest, almost every start direction turns towards its eigenvector.
               If $\lambda_1 = -\lambda_2$, most start directions jump between two lines forever.
               Golub and Van Loan, *Matrix Computations* (4th edition), section 8.2, treat this power iteration.
               `test_power_iteration_finds_the_top_eigenvector` checks both cases.
            """),
            r"Derivation 3: the SVD of a $2 \times 2$ matrix": mo.md(r"""
            1. Why look at $A^\top A$? It is symmetric, so section 2 and derivation 2 apply to it.
               $A = U\,\Sigma\,V^\top$ gives $A^\top A = V\,\Sigma^2\,V^\top$, since $U^\top U = I$.
               So the columns of $V$ are the eigenvectors of $A^\top A$, and $\sigma_1^2, \sigma_2^2$ are its eigenvalues.
            2. Why no solver? The sum and the product of two eigenvalues fix them (derivation 2, step 3):

            $$\sigma_1^2 + \sigma_2^2 = \operatorname{tr}(A^\top A) = a^2 + b^2 + c^2 + d^2 = S, \qquad \sigma_1 \sigma_2 = |\det A|.$$

            3. Solve the quadratic: $\sigma_1^2 = \tfrac{1}{2}\big(S + \sqrt{S^2 - 4 \det^2 A}\big)$ and $\sigma_2 = |\det A| / \sigma_1$.
            4. Why a second form? Near $\sigma_1 = \sigma_2$ this root subtracts two close numbers and loses about half of the digits.
               The factors $S - 2\det A = (a - d)^2 + (b + c)^2$ and $S + 2\det A = (a + d)^2 + (b - c)^2$ avoid the subtraction:

            $$\sigma_1 = \tfrac{1}{2}\big(\lVert (a + d,\ b - c) \rVert + \lVert (a - d,\ b + c) \rVert\big).$$

            5. `test_closed_form_singular_values_match_numpy` compares this form with `np.linalg.svd`, also at $\sigma_1 = \sigma_2$.
            6. Why call them stretches? The length $|A\,v|$ of a unit vector $v$ runs from $\sigma_2$ to $\sigma_1$. These are the half-axes of the ellipse.
               `test_singular_values_are_the_longest_and_shortest_stretch` measures $|A\,v|$ for 200,001 directions.
            7. Why a distance? ICP wants the rotation closest to $A$, and closest needs a measure.
               Measure the distance between two matrices with the Frobenius norm: $\lVert M \rVert_F^2$ is the sum of the squared entries of $M$.
               For a rotation $R$, $\lVert A - R \rVert_F^2 = \lVert A \rVert_F^2 + 2 - 2\operatorname{tr}(R^\top A)$.
               So the closest rotation makes $\operatorname{tr}(R^\top A) = \operatorname{tr}(V^\top R^\top U\,\Sigma)$ as large as possible.
            8. With $V^\top R^\top U = R(\psi)$ this trace is $(\sigma_1 + \sigma_2)\cos\psi$. It peaks at $\psi = 0$, so $R = U\,V^\top$.
               Arun, Huang and Blostein (1987) use this step for point sets. `test_nearest_rotation_is_u_v_transpose` searches 360,001 angles.
            9. Why the determinant guard? If $\det(U\,V^\top) = -1$, this $R$ mirrors. Sheet 10 then flips the last singular direction (Umeyama, 1991).
            10. `test_svd_of_the_built_matrix_returns_its_parts`, `test_three_moves_give_the_map` and `test_svd_symmetry_matches_the_entries`
                check the three moves of section 3 and its symmetric cases.
            """),
            "Derivation 4: a normalization folds into the next matrix": mo.md(rf"""
            1. Why fold? Then one deploy file carries the scaling with the network (step 8).
               A robot policy scales each sensor before its first layer: $\hat x = D\,(x - \mu)$, with $D = \operatorname{{diag}}(1/\sigma_1,\ 1/\sigma_2)$.
               Here $\mu_j$ and $\sigma_j$ are the mean and the spread of sensor $j$ in the training data.
            2. Why can two steps merge? Two maps in a row act as one map (section 1).
               The first layer computes $W \hat x + b$. Insert $\hat x$:

            $$W D\,(x - \mu) + b = (W D)\,x + (b - W D\,\mu).$$

            3. So the two steps are one map $W' x + b'$, with $W' = W D$ and $b' = b - W' \mu$.
               $D$ sends $(1, 0)$ to $(1/\sigma_1, 0)$. So column $j$ of $W'$ is column $j$ of $W$, divided by $\sigma_j$.
               The product rule of derivation 1 gives $\det W' = \det W / (\sigma_1 \sigma_2)$.
            4. What about the output side? It works the same way. The joint target is $q = q_0 + s \odot a$, for the network output $a = W_2 h + b_2$.
               So $q = (\operatorname{{diag}}(s)\,W_2)\,h + (q_0 + s \odot b_2)$. The factor $s_i$ multiplies row $i$ of $W_2$.
            5. Why does the $\tanh$ between the layers not matter? A nonlinear step between the layers does not stop the fold.
               The input scaling changes only the first matrix, and the output scaling only the last one.
            6. Example: an angle sensor with $\sigma_1 = {_p["std"][0]:g}$ rad and a speed sensor with $\sigma_2 = {_p["std"][1]:g}$ rad/s. Then

            $$W = {_pm(_p["W1"])} \quad\longrightarrow\quad W' = {_pm(_W1f)}, \qquad b' = ({num(_b1f[0])},\ {num(_b1f[1])}).$$

            7. $\det W = {num(det2(*_p["W1"].ravel()), 3)}$ and $\det W' = {num(det2(*_W1f.ravel()), 3)}$, which is $\det W / {_p["std"][0] * _p["std"][1]:g}$.
               For the reading $x = ({_p["x"][0]:g},\ {_p["x"][1]:g})$, both routes give the joint targets $q = ({num(_q[0], 4)},\ {num(_q[1], 4)})$ rad.
               {_agree}
            8. So one deploy file can carry the scaling with the network. The robot code then only reads sensors and writes motor targets.
               `test_folded_layers_give_the_same_actions` checks the fold on random policies with up to 16 hidden units.
            """),
            r"Derivation 5: when is a symmetric $3 \times 3$ matrix the inertia of a body?": mo.md(rf"""
            1. Why start from the spread of the mass? Section 2 showed that a spread has no negative eigenvalue.
               Measure each mass $m_i$ of a rigid body from its centre of mass, at $r_i$. The mass spread is $C = \sum_i m_i\,r_i r_i^\top$.
               It is a covariance matrix times the mass. As in section 2, its eigenvalues $c_k$ are never negative.
            2. The same sums give the inertia tensor (Landau and Lifshitz, *Mechanics*, section 32):

            $$I = \sum_i m_i\,\big(\lVert r_i \rVert^2\,\mathbf{{1}} - r_i r_i^\top\big) = \operatorname{{tr}}(C)\,\mathbf{{1}} - C.$$

            3. Here $\mathbf{{1}}$ is the 3×3 identity matrix, so the term $\operatorname{{tr}}(C)\,\mathbf{{1}}$ keeps every direction. So $I$ and $C$ have the same eigenvectors, the principal axes.
               The principal moments are $I_k = \operatorname{{tr}}(C) - c_k = c_i + c_j$: the sum of the two other spreads.
            4. Why solve for the spreads? Each spread is never negative, and that gives a rule for $I$.
               Solve for the spreads: $c_k = \tfrac12\,(I_i + I_j - I_k)$. So $c_k \ge 0$ is the triangle rule $I_i + I_j \ge I_k$.
               A matrix that breaks the rule needs a negative mass spread, and no body has one.
               A moment $I_k = 0$ needs two zero spreads: a thin rod, turned about its own axis.
            5. A thin plate has no spread across it, so $c_3 = 0$. Then $I_3 = I_1 + I_2$ exactly: the plate sits on the edge of the rule.
            6. A model file can store $I$ with off-diagonal entries. Then the diagonal entries are no principal moments, and a check needs the eigenvalues.

            | Matrix | Principal moments $I_k$ [kg m²] | Spreads $c_k$ [kg m²] | Verdict |
            |---|---|---|---|
            {_inertia_table}

            7. Why audit the XML text? MuJoCo stops at a broken tensor with a compile error, unless the compiler option `balanceinertia` is on.
               That option replaces the three moments by their mean, without a message (MuJoCo XML reference, `compiler`).
               The MJCF files of the RP1 humanoid turn it on. So their audit checks the moments in the XML text, before the compiler runs.
            8. `test_inertia_is_the_trace_of_the_spread_minus_the_spread`, `test_box_inertia_matches_sampled_points`
               and `test_inertia_verdict_matches_the_rp1_audit_rule_and_ignores_turns` check these steps.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _a, _b, _d = 3.0, 1.0, 3.0
    _shear = (1.5, 0.5, 0.0, 1.0)
    _l1, _l2, _t1 = sym_eigen(_a, _b, _d)
    _s1, _s2 = singular_values_2x2(mat(_a, _b, _b, _d))
    _det = det2(_a, _b, _b, _d)
    _m1, _m2 = sorted((_lam.real for _lam in eigenvalues_2x2(*_shear)), reverse=True)
    _e1, _e2 = eigenvector_angle(*_shear, _m1), eigenvector_angle(*_shear, _m2)
    _q1, _q2 = singular_values_2x2(mat(*_shear))
    mo.vstack(
        [
            mo.md(rf"""
            ## 4. Teach back

            **Teach back.** Take $A = \begin{{pmatrix}} {_a:g} & {_b:g} \\ {_b:g} & {_d:g} \end{{pmatrix}}$
            and the shear $B = \begin{{pmatrix}} {_shear[0]:g} & {_shear[1]:g} \\ {_shear[2]:g} & {_shear[3]:g} \end{{pmatrix}}$ of section 1.
            Why are the singular values of $A$ equal to its eigenvalues, but those of $B$ not?
            Answer aloud, with numbers, before you open the answer.
            """),
            mo.accordion(
                {
                    "Answer": mo.md(rf"""
                    $A$ is symmetric. Its eigenvectors at ${math.degrees(_t1):g}^\circ$ and ${math.degrees(_t1) + 90.0:g}^\circ$ are perpendicular.
                    Both eigenvalues, $\lambda_1 = {_l1:g}$ and $\lambda_2 = {_l2:g}$, are positive.
                    So $A = R({math.degrees(_t1):g}^\circ)\,\operatorname{{diag}}({_l1:g}, {_l2:g})\,R({math.degrees(_t1):g}^\circ)^\top$ is already an SVD with $U = V$.
                    Thus $\sigma_1 = {_s1:g}$ and $\sigma_2 = {_s2:g}$, and $\sigma_1 \sigma_2 = \det A = {_det:g}$.

                    $B$ is not symmetric. Its eigenvalues ${_m1:g}$ and ${_m2:g}$ belong to the lines at ${_e1:g}^\circ$ and ${_e2:g}^\circ$.
                    These lines are not perpendicular. The singular directions $v_1$ and $v_2$ are perpendicular, so they cannot lie on both lines.
                    $B$ turns them, and they stretch by $\sigma_1 = {_q1:.2f}$ and $\sigma_2 = {_q2:.2f}$.
                    Both pairs multiply to $\det B = {det2(*_shear):g}$. `test_teach_back_numbers` checks every number here.
                    """)
                }
            ),
            mo.md(r"""
            **Gap check.** If the eigenvector part did not come, reread section 2 and derivation 2.
            If the singular values did not come, reread section 3 and derivation 3.
            Then read Strang, *Introduction to Linear Algebra* (5th edition), sections 6.1 and 6.4 and chapter 7.
            For the rotation $R(\theta)$, read deck `01-transformations` pages 2 and 3 of the Freiburg course (private copy).
            To see derivations 4 and 5 at work, read the table "The exported file" in `integrations/exploy/README.md`.
            Then read `_inertia_problem` in `integrations/rp1/audit_models.py`.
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
