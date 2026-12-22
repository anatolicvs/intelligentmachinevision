# SPDX-License-Identifier: Apache-2.0
# Part of a non-profit, open-source test bed for the latest robot-learning methods.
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
def rotation(theta_deg):
    """R(theta) in the plane, theta in degrees: it turns a point counterclockwise about the origin."""
    th = math.radians(theta_deg)
    c, s = math.cos(th), math.sin(th)
    return np.array([[c, -s], [s, c]])


@app.function
def se2(x, y, theta_deg):
    """The homogeneous 3x3 matrix T = [[R(theta), t], [0, 1]] of the pose (x, y, theta), theta in degrees."""
    T = np.eye(3)
    T[:2, :2] = rotation(theta_deg)
    T[:2, 2] = (x, y)
    return T


@app.function
def apply(T, p):
    """The first two entries of T (p, 1), for a point (shape (2,)) or points (shape (n, 2)).

    For T = T_AB it takes coordinates in frame B to coordinates in frame A.
    """
    p = np.asarray(p, dtype=float)
    return p @ T[:2, :2].T + T[:2, 2]


@app.function
def invert(T):
    """Closed-form inverse of a homogeneous transform: [[R^T, -R^T t], [0, 1]]. No general matrix inverse."""
    R, t = T[:2, :2], T[:2, 2]
    out = np.eye(3)
    out[:2, :2] = R.T
    out[:2, 2] = -R.T @ t
    return out


@app.function
def pose_of(T):
    """The pose (x, y, theta) of a homogeneous matrix; theta in degrees from atan2, wrapped into (-180, 180]."""
    theta = math.degrees(math.atan2(T[1, 0], T[0, 0]))
    return float(T[0, 2]), float(T[1, 2]), (theta + 360.0 if theta <= -180.0 else theta)


@app.function
def swap_shift(t_wb, t_bl):
    """The shift from T_WB T_BL to the swapped product T_BL T_WB. It is the same for every point.

    Plane turns commute, so both products turn by the same angle. Only their offsets differ:
    (R_BL t_WB + t_BL) - (R_WB t_BL + t_WB) = (R_BL - I) t_WB - (R_WB - I) t_BL.
    """
    return (t_bl @ t_wb)[:2, 2] - (t_wb @ t_bl)[:2, 2]


@app.function
def rot_x(alpha_deg):
    """3D rotation by alpha degrees about the x axis (right-hand rule: thumb along +x, fingers curl positive)."""
    a = math.radians(alpha_deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


@app.function
def rot_y(beta_deg):
    """3D rotation by beta degrees about the y axis (right-hand rule: thumb along +y, fingers curl positive)."""
    b = math.radians(beta_deg)
    c, s = math.cos(b), math.sin(b)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


@app.function
def rotation_angle_deg(R):
    """Turn angle of a 3x3 rotation matrix in degrees, in [0, 180].

    A turn by phi about a unit axis has tr R - 1 = 2 cos(phi) and R - R^T = 2 sin(phi) [axis],
    so |R - R^T| = 2 sqrt(2) sin(phi) (Lynch and Park, Modern Robotics, section 3.2.3.3,
    matrix logarithm of rotations). Their atan2 stays accurate for small and large phi.
    """
    return math.degrees(math.atan2(np.linalg.norm(R - R.T) / math.sqrt(2.0), np.trace(R) - 1.0))


@app.function
def order_gap_deg(alpha_deg, beta_deg):
    """The gap phi: turn angle between R_x(alpha) R_y(beta) and R_y(beta) R_x(alpha), in degrees."""
    xy = rot_x(alpha_deg) @ rot_y(beta_deg)
    yx = rot_y(beta_deg) @ rot_x(alpha_deg)
    return rotation_angle_deg(xy.T @ yx)


@app.function
def order_gap_closed_form_deg(alpha_deg, beta_deg):
    """The same gap from quaternions: sin(phi/4) = |sin(alpha/2) sin(beta/2)|, folded into [0, 180]."""
    s = abs(math.sin(math.radians(alpha_deg) / 2.0) * math.sin(math.radians(beta_deg) / 2.0))
    phi = 4.0 * math.degrees(math.asin(min(1.0, s)))
    return min(phi, 360.0 - phi)


@app.function
def small_angle_gap_deg(alpha_deg, beta_deg):
    """Small-angle law: the gap is about |alpha * beta| with both angles in radians. Returned in degrees."""
    return math.degrees(abs(math.radians(alpha_deg) * math.radians(beta_deg)))


@app.function
def tip_angle_deg(alpha_deg, beta_deg):
    """Angle between the tool tips R_x R_y e_z and R_y R_x e_z, in degrees. It never exceeds the gap phi."""
    ez = np.array([0.0, 0.0, 1.0])
    t1 = rot_x(alpha_deg) @ rot_y(beta_deg) @ ez
    t2 = rot_y(beta_deg) @ rot_x(alpha_deg) @ ez
    return math.degrees(math.atan2(np.linalg.norm(np.cross(t1, t2)), float(t1 @ t2)))


@app.function
def tip_route(alpha_deg, beta_deg, y_first, n=40):
    """Path of a tool tip e_z = (0, 0, 1) while two turns act one after the other.

    y_first=True follows R_x(alpha) R_y(beta) e_z: the turn about y acts first, then the turn about the fixed x axis.
    y_first=False follows R_y(beta) R_x(alpha) e_z. Returns an array of shape (2 n, 3).
    """
    ez = np.array([0.0, 0.0, 1.0])
    s = np.linspace(0.0, 1.0, n)
    if y_first:
        first = [rot_y(beta_deg * u) @ ez for u in s]
        second = [rot_x(alpha_deg * u) @ rot_y(beta_deg) @ ez for u in s]
    else:
        first = [rot_x(alpha_deg * u) @ ez for u in s]
        second = [rot_y(beta_deg * u) @ rot_x(alpha_deg) @ ez for u in s]
    return np.array(first + second)


@app.function
def tex_num(x, digits=3):
    """A number for KaTeX in fixed point, without a negative zero."""
    return f"{round(float(x), digits) + 0.0:.{digits}f}"


@app.function
def tex_small(x):
    """A small error for KaTeX, as m times 10 to a power; exactly zero prints 0."""
    x = float(x)
    if x == 0.0:
        return "0"
    exponent = math.floor(math.log10(abs(x)))
    return rf"{x / 10 ** exponent:.1f} \times 10^{{{exponent}}}"


@app.function
def tex_matrix(M, digits=2):
    """A matrix as a KaTeX bmatrix, without negative zeros."""
    rows = [" & ".join(tex_num(v, digits) for v in row) for row in np.asarray(M)]
    return r"\begin{bmatrix} " + r" \\ ".join(rows) + r" \end{bmatrix}"


@app.function
def tex_deg(theta_deg):
    """A heading in whole degrees for the text, wrapped into (-180, 180], without a negative zero."""
    d = round(float(theta_deg)) % 360
    return str(d - 360 if d > 180 else d)


@app.function
def tex_length(d):
    """A length for KaTeX: three decimals, or m times 10 to a power below 1 mm."""
    return tex_num(d) if abs(float(d)) >= 1e-3 else tex_small(d)


@app.function
def tex_noise(err):
    """A rounding error for the text: 'exactly 0', or its size and the words 'rounding noise only'."""
    return r"exactly $0$" if float(err) == 0.0 else rf"${tex_small(err)}$, rounding noise only"


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("What are the two columns of the 2D rotation R(θ)?",
         "Where the x and y axes land: (cos θ, sin θ) and (−sin θ, cos θ)."),
        ("Why is the inverse of a rotation its transpose?",
         "Entry (i, j) of $R^{\\top}$ R is the dot product of columns i and j. The columns have unit length "
         "and stand at a right angle, so $R^{\\top}$ R = I. Thus $R^{\\top}$ undoes R."),
        ("$T_{AB}$ takes a point from which frame to which frame?",
         "It takes the coordinates in frame B to the coordinates in frame A: $\\tilde{p}_{A}$ = $T_{AB}$ $\\tilde{p}_{B}$, with p̃ = ($p_{x}$, $p_{y}$, 1). "
         "In a chain the inner letters cancel: $T_{AC}$ = $T_{AB}$ $T_{BC}$."),
        ("Write the inverse of T = [R t; 0 1] in closed form.",
         "$T^{-1}$ = [$R^{\\top}$, −$R^{\\top}$ t; 0 1]. The offset −$R^{\\top}$ t is the old origin, seen from the moved frame."),
        ("You know $T_{WB}$ and $T_{WL}$. Which product gives $T_{BL}$, the laser seen from the robot?",
         "$T_{BL}$ = $T_{WB}^{-1}$ $T_{WL}$ = $T_{BW}$ $T_{WL}$: back from B to the world, then forward to L. The inner letters W cancel."),
        ("Do two rotations commute?",
         "In the plane, yes: R(a) R(b) = R(a + b). In 3D, not in general: $R_{x}$(α) $R_{y}$(β) ≠ $R_{y}$(β) $R_{x}$(α) "
         "unless an angle is 0, or both are 180°. Turns about one axis still commute. "
         "For small angles the two orders differ by about |αβ|, with both angles in radians."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Unit circle: cos and sin",
         r"On the unit circle, the point at the angle $\theta$ counterclockwise from the x axis is $(\cos\theta, \sin\theta)$."),
        ("T2", "A turn keeps sums and multiples",
         r"A turn $R$ about the origin sends $p_x e_1 + p_y e_2$ to $p_x\,R e_1 + p_y\,R e_2$."),
        ("T3", "Dot product: cosine of the angle",
         "The dot product of two unit vectors is the cosine of the angle between them."),
        ("T4", "Pose: origin and turned axes",
         r"A frame with the pose $(x, y, \theta)$ has its origin at $t = (x, y)$ and its axes along $R(\theta)\,e_1$ and $R(\theta)\,e_2$."),
        ("T5", "Product: the right factor acts first",
         r"Every matrix product acts on a vector from the right: $A\,B\,x = A\,(B\,x)$."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("R", "Columns of R: the turned axes", ["T1", "T2"]),
        ("I", "Transpose undoes the turn", ["R", "T3"]),
        ("C", "Pose matrix: chain and invert", ["I", "T4", "T5"]),
        ("O", "Order matters, even for 3D turns", ["C", "T5"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "Where on the unit circle is the point at 90° counterclockwise from the x axis?",
         "(0, 1)", ["(1, 0)", "(0, -1)"],
         r"The point at the angle $\theta$ is $(\cos\theta, \sin\theta)$ (T1), with $\cos 90^\circ = 0$ and $\sin 90^\circ = 1$. "
         "The answer (1, 0) swaps cosine and sine. The answer (0, -1) turns clockwise. "
         "If this was new, read Strang, *Introduction to Linear Algebra* (5th edition), section 1.2."),
        ("footing", "Two unit vectors stand at a right angle. What is their dot product?",
         "0", ["1", "-1"],
         r"The dot product of two unit vectors is the cosine of their angle (T3), and $\cos 90^\circ = 0$. "
         "The answer 1 is the dot product of a unit vector with itself. The answer -1 belongs to opposite vectors. "
         "If this was new, read Strang, *Introduction to Linear Algebra* (5th edition), section 1.2."),
        ("footing", "A = R(90°) turns, and B = diag(2, 1) stretches along x. Where does A B send (1, 0)?",
         "(0, 2)", ["(0, 1)", "(2, 0)"],
         r"$A\,B\,x = A\,(B\,x)$ (T5): $B$ stretches $(1, 0)$ to $(2, 0)$, then $A$ turns it to $(0, 2)$. "
         r"The answer (0, 1) lets $A$ act first: that is $B\,A\,x$. The answer (2, 0) forgets $A$. "
         "If this was new, read [Matrices as maps](01_linear_maps.py), section 1."),
        (1, "R(90°) turns the point p = (1, 2). Where does it land?",
         "(-2, 1)", ["(2, -1)", "(2, 1)"],
         r"$R(90^\circ)$ has the columns $(0, 1)$ and $(-1, 0)$ (T1). "
         r"So $R\,p = 1 \cdot (0, 1) + 2 \cdot (-1, 0) = (-2, 1)$ (T2). "
         r"The answer (2, -1) turns clockwise: that is $R^\top p$. The answer (2, 1) swaps the coordinates, a mirror."),
        (1, "You know R p for a turn R by 30°. Which product gives back p?",
         "Rᵀ times R p", ["R times R p", "-R times R p"],
         r"The columns of $R$ have unit length and stand at a right angle (T3). So $R^\top R = I$. "
         r"The answer $R\,R\,p$ turns twice as far: it returns $p$ only for a half turn. "
         r"The minus sign adds a half turn, so $-R\,R\,p$ misses $p$ as well."),
        (2, "A robot stands at (1, 0) with heading 90°. Where is the world origin in the robot frame?",
         "(0, 1)", ["(-1, 0)", "(0, -1)"],
         r"The inverse pose has the offset $-R^\top t$ (second derivation). Here $R^\top t = (0, -1)$, so $-R^\top t = (0, 1)$. "
         r"The answer $(-1, 0)$ is $-t$: it forgets to turn the offset into the robot frame. "
         "The answer (0, -1) drops the minus sign."),
        (2, "You swap the product: $T_{BL}$ $T_{WB}$ instead of $T_{WB}$ $T_{BL}$. What changes?",
         "Only the offset", ["Only the heading", "Nothing"],
         "Turns in the plane commute, so the headings add in both orders. "
         r"The offsets differ: $R_1 t_2 + t_1$ against $R_2 t_1 + t_2$ (second derivation). "
         "The answer 'nothing' holds for plane turns, not for poses."),
        (3, "Both angles are 10°, with the gap φ. You set both angles to 5°. What happens to φ?",
         "It drops to about a quarter", ["It drops to about a half", "It stays the same"],
         r"For small angles $\varphi \approx |\alpha\beta|$, the small-angle law. Halve both factors, and the product drops to a quarter. "
         "The answer 'a half' treats the gap as linear in the angles."),
        (3, "Which pair of turns in space commutes for every choice of the two angles?",
         "Two turns about one axis", ["A turn about x and one about y", "Any two small turns"],
         "Two turns about one axis add their angles, as turns in the plane do. "
         "Turns about x and y commute only in the exceptions of section 3. "
         r"Small turns nearly commute, but their gap is about $|\alpha\beta|$, not 0."),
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
def test_rotation_matches_complex_multiplication():
    # Independent route: a turn by theta multiplies x + iy by e^(i theta).
    # Seeded points and exact identities: a correct helper never fails (false-failure probability 0).
    rng = np.random.default_rng(0)
    for theta in [0.0, 30.0, 90.0, 137.5, 180.0, 300.0]:
        for x, y in rng.normal(size=(5, 2)):
            z = complex(x, y) * np.exp(1j * math.radians(theta))
            got = rotation(theta) @ np.array([x, y])
            assert abs(got[0] - z.real) < 1e-12 and abs(got[1] - z.imag) < 1e-12


@app.function
def test_many_small_turns_build_the_rotation():
    # A small turn d moves a point at a right angle to its radius: p -> (I + d J) p, J = [[0, -1], [1, 0]].
    # 2^20 such steps (repeated squaring) land on R(theta); the error shrinks like theta^2 / (2 n), here below 1e-5.
    J = np.array([[0.0, -1.0], [1.0, 0.0]])
    n = 2**20
    for theta in [10.0, 90.0, 250.0]:
        built = np.linalg.matrix_power(np.eye(2) + math.radians(theta) / n * J, n)
        assert np.max(np.abs(built - rotation(theta))) < 1e-4


@app.function
def test_chain_matches_complex_numbers():
    # Independent route: a pose as (z, theta) with z = x + iy. Chain: z_AC = z_AB + e^(i theta_AB) z_BC.
    # Seeded poses and exact identities: false-failure probability 0.
    rng = np.random.default_rng(1)
    for _ in range(50):
        x1, y1, x2, y2, px, py = rng.uniform(-3.0, 3.0, 6)
        h1, h2 = rng.uniform(-180.0, 180.0, 2)
        e1, e2 = np.exp(1j * math.radians(h1)), np.exp(1j * math.radians(h2))
        z = complex(x1, y1) + e1 * complex(x2, y2)
        x, y, h = pose_of(se2(x1, y1, h1) @ se2(x2, y2, h2))
        assert abs(x - z.real) < 1e-12 and abs(y - z.imag) < 1e-12
        assert -180.0 < h <= 180.0
        d = (h - h1 - h2) % 360.0
        assert min(d, 360.0 - d) < 1e-9
        point = complex(x1, y1) + e1 * (complex(x2, y2) + e2 * complex(px, py))
        got = apply(se2(x1, y1, h1) @ se2(x2, y2, h2), (px, py))
        assert abs(got[0] - point.real) < 1e-12 and abs(got[1] - point.imag) < 1e-12


@app.function
def test_headings_print_in_one_range():
    # By hand: atan2 gives -0.0 for the inverse of T(x, y, 0) and -180 for the inverse of T(x, y, 180).
    # Both must print as one heading in (-180, 180]: 0 and 180.
    assert tex_deg(pose_of(invert(se2(1.0, 0.5, 0.0)))[2]) == "0"
    assert pose_of(invert(se2(1.0, 0.5, 180.0)))[2] == 180.0
    assert tex_deg(pose_of(se2(0.0, 0.0, 180.0) @ se2(0.0, 0.0, 180.0))[2]) == "0"
    for h in range(-540, 541, 5):
        assert -180 < int(tex_deg(h)) <= 180 and (int(tex_deg(h)) - h) % 360 == 0


@app.function
def test_closed_form_inverse_matches_numpy():
    # Independent route: numpy's general inverse (LU factorization) of the same 3x3 matrix.
    # Seeded poses and exact identities: false-failure probability 0.
    rng = np.random.default_rng(2)
    for _ in range(50):
        x, y, h = rng.uniform(-3.0, 3.0), rng.uniform(-3.0, 3.0), rng.uniform(-180.0, 180.0)
        T = se2(x, y, h)
        assert np.max(np.abs(invert(T) - np.linalg.inv(T))) < 1e-12
        assert np.max(np.abs(T @ invert(T) - np.eye(3))) < 1e-12


@app.function
def test_plane_turns_commute_but_poses_do_not():
    # By hand: R(40) R(110) = R(150) = [[-sqrt(3)/2, -1/2], [1/2, -sqrt(3)/2]], in either order.
    expected = np.array([[-math.sqrt(3.0) / 2.0, -0.5], [0.5, -math.sqrt(3.0) / 2.0]])
    assert np.max(np.abs(rotation(40.0) @ rotation(110.0) - expected)) < 1e-12
    assert np.max(np.abs(rotation(110.0) @ rotation(40.0) - expected)) < 1e-12
    # By hand: T1 = T(1, 0, 90), T2 = T(1, 0, 0). T1 T2 turns the second offset: (1, 1). T2 T1 does not: (2, 0).
    t1, t2 = se2(1.0, 0.0, 90.0), se2(1.0, 0.0, 0.0)
    assert np.allclose(pose_of(t1 @ t2), (1.0, 1.0, 90.0))
    assert np.allclose(pose_of(t2 @ t1), (2.0, 0.0, 90.0))
    # So the swapped order shifts every point by (2, 0) - (1, 1) = (1, -1).
    assert np.allclose(swap_shift(t1, t2), (1.0, -1.0))


@app.function
def test_swapped_order_only_shifts_the_point():
    # Independent route: complex numbers. T_WB T_BL l = e^(ih) (e^(if) l + m) + w, T_BL T_WB l = e^(if) (e^(ih) l + w) + m.
    # Their difference (e^(if) - 1) w - (e^(ih) - 1) m does not depend on l. Seeded, exact identities: false-failure probability 0.
    rng = np.random.default_rng(3)
    for _ in range(50):
        x, y, mx, my, lx, ly = rng.uniform(-2.0, 2.0, 6)
        h, f = rng.uniform(-180.0, 180.0, 2)
        eh, ef = np.exp(1j * math.radians(h)), np.exp(1j * math.radians(f))
        w, m, l = complex(x, y), complex(mx, my), complex(lx, ly)
        t_wb, t_bl = se2(x, y, h), se2(mx, my, f)
        shift = (ef - 1.0) * w - (eh - 1.0) * m
        assert abs((ef * (eh * l + w) + m) - (eh * (ef * l + m) + w) - shift) < 1e-12
        got = apply(t_bl @ t_wb, (lx, ly)) - apply(t_wb @ t_bl, (lx, ly))
        assert abs(got[0] - shift.real) < 1e-12 and abs(got[1] - shift.imag) < 1e-12
        assert np.max(np.abs(swap_shift(t_wb, t_bl) - got)) < 1e-12
    # By hand: the shift vanishes if T_BL = I, if both poses are pure shifts, or if both turn about the origin.
    for t_wb, t_bl in [(se2(1.0, 0.5, 45.0), se2(0.0, 0.0, 0.0)), (se2(1.0, 0.5, 0.0), se2(0.2, 0.0, 0.0)),
                       (se2(0.0, 0.0, 45.0), se2(0.0, 0.0, 180.0))]:
        assert np.max(np.abs(swap_shift(t_wb, t_bl))) < 1e-12


@app.function
def test_order_gap_matches_quaternions():
    # Independent route: unit quaternions (w, x, y, z), multiplied with the Hamilton product.
    def qmul(p, q):
        w1, x1, y1, z1 = p
        w2, x2, y2, z2 = q
        return np.array([
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ])

    # On this grid both routes agree with the quaternions to about 1e-13 degrees. asin loses digits only
    # near |sin(phi/4)| = 1, which this grid reaches only exactly, at +-180. So 1e-9 leaves a wide margin.
    for alpha in np.arange(-180.0, 181.0, 15.0):
        for beta in np.arange(-180.0, 181.0, 15.0):
            a, b = math.radians(alpha) / 2.0, math.radians(beta) / 2.0
            qx = np.array([math.cos(a), math.sin(a), 0.0, 0.0])
            qy = np.array([math.cos(b), 0.0, math.sin(b), 0.0])
            rel = qmul(qmul(qx, qy) * np.array([1.0, -1.0, -1.0, -1.0]), qmul(qy, qx))
            phi = math.degrees(2.0 * math.atan2(np.linalg.norm(rel[1:]), abs(rel[0])))
            assert abs(order_gap_deg(alpha, beta) - phi) < 1e-9
            assert abs(order_gap_closed_form_deg(alpha, beta) - phi) < 1e-9


@app.function
def test_two_quarter_turns_give_a_third_of_a_turn():
    # By hand: R_x(90) R_y(90) sends e1 to e2, e2 to e3 and e3 to e1, a cyclic permutation of the axes.
    # Its trace is 0, so cos(phi) = (0 - 1) / 2 and phi = 120 degrees. The diagonal (1, 1, 1) stays fixed.
    q = rot_x(90.0) @ rot_y(90.0)
    assert np.allclose(q, [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    assert abs(rotation_angle_deg(q) - 120.0) < 1e-9
    axis = np.array([q[2, 1] - q[1, 2], q[0, 2] - q[2, 0], q[1, 0] - q[0, 1]])
    assert np.allclose(axis / np.linalg.norm(axis), np.ones(3) / math.sqrt(3.0))
    assert abs(order_gap_deg(90.0, 90.0) - 120.0) < 1e-9


@app.function
def test_the_exceptions_commute():
    # By hand: R_x(30) R_x(70) = R_x(100) in either order, and R_y(0) = I.
    assert np.max(np.abs(rot_x(30.0) @ rot_x(70.0) - rot_x(100.0))) < 1e-12
    assert np.max(np.abs(rot_x(70.0) @ rot_x(30.0) - rot_x(100.0))) < 1e-12
    assert order_gap_deg(60.0, 0.0) < 1e-9 and order_gap_deg(0.0, -45.0) < 1e-9
    # By hand: two half turns about x and y give diag(-1, -1, 1), a half turn about z, in either order.
    half = np.diag([-1.0, -1.0, 1.0])
    assert np.max(np.abs(rot_x(180.0) @ rot_y(180.0) - half)) < 1e-12
    assert np.max(np.abs(rot_y(180.0) @ rot_x(180.0) - half)) < 1e-12
    assert order_gap_deg(180.0, 180.0) < 1e-9


@app.function
def test_small_turns_nearly_commute():
    # Second-order law: gap / |alpha beta| -> 1 as both angles shrink. Relative error about (a^2 + b^2) / 24.
    for alpha, beta in [(0.5, 0.5), (1.0, -0.3), (-0.2, 0.8)]:
        assert abs(order_gap_deg(alpha, beta) / small_angle_gap_deg(alpha, beta) - 1.0) < 1e-4
    # Halve both angles: the gap drops to about a quarter, not to a half.
    assert abs(order_gap_deg(5.0, 5.0) / order_gap_deg(10.0, 10.0) - 0.25) < 2e-3


@app.function
def test_commutator_of_small_turns_is_a_turn_about_z():
    # By hand: J_x p = e_x x p, J_y p = e_y x p, J_z p = e_z x p, and J_x J_y - J_y J_x = J_z exactly.
    jx = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
    jy = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 0.0], [-1.0, 0.0, 0.0]])
    jz = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    assert np.max(np.abs(jx @ jy - jy @ jx - jz)) == 0.0
    # Finite differences of the helpers at 0.1 degrees. Their error shrinks like the angle: about 9e-4 here.
    a = 0.1
    r = math.radians(a)
    assert np.max(np.abs((rot_x(a) - np.eye(3)) / r - jx)) < 2e-3
    assert np.max(np.abs((rot_y(a) - np.eye(3)) / r - jy)) < 2e-3
    assert np.max(np.abs((rot_x(a) @ rot_y(a) - rot_y(a) @ rot_x(a)) / r**2 - jz)) < 2e-3


@app.function
def test_tool_tip_routes_end_where_the_hand_formula_says():
    # By hand: R_x(a) R_y(b) e_z = (sin b, -sin a cos b, cos a cos b); R_y(b) R_x(a) e_z = (cos a sin b, -sin a, cos a cos b).
    a, b = math.radians(60.0), math.radians(45.0)
    n = 40
    xy, yx = tip_route(60.0, 45.0, y_first=True, n=n), tip_route(60.0, 45.0, y_first=False, n=n)
    assert np.allclose(xy[-1], (math.sin(b), -math.sin(a) * math.cos(b), math.cos(a) * math.cos(b)))
    assert np.allclose(yx[-1], (math.cos(a) * math.sin(b), -math.sin(a), math.cos(a) * math.cos(b)))
    # Both routes start at e_z, and their two legs join.
    for route in (xy, yx):
        assert np.allclose(route[0], (0.0, 0.0, 1.0)) and np.allclose(route[n - 1], route[n])
    # The first leg turns about the right axis: y stays 0 for a turn about y, x stays 0 for a turn about x.
    assert np.max(np.abs(xy[:n, 1])) < 1e-12 and np.max(np.abs(yx[:n, 0])) < 1e-12
    # By hand, the first leg ends at R_y(b) e_z = (sin b, 0, cos b) or at R_x(a) e_z = (0, -sin a, cos a).
    assert np.allclose(xy[n - 1], (math.sin(b), 0.0, math.cos(b)))
    assert np.allclose(yx[n - 1], (0.0, -math.sin(a), math.cos(a)))


@app.function
def test_tips_differ_by_less_than_the_gap():
    # By hand at alpha = beta = 90: the tips are (1, 0, 0) and (0, -1, 0), 90 degrees apart, while phi = 120 degrees.
    assert abs(tip_angle_deg(90.0, 90.0) - 90.0) < 1e-9
    # Independent route: the dot product of the two hand formulas of the tips.
    for alpha, beta in [(60.0, 40.0), (-30.0, 75.0)]:
        a, b = math.radians(alpha), math.radians(beta)
        dot = math.cos(a) * math.sin(b) ** 2 + math.sin(a) ** 2 * math.cos(b) + (math.cos(a) * math.cos(b)) ** 2
        assert abs(tip_angle_deg(alpha, beta) - math.degrees(math.acos(dot))) < 1e-9
    # A turn by phi moves a unit vector by at most phi. A twist about the tool axis moves no tip.
    for alpha in range(-90, 91, 15):
        for beta in range(-90, 91, 15):
            assert tip_angle_deg(alpha, beta) <= order_gap_deg(alpha, beta) + 1e-9


@app.function
def test_quiz_answers():
    # Footing: the point at 90 degrees, and the two misreadings (cosine and sine swapped, clockwise turn).
    e1 = np.array([1.0, 0.0])
    assert np.allclose(rotation(90.0) @ e1, (0.0, 1.0), atol=1e-15)
    assert np.allclose(rotation(-90.0) @ e1, (0.0, -1.0), atol=1e-15)
    # Footing: the columns of a turn are unit vectors at a right angle, so their dot product is 0.
    R = rotation(37.0)
    assert abs(R[:, 0] @ R[:, 1]) < 1e-15 and abs(R[:, 0] @ R[:, 0] - 1.0) < 1e-15 and abs(R[:, 0] @ -R[:, 0] + 1.0) < 1e-15
    # Footing: A B (1, 0) with A = R(90), B = diag(2, 1) is (0, 2); B A (1, 0) is (0, 1).
    A, B = rotation(90.0), np.diag([2.0, 1.0])
    assert np.allclose(A @ B @ e1, (0.0, 2.0), atol=1e-15) and np.allclose(B @ A @ e1, (0.0, 1.0), atol=1e-15)
    # Section 1: R(90) (1, 2) = (-2, 1); R^T (1, 2) = (2, -1).
    p = np.array([1.0, 2.0])
    assert np.allclose(rotation(90.0) @ p, (-2.0, 1.0), atol=1e-15)
    assert np.allclose(rotation(90.0).T @ p, (2.0, -1.0), atol=1e-15)
    # Section 1: R^T undoes R(30); R and -R do not; R R gives back p only for a half turn.
    R = rotation(30.0)
    assert np.allclose(R.T @ R @ p, p, atol=1e-15)
    assert not np.allclose(R @ R @ p, p, atol=1e-3) and not np.allclose(-R @ R @ p, p, atol=1e-3)
    assert np.allclose(rotation(180.0) @ rotation(180.0) @ p, p, atol=1e-12)
    # Section 2: the robot at (1, 0) with heading 90. R^T t = (0, -1), and the world origin sits at (0, 1).
    T = se2(1.0, 0.0, 90.0)
    assert np.allclose(T[:2, :2].T @ T[:2, 2], (0.0, -1.0), atol=1e-15)
    assert np.allclose(invert(T)[:2, 2], (0.0, 1.0), atol=1e-15)
    assert np.allclose(apply(invert(T), (0.0, 0.0)), (0.0, 1.0), atol=1e-15)
    # Section 2: the swapped product of the start poses has the same heading but another offset.
    t_wb, t_bl = se2(1.0, 0.5, 45.0), se2(0.2, 0.0, 180.0)
    turn = (pose_of(t_wb @ t_bl)[2] - pose_of(t_bl @ t_wb)[2]) % 360.0
    assert min(turn, 360.0 - turn) < 1e-9 and np.linalg.norm(swap_shift(t_wb, t_bl)) > 0.1
    # Section 3: halving both angles from 10 to 5 degrees cuts the gap to about a quarter.
    assert abs(order_gap_deg(5.0, 5.0) / order_gap_deg(10.0, 10.0) - 0.25) < 2e-3
    # Section 3: two turns about x commute for every pair of angles; turns about x and y, also small ones, do not.
    for a, b in [(30.0, 70.0), (-45.0, 120.0), (5.0, 5.0)]:
        assert np.max(np.abs(rot_x(a) @ rot_x(b) - rot_x(b) @ rot_x(a))) < 1e-12
    assert order_gap_deg(60.0, 40.0) > 1.0 and order_gap_deg(5.0, 5.0) > 0.1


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
    DATA = {"light": "#147a68", "dark": "#5ed5bd"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    return DATA, MODEL, ObservablePlot, STATE, TangleLatex, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Rotations and homogeneous transforms

    A robot, its laser and the world each have their own frame. A laser point means nothing until you know its frame.
    One 3x3 matrix takes the coordinates of a point from one frame to the next. A product of such matrices chains the frames.

    | Where this idea lives in the repository | File |
    |---|---|
    | Sheet 01: frames, a pose matrix, a laser scan | [`mobile_robotics/sheet01_transforms/`](../../mobile_robotics/sheet01_transforms/README.md) |
    | Your own `se2` and `invert` for sheet 01; `run.py --target exercise` draws your figures | [`mobile_robotics/sheet01_transforms/exercise.py`](../../mobile_robotics/sheet01_transforms/exercise.py), [`run.py`](../../mobile_robotics/sheet01_transforms/run.py) |
    | The reference solution of sheet 01, to read after your attempt | [`mobile_robotics/sheet01_transforms/solution.py`](../../mobile_robotics/sheet01_transforms/solution.py) |
    | `se2_compose` and `se2_inverse` of PoRA chapter 14 | [`pora_solutions/ch14/slam_utils.py`](../../pora_solutions/ch14/slam_utils.py) |

    Notation: $T_{AB}$ takes the coordinates of a point in frame $B$ to its coordinates in frame $A$.
    Angles are in degrees in this notebook. Sheet 01 and PoRA take angles in radians.
    Sources: Lynch and Park, *Modern Robotics*, sections 3.2.1, 3.2.3.3 and 3.3.1; Freiburg deck `01-transformations`, pages 2 to 7 (private copy).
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
    ## 1. A rotation turns every point and keeps its length

    The robot turns, and the points it sees must turn with it. Which matrix turns every point by one angle?
    A rotation $R(\theta)$ turns every point about the origin by the same angle $\theta$, counterclockwise.
    The x axis $e_1$ lands at $R e_1 = (\cos\theta, \sin\theta)$ (T1). The y axis $e_2$ lands at $R e_2 = (-\sin\theta, \cos\theta)$.
    A turn keeps sums and multiples (T2), so these two vectors are the columns of $R(\theta)$.
    They keep unit length and stay at a right angle. How do you undo the turn?
    Entry $(i, j)$ of $R^\top R$ is the dot product of columns $i$ and $j$ (T3): 1 on the diagonal, 0 elsewhere.
    So $R^\top R = I$, and the transpose undoes the turn: $R^{-1} = R^\top = R(-\theta)$.
    Drag the colored numbers sideways. Click a number to type a value.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, STATE, TangleLatex, mo):
    turn = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"R(\note{th}{\tangle{theta}}^\circ) = \begin{bmatrix} \cos \tangle{theta}^\circ & -\sin \tangle{theta}^\circ \\"
                r" \sin \tangle{theta}^\circ & \cos \tangle{theta}^\circ \end{bmatrix},"
                r"\qquad p = \bigl(\note{pxn}{\tangle{px}},\ \note{pyn}{\tangle{py}}\bigr)"
            ),
            parameters={
                "theta": {"value": 30, "min_value": 0, "max_value": 360, "step": 5, "digits": 0, "color": STATE},
                "px": {"value": 1.0, "min_value": -1.5, "max_value": 1.5, "step": 0.1, "digits": 1, "color": DATA},
                "py": {"value": 1.5, "min_value": -1.5, "max_value": 1.5, "step": 0.1, "digits": 1, "color": DATA},
            },
            notes={
                "th": {"text": "turn angle, counterclockwise", "side": "bottom"},
                "pxn": {"text": "x of the point to turn", "side": "bottom"},
                "pyn": {"text": "y of the point to turn", "side": "bottom"},
            },
            theme="light",
        )
    )
    return (turn,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, turn):
    _v, _v0 = turn.values, turn.committed_values
    turn_R = rotation(_v["theta"])
    turn_p = np.array([_v["px"], _v["py"]])
    turn_rp = turn_R @ turn_p
    _rp0 = rotation(_v0["theta"]) @ np.array([_v0["px"], _v0["py"]])
    _radius = float(np.linalg.norm(turn_p))

    def _tip(v, text):
        # The label sits a little beyond the arrow tip, so the labels of different arrows rarely touch.
        n = float(np.linalg.norm(v))
        u = v / n if n > 1e-9 else np.array([0.7, 0.7])
        return {"x": float(v[0]), "y": float(v[1]), "lx": float(v[0] + 0.3 * u[0]), "ly": float(v[1] + 0.3 * u[1]), "label": text}

    turn_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 36, marginRight: 16, marginTop: 16, marginBottom: 36,
            x: { domain: [-2.4, 2.4], grid: true, label: "x" },
            y: { domain: [-2.4, 2.4], grid: true, label: "y" },
            marks: [
                Plot.ruleX([0], { stroke: "#bbbbbb" }),
                Plot.ruleY([0], { stroke: "#bbbbbb" }),
                Plot.line(circle, { x: "x", y: "y", stroke: "#bbbbbb" }),
                Plot.arrow(before, { x1: 0, y1: 0, x2: "x", y2: "y", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.arrow(axes, { x1: 0, y1: 0, x2: "x", y2: "y", stroke: "#246bce", strokeWidth: 2 }),
                Plot.text(axes, { x: "lx", y: "ly", text: "label", fill: "#246bce", fontSize: 12 }),
                Plot.arrow(point, { x1: 0, y1: 0, x2: "x", y2: "y", stroke: "#147a68", strokeWidth: 2 }),
                Plot.text(point, { x: "lx", y: "ly", text: "label", fill: "#147a68", fontSize: 12 }),
                Plot.arrow(turned, { x1: 0, y1: 0, x2: "x", y2: "y", stroke: "#222222", strokeWidth: 2 }),
                Plot.text(turned, { x: "lx", y: "ly", text: "label", fill: "#222222", fontSize: 12 }),
            ],
        })
        """,
        variables={
            "circle": [{"x": _radius * math.cos(a), "y": _radius * math.sin(a)} for a in np.linspace(0.0, 2.0 * math.pi, 121)],
            "axes": [_tip(turn_R[:, 0], "Re₁"), _tip(turn_R[:, 1], "Re₂")],
            "point": [_tip(turn_p, "p")],
            "turned": [_tip(turn_rp, "Rp")],
            "before": [{"x": float(_rp0[0]), "y": float(_rp0[1])}],
        },
        width=340,
        height=340,
    )
    mo.hstack(
        [
            mo.vstack(
                [
                    turn,
                    mo.md(
                        rf"""
                        $R({_v["theta"]:.0f}^\circ) = {tex_matrix(turn_R, 3)}$, so $R\,p = ({tex_num(turn_rp[0])},\ {tex_num(turn_rp[1])})$.

                        Teal: a point $p$ that the robot sees. Black: the turned point $R\,p$. Blue: the turned axes $R e_1$ and $R e_2$.
                        The gray circle has radius $|p|$. Dashed gray: $R\,p$ at the start of the drag in progress.
                        """
                    ),
                ],
                gap=0.6,
            ),
            turn_plot,
        ],
        widths=[1, 0],
        gap=1,
        align="start",
    )
    return turn_R, turn_p, turn_rp


@app.cell(hide_code=True)
def _(mo, turn_R, turn_p, turn_rp):
    _back = turn_R.T @ turn_rp
    _err = np.max(np.abs(turn_R.T @ turn_R - np.eye(2)))
    mo.md(rf"""
    **Analogy.** Put a coin on a turntable and turn the table.
    The coin turns by the same angle and keeps its distance to the centre.

    **Do.** Predict first, then drag to check:

    1. Where does the x axis land for $\theta = 90^\circ$? Drag $\theta$ to 90 and read the arrow $Re_1$.
    2. Does $|R\,p|$ change when $\theta$ changes? Drag $\theta$ and watch the black arrow.
    3. What is $R\,p$ for $\theta = 180^\circ$? Drag $\theta$ to 180 and compare it with $p$.

    **Observe.** Now $|p| = {tex_num(np.linalg.norm(turn_p))}$ and $|R\,p| = {tex_num(np.linalg.norm(turn_rp))}$: the turn keeps the length.
    $\det R = {tex_num(np.linalg.det(turn_R))}$. The largest absolute entry of $R^\top R - I$ is {tex_noise(_err)}.
    The transpose turns the point back: $R^\top R\,p = ({tex_num(_back[0])},\ {tex_num(_back[1])})$, which is $p$.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_turn = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_turn])
    return (check_turn,)


@app.cell(hide_code=True)
def _(check_turn, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_turn.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. One matrix for a pose: chain frames, invert a pose

    The laser reports a point in its own frame, but the map needs it in the world frame. How do you get there?
    A robot at the pose $(x, y, \theta)$ has its origin at $t = (x, y)$ in the world (T4).
    Its x and y axes point along $R e_1$ and $R e_2$, the columns of $R(\theta)$ from section 1.
    A point $p = (p_x, p_y)$ in the robot frame sits at $t + p_x\,R e_1 + p_y\,R e_2 = R\,p + t$ in the world.
    So the pose turns the coordinates by $R(\theta)$, then shifts them by $t$.
    A turn and a shift are two steps, and a chain of frames would pile them up. One matrix for both would help.
    Append a 1 to the point, $\tilde p = (p_x, p_y, 1)$. Then one 3x3 matrix does both steps: $T\,\tilde p = (R\,p + t,\ 1)$.
    $T_{AB}$ takes coordinates in frame $B$ to coordinates in frame $A$.
    Frames chain by one product (T5), and the inner letters cancel. The closed form of the inverse goes back:

    $$T = \begin{bmatrix} R & t \\ 0 & 1 \end{bmatrix}, \qquad T_{AC} = T_{AB}\,T_{BC}, \qquad T^{-1} = \begin{bmatrix} R^\top & -R^\top t \\ 0 & 1 \end{bmatrix}.$$

    A robot frame $B$ stands in the world frame $W$, and a laser frame $L$ sits on the robot.
    The laser sees a point 1 m straight ahead, $l_L = (1, 0)$. The start values are the poses of sheet 01, Ex 2.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, STATE, TangleLatex, mo):
    pose = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"T_{WB} &= T\bigl(\note{xn}{\tangle{x}},\ \note{yn}{\tangle{y}},\ \note{hn}{\tangle{h}}^\circ\bigr) \\"
                r"T_{BL} &= T\bigl(\note{mn}{\tangle{m}},\ 0,\ \note{fn}{\tangle{f}}^\circ\bigr)"
                r"\end{aligned}"
            ),
            parameters={
                "x": {"value": 1.0, "min_value": -1.0, "max_value": 1.0, "step": 0.1, "digits": 1, "color": STATE},
                "y": {"value": 0.5, "min_value": -1.0, "max_value": 1.0, "step": 0.1, "digits": 1, "color": STATE},
                "h": {"value": 45, "min_value": -180, "max_value": 180, "step": 5, "digits": 0, "color": STATE},
                "m": {"value": 0.2, "min_value": -0.5, "max_value": 0.5, "step": 0.05, "digits": 2, "color": MODEL},
                "f": {"value": 180, "min_value": -180, "max_value": 180, "step": 5, "digits": 0, "color": MODEL},
            },
            notes={
                "xn": "robot x in the world",
                "yn": "robot y in the world",
                "hn": "robot heading",
                "mn": "laser offset on the robot",
                "fn": "laser mount angle",
            },
            theme="light",
        )
    )
    return (pose,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, pose):
    _v, _v0 = pose.values, pose.committed_values
    t_wb = se2(_v["x"], _v["y"], _v["h"])
    t_bl = se2(_v["m"], 0.0, _v["f"])
    t_wl = t_wb @ t_bl
    l_w = apply(t_wl, (1.0, 0.0))
    _swapped = apply(t_bl @ t_wb, (1.0, 0.0))
    _shift = float(np.linalg.norm(swap_shift(t_wb, t_bl)))
    _lx, _ly, _lh = pose_of(t_wl)
    _t_wl0 = se2(_v0["x"], _v0["y"], _v0["h"]) @ se2(_v0["m"], 0.0, _v0["f"])
    _o0, _l0 = apply(_t_wl0, (0.0, 0.0)), apply(_t_wl0, (1.0, 0.0))
    if _shift < 1e-9:
        _swap_text = r"lands on $l_W$ here: at this pose both orders give the same offset."
    else:
        _swap_text = rf"lands ${tex_length(_shift)}$ m from $l_W$, a wrong place."

    def _above(y, wish):
        # A label goes above its dot if wished, unless the dot sits near the top or bottom edge of the plot.
        return wish if abs(y) < 2.6 else y < 0.0

    # The l_W label goes to the side that the beam points to, so it never covers the beam.
    # The orange label goes away from the robot body. Two close dots stack both labels on the free side.
    _dy = 0.3 if _above(l_w[1], l_w[1] >= _ly) else -0.3
    if np.max(np.abs(_swapped - l_w)) < 0.7:
        _end = max(l_w[1], _swapped[1]) if _dy > 0 else min(l_w[1], _swapped[1])
        _lw_y, _sw_y = _end + _dy, _end + 2.0 * _dy
    else:
        _lw_y = l_w[1] + _dy
        _sw_y = _swapped[1] + (0.3 if _above(_swapped[1], _swapped[1] >= t_wb[1, 2]) else -0.3)

    def _frame(T, length):
        o, ex, ey = apply(T, (0.0, 0.0)), apply(T, (length, 0.0)), apply(T, (0.0, length))
        return [
            {"x1": float(o[0]), "y1": float(o[1]), "x2": float(ex[0]), "y2": float(ex[1]), "w": 2.5},
            {"x1": float(o[0]), "y1": float(o[1]), "x2": float(ey[0]), "y2": float(ey[1]), "w": 1.2},
        ]

    def _name(T, text):
        # The frame name sits next to the origin, opposite to its two axes.
        o = apply(T, (0.0, 0.0))
        d = apply(T, (1.0, 1.0)) - o
        at = o - 0.32 * d / np.linalg.norm(d)
        return [{"x": float(at[0]), "y": float(at[1]), "label": text}]

    # The pose ranges keep every mark inside the plot: each coordinate of the beam end and of the swapped point stays within 2.92 m of 0.
    frames_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 36, marginRight: 16, marginTop: 16, marginBottom: 36,
            x: { domain: [-3, 3], grid: true, label: "world x (m)" },
            y: { domain: [-3, 3], ticks: [-2.5, -2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2, 2.5], grid: true, label: "world y (m)" },
            marks: [
                Plot.link(before, { x1: "x1", y1: "y1", x2: "x2", y2: "y2", stroke: "#888888", strokeDasharray: "4,4", clip: true }),
                Plot.arrow(world, { x1: "x1", y1: "y1", x2: "x2", y2: "y2", stroke: "#444444", strokeWidth: "w", clip: true }),
                Plot.dot(body, { x: "x", y: "y", r: 13, stroke: "#246bce", strokeWidth: 1.5, clip: true }),
                Plot.arrow(robot, { x1: "x1", y1: "y1", x2: "x2", y2: "y2", stroke: "#246bce", strokeWidth: "w", clip: true }),
                Plot.arrow(laser, { x1: "x1", y1: "y1", x2: "x2", y2: "y2", stroke: "#6f5cbd", strokeWidth: "w", clip: true }),
                Plot.link(beam, { x1: "x1", y1: "y1", x2: "x2", y2: "y2", stroke: "#147a68", strokeWidth: 2.5,
                                  strokeDasharray: "1,5", strokeLinecap: "round", clip: true }),
                Plot.dot(beam, { x: "x2", y: "y2", fill: "#147a68", r: 4.5, clip: true }),
                Plot.dot(swapped, { x: "x", y: "y", fill: "#b45b1b", r: 3.2, clip: true }),
                Plot.text(lwtag, { x: "x", y: "y", text: "label", fill: "#147a68", fontStyle: "italic",
                                   stroke: "white", strokeWidth: 3, paintOrder: "stroke", clip: true }),
                Plot.text(swaptag, { x: "x", y: "y", text: "label", fill: "#b45b1b",
                                     stroke: "white", strokeWidth: 3, paintOrder: "stroke", clip: true }),
                Plot.text(wname, { x: "x", y: "y", text: "label", fill: "#444444", fontWeight: "bold", clip: true }),
                Plot.text(bname, { x: "x", y: "y", text: "label", fill: "#246bce", fontWeight: "bold", clip: true }),
                Plot.text(lname, { x: "x", y: "y", text: "label", fill: "#6f5cbd", fontWeight: "bold", clip: true }),
            ],
        })
        """,
        variables={
            "world": _frame(np.eye(3), 0.35),
            "robot": _frame(t_wb, 0.5),
            "laser": _frame(t_wl, 0.35),
            "body": [{"x": float(t_wb[0, 2]), "y": float(t_wb[1, 2])}],
            "beam": [{"x1": _lx, "y1": _ly, "x2": float(l_w[0]), "y2": float(l_w[1])}],
            "before": [{"x1": float(_o0[0]), "y1": float(_o0[1]), "x2": float(_l0[0]), "y2": float(_l0[1])}],
            "swapped": [{"x": float(_swapped[0]), "y": float(_swapped[1])}],
            "lwtag": [{"x": float(l_w[0]), "y": float(_lw_y), "label": "l_W"}],
            "swaptag": [{"x": float(_swapped[0]), "y": float(_sw_y), "label": "swapped order"}],
            "wname": _name(np.eye(3), "W"),
            "bname": _name(t_wb, "B"),
            "lname": _name(t_wl, "L"),
        },
        width=400,
        height=400,
    )
    mo.hstack(
        [
            mo.vstack(
                [
                    pose,
                    mo.md(
                        rf"""
                        $T_{{WL}} = T_{{WB}}\,T_{{BL}} = {tex_matrix(t_wl, 3)}$: the laser sits at $({tex_num(_lx)}, {tex_num(_ly)})$ and faces ${tex_deg(_lh)}^\circ$.
                        The point lands at $\tilde l_W = T_{{WL}}\,\tilde l_L = ({tex_num(l_w[0])}, {tex_num(l_w[1])}, 1)$.
                        Orange: the swapped product $T_{{BL}}\,T_{{WB}}\,\tilde l_L = ({tex_num(_swapped[0])}, {tex_num(_swapped[1])}, 1)$ {_swap_text}
                        Gray: world $W$. Blue: robot $B$. Purple: laser $L$. Teal dots: the beam to $l_W$. Thick arrows: x axes.
                        Dashed gray: the beam at the start of the drag in progress.
                        """
                    ),
                ],
                gap=0.6,
            ),
            frames_plot,
        ],
        widths=[1, 0],
        gap=1,
        align="start",
    )
    return l_w, t_bl, t_wb


@app.cell(hide_code=True)
def _(l_w, mo, t_bl, t_wb):
    _inv = invert(t_wb)
    _ix, _iy, _ih = pose_of(_inv)
    _back = apply(_inv, l_w)
    _on_robot = apply(t_bl, (1.0, 0.0))
    _err = np.max(np.abs(t_wb @ _inv - np.eye(3)))
    mo.md(rf"""
    **Analogy.** A passenger walks on the deck of a ferry.
    Her place on the sea chart is the ferry pose times her place on the deck.

    **Do.** Predict first, then drag to check:

    1. Where does the beam point for a mount angle of $0^\circ$? Drag the purple angle to 0 and watch the teal beam.
    2. Does the swapped product $T_{{BL}}\,T_{{WB}}$ give the same point? Compare the orange dot with the teal dot.
    3. Put the robot at $(1, 0)$ with heading $90^\circ$. Where is the world origin in the robot frame? Read $-R^\top t$ below.

    **Observe.** The closed form gives $T_{{WB}}^{{-1}} = T({tex_num(_ix)}, {tex_num(_iy)}, {tex_deg(_ih)}^\circ)$: the inverse of a pose is a pose again.
    Its offset $-R^\top t = ({tex_num(_inv[0, 2])}, {tex_num(_inv[1, 2])})$ is the world origin, seen from the robot.
    Back from the world, $T_{{WB}}^{{-1}}\,\tilde l_W = ({tex_num(_back[0])}, {tex_num(_back[1])}, 1)$.
    This matches the point in the robot frame, $T_{{BL}}\,\tilde l_L = ({tex_num(_on_robot[0])}, {tex_num(_on_robot[1])}, 1)$.
    In matrices, $T_{{WB}}^{{-1}}\,T_{{WL}} = T_{{BL}}$: the inner letters $W$ cancel.
    The largest absolute entry of $T_{{WB}}\,T_{{WB}}^{{-1}} - I$ is {tex_noise(_err)}.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_pose = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_pose])
    return (check_pose,)


@app.cell(hide_code=True)
def _(check_pose, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_pose.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. In 3D the order of two turns matters

    Section 2 showed that the order of two poses matters. In the plane, the order of two turns does not.
    Is that still true in space? In space a rotation turns about an axis.
    $R_x(\alpha)$ turns about the x axis, and $R_y(\beta)$ about the y axis:

    $$R_x(\alpha) = \begin{bmatrix} 1 & 0 & 0 \\ 0 & \cos\alpha & -\sin\alpha \\ 0 & \sin\alpha & \cos\alpha \end{bmatrix}, \qquad R_y(\beta) = \begin{bmatrix} \cos\beta & 0 & \sin\beta \\ 0 & 1 & 0 \\ -\sin\beta & 0 & \cos\beta \end{bmatrix}.$$

    A positive angle follows the right-hand rule. Point your right thumb along the axis.
    Your fingers then curl in the direction of a positive turn.
    In the plane two turns commute: $R(a)\,R(b) = R(a + b) = R(b)\,R(a)$. In space they do not commute in general.
    The exceptions are two turns about one axis, a turn by $0^\circ$, and two half turns about perpendicular axes.
    The product $R_x R_y\,p$ turns $p$ about the y axis first (T5), then about the fixed x axis.
    The two orders differ by a turn of angle $\varphi$, the gap.
    For small angles, $\varphi \approx |\alpha\beta|$ with both angles in radians. This is the small-angle law.
    A tool points straight up, along $e_z$. Where does its tip end after each order?
    """)
    return


@app.cell(hide_code=True)
def _(STATE, TangleLatex, mo):
    order = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"R_x(\note{an}{\tangle{alpha}}^\circ)\,R_y(\note{bn}{\tangle{beta}}^\circ)"
                r"\;\overset{?}{=}\; R_y(\tangle{beta}^\circ)\,R_x(\tangle{alpha}^\circ)"
            ),
            parameters={
                "alpha": {"value": 60, "min_value": -90, "max_value": 90, "step": 5, "digits": 0, "color": STATE},
                "beta": {"value": 40, "min_value": -90, "max_value": 90, "step": 5, "digits": 0, "color": STATE},
            },
            notes={
                "an": {"text": "turn about the x axis", "side": "top"},
                "bn": {"text": "turn about the y axis", "side": "top"},
            },
            theme="light",
        )
    )
    return (order,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, order):
    _v, _v0 = order.values, order.committed_values
    _a, _b = _v["alpha"], _v["beta"]
    gap = order_gap_deg(_a, _b)
    _tips_apart = tip_angle_deg(_a, _b)
    _xy, _yx = rot_x(_a) @ rot_y(_b), rot_y(_b) @ rot_x(_a)
    _route_xy = tip_route(_a, _b, y_first=True)
    _route_yx = tip_route(_a, _b, y_first=False)
    tip_xy, tip_yx = _route_xy[-1], _route_yx[-1]
    _before = [{"x": float(p[0]), "y": float(p[1]), "route": name}
               for name, first in (("xy", True), ("yx", False))
               for p in tip_route(_v0["alpha"], _v0["beta"], y_first=first)]
    if gap < 1e-9:
        _sign = "="
        _gap_text = rf"The two products are equal here, so the gap is $\varphi = {gap:.1f}^\circ$."
        _tip_text = "Both orders put the tool tip at the same place."
    else:
        _sign = r"\neq"
        _gap_text = rf"The two products differ by a turn of $\varphi = {gap:.1f}^\circ$, the gap."
        _tip_text = (rf"The two tips are only ${_tips_apart:.1f}^\circ$ apart."
                     r" $\varphi$ also counts a twist of the tool about its own axis, which no tip can show.")
    routes_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 36, marginRight: 16, marginTop: 16, marginBottom: 36,
            x: { domain: [-1.15, 1.15], grid: true, label: "x (seen from above)" },
            y: { domain: [-1.15, 1.15], grid: true, label: "y" },
            marks: [
                Plot.line(rim, { x: "x", y: "y", stroke: "#bbbbbb" }),
                Plot.line(before, { x: "x", y: "y", z: "route", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(xy, { x: "x", y: "y", stroke: "#222222", strokeWidth: 2 }),
                Plot.line(yx, { x: "x", y: "y", stroke: "#222222", strokeWidth: 1.5, marker: "dot" }),
                Plot.link(tips, { x1: "x1", y1: "y1", x2: "x2", y2: "y2", stroke: "#b45b1b", strokeWidth: 2.5 }),
                Plot.dot(ends, { x: "x", y: "y", fill: "#222222", r: 4 }),
                Plot.dot(start, { x: "x", y: "y", fill: "#444444", r: 3 }),
                Plot.text(start, { x: "x", y: "y", text: "label", fill: "#444444", dx: -6, dy: -9, textAnchor: "end" }),
            ],
        })
        """,
        variables={
            "rim": [{"x": math.cos(t), "y": math.sin(t)} for t in np.linspace(0.0, 2.0 * math.pi, 121)],
            "before": _before,
            "xy": [{"x": float(p[0]), "y": float(p[1])} for p in _route_xy],
            "yx": [{"x": float(p[0]), "y": float(p[1])} for p in _route_yx[::3]],
            "tips": [{"x1": float(tip_xy[0]), "y1": float(tip_xy[1]), "x2": float(tip_yx[0]), "y2": float(tip_yx[1])}],
            "ends": [{"x": float(tip[0]), "y": float(tip[1])} for tip in (tip_xy, tip_yx)],
            "start": [{"x": 0.0, "y": 0.0, "label": "start: straight up"}],
        },
        width=340,
        height=340,
    )
    mo.hstack(
        [
            mo.vstack(
                [
                    order,
                    mo.md(
                        rf"""
                        $$R_x R_y = {tex_matrix(_xy, 2)} {_sign} {tex_matrix(_yx, 2)} = R_y R_x$$

                        {_gap_text}
                        The plot shows the tool tip from above. Solid black: $R_x R_y$, y first. Black with dots: $R_y R_x$, x first.
                        Orange: the segment between the two tips. {_tip_text}
                        Dashed gray: the routes at the start of the drag in progress.
                        """
                    ),
                ],
                gap=0.6,
            ),
            routes_plot,
        ],
        widths=[1, 0],
        gap=1,
        align="start",
    )
    return gap, tip_xy, tip_yx


@app.cell(hide_code=True)
def _(gap, mo, order, tip_xy, tip_yx):
    _a, _b = order.values["alpha"], order.values["beta"]
    _ra, _rb = abs(math.radians(_a)), abs(math.radians(_b))
    mo.md(rf"""
    **Analogy.** Hold a book flat. Turn it a quarter turn about one edge, then about another edge.
    Swap the order, and the book ends in another pose.

    **Do.** Predict first, then drag to check:

    1. Set $\beta$ to 0. What is the gap $\varphi$ now? Drag and read $\varphi$.
    2. Note $\varphi$. Then halve both angles, for example $60 \to 30$ and $40 \to 20$. Does $\varphi$ halve, or drop to a quarter?
    3. Set both angles to 90. Where does the tool point after each order? Use your right hand, then read the tips below.

    **Observe.** Now $\varphi = {gap:.1f}^\circ$.
    The closed form $\sin\tfrac{{\varphi}}{{4}} = \bigl|\sin\tfrac{{\alpha}}{{2}}\,\sin\tfrac{{\beta}}{{2}}\bigr|$ gives ${order_gap_closed_form_deg(_a, _b):.1f}^\circ$ as well.
    With both angles in radians, the small-angle law gives $|\alpha\beta| = {tex_num(_ra)} \cdot {tex_num(_rb)} = {tex_num(_ra * _rb)}\ \text{{rad}} = {small_angle_gap_deg(_a, _b):.1f}^\circ$.
    The tool tip ends at $({tex_num(tip_xy[0], 2)}, {tex_num(tip_xy[1], 2)}, {tex_num(tip_xy[2], 2)})$ after $R_x R_y$.
    It ends at $({tex_num(tip_yx[0], 2)}, {tex_num(tip_yx[1], 2)}, {tex_num(tip_yx[2], 2)})$ after $R_y R_x$.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_order = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_order])
    return (check_order,)


@app.cell(hide_code=True)
def _(check_order, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_order.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            r"Derivation: the columns of $R(\theta)$": mo.md(r"""
            Why start with the two axes? A turn keeps sums and multiples (T2), so the axes fix every point.
            The x axis $e_1 = (1, 0)$ turned by $\theta$ lands at $(\cos\theta, \sin\theta)$.
            This is the definition of cosine and sine on the unit circle (T1).
            The y axis is the x axis turned by $90^\circ$. It lands at $(\cos(\theta + 90^\circ), \sin(\theta + 90^\circ)) = (-\sin\theta, \cos\theta)$.
            A turn is linear (T2), so it sends $p = p_x e_1 + p_y e_2$ to the same mix of the turned axes:

            $$R(\theta)\,p = p_x \begin{bmatrix} \cos\theta \\ \sin\theta \end{bmatrix} + p_y \begin{bmatrix} -\sin\theta \\ \cos\theta \end{bmatrix}.$$

            Is there a second route to check this? In the complex plane the same turn is a product: $(p_x + i\,p_y)\,e^{i\theta}$.
            `test_rotation_matches_complex_multiplication` checks $R(\theta)\,p$ against this product.
            A third route builds the turn from many small ones. A small turn $d\theta$ moves $p$ at a right angle to its radius: $dp = J\,p\,d\theta$ with $J = R(90^\circ)$.
            `test_many_small_turns_build_the_rotation` multiplies $2^{20}$ such steps and lands on $R(\theta)$.
            """),
            "Derivation: the chain and the closed-form inverse": mo.md(r"""
            Why a product? Each frame knows only its pose in the next frame, so a point must pass through them in turn.
            Frame $C$ has the pose $(R, t)$ in frame $B$. Its axes are the columns of $R$, and its origin is $t$ (T4).
            A point with coordinates $p_C$ in frame $C$ sits at $p_B = R\,p_C + t$ in frame $B$, as in section 2.
            With a 1 appended this reads $\tilde p_B = T_{BC}\,\tilde p_C$.
            Frame $A$ sees the point at $\tilde p_A = T_{AB}\,\tilde p_B = T_{AB}\,T_{BC}\,\tilde p_C$ (T5). So $T_{AC} = T_{AB}\,T_{BC}$.
            What does the product hold? Multiply the blocks:

            $$\begin{bmatrix} R_1 & t_1 \\ 0 & 1 \end{bmatrix}\begin{bmatrix} R_2 & t_2 \\ 0 & 1 \end{bmatrix} = \begin{bmatrix} R_1 R_2 & R_1 t_2 + t_1 \\ 0 & 1 \end{bmatrix}.$$

            The headings add in both orders, because turns in the plane commute.
            The offsets differ: $T_1 T_2$ has $R_1 t_2 + t_1$, and $T_2 T_1$ has $R_2 t_1 + t_2$.
            So the swapped product shifts every point by the same vector, $(R_2 - I)\,t_1 - (R_1 - I)\,t_2$.
            `test_swapped_order_only_shifts_the_point` checks this shift with complex numbers.
            Why no general 3x3 inverse? Section 1 already undoes the turn with $R^\top$.
            For the inverse, solve $p_A = R\,p_B + t$ for $p_B$: $p_B = R^\top (p_A - t) = R^\top p_A - R^\top t$.
            Read off the blocks: $T^{-1}$ has $R^\top$ in the corner and $-R^\top t$ as its offset.
            In PoRA, `se2_compose(a, b)` returns the pose of $T(a)\,T(b)$, and `se2_inverse(p)` returns the pose of $T(p)^{-1}$.
            `test_chain_matches_complex_numbers` and `test_closed_form_inverse_matches_numpy` check these steps.
            `test_plane_turns_commute_but_poses_do_not` checks the order effect on a case you can do by hand.
            """),
            "Derivation: the order gap in 3D": mo.md(r"""
            Why start with small turns? Their products expand into short sums, and the sums compare term by term.
            All angles are in radians here.
            A small turn by $\alpha$ about x moves a point $p$ by $\alpha\,e_x \times p$.
            Write this as $\alpha\,J_x\,p$. $J_y$ and $J_z$ do the same for the y and z axes.
            On the x-y plane, $J_z$ acts like $J$ in the first derivation.
            Expand each turn as a matrix exponential (Lynch and Park, section 3.2.3): $R_x(\alpha) = I + \alpha J_x + \tfrac{1}{2}\alpha^2 J_x^2 + \dots$.
            The same holds for $R_y(\beta)$ with $J_y$.
            In the difference of the two orders, every term up to second order cancels, except the mixed term:

            $$R_x R_y - R_y R_x = \alpha\beta\,(J_x J_y - J_y J_x) + \dots = \alpha\beta\,J_z + \dots$$

            So $R_y R_x \approx R_x R_y\,(I - \alpha\beta\,J_z)$, and $I - \alpha\beta\,J_z$ is a small turn by $-\alpha\beta$ about z.
            The gap is about $|\alpha\beta|$: halve both angles, and the gap drops to a quarter.
            `test_commutator_of_small_turns_is_a_turn_about_z` checks $J_x J_y - J_y J_x = J_z$ and this limit with the helpers.

            Why quaternions? The expansion holds only for small angles. Unit quaternions give the exact gap.
            A unit quaternion $q = (\cos\tfrac{\alpha}{2},\ \sin\tfrac{\alpha}{2}\,u)$ turns by $\alpha$ about the unit axis $u$.
            The product of two quaternions turns like the product of the two matrices (Solà 2017, arXiv:1711.02508).
            Write $c_a = \cos\tfrac{\alpha}{2}$, $s_a = \sin\tfrac{\alpha}{2}$, and the same for $\beta$. The Hamilton product gives

            $$q_x q_y = c_a c_b + s_a c_b\,i + c_a s_b\,j + s_a s_b\,k, \qquad q_y q_x = c_a c_b + s_a c_b\,i + c_a s_b\,j - s_a s_b\,k.$$

            The two products differ only in the sign of the $k$ part.
            The turn between them is $(q_x q_y)^{*}\,(q_y q_x)$. Its real part is the 4D dot product of the two:
            $c_a^2 c_b^2 + s_a^2 c_b^2 + c_a^2 s_b^2 - s_a^2 s_b^2 = 1 - 2\,s_a^2 s_b^2$.
            A real part $w \ge 0$ means a turn by $\varphi$ with $\cos\tfrac{\varphi}{2} = w$.
            Here $w \ge \tfrac{1}{2}$, because $s_a^2 \le \tfrac{1}{2}$ and $s_b^2 \le \tfrac{1}{2}$ for angles up to $90^\circ$.
            With $\cos 2x = 1 - 2\sin^2 x$ this gives $\sin\tfrac{\varphi}{4} = |s_a s_b|$.
            Beyond $90^\circ$, $w$ can turn negative. Then the turn is $360^\circ - \varphi$, and the helper folds it back.
            For small angles, $\sin x \approx x$ gives $\varphi \approx |\alpha\beta|$ again, the small-angle law.
            `test_order_gap_matches_quaternions` checks the matrices and the closed form against quaternion products.
            `test_two_quarter_turns_give_a_third_of_a_turn` and `test_small_turns_nearly_commute` check two special cases.
            `test_the_exceptions_commute` checks the exceptions of section 3 on cases you can do by hand.
            `test_tips_differ_by_less_than_the_gap` checks that the tool tips never differ by more than $\varphi$.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _x, _y, _h = 2.0, 1.0, 90.0
    _t = se2(_x, _y, _h)
    _axis = _t[:2, 0]
    _landmark = apply(_t, (1.0, 0.0))
    mo.vstack(
        [
            mo.md(rf"""
            ## 4. Teach back

            **Teach back.** A robot stands at $({tex_num(_x, 0)}, {tex_num(_y, 0)})$ with heading ${tex_deg(_h)}^\circ$, along the world y axis.
            Its laser sits at the robot centre and sees a landmark 1 m straight ahead.
            Explain to a friend where the landmark is in the world, and why $T_{{WB}}$ puts it there.
            Answer aloud before you open the answer.
            """),
            mo.accordion(
                {
                    "Answer": mo.md(
                        rf"""
                        The laser sits at the robot centre, so the landmark is at $l_B = (1, 0)$ in the robot frame.
                        The robot x axis is the first column of $R({tex_deg(_h)}^\circ)$: $R e_1 = ({tex_num(_axis[0], 1)}, {tex_num(_axis[1], 1)})$ in the world.
                        So the landmark lands at $t + 1 \cdot R e_1 = ({tex_num(_landmark[0], 1)}, {tex_num(_landmark[1], 1)})$.
                        The matrix says the same: $T_{{WB}}\,\tilde l_B = ({tex_num(_landmark[0], 1)}, {tex_num(_landmark[1], 1)}, 1)$.
                        The sheet 01 README uses the same example pose in Ex 1 (a) and finds the same landmark.
                        """
                    )
                }
            ),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread section 2 and the second derivation.
            Then redo Ex 1 of sheet 01 on paper, or read Lynch and Park, section 3.3.1.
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
