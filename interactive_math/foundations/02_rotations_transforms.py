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
    """T times (p, 1): a point (shape (2,)) or points (shape (n, 2)) from frame B into frame A, for T = T_AB."""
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
    """The pose (x, y, theta) of a homogeneous matrix; theta in degrees from atan2, in (-180, 180]."""
    return float(T[0, 2]), float(T[1, 2]), math.degrees(math.atan2(T[1, 0], T[0, 0]))


@app.function
def rot_x(alpha_deg):
    """3D rotation by alpha degrees about the x axis (right-hand rule)."""
    a = math.radians(alpha_deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


@app.function
def rot_y(beta_deg):
    """3D rotation by beta degrees about the y axis (right-hand rule)."""
    b = math.radians(beta_deg)
    c, s = math.cos(b), math.sin(b)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


@app.function
def rotation_angle_deg(R):
    """Turn angle of a 3x3 rotation matrix in degrees, in [0, 180].

    |R - R^T| = 2 sqrt(2) sin(phi) and tr R - 1 = 2 cos(phi). Their atan2 stays accurate for small and large phi.
    """
    return math.degrees(math.atan2(np.linalg.norm(R - R.T) / math.sqrt(2.0), np.trace(R) - 1.0))


@app.function
def order_gap_deg(alpha_deg, beta_deg):
    """Turn angle between R_x(alpha) R_y(beta) and R_y(beta) R_x(alpha), in degrees."""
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
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("What are the two columns of the 2D rotation R(θ)?",
         "Where the x and y axes land: (cos θ, sin θ) and (−sin θ, cos θ)."),
        ("Why is the inverse of a rotation its transpose?",
         "Its columns have unit length and stand at a right angle. So R^T R = I, and R^T undoes R."),
        ("T_AB takes a point from which frame to which frame?",
         "From frame B to frame A: p_A = T_AB p_B. In a chain the inner letters cancel: T_AC = T_AB T_BC."),
        ("Write the inverse of T = [R t; 0 1] in closed form.",
         "T^-1 = [R^T, −R^T t; 0 1]. The offset −R^T t is the old origin, seen from the moved frame."),
        ("Which product gives pose x2 seen from pose x1?",
         "T_12 = T_1^-1 T_2: go back from x1 to the world, then forward to x2."),
        ("Do two rotations commute?",
         "In the plane, yes: R(a) R(b) = R(a + b). In 3D, no: R_x R_y and R_y R_x differ by about |αβ| for small angles."),
    ]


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
        d = (h - h1 - h2) % 360.0
        assert min(d, 360.0 - d) < 1e-9
        point = complex(x1, y1) + e1 * (complex(x2, y2) + e2 * complex(px, py))
        got = apply(se2(x1, y1, h1) @ se2(x2, y2, h2), (px, py))
        assert abs(got[0] - point.real) < 1e-12 and abs(got[1] - point.imag) < 1e-12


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
    # Turns in the plane add their angles in either order. Poses with offsets do not commute.
    a, b = 40.0, 110.0
    assert np.max(np.abs(rotation(a) @ rotation(b) - rotation(b) @ rotation(a))) < 1e-12
    assert np.max(np.abs(rotation(a) @ rotation(b) - rotation(a + b))) < 1e-12
    # By hand: T1 = T(1, 0, 90), T2 = T(1, 0, 0). T1 T2 turns the second offset: (1, 1). T2 T1 does not: (2, 0).
    t1, t2 = se2(1.0, 0.0, 90.0), se2(1.0, 0.0, 0.0)
    assert np.allclose(pose_of(t1 @ t2), (1.0, 1.0, 90.0))
    assert np.allclose(pose_of(t2 @ t1), (2.0, 0.0, 90.0))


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

    for alpha in np.arange(-180.0, 181.0, 15.0):
        for beta in np.arange(-180.0, 181.0, 15.0):
            a, b = math.radians(alpha) / 2.0, math.radians(beta) / 2.0
            qx = np.array([math.cos(a), math.sin(a), 0.0, 0.0])
            qy = np.array([math.cos(b), 0.0, math.sin(b), 0.0])
            rel = qmul(qmul(qx, qy) * np.array([1.0, -1.0, -1.0, -1.0]), qmul(qy, qx))
            phi = math.degrees(2.0 * math.atan2(np.linalg.norm(rel[1:]), abs(rel[0])))
            assert abs(order_gap_deg(alpha, beta) - phi) < 1e-9
            assert abs(order_gap_closed_form_deg(alpha, beta) - phi) < 1e-6


@app.function
def test_two_quarter_turns_give_a_third_of_a_turn():
    # Textbook value (the turns of a cube): R_x(90) R_y(90) is a 120 degree turn about the diagonal (1, 1, 1).
    q = rot_x(90.0) @ rot_y(90.0)
    assert abs(rotation_angle_deg(q) - 120.0) < 1e-9
    axis = np.array([q[2, 1] - q[1, 2], q[0, 2] - q[2, 0], q[1, 0] - q[0, 1]])
    assert np.allclose(axis / np.linalg.norm(axis), np.ones(3) / math.sqrt(3.0))
    assert abs(order_gap_deg(90.0, 90.0) - 120.0) < 1e-9


@app.function
def test_small_turns_nearly_commute():
    # Second-order law: gap / |alpha beta| -> 1 as both angles shrink. Relative error about (a^2 + b^2) / 24.
    for alpha, beta in [(0.5, 0.5), (1.0, -0.3), (-0.2, 0.8)]:
        assert abs(order_gap_deg(alpha, beta) / small_angle_gap_deg(alpha, beta) - 1.0) < 1e-4
    # Halve both angles: the gap drops to about a quarter, not to a half.
    assert abs(order_gap_deg(5.0, 5.0) / order_gap_deg(10.0, 10.0) - 0.25) < 2e-3


@app.function
def test_tool_tip_routes_end_where_the_hand_formula_says():
    # By hand: R_x(a) R_y(b) e_z = (sin b, -sin a cos b, cos a cos b); R_y(b) R_x(a) e_z = (cos a sin b, -sin a, cos a cos b).
    a, b = math.radians(60.0), math.radians(45.0)
    assert np.allclose(tip_route(60.0, 45.0, y_first=True)[-1],
                       (math.sin(b), -math.sin(a) * math.cos(b), math.cos(a) * math.cos(b)))
    assert np.allclose(tip_route(60.0, 45.0, y_first=False)[-1],
                       (math.cos(a) * math.sin(b), -math.sin(a), math.cos(a) * math.cos(b)))


@app.cell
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
    # Rotations and homogeneous transforms

    A robot, its laser and the world each have their own frame. A laser point means nothing until you know its frame.
    One 3x3 matrix moves a point from one frame to the next. A product of such matrices chains the frames.

    | Where this idea lives in the repository | File |
    |---|---|
    | Sheet 01: frames, a pose matrix, a laser scan | [`mobile_robotics/sheet01_transforms/`](../../mobile_robotics/sheet01_transforms/README.md) |
    | `se2` and the closed-form `invert` of sheet 01 | [`mobile_robotics/sheet01_transforms/solution.py`](../../mobile_robotics/sheet01_transforms/solution.py) |
    | `se2_compose` and `se2_inverse` of PoRA chapter 14 | [`pora_solutions/ch14/slam_utils.py`](../../pora_solutions/ch14/slam_utils.py) |

    Notation: $T_{AB}$ takes the coordinates of a point in frame $B$ to its coordinates in frame $A$. Angles are in degrees.
    Sources: Lynch and Park, *Modern Robotics*, sections 3.2.1 and 3.3.1; Freiburg deck `01-transformations`, pages 2 to 7 (private copy).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. A rotation turns every point and keeps its length

    A rotation $R(\theta)$ turns every point about the origin by the same angle $\theta$, counterclockwise.
    The x axis $e_1$ lands at $R e_1 = (\cos\theta, \sin\theta)$. The y axis $e_2$ lands at $R e_2 = (-\sin\theta, \cos\theta)$.
    These two vectors are the columns of $R(\theta)$. They keep unit length and stay at a right angle.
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
                r"\qquad p = \big(\note{pxn}{\tangle{px}},\ \note{pyn}{\tangle{py}}\big)"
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
                        The gray circle has radius $|p|$. Dashed gray: $R\,p$ before your last drag.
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
    $\det R = {tex_num(np.linalg.det(turn_R))}$. The largest entry of $R^\top R - I$ is ${tex_small(_err)}$, rounding noise only.
    The transpose turns the point back: $R^\top R\,p = ({tex_num(_back[0])},\ {tex_num(_back[1])})$, which is $p$.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. One matrix for a pose: chain frames, invert a pose

    A pose $(x, y, \theta)$ turns a point by $R(\theta)$, then shifts it by $t = (x, y)$.
    Append a 1 to the point, $\tilde p = (p_x, p_y, 1)$, and one 3x3 matrix $T(x, y, \theta)$ does both steps.
    $T_{AB}$ maps frame $B$ into frame $A$. Frames chain by one product, and the inner letters cancel.
    The closed form of the inverse goes back:

    $$T = \begin{bmatrix} R & t \\ 0 & 1 \end{bmatrix}, \qquad T_{AC} = T_{AB}\,T_{BC}, \qquad T^{-1} = \begin{bmatrix} R^\top & -R^\top t \\ 0 & 1 \end{bmatrix}.$$

    A robot frame $B$ stands in the world frame $W$, and a laser frame $L$ sits on the robot.
    The laser sees a point 1 m straight ahead, $l_L = (1, 0)$. The start values are the poses of sheet 01.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, STATE, TangleLatex, mo):
    pose = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"T_{WB} &= T\big(\note{xn}{\tangle{x}},\ \note{yn}{\tangle{y}},\ \note{hn}{\tangle{h}}^\circ\big) \\"
                r"T_{BL} &= T\big(\note{mn}{\tangle{m}},\ 0,\ \note{fn}{\tangle{f}}^\circ\big)"
                r"\end{aligned}"
            ),
            parameters={
                "x": {"value": 1.0, "min_value": -1.5, "max_value": 1.5, "step": 0.1, "digits": 1, "color": STATE},
                "y": {"value": 0.5, "min_value": -1.5, "max_value": 1.5, "step": 0.1, "digits": 1, "color": STATE},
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
    _lx, _ly, _lh = pose_of(t_wl)
    _t_wl0 = se2(_v0["x"], _v0["y"], _v0["h"]) @ se2(_v0["m"], 0.0, _v0["f"])
    _o0, _l0 = apply(_t_wl0, (0.0, 0.0)), apply(_t_wl0, (1.0, 0.0))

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

    frames_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 36, marginRight: 16, marginTop: 16, marginBottom: 36,
            x: { domain: [-2.6, 2.6], grid: true, label: "world x (m)" },
            y: { domain: [-2.6, 2.6], grid: true, label: "world y (m)" },
            marks: [
                Plot.link(before, { x1: "x1", y1: "y1", x2: "x2", y2: "y2", stroke: "#888888", strokeDasharray: "4,4", clip: true }),
                Plot.arrow(world, { x1: "x1", y1: "y1", x2: "x2", y2: "y2", stroke: "#444444", strokeWidth: "w", clip: true }),
                Plot.dot(body, { x: "x", y: "y", r: 13, stroke: "#246bce", strokeWidth: 1.5, clip: true }),
                Plot.link(beam, { x1: "x1", y1: "y1", x2: "x2", y2: "y2", stroke: "#147a68", strokeWidth: 2, clip: true }),
                Plot.dot(beam, { x: "x2", y: "y2", fill: "#147a68", r: 4.5, clip: true }),
                Plot.arrow(robot, { x1: "x1", y1: "y1", x2: "x2", y2: "y2", stroke: "#246bce", strokeWidth: "w", clip: true }),
                Plot.arrow(laser, { x1: "x1", y1: "y1", x2: "x2", y2: "y2", stroke: "#6f5cbd", strokeWidth: "w", clip: true }),
                Plot.dot(swapped, { x: "x", y: "y", fill: "#b45b1b", r: 4.5, clip: true }),
                Plot.text(swapped, { x: "x", y: "y", text: "label", fill: "#b45b1b", dy: -11, clip: true }),
                Plot.text(wname, { x: "x", y: "y", text: "label", fill: "#444444", fontWeight: "bold", clip: true }),
                Plot.text(bname, { x: "x", y: "y", text: "label", fill: "#246bce", fontWeight: "bold", clip: true }),
                Plot.text(lname, { x: "x", y: "y", text: "label", fill: "#6f5cbd", fontWeight: "bold", clip: true }),
            ],
        })
        """,
        variables={
            "world": _frame(np.eye(3), 0.6),
            "robot": _frame(t_wb, 0.6),
            "laser": _frame(t_wl, 0.4),
            "body": [{"x": float(t_wb[0, 2]), "y": float(t_wb[1, 2])}],
            "beam": [{"x1": _lx, "y1": _ly, "x2": float(l_w[0]), "y2": float(l_w[1])}],
            "before": [{"x1": float(_o0[0]), "y1": float(_o0[1]), "x2": float(_l0[0]), "y2": float(_l0[1])}],
            "swapped": [{"x": float(_swapped[0]), "y": float(_swapped[1]), "label": "swapped order"}],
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
                        $T_{{WL}} = T_{{WB}}\,T_{{BL}} = {tex_matrix(t_wl, 3)}$: the laser sits at $({tex_num(_lx)}, {tex_num(_ly)})$ and faces ${_lh:.0f}^\circ$.
                        The point lands at $l_W = T_{{WL}}\,\tilde l_L = ({tex_num(l_w[0])}, {tex_num(l_w[1])})$.
                        Orange: the swapped product $T_{{BL}}\,T_{{WB}}\,\tilde l_L = ({tex_num(_swapped[0])}, {tex_num(_swapped[1])})$, a wrong place.
                        Gray: world $W$. Blue: robot $B$. Purple: laser $L$. Teal: the beam. Thick arrows: x axes.
                        Dashed gray: the beam before your last drag.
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

    **Observe.** The closed form gives $T_{{WB}}^{{-1}} = T({tex_num(_ix)}, {tex_num(_iy)}, {_ih:.0f}^\circ)$: the inverse of a pose is a pose again.
    Its offset $-R^\top t = ({tex_num(_inv[0, 2])}, {tex_num(_inv[1, 2])})$ is the world origin, seen from the robot.
    Back from the world, $T_{{WB}}^{{-1}}\,l_W = ({tex_num(_back[0])}, {tex_num(_back[1])})$.
    This matches the point in the robot frame, $T_{{BL}}\,l_L = ({tex_num(_on_robot[0])}, {tex_num(_on_robot[1])})$.
    The largest entry of $T_{{WB}}\,T_{{WB}}^{{-1}} - I$ is ${tex_small(_err)}$, rounding noise only.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. In 3D the order of two turns matters

    In space a rotation turns about an axis. $R_x(\alpha)$ turns about the x axis, and $R_y(\beta)$ about the y axis:

    $$R_x(\alpha) = \begin{bmatrix} 1 & 0 & 0 \\ 0 & \cos\alpha & -\sin\alpha \\ 0 & \sin\alpha & \cos\alpha \end{bmatrix}, \qquad R_y(\beta) = \begin{bmatrix} \cos\beta & 0 & \sin\beta \\ 0 & 1 & 0 \\ -\sin\beta & 0 & \cos\beta \end{bmatrix}.$$

    In the plane two turns commute: $R(a)\,R(b) = R(a + b) = R(b)\,R(a)$. In space they do not.
    The product $R_x R_y\,p$ turns $p$ about the y axis first, then about the fixed x axis.
    A tool points straight up, along $e_z$. Where does its tip end after each order?
    """)
    return


@app.cell(hide_code=True)
def _(STATE, TangleLatex, mo):
    order = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"R_x(\note{an}{\tangle{alpha}}^\circ)\,R_y(\note{bn}{\tangle{beta}}^\circ)"
                r"\;\neq\; R_y(\tangle{beta}^\circ)\,R_x(\tangle{alpha}^\circ)"
            ),
            parameters={
                "alpha": {"value": 60, "min_value": -90, "max_value": 90, "step": 5, "digits": 0, "color": STATE},
                "beta": {"value": 45, "min_value": -90, "max_value": 90, "step": 5, "digits": 0, "color": STATE},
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
    _a, _b = order.values["alpha"], order.values["beta"]
    gap = order_gap_deg(_a, _b)
    _xy, _yx = rot_x(_a) @ rot_y(_b), rot_y(_b) @ rot_x(_a)
    _route_xy = tip_route(_a, _b, y_first=True)
    _route_yx = tip_route(_a, _b, y_first=False)
    tip_xy, tip_yx = _route_xy[-1], _route_yx[-1]
    routes_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 36, marginRight: 16, marginTop: 16, marginBottom: 36,
            x: { domain: [-1.15, 1.15], grid: true, label: "x (seen from above)" },
            y: { domain: [-1.15, 1.15], grid: true, label: "y" },
            marks: [
                Plot.line(rim, { x: "x", y: "y", stroke: "#bbbbbb" }),
                Plot.line(xy, { x: "x", y: "y", stroke: "#222222", strokeWidth: 2 }),
                Plot.line(yx, { x: "x", y: "y", stroke: "#222222", strokeWidth: 1.5, marker: "dot" }),
                Plot.link(gap, { x1: "x1", y1: "y1", x2: "x2", y2: "y2", stroke: "#b45b1b", strokeWidth: 2.5 }),
                Plot.dot(ends, { x: "x", y: "y", fill: "#222222", r: 4 }),
                Plot.dot(start, { x: "x", y: "y", fill: "#444444", r: 3 }),
                Plot.text(start, { x: "x", y: "y", text: "label", fill: "#444444", dx: -6, dy: -9, textAnchor: "end" }),
            ],
        })
        """,
        variables={
            "rim": [{"x": math.cos(t), "y": math.sin(t)} for t in np.linspace(0.0, 2.0 * math.pi, 121)],
            "xy": [{"x": float(p[0]), "y": float(p[1])} for p in _route_xy],
            "yx": [{"x": float(p[0]), "y": float(p[1])} for p in _route_yx[::3]],
            "gap": [{"x1": float(tip_xy[0]), "y1": float(tip_xy[1]), "x2": float(tip_yx[0]), "y2": float(tip_yx[1])}],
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
                        $$R_x R_y = {tex_matrix(_xy, 2)} \neq {tex_matrix(_yx, 2)} = R_y R_x$$

                        The two products differ by a turn of $\varphi = {gap:.1f}^\circ$.
                        The plot shows the tool tip from above. Solid black: $R_x R_y$, y first.
                        Black with dots: $R_y R_x$, x first. Orange: the gap between the two tips.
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
    mo.md(rf"""
    **Analogy.** Hold a book flat. Turn it a quarter turn about one edge, then about another edge.
    Swap the order, and the book ends in another pose.

    **Do.** Predict first, then drag to check:

    1. Set $\beta$ to 0. What is the gap $\varphi$ now? Drag and read $\varphi$.
    2. Halve both angles. Does $\varphi$ halve, or drop to a quarter? Read $\varphi$ before and after.
    3. Set both angles to 90. Where does the tool point after each order? Use your right hand, then read the tips below.

    **Observe.** Now $\varphi = {gap:.1f}^\circ$.
    The closed form $\sin\tfrac{{\varphi}}{{4}} = \big|\sin\tfrac{{\alpha}}{{2}}\,\sin\tfrac{{\beta}}{{2}}\big|$ gives ${order_gap_closed_form_deg(_a, _b):.1f}^\circ$ as well.
    The small-angle law gives $|\alpha\beta| = {small_angle_gap_deg(_a, _b):.1f}^\circ$.
    The tool tip ends at $({tex_num(tip_xy[0], 2)}, {tex_num(tip_xy[1], 2)}, {tex_num(tip_xy[2], 2)})$ after $R_x R_y$.
    It ends at $({tex_num(tip_yx[0], 2)}, {tex_num(tip_yx[1], 2)}, {tex_num(tip_yx[2], 2)})$ after $R_y R_x$.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: the columns of R(θ)": mo.md(r"""
            The x axis $e_1 = (1, 0)$ turned by $\theta$ lands at $(\cos\theta, \sin\theta)$.
            This is the definition of cosine and sine on the unit circle.
            The y axis is the x axis turned by $90^\circ$. It lands at $(\cos(\theta + 90^\circ), \sin(\theta + 90^\circ)) = (-\sin\theta, \cos\theta)$.
            A turn is linear, so it sends $p = p_x e_1 + p_y e_2$ to the same mix of the turned axes:

            $$R(\theta)\,p = p_x \begin{bmatrix} \cos\theta \\ \sin\theta \end{bmatrix} + p_y \begin{bmatrix} -\sin\theta \\ \cos\theta \end{bmatrix}.$$

            In the complex plane the same turn is a product: $(p_x + i\,p_y)\,e^{i\theta}$.
            `test_rotation_matches_complex_multiplication` checks $R(\theta)\,p$ against this product.
            A small turn $d\theta$ moves $p$ at a right angle to its radius: $dp = J\,p\,d\theta$ with $J = R(90^\circ)$.
            `test_many_small_turns_build_the_rotation` multiplies $2^{20}$ such steps and lands on $R(\theta)$.
            """),
            "Derivation: the chain and the closed-form inverse": mo.md(r"""
            A point has coordinates $\tilde p_C$ in frame $C$. Frame $B$ sees it at $\tilde p_B = T_{BC}\,\tilde p_C$.
            Frame $A$ sees it at $\tilde p_A = T_{AB}\,\tilde p_B = T_{AB}\,T_{BC}\,\tilde p_C$. So $T_{AC} = T_{AB}\,T_{BC}$.
            Multiply the blocks:

            $$\begin{bmatrix} R_1 & t_1 \\ 0 & 1 \end{bmatrix}\begin{bmatrix} R_2 & t_2 \\ 0 & 1 \end{bmatrix} = \begin{bmatrix} R_1 R_2 & R_1 t_2 + t_1 \\ 0 & 1 \end{bmatrix}.$$

            The headings add. The second offset $t_2$ turns with the first frame, so the order of the product matters.
            For the inverse, solve $p_A = R\,p_B + t$ for $p_B$: $p_B = R^\top (p_A - t) = R^\top p_A - R^\top t$.
            Read off the blocks: $T^{-1}$ has $R^\top$ in the corner and $-R^\top t$ as its offset.
            In PoRA, `se2_compose(a, b)` returns the pose of $T(a)\,T(b)$, and `se2_inverse(p)` returns the pose of $T(p)^{-1}$.
            `test_chain_matches_complex_numbers` and `test_closed_form_inverse_matches_numpy` check these steps.
            `test_plane_turns_commute_but_poses_do_not` checks the order effect on a case you can do by hand.
            """),
            "Derivation: the order gap in 3D": mo.md(r"""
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
            For small angles, $\sin x \approx x$ gives $\varphi \approx |\alpha\beta|$ in radians. The gap grows with the product of the angles.
            `test_order_gap_matches_quaternions` checks the matrices and the closed form against quaternion products.
            `test_two_quarter_turns_give_a_third_of_a_turn` and `test_small_turns_nearly_commute` check two special cases.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _t = se2(2.0, 1.0, 90.0)
    _landmark = apply(_t, (1.0, 0.0))
    _origin = apply(invert(_t), (0.0, 0.0))
    mo.vstack(
        [
            mo.md(r"""
            ## 4. Teach back

            **Teach back.** A robot stands at $(2, 1)$ with heading $90^\circ$, along the world y axis.
            Its laser sits at the robot centre and sees a landmark 1 m straight ahead.
            Where is the landmark in the world? Where is the world origin in the robot frame?
            Answer aloud before you open the answer.
            """),
            mo.accordion(
                {
                    "Answer": mo.md(
                        rf"""
                        $T_{{WB}} = T(2, 1, 90^\circ)$, so the landmark lands at $R\,(1, 0) + t = ({tex_num(_landmark[0], 1)}, {tex_num(_landmark[1], 1)})$.
                        The world origin sits at $-R^\top t = ({tex_num(_origin[0], 1)}, {tex_num(_origin[1], 1)})$ in the robot frame.
                        That is {tex_num(-_origin[0], 1)} m behind the robot and {tex_num(_origin[1], 1)} m to its left.
                        Sheet 01, Ex 1 (a), uses the same pose and finds the same landmark.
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
