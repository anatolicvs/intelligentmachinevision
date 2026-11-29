# SPDX-License-Identifier: Apache-2.0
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
def repository_dls_settings():
    """Defaults of the two DLS solvers in the repository, in the symbols of this notebook."""
    ex1_damping, ex1_pos_gain, ex1_dt = 1e-3, 2.0, 0.1  # robot_control_mdps/exercises/ex1.py, ik_track
    vla_damping, vla_step_clip = 0.04, 0.35  # vla/vla_lab/control_expert.py, damped_least_squares_ik
    return {
        "ex1_damping": ex1_damping,
        "ex1_lambda": math.sqrt(ex1_damping),  # ex1 adds damping * I, so damping = lambda^2
        "ex1_alpha": ex1_pos_gain * ex1_dt,  # ex1 adds dt * qdot, and qdot carries pos_gain * err
        "vla_lambda": vla_damping,  # control_expert adds damping**2 * I, so damping = lambda
        "vla_step_clip": vla_step_clip,
    }


@app.function
def arm_defaults():
    """Fixed numbers of the notebook. Lengths in m, angles in degrees."""
    return {
        "l1": 1.0,
        "l2": 0.7,
        "q_start_deg": (-20.0, 100.0),  # start pose of the inverse-kinematics runs in section 3
        "alpha": repository_dls_settings()["ex1_alpha"],  # share of each DLS step that the arm takes
        "ellipse_scale": 0.5,  # drawing scale of the velocity ellipse in section 2
        "tolerance": 1e-3,  # 1 mm
    }


@app.function
def hand_position(q, l1, l2):
    """Forward kinematics of the planar two-link arm: p = (l1 c1 + l2 c12, l1 s1 + l2 s12). Angles in rad."""
    q1, q2 = q
    return np.array([l1 * math.cos(q1) + l2 * math.cos(q1 + q2), l1 * math.sin(q1) + l2 * math.sin(q1 + q2)])


@app.function
def arm_rows(q, l1, l2):
    """Base, elbow and hand of the arm as plot rows."""
    elbow = (l1 * math.cos(q[0]), l1 * math.sin(q[0]))
    hand = hand_position(q, l1, l2)
    return [
        {"x": 0.0, "y": 0.0, "name": "base"},
        {"x": float(elbow[0]), "y": float(elbow[1]), "name": "elbow"},
        {"x": float(hand[0]), "y": float(hand[1]), "name": "hand"},
    ]


@app.function
def label_anchor(direction):
    """Text anchor that keeps a label on the far side of its point: start (right), end (left) or middle."""
    if direction[0] > 0.3:
        return "start"
    if direction[0] < -0.3:
        return "end"
    return "middle"


@app.function
def label_rows(q, l1, l2, offset=0.25):
    """Plot rows for the labels "elbow" and "hand", placed just outside the arm so that no line crosses them."""
    elbow = np.array([l1 * math.cos(q[0]), l1 * math.sin(q[0])])
    hand = hand_position(q, l1, l2)
    to_base, to_hand = -elbow / l1, (hand - elbow) / l2
    away = -(to_base + to_hand)  # bisector outside the elbow angle
    if np.linalg.norm(away) < 1e-6:  # straight or folded arm: go sideways
        away = np.array([-to_hand[1], to_hand[0]])
    away = away / np.linalg.norm(away)
    rows = []
    for name, point, direction in [("elbow", elbow, away), ("hand", hand, to_hand)]:
        spot = point + offset * direction
        rows.append({"x": float(spot[0]), "y": float(spot[1]), "name": name, "anchor": label_anchor(direction)})
    return rows


@app.function
def circle_rows(radius, n=181):
    """A circle around the base as plot rows."""
    return [{"x": float(radius * math.cos(a)), "y": float(radius * math.sin(a))} for a in np.linspace(0.0, 2.0 * math.pi, n)]


@app.function
def wrap_deg(angle):
    """An angle in rad as degrees in (-180, 180]."""
    d = math.degrees(angle) % 360.0
    return d - 360.0 if d > 180.0 else d


@app.function
def reach_by_law_of_cosines(q2, l1, l2):
    """Distance from the base to the hand: |p| = sqrt(l1^2 + l2^2 + 2 l1 l2 cos q2). The angle q1 is not in it."""
    return math.sqrt(max(l1 * l1 + l2 * l2 + 2.0 * l1 * l2 * math.cos(q2), 0.0))


@app.function
def mirror_pose(q, l1, l2):
    """The second pose with the same hand point: q2' = -q2 and q1' = q1 + 2 atan2(l2 s2, l1 + l2 c2)."""
    q1, q2 = q
    beta = math.atan2(l2 * math.sin(q2), l1 + l2 * math.cos(q2))
    return (q1 + 2.0 * beta, -q2)


@app.function
def analytic_ik(target, l1, l2):
    """Both closed-form solutions for a reachable target (law of cosines, Modern Robotics chapter 6)."""
    x, y = target
    c2 = (x * x + y * y - l1 * l1 - l2 * l2) / (2.0 * l1 * l2)
    poses = []
    for q2 in (math.acos(c2), -math.acos(c2)):
        poses.append((math.atan2(y, x) - math.atan2(l2 * math.sin(q2), l1 + l2 * math.cos(q2)), q2))
    return poses


@app.function
def jacobian(q, l1, l2):
    """J = dp/dq of the two-link arm in m per rad. Column i is the hand velocity when only joint i turns."""
    q1, q2 = q
    s1, c1 = math.sin(q1), math.cos(q1)
    s12, c12 = math.sin(q1 + q2), math.cos(q1 + q2)
    return np.array([[-l1 * s1 - l2 * s12, -l2 * s12], [l1 * c1 + l2 * c12, l2 * c12]])


@app.function
def singular_values(J):
    """The singular values sigma_1 >= sigma_2 of J: the half-axes of the velocity ellipse."""
    return np.linalg.svd(np.asarray(J, dtype=float), compute_uv=False)


@app.function
def manipulability(J):
    """Yoshikawa's measure w = sqrt(det(J J^T)) (IJRR 1985). Round-off below 0 counts as 0."""
    J = np.asarray(J, dtype=float)
    return math.sqrt(max(float(np.linalg.det(J @ J.T)), 0.0))


@app.function
def manipulability_two_link(q2, l1, l2):
    """Closed form for the two-link arm: w = |det J| = l1 l2 |sin q2|."""
    return l1 * l2 * abs(math.sin(q2))


@app.function
def velocity_ellipse(J, n=241):
    """Hand velocities J qdot for all joint speeds on the unit circle |qdot| = 1. Shape (n, 2); the polygon is closed."""
    t = np.linspace(0.0, 2.0 * math.pi, n)
    return (np.asarray(J, dtype=float) @ np.vstack([np.cos(t), np.sin(t)])).T


@app.function
def column_angle_deg(J):
    """Angle between the two columns of J in degrees. 0 or 180 means parallel columns: a singular pose."""
    a, b = J[:, 0], J[:, 1]
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return math.degrees(math.acos(min(max(float(a @ b) / (na * nb), -1.0), 1.0)))


@app.function
def dls_step(J, e, lam):
    """Damped least squares: dq = J^T (J J^T + lam^2 I)^-1 e (Wampler 1986; Nakamura and Hanafusa 1986)."""
    J = np.asarray(J, dtype=float)
    return J.T @ np.linalg.solve(J @ J.T + lam * lam * np.eye(J.shape[0]), np.asarray(e, dtype=float))


@app.function
def dls_gain(sigma, lam):
    """Gain of DLS along a singular direction: sigma / (sigma^2 + lam^2). The pseudoinverse uses 1 / sigma."""
    sigma = np.asarray(sigma, dtype=float)
    return sigma / (sigma * sigma + lam * lam)


@app.function
def dls_step_bound(e_norm, lam):
    """Upper bound |dq| <= |e| / (2 lam). It follows from sigma^2 + lam^2 >= 2 sigma lam."""
    return e_norm / (2.0 * lam)


@app.function
def ik_dls(target, q0, l1, l2, lam, alpha, n):
    """Run n steps of q <- q + alpha * dls_step(J(q), target - p(q), lam). Deterministic.

    Returns the poses q (n+1, 2), the hand points (n+1, 2), the errors |e| (n+1,)
    and, for each step, the ratio |dq| / (|e| / (2 lam)), which never exceeds 1.
    """
    target = np.asarray(target, dtype=float)
    q = np.asarray(q0, dtype=float).copy()
    poses, hands, errors, ratios = [q.copy()], [hand_position(q, l1, l2)], [], []
    for _ in range(int(n)):
        e = target - hands[-1]
        dq = dls_step(jacobian(q, l1, l2), e, lam)
        e_norm = float(np.linalg.norm(e))
        errors.append(e_norm)
        ratios.append(float(np.linalg.norm(dq)) / dls_step_bound(e_norm, lam) if e_norm > 0.0 else 0.0)
        q = q + alpha * dq
        poses.append(q.copy())
        hands.append(hand_position(q, l1, l2))
    errors.append(float(np.linalg.norm(target - hands[-1])))
    return {"q": np.array(poses), "hand": np.array(hands), "error": np.array(errors), "ratio": np.array(ratios)}


@app.function
def closest_distance(target, l1, l2):
    """Smallest possible distance from the hand to the target: the gap to the ring |l1 - l2| <= |p| <= l1 + l2."""
    r = float(np.linalg.norm(target))
    return max(r - (l1 + l2), abs(l1 - l2) - r, 0.0)


@app.function
def first_step_below(errors, tol):
    """Index of the first error below tol, or None."""
    hits = np.flatnonzero(np.asarray(errors) < tol)
    return int(hits[0]) if hits.size else None


@app.function
def teach_back_numbers():
    """Inputs and answers of the teach-back question."""
    sigma, lam, e = 0.01, 0.1, 0.01
    damped = float(dls_gain(sigma, lam)) * e
    return {
        "sigma": sigma,
        "lam": lam,
        "e_cm": 100.0 * e,
        "pinv": e / sigma,
        "pinv_deg": math.degrees(e / sigma),
        "damped": damped,
        "damped_deg": math.degrees(damped),
        "hand_mm": 1000.0 * sigma * damped,
    }


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("Write the hand position p of a planar two-link arm.",
         "p = (l1 cos q1 + l2 cos(q1 + q2), l1 sin q1 + l2 sin(q1 + q2)). The forearm angle is q1 + q2."),
        ("Which joint angle sets the distance from the base to the hand?",
         "Only the elbow angle: |p|^2 = l1^2 + l2^2 + 2 l1 l2 cos q2. The shoulder angle q1 only turns the arm."),
        ("What does column i of the Jacobian J mean?",
         "The hand velocity when only joint i turns at 1 rad/s. Both joints together give pdot = J qdot."),
        ("Give the manipulability w of the two-link arm. Where is it zero?",
         "w = sqrt(det(J J^T)) = l1 l2 |sin q2|. It is zero at q2 = 0 and 180 degrees: a straight or folded arm."),
        ("Write the damped least-squares step and the cost that it minimizes.",
         "dq = J^T (J J^T + lambda^2 I)^-1 e. It minimizes |J dq - e|^2 + lambda^2 |dq|^2."),
        ("Why does DLS stay calm near a singular pose?",
         "Along each singular direction it uses the gain sigma / (sigma^2 + lambda^2), not 1 / sigma. "
         "That gain is at most 1 / (2 lambda), so |dq| <= |e| / (2 lambda)."),
    ]


@app.function
def test_hand_position_matches_chained_transforms():
    # Independent route: multiply homogeneous 3x3 transforms Rot(q1) Trans(l1) Rot(q2) Trans(l2).
    def rot(a):
        return np.array([[math.cos(a), -math.sin(a), 0.0], [math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]])

    def trans(d):
        return np.array([[1.0, 0.0, d], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])

    for q1, q2, l1, l2 in [(0.3, 1.1, 1.0, 0.7), (-2.0, 2.9, 0.5, 1.2), (3.0, -0.4, 1.0, 1.0)]:
        tip = rot(q1) @ trans(l1) @ rot(q2) @ trans(l2) @ np.array([0.0, 0.0, 1.0])
        assert np.allclose(hand_position((q1, q2), l1, l2), tip[:2], atol=1e-12)


@app.function
def test_reach_follows_the_law_of_cosines():
    for q1 in np.linspace(-3.0, 3.0, 7):
        for q2 in np.linspace(-math.pi, math.pi, 25):
            r = float(np.linalg.norm(hand_position((q1, q2), 1.0, 0.7)))
            assert abs(r - reach_by_law_of_cosines(q2, 1.0, 0.7)) < 1e-12


@app.function
def test_mirror_pose_reaches_the_same_point():
    for q, l1, l2 in [((0.3, 1.1), 1.0, 0.7), ((-2.0, 2.5), 1.0, 0.7), ((1.0, -0.4), 0.5, 1.2), ((0.5, math.pi), 1.0, 0.7)]:
        assert np.allclose(hand_position(mirror_pose(q, l1, l2), l1, l2), hand_position(q, l1, l2), atol=1e-12)


@app.function
def test_jacobian_matches_central_differences():
    h = 1e-6
    for q, l1, l2 in [((0.3, 1.1), 1.0, 0.7), ((-2.0, 0.0), 0.5, 1.2), ((3.0, -2.9), 1.0, 1.0)]:
        q = np.array(q)
        J = jacobian(q, l1, l2)
        for i in range(2):
            dq = np.zeros(2)
            dq[i] = h
            column = (hand_position(q + dq, l1, l2) - hand_position(q - dq, l1, l2)) / (2.0 * h)
            assert np.allclose(J[:, i], column, atol=1e-8)


@app.function
def test_manipulability_matches_the_closed_form():
    for l1, l2 in [(1.0, 0.7), (0.4, 1.2)]:
        for q1 in np.linspace(-3.0, 3.0, 5):
            for q2 in np.linspace(-math.pi, math.pi, 37):
                J = jacobian((q1, q2), l1, l2)
                closed = manipulability_two_link(q2, l1, l2)
                # det(J J^T) carries round-off near 1e-16; its square root near 1e-8. Hence two tolerances.
                assert abs(float(np.linalg.det(J @ J.T)) - closed**2) < 1e-12
                assert abs(manipulability(J) - closed) < 1e-7
                s = singular_values(J)
                assert abs(s[0] * s[1] - closed) < 1e-12


@app.function
def test_ellipse_area_is_pi_times_w():
    # Shoelace area of the mapped unit circle. The inscribed polygon with 20,000 edges is
    # smaller than the ellipse by a relative 1.6e-8.
    for q, l1, l2 in [((0.3, 1.1), 1.0, 0.7), ((-1.0, 2.5), 0.5, 1.2), ((2.0, -0.4), 1.0, 1.0)]:
        J = jacobian(q, l1, l2)
        pts = velocity_ellipse(J, n=20_001)
        x, y = pts[:, 0], pts[:, 1]
        area = 0.5 * abs(float(np.dot(x[:-1], y[1:]) - np.dot(x[1:], y[:-1])))
        assert abs(area / (math.pi * manipulability(J)) - 1.0) < 1e-6


@app.function
def test_dls_is_the_regularized_least_squares_minimizer():
    # Independent route: numpy's least squares on the stacked system [J; lam I] dq = [e; 0].
    # Seeded, so the inputs are fixed and a failure is never a chance event.
    rng = np.random.default_rng(1)
    for shape in [(2, 2), (2, 3), (3, 3)]:
        for _ in range(100):
            J, e, lam = rng.normal(size=shape), rng.normal(size=shape[0]), float(rng.uniform(0.01, 1.0))
            stacked = np.vstack([J, lam * np.eye(shape[1])])
            reference = np.linalg.lstsq(stacked, np.concatenate([e, np.zeros(shape[1])]), rcond=None)[0]
            assert np.allclose(dls_step(J, e, lam), reference, atol=1e-9)


@app.function
def test_dls_matches_the_svd_gains():
    # Independent route: the SVD J = U diag(s) V^T and the gain s / (s^2 + lam^2) per direction. Seeded.
    rng = np.random.default_rng(4)
    for shape in [(2, 2), (2, 3)]:
        for _ in range(100):
            J, e, lam = rng.normal(size=shape), rng.normal(size=shape[0]), float(rng.uniform(0.01, 1.0))
            U, s, Vt = np.linalg.svd(J, full_matrices=False)
            assert np.allclose(dls_step(J, e, lam), Vt.T @ (dls_gain(s, lam) * (U.T @ e)), atol=1e-10)


@app.function
def test_dls_step_never_exceeds_the_bound():
    # Seeded random matrices, also tiny and rank-one ones: a failure means the bound is false.
    rng = np.random.default_rng(2)
    for k in range(3000):
        if k % 3 == 2:
            J = np.outer(rng.normal(size=2), rng.normal(size=2))
        else:
            J = rng.normal(size=(2, 2)) * (1e-3 if k % 3 else 1.0)
        e, lam = rng.normal(size=2), float(rng.uniform(0.01, 1.0))
        assert np.linalg.norm(dls_step(J, e, lam)) <= dls_step_bound(float(np.linalg.norm(e)), lam) * (1.0 + 1e-12)
    # Brute force on a grid: the largest gain is 1 / (2 lam), and it sits at sigma = lam.
    sigma = np.linspace(1e-4, 5.0, 200_001)
    for lam in (0.05, 0.3, 1.0):
        gain = dls_gain(sigma, lam)
        assert abs(float(gain.max()) - 1.0 / (2.0 * lam)) < 1e-6
        assert abs(float(sigma[gain.argmax()]) - lam) < 1e-3


@app.function
def test_ik_reaches_an_analytic_solution():
    l1, l2 = 1.0, 0.7
    start = (math.radians(-20.0), math.radians(100.0))
    for target in [(-0.6, 1.2), (0.2, 1.4), (1.2, -0.5), (-1.2, 0.6)]:
        run = ik_dls(target, start, l1, l2, 0.05, 1.0, 50)
        assert run["error"][-1] < 1e-9
        q = run["q"][-1]
        gaps = [max(abs(math.remainder(q[0] - a, 2.0 * math.pi)), abs(math.remainder(q[1] - b, 2.0 * math.pi)))
                for a, b in analytic_ik(target, l1, l2)]
        assert min(gaps) < 1e-6


@app.function
def test_ik_outside_the_reach_stops_at_the_closest_point():
    l1, l2 = 1.0, 0.7
    start = (math.radians(-20.0), math.radians(100.0))
    for target in [(2.0, 1.0), (-1.5, 1.5), (0.0, -2.3), (2.4, 2.4)]:
        run = ik_dls(target, start, l1, l2, 0.3, 0.2, 200)
        closest = (l1 + l2) * np.asarray(target) / np.linalg.norm(target)
        assert np.linalg.norm(run["hand"][-1] - closest) < 1e-6
        assert abs(run["error"][-1] - closest_distance(target, l1, l2)) < 1e-6


@app.cell
def _():
    import marimo as mo
    from wigglystuff import ObservablePlot, TangleLatex

    # Role palette of interactive_math/curriculum.json: one color for each role, in every notebook.
    STATE = {"light": "#246bce", "dark": "#75a7ff"}
    DATA = {"light": "#147a68", "dark": "#5ed5bd"}
    WEIGHT = {"light": "#a23b78", "dark": "#f08bc2"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    return DATA, MODEL, ObservablePlot, STATE, TangleLatex, WEIGHT, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Arm kinematics: forward kinematics, Jacobian, damped least squares

    A robot arm sets joint angles, but its task lives at the hand.
    Forward kinematics turns the angles into a hand position, and the Jacobian turns joint speeds into hand speeds.
    Damped least squares runs this map backwards and steers the hand to a target, also near a singular pose.

    | Where this idea lives in the repository | File |
    |---|---|
    | Homework 2: inverse kinematics, PID control and a PPO policy for the SO-100 arm | [`robot_control_mdps/`](../../robot_control_mdps/README.md) |
    | The DLS step of that homework, `ik_track` | [`robot_control_mdps/exercises/ex1.py`](../../robot_control_mdps/exercises/ex1.py) |
    | URDF anatomy and the reach check of four arms | [`vla/tutorials/01_urdf_anatomy_and_reach.py`](../../vla/tutorials/01_urdf_anatomy_and_reach.py) |
    | The DLS solver behind that reach check | [`vla/vla_lab/control_expert.py`](../../vla/vla_lab/control_expert.py) |

    Notation: $q = (q_1, q_2)$ are the shoulder and elbow angles, and $l_1, l_2$ are the link lengths.
    Short forms: $c_1 = \cos q_1$, $s_1 = \sin q_1$, $c_{12} = \cos(q_1 + q_2)$, $s_{12} = \sin(q_1 + q_2)$.
    The formulas show angles in degrees. The helpers compute in radians.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Forward kinematics: from joint angles to the hand

    Think of each link as an arrow. The upper arm has length $l_1$ and points at the angle $q_1$.
    The forearm starts at the elbow. It turns with the upper arm, so it points at the angle $q_1 + q_2$.
    The hand sits at the tip of the second arrow:

    $$p = (l_1 c_1 + l_2 c_{12},\ l_1 s_1 + l_2 s_{12}).$$

    Source: Lynch and Park, *Modern Robotics* (2017), the two-link arm at the start of chapter 5.
    Drag the colored numbers sideways. Click a number to type a value.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, STATE, TangleLatex, mo):
    fk_formula = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"p_x &= \note{len1}{\tangle{l1}}\cos\note{ang1}{\tangle{q1}}^\circ"
                r" + \tangle{l2}\cos(\tangle{q1}^\circ + \tangle{q2}^\circ) \\"
                r"p_y &= \tangle{l1}\sin\tangle{q1}^\circ"
                r" + \note{len2}{\tangle{l2}}\sin(\tangle{q1}^\circ + \note{ang2}{\tangle{q2}}^\circ)"
                r"\end{aligned}"
            ),
            parameters={
                "q1": {"value": 30, "min_value": -180, "max_value": 180, "step": 1, "digits": 0, "color": STATE},
                "q2": {"value": 60, "min_value": -180, "max_value": 180, "step": 1, "digits": 0, "color": STATE},
                "l1": {"value": 1.0, "min_value": 0.2, "max_value": 1.2, "step": 0.05, "digits": 2, "color": MODEL},
                "l2": {"value": 0.7, "min_value": 0.2, "max_value": 1.2, "step": 0.05, "digits": 2, "color": MODEL},
            },
            notes={
                "len1": "upper arm length in m",
                "ang1": "shoulder angle: turns the whole arm",
                "len2": "forearm length in m",
                "ang2": "elbow angle: bends the forearm",
            },
            theme="light",
        )
    )
    return (fk_formula,)


@app.cell(hide_code=True)
def _(ObservablePlot, fk_formula, mo):
    _v, _v0 = fk_formula.values, fk_formula.committed_values
    _q = (math.radians(_v["q1"]), math.radians(_v["q2"]))
    _q0 = (math.radians(_v0["q1"]), math.radians(_v0["q2"]))
    _l1, _l2 = _v["l1"], _v["l2"]
    _p = hand_position(_q, _l1, _l2)
    _mirror = mirror_pose(_q, _l1, _l2)
    fk_live = {
        "p": _p,
        "reach": float(np.linalg.norm(_p)),
        "law": reach_by_law_of_cosines(_q[1], _l1, _l2),
        "mirror_deg": (wrap_deg(_mirror[0]), wrap_deg(_mirror[1])),
        "outer": _l1 + _l2,
        "inner": abs(_l1 - _l2),
    }
    _grid = np.linspace(-180.0, 180.0, 361)
    _arm_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            marginLeft: 44, marginRight: 30, marginTop: 30, marginBottom: 44,
            x: { domain: [-2.5, 2.5], grid: true, label: "x (m)" },
            y: { domain: [-2.5, 2.5], grid: true, label: "y (m)" },
            marks: [
                Plot.line(outer, { x: "x", y: "y", stroke: "#6f5cbd", strokeWidth: 1.5 }),
                Plot.line(inner, { x: "x", y: "y", stroke: "#6f5cbd", strokeWidth: 1.5 }),
                Plot.line(before, { x: "x", y: "y", stroke: "#888888", strokeWidth: 2, strokeDasharray: "4,4" }),
                Plot.line(mirror, { x: "x", y: "y", stroke: "#246bce", strokeOpacity: 0.35, strokeWidth: 4 }),
                Plot.line(arm, { x: "x", y: "y", stroke: "#246bce", strokeWidth: 5 }),
                Plot.dot(arm, { x: "x", y: "y", fill: "#246bce", r: 5 }),
                Plot.dot(arm.slice(0, 1), { x: "x", y: "y", fill: "#222222", r: 7, symbol: "square" }),
                ...["start", "middle", "end"].map((anchor) => Plot.text(labels.filter((d) => d.anchor === anchor),
                    { x: "x", y: "y", text: "name", textAnchor: anchor, fill: "#222222", fontSize: 12 })),
            ],
        })
        """,
        variables={
            "arm": arm_rows(_q, _l1, _l2),
            "labels": label_rows(_q, _l1, _l2),
            "mirror": arm_rows(_mirror, _l1, _l2),
            "before": arm_rows(_q0, _v0["l1"], _v0["l2"]),
            "outer": circle_rows(fk_live["outer"]),
            "inner": circle_rows(fk_live["inner"]),
        },
        width=400,
        height=400,
    )
    _reach_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            marginLeft: 50,
            x: { domain: [-180, 180], ticks: [-180, -90, 0, 90, 180], label: "elbow angle q2 (degrees)" },
            y: { domain: [0, 2.5], grid: true, label: "reach |p| (m)" },
            marks: [
                Plot.ruleY([0]),
                Plot.line(before, { x: "q2", y: "r", stroke: "#888888", strokeWidth: 2, strokeDasharray: "4,4" }),
                Plot.line(curve, { x: "q2", y: "r", stroke: "#222222", strokeWidth: 2 }),
                Plot.dot([now], { x: "q2", y: "r", fill: "#246bce", r: 6 }),
            ],
        })
        """,
        variables={
            "curve": [{"q2": float(a), "r": reach_by_law_of_cosines(math.radians(a), _l1, _l2)} for a in _grid],
            "before": [{"q2": float(a), "r": reach_by_law_of_cosines(math.radians(a), _v0["l1"], _v0["l2"])} for a in _grid],
            "now": {"q2": wrap_deg(_q[1]), "r": fk_live["reach"]},
        },
        width=420,
        height=320,
    )
    mo.vstack(
        [
            fk_formula,
            mo.hstack([_arm_plot, _reach_plot], justify="start", align="center", gap=1),
            mo.md(
                rf"""
                $p = ({_p[0]:.2f},\ {_p[1]:.2f})$ m, and the hand is $|p| = {fk_live["reach"]:.3f}$ m from the base.
                Left: the arm in blue, and in faint blue the second arm shape with the same hand point.
                The purple circles bound the reach: $l_1 + l_2 = {fk_live["outer"]:.2f}$ m and $|l_1 - l_2| = {fk_live["inner"]:.2f}$ m.
                The dashed gray arm is the arm before your last drag.
                Right: the reach $|p|$ against the elbow angle. The blue dot is your arm.
                """
            ),
        ],
        gap=0.6,
    )
    return (fk_live,)


@app.cell(hide_code=True)
def _(fk_live, mo):
    mo.md(rf"""
    **Analogy.** Your own arm works the same way. The shoulder aims the upper arm, and the elbow aims the forearm.
    Your fingertip lands at the sum of the two arrows.

    **Do.** Predict first, then drag to check:

    1. Drag only $q_1$. Does the distance $|p|$ from the base change?
    2. Set $q_2$ to 0. Where does the hand land?
    3. How many arm shapes reach the same hand point? Look for the faint blue arm.

    **Observe.** Now $|p| = {fk_live["reach"]:.3f}$ m.
    The law of cosines gives $\sqrt{{l_1^2 + l_2^2 + 2 l_1 l_2 \cos q_2}} = {fk_live["law"]:.3f}$ m.
    The shoulder angle $q_1$ is not in this formula. So $q_1$ turns the arm, and $q_2$ sets the reach.
    The second arm shape uses $q_1' = {fk_live["mirror_deg"][0]:.0f}^\circ$ and $q_2' = {fk_live["mirror_deg"][1]:.0f}^\circ$.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. The Jacobian: joint speeds become hand speeds

    Turn only the shoulder at 1 rad/s. The hand then moves with the first column of $J = \partial p / \partial q$.
    Turn only the elbow, and the hand moves with the second column. Both together give $\dot p = J \dot q$:

    $$J = \begin{bmatrix} -l_1 s_1 - l_2 s_{12} & -l_2 s_{12} \\ l_1 c_1 + l_2 c_{12} & l_2 c_{12} \end{bmatrix}.$$

    All joint speeds with $|\dot q| = 1$ rad/s map to an ellipse of hand speeds.
    Its half-axes are the singular values $\sigma_1 \ge \sigma_2$ of $J$.
    The manipulability $w = \sqrt{\det(J J^\top)} = \sigma_1 \sigma_2$ measures this ellipse: its area is $\pi w$.
    For the two-link arm, $w = l_1 l_2 |\sin q_2|$.
    Sources: Yoshikawa (1985), and *Modern Robotics*, section 5.4.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, STATE, TangleLatex, mo):
    jac_formula = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"q &= (\note{ang1}{\tangle{q1}}^\circ,\ \note{ang2}{\tangle{q2}}^\circ) \\"
                r"w &= \sqrt{\det(J J^\top)} = \note{len1}{\tangle{l1}} \cdot \note{len2}{\tangle{l2}}"
                r" \cdot |\sin \tangle{q2}^\circ|"
                r"\end{aligned}"
            ),
            parameters={
                "q1": {"value": 30, "min_value": -180, "max_value": 180, "step": 1, "digits": 0, "color": STATE},
                "q2": {"value": 70, "min_value": -180, "max_value": 180, "step": 1, "digits": 0, "color": STATE},
                "l1": {"value": 1.0, "min_value": 0.2, "max_value": 1.2, "step": 0.05, "digits": 2, "color": MODEL},
                "l2": {"value": 0.7, "min_value": 0.2, "max_value": 1.2, "step": 0.05, "digits": 2, "color": MODEL},
            },
            notes={
                "ang1": "shoulder angle: turns arm and ellipse",
                "ang2": "elbow angle: sets the ellipse shape",
                "len1": "upper arm length in m",
                "len2": "forearm length in m",
            },
            theme="light",
        )
    )
    return (jac_formula,)


@app.cell(hide_code=True)
def _(ObservablePlot, jac_formula, mo):
    _v, _v0 = jac_formula.values, jac_formula.committed_values
    _q = (math.radians(_v["q1"]), math.radians(_v["q2"]))
    _q0 = (math.radians(_v0["q1"]), math.radians(_v0["q2"]))
    _l1, _l2 = _v["l1"], _v["l2"]
    _J = jacobian(_q, _l1, _l2)
    _s = singular_values(_J)
    _scale = arm_defaults()["ellipse_scale"]
    _hand = hand_position(_q, _l1, _l2)
    _hand0 = hand_position(_q0, _v0["l1"], _v0["l2"])
    jac_live = {
        "J": _J,
        "s1": float(_s[0]),
        "s2": float(_s[1]),
        "w": manipulability(_J),
        "closed": manipulability_two_link(_q[1], _l1, _l2),
        "angle": column_angle_deg(_J),
        "scale": _scale,
    }
    _grid = np.linspace(-180.0, 180.0, 361)
    _columns = []
    for _i, _name in enumerate(["shoulder only", "elbow only"]):
        _tip = _hand + _scale * _J[:, _i]
        _length = float(np.linalg.norm(_J[:, _i]))
        _unit = _J[:, _i] / _length if _length > 1e-9 else np.zeros(2)
        _spot = _tip + 0.15 * _unit
        _columns.append({"x1": float(_hand[0]), "y1": float(_hand[1]), "x2": float(_tip[0]), "y2": float(_tip[1]),
                         "lx": float(_spot[0]), "ly": float(_spot[1]), "name": _name, "anchor": label_anchor(_unit)})
    _ellipse_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            marginLeft: 44, marginRight: 30, marginTop: 30, marginBottom: 44,
            x: { domain: [-2.5, 2.5], grid: true, label: "x (m)" },
            y: { domain: [-2.5, 2.5], grid: true, label: "y (m)" },
            marks: [
                Plot.line(before, { x: "x", y: "y", stroke: "#888888", strokeWidth: 2, strokeDasharray: "4,4", clip: true }),
                Plot.line(ellipse, { x: "x", y: "y", stroke: "#246bce", strokeWidth: 2.5, clip: true }),
                Plot.line(arm, { x: "x", y: "y", stroke: "#246bce", strokeWidth: 5 }),
                Plot.dot(arm, { x: "x", y: "y", fill: "#246bce", r: 5 }),
                Plot.dot(arm.slice(0, 1), { x: "x", y: "y", fill: "#222222", r: 7, symbol: "square" }),
                Plot.arrow(columns, { x1: "x1", y1: "y1", x2: "x2", y2: "y2", stroke: "#222222", strokeWidth: 2, clip: true }),
                ...["start", "middle", "end"].map((anchor) => Plot.text(columns.filter((d) => d.anchor === anchor),
                    { x: "lx", y: "ly", text: "name", textAnchor: anchor, fill: "#222222", fontSize: 12 })),
            ],
        })
        """,
        variables={
            "arm": arm_rows(_q, _l1, _l2),
            "ellipse": [{"x": float(x), "y": float(y)} for x, y in _hand + _scale * velocity_ellipse(_J)],
            "before": [{"x": float(x), "y": float(y)}
                       for x, y in _hand0 + _scale * velocity_ellipse(jacobian(_q0, _v0["l1"], _v0["l2"]))],
            "columns": _columns,
        },
        width=420,
        height=420,
    )
    _w_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            marginLeft: 50,
            x: { domain: [-180, 180], ticks: [-180, -90, 0, 90, 180], label: "elbow angle q2 (degrees)" },
            y: { domain: [0, 1.5], grid: true, label: "manipulability w (m²/rad²)" },
            marks: [
                Plot.ruleY([0]),
                Plot.line(before, { x: "q2", y: "w", stroke: "#888888", strokeWidth: 2, strokeDasharray: "4,4" }),
                Plot.line(curve, { x: "q2", y: "w", stroke: "#222222", strokeWidth: 2 }),
                Plot.dot([now], { x: "q2", y: "w", fill: "#246bce", r: 6 }),
            ],
        })
        """,
        variables={
            "curve": [{"q2": float(a), "w": manipulability(jacobian((_q[0], math.radians(a)), _l1, _l2))} for a in _grid],
            "before": [{"q2": float(a), "w": manipulability(jacobian((_q0[0], math.radians(a)), _v0["l1"], _v0["l2"]))}
                       for a in _grid],
            "now": {"q2": wrap_deg(_q[1]), "w": jac_live["w"]},
        },
        width=420,
        height=320,
    )
    mo.vstack(
        [
            jac_formula,
            mo.hstack([_ellipse_plot, _w_plot], justify="start", align="center", gap=1),
            mo.md(
                rf"""
                $J = \begin{{bmatrix}} {_J[0, 0]:.2f} & {_J[0, 1]:.2f} \\ {_J[1, 0]:.2f} & {_J[1, 1]:.2f} \end{{bmatrix}}$ m/rad.
                Its singular values are $\sigma_1 = {jac_live["s1"]:.3f}$ and $\sigma_2 = {jac_live["s2"]:.3f}$,
                so $w = \sigma_1 \sigma_2 = {jac_live["w"]:.3f}$. The closed form gives $l_1 l_2 |\sin q_2| = {jac_live["closed"]:.3f}$.
                Left: the blue ellipse holds the hand speeds for $|\dot q| = 1$ rad/s, drawn at {_scale:g} times its size.
                The dark arrows are the columns of $J$: the hand velocity when only one joint turns.
                The dashed gray ellipse is the one before your last drag.
                Right: $w$ against the elbow angle. The blue dot is your arm.
                """
            ),
        ],
        gap=0.6,
    )
    return (jac_live,)


@app.cell(hide_code=True)
def _(jac_live, mo):
    mo.md(rf"""
    **Analogy.** Stretch your arm straight out in front of you. Your hand can still move up, down and sideways.
    It cannot move further forward. That lost direction is the flat ellipse at $w = 0$.

    **Do.** Predict first, then drag to check:

    1. Drag $q_2$ toward 0. What happens to the ellipse and to $w$?
    2. Drag only $q_1$. Does $w$ change?
    3. Which elbow angle gives the largest $w$? Check the right plot.

    **Observe.** Now $w = {jac_live["w"]:.3f}$.
    The short half-axis is ${jac_live["s2"] / jac_live["s1"]:.2f}$ times the long one.
    The two columns of $J$ meet at ${jac_live["angle"]:.0f}^\circ$.
    At $q_2 = 0^\circ$ or $180^\circ$ the columns line up, and $\det J = 0$.
    Then no joint speed moves the hand along the line from the base to the hand.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    _d, _repo = arm_defaults(), repository_dls_settings()
    mo.md(rf"""
    ## 3. Damped least squares: steer the hand to a target

    Inverse kinematics asks for the joint angles that put the hand at a target $t$.
    Newton's method linearizes $p$ and looks for a step $\Delta q$ with $J \Delta q \approx e$, where $e = t - p(q)$.
    Near a singular pose $\sigma_2$ is tiny, and the exact solve divides by it.
    Damped least squares adds the penalty $\lambda^2 |\Delta q|^2$ to the squared error $|J \Delta q - e|^2$.
    The minimizer is

    $$\Delta q = J^\top (J J^\top + \lambda^2 I)^{{-1}} e.$$

    Along a direction with singular value $\sigma$, the pseudoinverse uses the gain $1/\sigma$.
    DLS uses $\sigma/(\sigma^2 + \lambda^2)$ instead, and that gain never exceeds $1/(2\lambda)$.
    Here the arm repeats $q \leftarrow q + \alpha\,\Delta q$ with $\alpha = {_d["alpha"]:g}$.
    It starts at $q = ({_d["q_start_deg"][0]:.0f}^\circ, {_d["q_start_deg"][1]:.0f}^\circ)$
    with $l_1 = {_d["l1"]:g}$ m and $l_2 = {_d["l2"]:g}$ m.
    Sources: Wampler (1986), Nakamura and Hanafusa (1986), and the survey by Buss (2004).

    In the SO-100 homework, `ik_track` solves with `J @ J^T + damping * I`, so its `damping` is $\lambda^2$.
    Its default ${_repo["ex1_damping"]:g}$ means $\lambda = {_repo["ex1_lambda"]:.3f}$ m.
    Its step factor `pos_gain * dt` is ${_repo["ex1_alpha"]:g}$, the $\alpha$ of this section.
    The reach check of the VLA tutorial adds `damping**2 * I`, so there `damping` is $\lambda = {_repo["vla_lambda"]:g}$ m.
    That solver takes full steps and clips each joint step at ${_repo["vla_step_clip"]:g}$ rad.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, TangleLatex, WEIGHT, mo):
    dls_formula = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\Delta q &= J^\top (J J^\top + \note{damp}{\tangle{lam}}^2\, I)^{-1} e \\"
                r"e &= (\note{tgx}{\tangle{tx}},\ \note{tgy}{\tangle{ty}}) - p(q),\quad N = \note{steps}{\tangle{n}}"
                r"\end{aligned}"
            ),
            parameters={
                "lam": {"value": 0.3, "min_value": 0.01, "max_value": 1.0, "step": 0.01, "digits": 2, "color": WEIGHT},
                "tx": {"value": -0.6, "min_value": -2.4, "max_value": 2.4, "step": 0.05, "digits": 2, "color": DATA},
                "ty": {"value": 1.2, "min_value": -2.4, "max_value": 2.4, "step": 0.05, "digits": 2, "color": DATA},
                "n": {"value": 60, "min_value": 1, "max_value": 120, "step": 1, "digits": 0, "color": MODEL},
            },
            notes={
                "damp": "damping in m: caps each joint step",
                "tgx": "target x of the hand",
                "tgy": "target y of the hand",
                "steps": rf"number of steps $q \leftarrow q + {arm_defaults()['alpha']:g}\,\Delta q$",
            },
            theme="light",
        )
    )
    return (dls_formula,)


@app.cell(hide_code=True)
def _(ObservablePlot, dls_formula, mo):
    _v, _v0 = dls_formula.values, dls_formula.committed_values
    _d = arm_defaults()
    _l1, _l2, _alpha = _d["l1"], _d["l2"], _d["alpha"]
    _start = (math.radians(_d["q_start_deg"][0]), math.radians(_d["q_start_deg"][1]))
    _target = (_v["tx"], _v["ty"])
    _run = ik_dls(_target, _start, _l1, _l2, _v["lam"], _alpha, int(_v["n"]))
    _run0 = ik_dls((_v0["tx"], _v0["ty"]), _start, _l1, _l2, _v0["lam"], _alpha, int(_v0["n"]))
    _q_end = _run["q"][-1]
    _s = singular_values(jacobian(_q_end, _l1, _l2))
    _elbow = [wrap_deg(a) for a in _run["q"][-3:, 1]]
    dls_live = {
        "lam": _v["lam"],
        "n": int(_v["n"]),
        "error": float(_run["error"][-1]),
        "closest": closest_distance(_target, _l1, _l2),
        "first": first_step_below(_run["error"], _d["tolerance"]),
        "elbow": _elbow,
        "cap": 1.0 / (2.0 * _v["lam"]),
        "ratio": float(_run["ratio"].max()),
        "s1": float(_s[0]),
        "s2": float(_s[1]),
        "pinv_gain": 1.0 / max(float(_s[1]), 1e-12),
        "dls_gain": float(dls_gain(_s[1], _v["lam"])),
    }
    _sigma = np.geomspace(1e-3, 3.0, 300)
    _path_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            marginLeft: 44, marginRight: 30, marginTop: 30, marginBottom: 44,
            x: { domain: [-2.5, 2.5], grid: true, label: "x (m)" },
            y: { domain: [-2.5, 2.5], grid: true, label: "y (m)" },
            marks: [
                Plot.line(outer, { x: "x", y: "y", stroke: "#6f5cbd", strokeWidth: 1.5 }),
                Plot.line(inner, { x: "x", y: "y", stroke: "#6f5cbd", strokeWidth: 1.5 }),
                Plot.line(before, { x: "x", y: "y", stroke: "#888888", strokeWidth: 1.5, strokeDasharray: "4,4" }),
                Plot.line(start, { x: "x", y: "y", stroke: "#444444", strokeWidth: 3 }),
                Plot.line(path, { x: "x", y: "y", stroke: "#246bce", strokeWidth: 1, strokeOpacity: 0.6 }),
                Plot.dot(path, { x: "x", y: "y", fill: "#246bce", r: 2.5 }),
                Plot.line(previous, { x: "x", y: "y", stroke: "#246bce", strokeOpacity: 0.35, strokeWidth: 4 }),
                Plot.line(arm, { x: "x", y: "y", stroke: "#246bce", strokeWidth: 5 }),
                Plot.dot(arm, { x: "x", y: "y", fill: "#246bce", r: 5 }),
                Plot.dot(arm.slice(0, 1), { x: "x", y: "y", fill: "#222222", r: 7, symbol: "square" }),
                Plot.dot([target], { x: "x", y: "y", fill: "#147a68", r: 7 }),
                Plot.dot([target], { x: "x", y: "y", stroke: "#147a68", r: 12, strokeWidth: 1.5 }),
            ],
        })
        """,
        variables={
            "outer": circle_rows(_l1 + _l2),
            "inner": circle_rows(abs(_l1 - _l2)),
            "before": [{"x": float(x), "y": float(y)} for x, y in _run0["hand"]],
            "start": arm_rows(_start, _l1, _l2),
            "path": [{"x": float(x), "y": float(y)} for x, y in _run["hand"]],
            "previous": arm_rows(_run["q"][-2], _l1, _l2),
            "arm": arm_rows(_q_end, _l1, _l2),
            "target": {"x": float(_target[0]), "y": float(_target[1])},
        },
        width=400,
        height=400,
    )
    _gain_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            marginLeft: 56,
            x: { type: "log", domain: [0.001, 3], ticks: [0.001, 0.01, 0.1, 1], tickFormat: "~g", grid: true,
                 label: "singular value σ (m/rad)" },
            y: { type: "log", domain: [0.001, 1000], ticks: [0.001, 0.01, 0.1, 1, 10, 100, 1000], tickFormat: "~g",
                 grid: true, label: "gain (rad/m)" },
            marks: [
                Plot.line(pinv, { x: "s", y: "g", stroke: "#444444", strokeWidth: 1.5 }),
                Plot.line(before, { x: "s", y: "g", stroke: "#888888", strokeWidth: 2, strokeDasharray: "4,4" }),
                Plot.ruleY([cap], { stroke: "#a23b78", strokeOpacity: 0.45 }),
                Plot.line(dls, { x: "s", y: "g", stroke: "#a23b78", strokeWidth: 2.5 }),
                Plot.dot(marks, { x: "s", y: "g", fill: "#246bce", r: 5 }),
                Plot.text(marks, { x: "s", y: "g", text: "name", dy: 16, fill: "#246bce", fontSize: 13 }),
            ],
        })
        """,
        variables={
            "pinv": [{"s": float(s), "g": float(1.0 / s)} for s in _sigma],
            "dls": [{"s": float(s), "g": float(g)} for s, g in zip(_sigma, dls_gain(_sigma, _v["lam"]))],
            "before": [{"s": float(s), "g": float(g)} for s, g in zip(_sigma, dls_gain(_sigma, _v0["lam"]))],
            "cap": dls_live["cap"],
            "marks": [{"s": max(float(s), 1e-3), "g": float(dls_gain(max(float(s), 1e-3), _v["lam"])), "name": name}
                      for s, name in zip(_s, ["σ₁", "σ₂"])],
        },
        width=420,
        height=360,
    )
    if dls_live["first"] is None:
        _reached = "The error never fell below 1 mm in this run."
    else:
        _reached = f"The error first fell below 1 mm at step {dls_live['first']}."
    mo.vstack(
        [
            dls_formula,
            mo.hstack([_path_plot, _gain_plot], justify="start", align="center", gap=1),
            mo.md(
                rf"""
                After $N = {dls_live["n"]}$ steps the hand is {dls_live["error"]:.3f} m from the target.
                No pose brings the hand closer than {dls_live["closest"]:.3f} m. {_reached}
                The last three elbow angles are ${_elbow[0]:.1f}^\circ$, ${_elbow[1]:.1f}^\circ$ and ${_elbow[2]:.1f}^\circ$.
                Left: the start arm is dark gray, and the final arm is blue. The faint blue arm is one step earlier.
                Blue dots trace the hand at each step. The teal dot is the target, and purple circles bound the reach.
                The dashed gray path is the run before your last drag.
                Right: the gain along a direction with singular value $\sigma$, on log axes.
                Dark gray: the pseudoinverse, $1/\sigma$. Magenta: DLS, $\sigma/(\sigma^2 + \lambda^2)$, under its cap $1/(2\lambda)$.
                The blue dots mark $\sigma_1$ and $\sigma_2$ of the final pose.
                """
            ),
        ],
        gap=0.6,
    )
    return (dls_live,)


@app.cell(hide_code=True)
def _(dls_live, mo):
    mo.md(rf"""
    **Analogy.** Picture a spring on each joint that resists large swings. Its stiffness is $\lambda^2$.
    Easy hand moves pass, but moves that need huge joint swings stay small.

    **Do.** Predict first, then drag to check:

    1. Move the target outside the purple circle, for example to $(2.00, 1.20)$. Where does the hand stop?
    2. Keep that target and drag $\lambda$ down to 0.10. Does the arm settle?
    3. Bring the target back inside and raise $\lambda$ to 1. Does the hand need more steps or fewer?

    **Observe.** With $\lambda = {dls_live["lam"]:.2f}$ m, no gain exceeds $1/(2\lambda) = {dls_live["cap"]:.2f}$ rad/m.
    The largest step of this run used {100 * dls_live["ratio"]:.0f} % of its cap $|e|/(2\lambda)$.
    At the final pose $\sigma_2 = {dls_live["s2"]:.3g}$ m/rad.
    The pseudoinverse multiplies that direction by $1/\sigma_2 = {dls_live["pinv_gain"]:.3g}$, and DLS by ${dls_live["dls_gain"]:.3g}$.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: forward kinematics and the reach": mo.md(r"""
            Start at the base. Walk $l_1$ along the angle $q_1$ to the elbow: $(l_1 c_1,\ l_1 s_1)$.
            The forearm turns with the upper arm, so its angle is $q_1 + q_2$. Walk $l_2$ along it:

            $$p = (l_1 c_1 + l_2 c_{12},\ l_1 s_1 + l_2 s_{12}).$$

            The chain of homogeneous transforms $R(q_1)\,T(l_1)\,R(q_2)\,T(l_2)$ gives the same point.
            The test `test_hand_position_matches_chained_transforms` checks this. Now square both coordinates and add:

            $$|p|^2 = l_1^2 + l_2^2 + 2 l_1 l_2 (c_1 c_{12} + s_1 s_{12}) = l_1^2 + l_2^2 + 2 l_1 l_2 \cos q_2.$$

            The bracket is $\cos(q_1 + q_2 - q_1) = \cos q_2$, so $q_1$ drops out.
            The test `test_reach_follows_the_law_of_cosines` checks this on a grid.
            The second arm shape mirrors the elbow across the line from the base to the hand.
            It uses $q_2' = -q_2$ and $q_1' = q_1 + 2\beta$ with $\beta = \operatorname{atan2}(l_2 s_2,\ l_1 + l_2 c_2)$.
            The test `test_mirror_pose_reaches_the_same_point` checks it.
            """),
            "Derivation: the Jacobian and the manipulability": mo.md(r"""
            Differentiate $p$ by $q_1$ and by $q_2$:

            $$J = \begin{bmatrix} -l_1 s_1 - l_2 s_{12} & -l_2 s_{12} \\ l_1 c_1 + l_2 c_{12} & l_2 c_{12} \end{bmatrix}.$$

            The test `test_jacobian_matches_central_differences` compares $J$ with central differences.
            Expand the determinant:

            $$\det J = -(l_1 s_1 + l_2 s_{12})\, l_2 c_{12} + l_2 s_{12}\,(l_1 c_1 + l_2 c_{12}) = l_1 l_2 (s_{12} c_1 - s_1 c_{12}) = l_1 l_2 \sin q_2.$$

            For a square $J$, $\det(J J^\top) = (\det J)^2$. So $w = |\det J| = l_1 l_2 |\sin q_2|$.
            Write $J = U \Sigma V^\top$. The rotation $V^\top$ keeps the unit circle, $\Sigma$ stretches it to an ellipse, and $U$ turns it.
            The half-axes are $\sigma_1$ and $\sigma_2$, so the area is $\pi \sigma_1 \sigma_2 = \pi w$.
            The tests `test_manipulability_matches_the_closed_form` and `test_ellipse_area_is_pi_times_w` check both claims.
            """),
            "Derivation: the damped least-squares step": mo.md(r"""
            DLS minimizes $f(\Delta q) = |J \Delta q - e|^2 + \lambda^2 |\Delta q|^2$.
            Set the gradient to zero: $2 J^\top (J \Delta q - e) + 2 \lambda^2 \Delta q = 0$.
            So $(J^\top J + \lambda^2 I)\,\Delta q = J^\top e$.
            The identity $J^\top (J J^\top + \lambda^2 I) = (J^\top J + \lambda^2 I)\, J^\top$ moves the inverse to the right:

            $$\Delta q = (J^\top J + \lambda^2 I)^{-1} J^\top e = J^\top (J J^\top + \lambda^2 I)^{-1} e.$$

            The test `test_dls_is_the_regularized_least_squares_minimizer` solves the stacked system $[J;\ \lambda I]\,\Delta q \approx [e;\ 0]$.
            Insert $J = U \Sigma V^\top$:

            $$\Delta q = \sum_i \frac{\sigma_i}{\sigma_i^2 + \lambda^2}\, (u_i^\top e)\, v_i.$$

            The test `test_dls_matches_the_svd_gains` checks this form.
            Because $\sigma^2 + \lambda^2 \ge 2 \sigma \lambda$, each gain is at most $1/(2\lambda)$, and $|\Delta q| \le |e|/(2\lambda)$.
            The test `test_dls_step_never_exceeds_the_bound` checks the bound on random and rank-one matrices.
            With $\lambda = 0$ and an invertible $J$, the step is the Newton step $J^{-1} e$.
            The tests `test_ik_reaches_an_analytic_solution` and `test_ik_outside_the_reach_stops_at_the_closest_point` run the full loop.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _t = teach_back_numbers()
    mo.vstack(
        [
            mo.md(rf"""
            ## 4. Teach back

            **Teach back.** The arm is almost straight, so $\sigma_2 = {_t["sigma"]:g}$ m/rad.
            The target asks for {_t["e_cm"]:g} cm of hand motion along that direction.
            How far do the joints turn with the pseudoinverse? How far with DLS at $\lambda = {_t["lam"]:g}$ m?
            Answer aloud before you open the answer.
            """),
            mo.accordion(
                {
                    "Answer": mo.md(rf"""
                    The pseudoinverse divides by $\sigma_2$: $|\Delta q| = {_t["pinv"]:.2f}$ rad, about ${_t["pinv_deg"]:.0f}^\circ$.
                    DLS multiplies by $\sigma_2 / (\sigma_2^2 + \lambda^2)$ instead: $|\Delta q| = {_t["damped"]:.4f}$ rad,
                    about ${_t["damped_deg"]:.2f}^\circ$. The hand then moves only {_t["hand_mm"]:.2f} mm in that direction.
                    DLS gives up most of a move that needs a huge joint swing.
                    """)
                }
            ),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread section 3 and the third derivation.
            Then read the parts on the pseudoinverse and on damped least squares in Buss (2004).
            *Modern Robotics*, chapter 6, covers numerical inverse kinematics.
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
