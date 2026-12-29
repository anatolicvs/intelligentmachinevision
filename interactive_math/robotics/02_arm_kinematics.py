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
    ex1_qdot_clip = 2.0  # ex1.py, ik_track: qdot = np.clip(qdot, -2.0, 2.0) in rad/s
    vla_damping, vla_step_clip = 0.04, 0.35  # vla/vla_lab/control_expert.py, damped_least_squares_ik
    lm_mu = 1.0  # integrations/video_to_data/retarget.py, LM_DAMPING: it adds LM_DAMPING * |e|^2 * I to J^T J
    return {
        "ex1_damping": ex1_damping,
        "ex1_lambda": math.sqrt(ex1_damping),  # ex1 adds damping * I, so damping = lambda^2
        "ex1_alpha": ex1_pos_gain * ex1_dt,  # ex1 adds dt * qdot, and qdot carries pos_gain * err
        "ex1_qdot_clip": ex1_qdot_clip,
        "ex1_step_clip": ex1_qdot_clip * ex1_dt,  # largest joint change of one ex1 step, in rad
        "vla_lambda": vla_damping,  # control_expert adds damping**2 * I, so damping = lambda
        "vla_step_clip": vla_step_clip,
        "lm_mu": lm_mu,  # lambda^2 = mu |e|^2, so mu has the unit 1/rad^2
    }


@app.function
def arm_defaults():
    """Fixed numbers of the notebook. Lengths in m, angles in degrees, singular values in m/rad."""
    return {
        "l1": 1.0,
        "l2": 0.7,
        "q_start_deg": (-20.0, 100.0),  # start pose of the inverse-kinematics runs in section 3
        "alpha": repository_dls_settings()["ex1_alpha"],  # share of each DLS step that the arm takes
        "ellipse_scale": 0.5,  # drawing scale of the velocity ellipse in section 2
        "tolerance": 1e-3,  # 1 mm
        "settle_deg": 0.01,  # a run whose last step turns the joints by less has settled
        "max_cycle": 12,  # longest cycle of poses that run_tail looks for
        "cycle_tol": 1e-4,  # a pose closer than this share of the last step to the pose p steps earlier repeats it
        "sigma_zero": 1e-6,  # a smaller sigma_2 counts as 0: a straight or folded arm
        "gain_plot_sigma_min": 1e-3,  # left edge of the gain plot in section 3
        "line_speed": 0.1,  # m/s, hand speed of the straight-line example in section 2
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
def tex_number(x, digits=3):
    """A number as LaTeX with `digits` significant digits: fixed decimals from 0.001 to 9999, else a times 10^k."""
    if x == 0:
        return "0"
    exponent = int(math.floor(math.log10(abs(x))))
    mantissa = x / 10.0**exponent
    if abs(round(mantissa, digits - 1)) >= 10.0:  # 9.996 rounds up to 10.0: move one decade up
        mantissa /= 10.0
        exponent += 1
    if -3 <= exponent <= 3:
        return f"{x:.{max(digits - 1 - exponent, 0)}f}"
    return f"{mantissa:.{digits - 1}f}" + r" \times 10^{" + str(exponent) + "}"


@app.function
def fixed(x, decimals=2):
    """x as text with `decimals` decimals. A value that rounds to zero gets no minus sign: "0.00", not "-0.00"."""
    text = f"{x:.{decimals}f}"
    return text[1:] if text.startswith("-") and float(text) == 0.0 else text


@app.function
def join_degrees(angles, digits=3):
    r"""Angles in degrees as LaTeX with `digits` significant digits (tex_number): "$a^\circ$", "$a^\circ$ and $b^\circ$" or "$a^\circ$, $b^\circ$ and $c^\circ$"."""
    parts = [f"${{{tex_number(a, digits)}}}^\\circ$" for a in angles]
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]


@app.function
def reach_by_law_of_cosines(q2, l1, l2):
    """Distance from the base to the hand: |p| = sqrt(l1^2 + l2^2 + 2 l1 l2 cos q2). The angle q1 is not in it."""
    return math.sqrt(max(l1 * l1 + l2 * l2 + 2.0 * l1 * l2 * math.cos(q2), 0.0))


@app.function
def mirror_pose(q, l1, l2):
    """The second pose with the same hand point: q2' = -q2 and q1' = q1 + 2 atan2(l2 s2, l1 + l2 c2).

    It mirrors the elbow across the line from the base to the hand: the elbow-up and elbow-down pair of
    Modern Robotics, start of chapter 6. At q2 = 0 or 180 degrees the two poses are the same.
    """
    q1, q2 = q
    beta = math.atan2(l2 * math.sin(q2), l1 + l2 * math.cos(q2))
    return (q1 + 2.0 * beta, -q2)


@app.function
def analytic_ik(target, l1, l2):
    """Both closed-form solutions for a reachable target (law of cosines, Modern Robotics, start of chapter 6)."""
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
def column_angle_deg(J, rel_tol=1e-9):
    """Angle between the two columns of J in degrees. 0 or 180 means parallel columns: a singular pose.

    None when one column is shorter than rel_tol times the other, so that it is zero up to round-off.
    For the two-link arm this happens only for l1 = l2 at q2 = 180 degrees: the hand sits on the base.
    """
    a, b = J[:, 0], J[:, 1]
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if min(na, nb) <= rel_tol * max(na, nb):
        return None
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
def ik_dls(target, q0, l1, l2, lam, alpha, n, mu=0.0):
    """Run n steps of q <- q + alpha * dls_step(J(q), target - p(q), lam_k). Deterministic.

    lam_k^2 = lam^2 + mu |e|^2. With mu = 0 the damping is the fixed lam. With lam = 0 and mu > 0 it is the
    Levenberg-Marquardt damping that grows with the squared error (Sugihara, IEEE T-RO 27(5), 2011).
    Returns the poses q (n+1, 2), the hand points (n+1, 2), the errors |e| (n+1,), the damping lam_k of each
    step and, for each step, the ratio |dq| / (|e| / (2 lam_k)), which never exceeds 1.
    """
    target = np.asarray(target, dtype=float)
    q = np.asarray(q0, dtype=float).copy()
    poses, hands, errors, ratios, damping = [q.copy()], [hand_position(q, l1, l2)], [], [], []
    for _ in range(int(n)):
        e = target - hands[-1]
        e_norm = float(np.linalg.norm(e))
        lam_k = math.sqrt(lam * lam + mu * e_norm * e_norm)
        dq = dls_step(jacobian(q, l1, l2), e, lam_k) if e_norm > 0.0 else np.zeros(2)
        errors.append(e_norm)
        damping.append(lam_k)
        ratios.append(float(np.linalg.norm(dq)) / dls_step_bound(e_norm, lam_k) if e_norm > 0.0 else 0.0)
        q = q + alpha * dq
        poses.append(q.copy())
        hands.append(hand_position(q, l1, l2))
    errors.append(float(np.linalg.norm(target - hands[-1])))
    return {"q": np.array(poses), "hand": np.array(hands), "error": np.array(errors), "ratio": np.array(ratios),
            "lam": np.array(damping)}


@app.function
def cycle_length(q, max_len, rel_tol):
    """Smallest p from 2 to max_len for which each of the last 2 p poses equals the pose p steps earlier.

    Equal means closer than rel_tol times the last step. Angles in rad, compared modulo 2 pi.
    A swing that dies out with the factor mu per step keeps a two-step gap near (1 - |mu|) times its step,
    so it fails the test unless |mu| > 1 - rel_tol. None if no p fits or if q holds fewer than 3 p poses.
    """
    q = np.asarray(q, dtype=float)
    for p in range(2, int(max_len) + 1):
        if len(q) < 3 * p:
            return None
        gap = np.remainder(q[-2 * p:] - q[-3 * p:-p] + math.pi, 2.0 * math.pi) - math.pi
        if float(np.max(np.abs(gap))) < rel_tol * float(np.linalg.norm(q[-1] - q[-2])):
            return p
    return None


@app.function
def run_tail(run, lam, alpha, settle_deg, max_cycle, cycle_tol):
    """How a DLS run of ik_dls ends. Angles in degrees.

    state: "settled" if the last step turns the joints by less than settle_deg; "cycle" if the run ends
    in a cycle of 2 to max_cycle poses (cycle_length with rel_tol = cycle_tol); "swing" if the last two
    steps point in opposite directions; else "moving". cycle is the number of poses of that cycle, or None.
    cap_deg is the bound alpha |e| / (2 lam) of the last step. elbow_deg holds the elbow angles of the
    last three poses (fewer if n < 2). flips counts the last steps in a row that move the elbow to the
    other side, that is, change the sign of the elbow angle.
    """
    steps = np.diff(run["q"], axis=0)
    sizes = np.degrees(np.linalg.norm(steps, axis=1))
    elbow = [wrap_deg(a) for a in run["q"][:, 1]]
    cycle = None if sizes[-1] < settle_deg else cycle_length(run["q"], max_cycle, cycle_tol)
    if sizes[-1] < settle_deg:
        state = "settled"
    elif cycle is not None:
        state = "cycle"
    elif len(steps) >= 2 and float(steps[-1] @ steps[-2]) < -0.5 * float(np.linalg.norm(steps[-1]) * np.linalg.norm(steps[-2])):
        state = "swing"
    else:
        state = "moving"
    flips = 0
    while flips < len(elbow) - 1 and elbow[-1 - flips] * elbow[-2 - flips] < 0.0:
        flips += 1
    return {
        "state": state,
        "cycle": cycle,
        "last_deg": [float(s) for s in sizes[-2:]],
        "cap_deg": math.degrees(alpha * dls_step_bound(float(run["error"][-2]), lam)),
        "elbow_deg": elbow[-3:],
        "flips": flips,
    }


@app.function
def closest_distance(target, l1, l2, round_off=1e-9):
    """Smallest possible distance from the hand to the target: the gap to the ring |l1 - l2| <= |p| <= l1 + l2.

    A gap below round_off m counts as 0. On the inner circle, 1.0 - 0.7 = 0.30000000000000004 leaves 5.6e-17 m.
    """
    r = float(np.linalg.norm(target))
    gap = max(r - (l1 + l2), abs(l1 - l2) - r, 0.0)
    return gap if gap >= round_off else 0.0


@app.function
def straight_pose_step_matrix(target, l1, l2, lam, alpha):
    """One DLS step near the straight pose, for a target out of reach: a small bend delta becomes D delta.

    D = I - alpha (g g^T + lam^2 I)^-1 (g g^T + d K) with L = l1 + l2, d = |t| - L, g = (L, l2) and
    K = [[L, l2], [l2, l2]]. Here g g^T is J^T J of the straight arm, and -d K is the curvature of p along e.
    """
    L = l1 + l2
    d = float(np.linalg.norm(target)) - L
    g = np.array([L, l2])
    K = np.array([[L, l2], [l2, l2]])
    return np.eye(2) - alpha * np.linalg.solve(np.outer(g, g) + lam * lam * np.eye(2), np.outer(g, g) + d * K)


@app.function
def critical_damping(target, l1, l2, alpha, round_off=1e-9):
    """Smallest lam for which the straight pose is stable, for a target out of reach. None for other targets.

    The smallest eigenvalue of D reaches -1 where det(2 lam^2 I + B) = 0 with B = (2 - alpha) g g^T - alpha d K.
    With x = lam^2 this is 4 x^2 + 2 x tr(B) + det(B) = 0; the positive root gives lam.
    A target less than round_off m beyond the reach counts as inside, as in closest_distance.
    """
    L = l1 + l2
    d = float(np.linalg.norm(target)) - L
    if d < round_off:
        return None
    g = np.array([L, l2])
    K = np.array([[L, l2], [l2, l2]])
    B = (2.0 - alpha) * np.outer(g, g) - alpha * d * K
    tr, det = float(np.trace(B)), float(np.linalg.det(B))
    x = (-tr + math.sqrt(tr * tr - 4.0 * det)) / 4.0
    return math.sqrt(x) if x > 0.0 else 0.0


@app.function
def lm_swing_limit(l1, l2, alpha, mu):
    """Largest gap d beyond the reach at which the damping lambda^2 = mu |e|^2 leaves the straight pose unstable (m).

    At the straight pose |e| = d, so the damping there is sqrt(mu) d. The pose is stable when sqrt(mu) d > lambda*(d).
    Bisection on d in (0, l1 + l2]. None if sqrt(mu) d stays below lambda*(d) on the whole interval.
    """
    L = l1 + l2

    def stable(d):
        return math.sqrt(mu) * d > critical_damping((L + d, 0.0), l1, l2, alpha)

    lo, hi = 1e-9, L
    if not stable(hi):
        return None
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if stable(mid):
            hi = mid
        else:
            lo = mid
    return hi


@app.function
def straight_out_rates(q2, l1, l2, v):
    """Elbow speed (rad/s) and acceleration (rad/s^2) while the hand moves straight away from the base at v (m/s).

    r^2 = l1^2 + l2^2 + 2 l1 l2 cos q2 gives r rdot = -l1 l2 sin(q2) q2dot, so q2dot = -r v / (l1 l2 sin q2).
    One more time derivative, with rdot = v, gives q2ddot. None at sin q2 = 0: the straight or folded arm.
    """
    s, c = math.sin(q2), math.cos(q2)
    if abs(s) < 1e-12:
        return None
    r = reach_by_law_of_cosines(q2, l1, l2)
    speed = -r * v / (l1 * l2 * s)
    return speed, -v * (v * s - r * c * speed) / (l1 * l2 * s * s)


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
        "given_up_pct": 100.0 * (1.0 - sigma * damped / e),
    }


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("Write the hand position p of a planar two-link arm.",
         "p = (l1 cos q1 + l2 cos(q1 + q2), l1 sin q1 + l2 sin(q1 + q2)). The forearm angle is q1 + q2."),
        ("Which joint angle sets the distance from the base to the hand?",
         "Only the elbow angle: |p|${}^{2}$ = ${l_{1}}^{2}$ + ${l_{2}}^{2}$ + 2 l1 l2 cos q2. The shoulder angle q1 only turns the arm."),
        ("What does column i of the Jacobian J mean?",
         "The hand velocity when only joint i turns at 1 rad/s. Both joints together give pdot = J qdot."),
        ("Give the manipulability w of the two-link arm. Where is it zero?",
         "w = sqrt(det(J $J^{\\top}$)) = l1 l2 |sin q2|. It is zero at q2 = 0 and 180 degrees: a straight or folded arm."),
        ("Write the damped least-squares step and the cost that it minimizes.",
         "dq = $J^{\\top}$ (J $J^{\\top}$ + $\\lambda^{2}$ I)${}^{-1}$ e. It minimizes |J dq - e|${}^{2}$ + $\\lambda^{2}$ |dq|${}^{2}$."),
        ("Why are DLS steps bounded near a singular pose, and when do they still swing back and forth?",
         "The gain sigma / ($\\sigma^{2}$ + $\\lambda^{2}$) is at most 1 / (2 lambda), so |dq| <= |e| / (2 lambda). "
         "A small lambda with a large error still allows big steps. "
         "For a target out of reach, the straight pose is unstable below a critical lambda. "
         "Slightly below it, the arm swings between two poses, and the elbow flips sides at each step. "
         "Far below it, the motion is mostly irregular."),
        ("The hand moves at a constant speed on a straight line toward the stretched arm. How do the elbow rates grow?",
         "q2dot = -r v / (l1 l2 sin q2). Near the stretched arm |q2dot| grows like (L - r)${}^{-1/2}$ and |q2ddot| like "
         "(L - r)${}^{-3/2}$. A speed factor s scales them by s and $s^{2}$, so a planner must check the joint limits on the line."),
        ("What does the damping $\\lambda^{2}$ = mu |e|${}^{2}$ change in DLS, and where does it fail?",
         "The step cap |e| / (2 lambda) becomes 1 / (2 sqrt(mu)) at every step, and near a reachable target the steps "
         "become Newton steps. For a target d beyond the reach, lambda ends at sqrt(mu) d. A little beyond the reach this "
         "is below the critical damping, so the arm swings. A floor $\\lambda_{0}^{2}$ under the root removes the swing."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Polar form of an arrow",
         r"An arrow of length $l$ at the angle $a$ from the $x$ axis is $(l\cos a,\ l\sin a)$."),
        ("T2", "Joint angles add along the chain",
         r"The elbow angle $q_2$ is measured from the upper arm, so the forearm points at $q_1 + q_2$."),
        ("T3", "Jacobian column: derivative by joint",
         r"Column $i$ of the Jacobian $J$ is the derivative of the hand position by the joint angle $q_i$."),
        ("T4", "Minimum: the gradient is zero",
         "A quadratic cost with a positive definite matrix has exactly one minimum: the point where its gradient is zero."),
        ("T5", "Matrix maps circle to ellipse",
         "Every 2 by 2 matrix maps the unit circle to an ellipse whose half-axes are its singular values. "
         "A zero singular value flattens the ellipse to a segment."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("FK", "Forward kinematics: hand from angles", ["T1", "T2"]),
        ("R", "Reach ring set by q2", ["FK"]),
        ("J", "Jacobian maps joint speeds", ["FK", "T3"]),
        ("W", "Ellipse and manipulability", ["J", "T5"]),
        ("D", "DLS: bounded steps near singularities", ["R", "W", "T4"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "f(x, y) = (x y, x + y). What is the first column of its Jacobian at (2, 3)?",
         "(3, 1)", ["(3, 2)", "(2, 1)", "(6, 5)"],
         r"Column 1 holds the derivatives by $x$: $\partial(xy)/\partial x = y = 3$ and $\partial(x + y)/\partial x = 1$. "
         "The option (3, 2) reads the first row instead of the first column. "
         "If this was new, read [Derivatives and Jacobians](../foundations/03_derivatives_jacobians.py), section 2."),
        ("footing", "A 2 by 2 matrix has the singular values 3 and 0.5. What area has the image of the unit circle?",
         "1.5 pi", ["3.5 pi", "9 pi", "pi"],
         r"The image is an ellipse with the half-axes 3 and 0.5. Its area is $\pi \cdot 3 \cdot 0.5 = 1.5\pi$. "
         "The option pi forgets the stretch, and 3.5 pi adds the half-axes instead of multiplying them. "
         "If this was new, read [Matrices as maps](../foundations/01_linear_maps.py), section 3."),
        ("footing", "Which equation does the x with the smallest |A x - b|${}^{2}$ solve?",
         "Aᵀ A x = Aᵀ b", ["A x = b", "A Aᵀ x = Aᵀ b", "Aᵀ A x = b"],
         r"Set the gradient to zero: $2A^\top(Ax - b) = 0$, so $A^\top A\,x = A^\top b$. "
         "The option A x = b asks for an exact fit. Noisy data with more rows than unknowns has none. "
         "If this was new, read [Least squares](../foundations/07_least_squares.py), section 1."),
        (1, "You drag only the shoulder angle q1. What happens to the distance from the base to the hand?",
         "It stays the same", ["It changes like cos q1", "It grows with q1"],
         r"The law of cosines gives $|p|^2 = l_1^2 + l_2^2 + 2 l_1 l_2 \cos q_2$, without $q_1$ (first derivation). "
         r"$q_1$ turns the whole arm about the base (T2). The answer 'like cos q1' mixes up $|p|$ with $p_x$."),
        (1, "l1 = 1 m and l2 = 0.7 m. Which distances from the base can the hand reach?",
         "From 0.3 m to 1.7 m", ["From 0 m to 1.7 m", "From 0.7 m to 1.7 m"],
         r"The reach runs from $|l_1 - l_2| = 0.3$ m (folded) to $l_1 + l_2 = 1.7$ m (stretched). "
         "The option from 0 m forgets the hole: the folded arm keeps the hand 0.3 m from the base. "
         "The option from 0.7 m takes the forearm alone as the shortest reach."),
        (2, "The elbow angle q2 goes to 0, and the arm stretches out. What happens to the manipulability w?",
         "It falls to zero", ["It reaches its largest value", "It stays the same"],
         r"$w = l_1 l_2 |\sin q_2|$ is zero at $q_2 = 0$. The two columns of $J$ line up. "
         "Then no joint speed moves the hand along the arm. The answer 'largest' mixes up the longest reach with mobility."),
        (2, "Along $\\sigma_{2}$ = 0.01 m/rad, the hand must move at 0.01 m/s. How fast must the joints turn?",
         "1 rad/s", ["0.0001 rad/s", "0.01 rad/s"],
         r"Joint speeds are $J^{-1}$ times hand speeds. Along $\sigma_2$ this is the factor $1/\sigma_2$: $0.01/0.01 = 1$ rad/s. "
         r"The option 0.0001 rad/s multiplies by $\sigma_2$ where it should divide."),
        (3, "lambda = 0.25 m/rad. What is the largest gain that DLS applies along any direction?",
         "2 rad/m", ["4 rad/m", "16 rad/m", "No largest gain"],
         r"Each gain $\sigma/(\sigma^2 + \lambda^2)$ is at most $1/(2\lambda) = 2$ rad/m, at $\sigma = \lambda$. "
         r"The pseudoinverse gain $1/\sigma$ has no largest value, but DLS has one. The option 4 rad/m uses $1/\lambda$."),
        (3, "Target (2.0, 1.2) lies out of reach. lambda = 0.10 m/rad, below the critical 0.149. What does the arm do?",
         "It keeps swinging and never settles", ["It settles at the closest point", "Its joint steps grow without bound"],
         r"Below $\lambda^*$ one step maps a small bend $\delta$ to $D\,\delta$ with an eigenvalue below $-1$ (last derivation). "
         r"So the elbow flips sides at each step. The answer 'settles' holds only above $\lambda^*$, for example at 0.30. "
         r"The steps stay below $|e|/(2\lambda)$, so they never grow without bound."),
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
def test_mirror_pose_is_the_second_analytic_solution():
    # Independent route: the two law-of-cosines solutions of analytic_ik (Modern Robotics, start of chapter 6).
    def gap(a, b):
        return max(abs(math.remainder(a[0] - b[0], 2.0 * math.pi)), abs(math.remainder(a[1] - b[1], 2.0 * math.pi)))

    for q, l1, l2 in [((0.3, 1.1), 1.0, 0.7), ((-2.0, 2.5), 1.0, 0.7), ((1.0, -0.4), 0.5, 1.2), ((2.5, -2.0), 1.0, 1.0)]:
        mirror = mirror_pose(q, l1, l2)
        assert np.allclose(hand_position(mirror, l1, l2), hand_position(q, l1, l2), atol=1e-12)
        assert gap(mirror, q) > 0.1  # a different pose, so the identity map fails this test
        solutions = analytic_ik(hand_position(q, l1, l2), l1, l2)
        assert min(gap(q, s) for s in solutions) < 1e-9
        assert min(gap(mirror, s) for s in solutions) < 1e-9
    # At q2 = 0 or 180 degrees (l1 != l2) the elbow lies on the line to the hand: the two shapes merge.
    for q in [(0.5, 0.0), (0.5, math.pi), (-1.0, -math.pi)]:
        assert gap(mirror_pose(q, 1.0, 0.7), q) < 1e-12


@app.function
def test_closest_distance_matches_a_grid_search():
    # Brute force: the smallest hand-to-target distance on a 1441 x 1441 grid of joint angles (0.25 degree steps).
    # Near its minimum the distance grows with the square of the angle error, so the grid misses it by under 1e-5 m.
    l1, l2 = 1.0, 0.7
    a = np.linspace(-math.pi, math.pi, 1441)
    q1, q2 = np.meshgrid(a, a, indexing="ij")
    x = l1 * np.cos(q1) + l2 * np.cos(q1 + q2)
    y = l1 * np.sin(q1) + l2 * np.sin(q1 + q2)
    for target in [(0.0, 0.0), (0.05, 0.0), (0.1, 0.1), (-0.2, 0.1), (2.0, 1.2), (0.0, -2.3)]:
        brute = float(np.min(np.hypot(x - target[0], y - target[1])))
        assert abs(brute - closest_distance(target, l1, l2)) < 1e-4
    # Slider targets on the two circles lie inside the reach. Round-off leaves 5.6e-17 m on the inner one.
    for target in [(0.3, 0.0), (-0.3, 0.0), (0.0, 0.3), (0.0, -0.3), (1.7, 0.0), (1.5, 0.8), (-0.8, -1.5)]:
        assert closest_distance(target, l1, l2) == 0.0
        assert critical_damping(target, l1, l2, 0.2) is None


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
def test_column_angle_is_the_angle_at_the_hand():
    # Independent route: the triangle base-elbow-hand. Column 1 is p turned by 90 degrees and column 2 the
    # forearm turned by 90 degrees, so cos(theta) = p . forearm / (|p| l2) = (l1 cos q2 + l2) / |p|.
    for l1, l2 in [(1.0, 0.7), (0.4, 1.2), (0.7, 0.7)]:
        for q1 in np.linspace(-3.0, 3.0, 5):
            for q2 in np.linspace(-math.pi + 0.01, math.pi - 0.01, 61):
                cos_theta = (l1 * math.cos(q2) + l2) / reach_by_law_of_cosines(q2, l1, l2)
                closed = math.degrees(math.acos(min(max(cos_theta, -1.0), 1.0)))
                assert abs(column_angle_deg(jacobian((q1, q2), l1, l2)) - closed) < 1e-4
                if l1 == l2:  # an isosceles triangle: the angle at the hand is |q2| / 2
                    assert abs(closed - abs(math.degrees(q2)) / 2.0) < 1e-4
    # l1 = l2 at q2 = 180 degrees: the hand sits on the base, and column 1 vanishes.
    assert column_angle_deg(jacobian((0.5, math.pi), 0.7, 0.7)) is None
    assert column_angle_deg(jacobian((0.5, math.pi), 1.0, 0.7)) > 179.999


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


@app.function
def test_straight_pose_swings_below_the_critical_damping():
    # Independent routes: central differences of one DLS step at the straight pose, and the full loop.
    # Deterministic: no random numbers.
    l1, l2, alpha = 1.0, 0.7, 0.2
    d = arm_defaults()
    limits = (d["settle_deg"], d["max_cycle"], d["cycle_tol"])
    start = (math.radians(-20.0), math.radians(100.0))
    for target in [(2.0, 1.2), (-1.5, 1.5), (2.4, 2.4), (0.0, -2.3)]:
        lam_c = critical_damping(target, l1, l2, alpha)
        q0 = np.array([math.atan2(target[1], target[0]), 0.0])
        for lam in (0.8 * lam_c, lam_c, 1.2 * lam_c):
            def step(q, lam=lam):
                return q + alpha * dls_step(jacobian(q, l1, l2), np.asarray(target) - hand_position(q, l1, l2), lam)

            h = 1e-6
            numeric = np.column_stack([(step(q0 + h * u) - step(q0 - h * u)) / (2.0 * h) for u in np.eye(2)])
            assert np.allclose(straight_pose_step_matrix(target, l1, l2, lam, alpha), numeric, atol=1e-7)
        assert abs(min(np.linalg.eigvals(straight_pose_step_matrix(target, l1, l2, lam_c, alpha)).real) + 1.0) < 1e-9
        swing = run_tail(ik_dls(target, start, l1, l2, 0.8 * lam_c, alpha, 600), 0.8 * lam_c, alpha, *limits)
        calm_run = ik_dls(target, start, l1, l2, 1.2 * lam_c, alpha, 600)
        assert swing["state"] == "cycle" and swing["cycle"] == 2 and swing["flips"] >= 500
        assert run_tail(calm_run, 1.2 * lam_c, alpha, *limits)["state"] == "settled"
        assert abs(math.remainder(float(calm_run["q"][-1, 1]), 2.0 * math.pi)) < 1e-9
    # Slightly above lambda* a small swing dies out by the factor |mu| per step, with mu the smallest eigenvalue
    # of D. Its poses repeat within 1e-6 rad after two steps, but run_tail must not call it a cycle.
    lam = 1.0005 * critical_damping((2.0, 1.2), l1, l2, alpha)
    mu = min(np.linalg.eigvals(straight_pose_step_matrix((2.0, 1.2), l1, l2, lam, alpha)).real)
    slow = ik_dls((2.0, 1.2), (math.atan2(1.2, 2.0), 2e-4), l1, l2, lam, alpha, 40)
    sizes = np.linalg.norm(np.diff(slow["q"], axis=0), axis=1)
    assert abs(sizes[-1] / sizes[-2] - abs(mu)) < 1e-5
    assert float(np.max(np.abs(slow["q"][-4:] - slow["q"][-6:-2]))) < 1e-6
    assert run_tail(slow, lam, alpha, *limits)["state"] == "swing"
    # Do task 2 of section 3 (N = 60): at the target (2.0, 1.2), lambda = 0.1 swings between two poses
    # and lambda = 0.3 settles.
    for lam, state in [(0.1, "cycle"), (0.3, "settled")]:
        assert run_tail(ik_dls((2.0, 1.2), start, l1, l2, lam, alpha, 60), lam, alpha, *limits)["state"] == state


@app.function
def test_swing_doubles_then_turns_irregular():
    # Independent route: a twin run from a start that differs by 1e-9 rad. In a cycle the twins end together.
    # In irregular motion the gap between the twins grows until they are far apart.
    # Target (2.0, 1.2), where lambda* = 0.149. Deterministic: no random numbers.
    l1, l2, alpha, target = 1.0, 0.7, 0.2, (2.0, 1.2)
    d = arm_defaults()
    start = np.array([math.radians(-20.0), math.radians(100.0)])
    assert abs(critical_damping(target, l1, l2, alpha) - 0.149) < 5e-4

    def end(lam, n):
        run = ik_dls(target, start, l1, l2, lam, alpha, n)
        twin = ik_dls(target, start + np.array([0.0, 1e-9]), l1, l2, lam, alpha, n)
        gap = float(np.max(np.abs(np.remainder(run["q"][-12:] - twin["q"][-12:] + math.pi, 2.0 * math.pi) - math.pi)))
        return run_tail(run, lam, alpha, d["settle_deg"], d["max_cycle"], d["cycle_tol"]), gap

    # Slightly below lambda*: two poses, and the elbow flips sides at each step. Further below: four poses.
    for lam, poses in [(0.12, 2), (0.10, 2), (0.09, 4)]:
        tail, gap = end(lam, 1500)
        assert tail["state"] == "cycle" and tail["cycle"] == poses and gap < 1e-6
        if poses == 2:
            assert tail["flips"] >= 1400
    # Far below lambda*, from 0.010 to 0.085: most values of lambda give an irregular motion.
    lams = np.arange(0.010, 0.0851, 0.005)
    irregular = 0
    for lam in lams:
        tail, gap = end(float(lam), 500)
        irregular += tail["state"] != "settled" and tail["cycle"] is None and gap > 1e-3
    assert 2 * irregular > len(lams)


@app.function
def test_error_scaled_damping_swings_close_beyond_the_reach():
    # Independent routes: central differences of one step with lambda^2 = mu |e|^2, and full runs.
    # Deterministic: no random numbers.
    l1, l2 = 1.0, 0.7
    L, d = l1 + l2, arm_defaults()
    limits = (d["settle_deg"], d["max_cycle"], d["cycle_tol"])
    start = (math.radians(-20.0), math.radians(100.0))
    for alpha, mu in [(0.2, 1.0), (1.0, 1.0), (0.2, 4.0)]:
        # One step at the straight pose has the matrix D of the fixed damping lambda = sqrt(mu) d.
        for target in [(2.0, 1.2), (L + 0.03, 0.0)]:
            gap = float(np.linalg.norm(target)) - L
            q0 = np.array([math.atan2(target[1], target[0]), 0.0])

            def step(q, target=target):
                e = np.asarray(target) - hand_position(q, l1, l2)
                return q + alpha * dls_step(jacobian(q, l1, l2), e, math.sqrt(mu) * float(np.linalg.norm(e)))

            h = 1e-6
            numeric = np.column_stack([(step(q0 + h * u) - step(q0 - h * u)) / (2.0 * h) for u in np.eye(2)])
            assert np.allclose(straight_pose_step_matrix(target, l1, l2, math.sqrt(mu) * gap, alpha), numeric, atol=1e-6)
        # Runs: below the swing limit the run cannot settle, above it the run settles on the closest point.
        edge = lm_swing_limit(l1, l2, alpha, mu)
        assert abs(math.sqrt(mu) * edge - critical_damping((L + edge, 0.0), l1, l2, alpha)) < 1e-9
        for factor, settles in [(0.5, False), (2.0, True)]:
            for angle in (0.0, 0.7, 2.0):
                r = L + factor * edge
                target = (r * math.cos(angle), r * math.sin(angle))
                run = ik_dls(target, start, l1, l2, 0.0, alpha, 800, mu=mu)
                tail = run_tail(run, float(run["lam"][-1]), alpha, *limits)
                assert (tail["state"] == "settled") == settles
                if settles:
                    assert abs(run["error"][-1] - factor * edge) < 1e-9
                    assert abs(run["lam"][-1] - math.sqrt(mu) * factor * edge) < 1e-9
                # The step cap |e| / (2 lambda) is the constant 1 / (2 sqrt(mu)) at every step.
                assert float(np.max(np.linalg.norm(np.diff(run["q"], axis=0), axis=1))) <= alpha / (2.0 * math.sqrt(mu)) + 1e-12
        # A floor lambda_0 = sqrt(mu) * edge under the root makes the same targets settle.
        for angle, factor in [(0.0, 0.5), (2.0, 0.1)]:
            r = L + factor * edge
            run = ik_dls((r * math.cos(angle), r * math.sin(angle)), start, l1, l2, 1.01 * math.sqrt(mu) * edge, alpha, 1500, mu=mu)
            assert run_tail(run, float(run["lam"][-1]), alpha, *limits)["state"] == "settled"
    # A reachable target: lambda shrinks with the error, so the run ends with Newton steps and reaches 1 mm.
    run = ik_dls((-0.6, 1.2), start, l1, l2, 0.0, 0.2, 200, mu=1.0)
    assert run["error"][-1] < 1e-9 and run["lam"][-1] < 1e-8


@app.function
def test_straight_out_rates_match_differences_and_the_power_laws():
    # Independent routes: central differences of the closed-form elbow angle along the line, the Jacobian
    # solve J qdot = pdot, and the slopes of log |q2dot| and log |q2ddot| against log (L - r) near the stretched arm.
    l1, l2, v = 1.0, 0.7, 0.1
    L = l1 + l2

    def elbow(r):
        return math.acos((r * r - l1 * l1 - l2 * l2) / (2.0 * l1 * l2))

    for q2_deg in (150.0, 70.0, 30.0, 10.0):
        q2 = math.radians(q2_deg)
        r, h = reach_by_law_of_cosines(q2, l1, l2), 1e-4
        speed, accel = straight_out_rates(q2, l1, l2, v)
        assert abs(speed - (elbow(r + v * h) - elbow(r - v * h)) / (2.0 * h)) < 1e-6 * (1.0 + abs(speed))
        assert abs(accel - (elbow(r + v * h) - 2.0 * q2 + elbow(r - v * h)) / (h * h)) < 1e-4 * (1.0 + abs(accel))
        q = (0.4, q2)
        p = hand_position(q, l1, l2)
        qdot = np.linalg.solve(jacobian(q, l1, l2), v * p / np.linalg.norm(p))
        assert abs(qdot[1] - speed) < 1e-12 * (1.0 + abs(speed))
    gaps = np.array([1e-3, 1e-4, 1e-5])
    rates = np.array([straight_out_rates(elbow(L - g), l1, l2, v) for g in gaps])
    slopes = np.diff(np.log(np.abs(rates)), axis=0) / np.diff(np.log(gaps))[:, None]
    assert np.all(np.abs(slopes[:, 0] + 0.5) < 2e-3) and np.all(np.abs(slopes[:, 1] + 1.5) < 2e-3)
    # A speed scale s multiplies the elbow speed by s and its acceleration by s^2.
    base, half = straight_out_rates(0.2, l1, l2, v), straight_out_rates(0.2, l1, l2, 0.5 * v)
    assert abs(half[0] - 0.5 * base[0]) < 1e-12 and abs(half[1] - 0.25 * base[1]) < 1e-12
    assert straight_out_rates(0.0, l1, l2, v) is None


@app.function
def test_tex_number_round_trips():
    # Parse the LaTeX back into a float: it must equal x to the printed digits, with no e-notation.
    for x in (0.475, 2.1, 0.0796, 12.56, 4.87, 2.349e9, 4.26e-10, 9.996, 999.6, 9999.6, -2.5, 1e-6, 0.00099):
        text = tex_number(x)
        assert "e+" not in text and "e-" not in text
        assert abs(float(text.replace(r" \times 10^{", "e").rstrip("}")) / x - 1.0) < 5e-3


@app.function
def test_fixed_shows_no_negative_zero():
    # Reference: Python's own fixed-point format. Only a rounded zero loses its minus sign.
    for x in (-1.1102230246251565e-16, -0.0, -0.004, 0.004):  # the first is J[0, 0] at l1 = l2, q2 = 180 degrees
        assert fixed(x) == "0.00"
    for x in (-0.3, -0.5, -0.0, 0.4):
        assert fixed(x, 0) == "0"
    for x, decimals in [(-0.006, 2), (-0.35, 2), (0.61, 2), (-12.5, 1), (-179.6, 0), (2.675, 2)]:
        assert fixed(x, decimals) == f"{x:.{decimals}f}"
    # Small swings keep their digits, and a zero angle shows no minus sign.
    assert join_degrees([0.0215, -0.0211, 0.0207]) == r"${0.0215}^\circ$, ${-0.0211}^\circ$ and ${0.0207}^\circ$"
    assert join_degrees([-0.0]) == r"${0}^\circ$"


@app.function
def test_quiz_answers():
    # The numbers of quiz_cards(). No random numbers: no false failure.
    def rot(a):
        return np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])

    # Footing: the first Jacobian column of f(x, y) = (x y, x + y) at (2, 3), by central differences.
    def f(x, y):
        return np.array([x * y, x + y])

    h = 1e-6
    assert np.allclose((f(2.0 + h, 3.0) - f(2.0 - h, 3.0)) / (2.0 * h), (3.0, 1.0), atol=1e-8)
    # Footing: singular values 3 and 0.5 map the unit circle to an ellipse of area 1.5 pi (shoelace, 20,000 edges).
    a = rot(0.4) @ np.diag([3.0, 0.5]) @ rot(-1.1)
    assert np.allclose(singular_values(a), (3.0, 0.5))
    pts = velocity_ellipse(a, n=20_001)
    area = 0.5 * abs(float(np.dot(pts[:-1, 0], pts[1:, 1]) - np.dot(pts[1:, 0], pts[:-1, 1])))
    assert abs(area / (1.5 * math.pi) - 1.0) < 1e-6
    # Footing: the normal equations give numpy's least-squares solution of a fixed system with 3 rows.
    a3, b3 = np.array([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]]), np.array([1.0, 2.0, 2.0])
    assert np.allclose(np.linalg.solve(a3.T @ a3, a3.T @ b3), np.linalg.lstsq(a3, b3, rcond=None)[0], atol=1e-12)
    # Section 1: q1 leaves the reach unchanged; the ring runs from 0.3 m to 1.7 m.
    reaches = [float(np.linalg.norm(hand_position((q1, 1.2), 1.0, 0.7))) for q1 in (-2.0, 0.0, 1.0, 3.0)]
    assert np.ptp(reaches) < 1e-12
    assert abs(reach_by_law_of_cosines(math.pi, 1.0, 0.7) - 0.3) < 1e-12
    assert abs(reach_by_law_of_cosines(0.0, 1.0, 0.7) - 1.7) < 1e-12
    assert abs(closest_distance((0.1, 0.0), 1.0, 0.7) - 0.2) < 1e-12 and closest_distance((0.5, 0.0), 1.0, 0.7) == 0.0
    # Section 2: w = 0 at the stretched arm; 0.01 m/s along sigma_2 = 0.01 m/rad needs 1 rad/s.
    # det(J J^T) carries round-off near 1e-16 and its square root near 1e-8, as in the closed-form test.
    assert manipulability_two_link(0.0, 1.0, 0.7) == 0.0 and manipulability(jacobian((0.4, 0.0), 1.0, 0.7)) < 1e-7
    jac = rot(0.3) @ np.diag([1.2, 0.01]) @ rot(0.8)
    assert abs(float(np.linalg.norm(np.linalg.solve(jac, 0.01 * (rot(0.3) @ np.array([0.0, 1.0]))))) - 1.0) < 1e-12
    # Section 3: lambda = 0.25 caps every gain at 1 / (2 lambda) = 2 rad/m.
    assert abs(float(dls_gain(np.linspace(1e-4, 5.0, 200_001), 0.25).max()) - 2.0) < 1e-6
    # Section 3: at (2.0, 1.2), lambda* = 0.149; lambda = 0.10 swings and lambda = 0.30 settles at the closest point.
    d = arm_defaults()
    start = (math.radians(d["q_start_deg"][0]), math.radians(d["q_start_deg"][1]))
    limits = (d["settle_deg"], d["max_cycle"], d["cycle_tol"])
    assert abs(critical_damping((2.0, 1.2), d["l1"], d["l2"], d["alpha"]) - 0.149) < 5e-4
    swing = ik_dls((2.0, 1.2), start, d["l1"], d["l2"], 0.10, d["alpha"], 60)
    assert run_tail(swing, 0.10, d["alpha"], *limits)["state"] == "cycle"
    assert float(swing["ratio"].max()) <= 1.0 + 1e-12  # each step stays below |e| / (2 lambda)
    calm = ik_dls((2.0, 1.2), start, d["l1"], d["l2"], 0.30, d["alpha"], 200)
    assert abs(calm["error"][-1] - closest_distance((2.0, 1.2), d["l1"], d["l2"])) < 1e-6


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
    WEIGHT = {"light": "#a23b78", "dark": "#f08bc2"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    return DATA, MODEL, ObservablePlot, STATE, TangleLatex, WEIGHT, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Arm kinematics: forward kinematics, Jacobian, damped least squares

    A robot arm sets joint angles, but its task lives at the hand.
    Forward kinematics turns the angles into a hand position, and the Jacobian turns joint speeds into hand speeds.
    Damped least squares runs this map backwards and steers the hand to a target.
    With enough damping it stays calm, also near a singular pose.

    | Where this idea lives in the repository | File |
    |---|---|
    | Homework 2: inverse kinematics, PID control and a PPO policy for the SO-100 arm | [`robot_control_mdps/`](../../robot_control_mdps/README.md) |
    | The DLS step of that homework: you implement `ik_track` | [`robot_control_mdps/exercises/ex1.py`](../../robot_control_mdps/exercises/ex1.py) |
    | Robot-model anatomy of the Franka, dual Franka, TurtleBot3 Lime and SO-100; a DLS reach check of the Franka only | [`vla/tutorials/01_urdf_anatomy_and_reach.py`](../../vla/tutorials/01_urdf_anatomy_and_reach.py) |
    | The DLS solver behind that reach check | [`vla/vla_lab/control_expert.py`](../../vla/vla_lab/control_expert.py) |
    | Manipulability and a DLS solver for the model of the reBot-Arm B601-DM | [`hardware/rebot_b601_dm/kinematics_and_twin.py`](../../hardware/rebot_b601_dm/kinematics_and_twin.py) |
    | A straight-line request to an industrial arm: planner, controller, and joint limits near the stretched pose | [`integrations/ros2srrc/README.md`](../../integrations/ros2srrc/README.md) |
    | Human fingertips to gripper pads: DLS with damping that grows with the squared error | [`integrations/video_to_data/retarget.py`](../../integrations/video_to_data/retarget.py) |
    | Before this notebook: singular values, $A = U \Sigma V^\top$ | [`interactive_math/foundations/01_linear_maps.py`](../foundations/01_linear_maps.py) |
    | Before this notebook: the Jacobian as a local linear map | [`interactive_math/foundations/03_derivatives_jacobians.py`](../foundations/03_derivatives_jacobians.py) |

    Notation: $q = (q_1, q_2)$ are the shoulder and elbow angles, and $l_1, l_2$ are the link lengths.
    Short forms: $c_1 = \cos q_1$, $s_1 = \sin q_1$, $c_{12} = \cos(q_1 + q_2)$, $s_{12} = \sin(q_1 + q_2)$.
    The formulas show angles in degrees. The helpers compute in radians.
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
    ## 1. Forward kinematics: from joint angles to the hand

    A task names a point for the hand, but the motors only set joint angles.
    So first answer the forward question: where do given angles put the hand?
    Think of each link as an arrow (T1). The upper arm has length $l_1$ and points at the angle $q_1$.
    The forearm starts at the elbow. It turns with the upper arm, so it points at the angle $q_1 + q_2$ (T2).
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
                "ang1": "shoulder angle from the x axis",
                "len2": "forearm length in m",
                "ang2": "elbow angle relative to the upper arm",
            },
            theme="light",
        )
    )
    return (fk_formula,)


@app.cell(hide_code=True)
def _(ObservablePlot, fk_formula, mo):
    _v, _v0 = fk_formula.values, fk_formula.committed_values
    _dragging = dict(_v) != dict(_v0)  # outside a drag the two are equal: then no dashed gray copy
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
        "merged": abs(math.sin(_q[1])) < 1e-9,  # q2 = 0 or 180 degrees: one shape only
        "on_base": float(np.linalg.norm(_p)) < 1e-9,  # l1 = l2 and q2 = 180 degrees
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
            "before": arm_rows(_q0, _v0["l1"], _v0["l2"]) if _dragging else [],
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
            "before": [{"q2": float(a), "r": reach_by_law_of_cosines(math.radians(a), _v0["l1"], _v0["l2"])}
                       for a in _grid] if _dragging else [],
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
                $p = ({fixed(_p[0])},\ {fixed(_p[1])})$ m, and the hand is $|p| = {fk_live["reach"]:.3f}$ m from the base.
                Left: your arm in blue. The purple circles bound the reach:
                $l_1 + l_2 = {fk_live["outer"]:.2f}$ m and $|l_1 - l_2| = {fk_live["inner"]:.2f}$ m.
                While you drag, the dashed gray arm shows the arm at the start of the drag.
                Right: the reach $|p|$ against the elbow angle. The blue dot is your arm.
                """
            ),
        ],
        gap=0.6,
    )
    return (fk_live,)


@app.cell(hide_code=True)
def _(fk_live, mo):
    if fk_live["on_base"]:
        _merge = r"Here $l_1 = l_2$ and $q_2 = 180^\circ$: every $q_1$ puts the hand on the base."
    elif fk_live["merged"]:
        _merge = "Your arm is in such a pose now."
    else:
        _merge = ""
    mo.md(rf"""
    **Analogy.** Your own arm works the same way. The shoulder aims the upper arm, and the elbow aims the forearm.
    Your fingertip lands at the sum of the two arrows.

    **Do.** Predict first, then drag to check:

    1. Drag only $q_1$. Does the distance $|p|$ from the base change?
    2. Set $q_2$ to 0. Where does the hand land?
    3. Can a second arm shape put the hand on the same point? Then look at the faint blue arm.

    **Observe.** Now $|p| = {fk_live["reach"]:.3f}$ m.
    The law of cosines gives $\sqrt{{l_1^2 + l_2^2 + 2 l_1 l_2 \cos q_2}} = {fk_live["law"]:.3f}$ m.
    The shoulder angle $q_1$ is not in this formula. So $q_1$ turns the arm, and $q_2$ sets the reach.
    The faint blue arm is a second arm shape with the same hand point.
    It mirrors the elbow across the line from the base to the hand:
    $q_1' = {fixed(fk_live["mirror_deg"][0], 0)}^\circ$ and $q_2' = {fixed(fk_live["mirror_deg"][1], 0)}^\circ$.
    At $q_2 = 0^\circ$ the two shapes merge into one, and at $180^\circ$ too unless $l_1 = l_2$. {_merge}
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_fk = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_fk])
    return (check_fk,)


@app.cell(hide_code=True)
def _(check_fk, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_fk.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. The Jacobian: joint speeds become hand speeds

    Section 1 says where the hand is. A controller also needs to know how fast it moves, and in which directions.
    Turn only the shoulder at 1 rad/s. The hand then moves with the first column of $J = \partial p / \partial q$ (T3).
    Turn only the elbow, and the hand moves with the second column. Both together give $\dot p = J \dot q$:

    $$J = \begin{bmatrix} -l_1 s_1 - l_2 s_{12} & -l_2 s_{12} \\ l_1 c_1 + l_2 c_{12} & l_2 c_{12} \end{bmatrix}.$$

    All joint speeds with $|\dot q| = 1$ rad/s map to an ellipse of hand speeds (T5).
    Its half-axes are the singular values $\sigma_1 \ge \sigma_2$ of $J$.
    The manipulability $w = \sqrt{\det(J J^\top)} = \sigma_1 \sigma_2$ measures this ellipse: its area is $\pi w$.
    For the two-link arm, $w = l_1 l_2 |\sin q_2|$.
    Sources: Yoshikawa (1985), and *Modern Robotics*, section 5.4.

    An industrial arm gets requests at the hand, such as "move the tool 5 cm down on a straight line".
    A planner makes a trajectory from the request. A controller then follows this trajectory in time.
    Along the line the joints need $\dot q = J^{-1} \dot p$, and in the direction of $\sigma_2$ that is a factor $1/\sigma_2$.
    Near a singular pose, a slow hand thus needs fast joints, and the planner must check each joint limit.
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
                "ang1": "shoulder angle from the x axis",
                "ang2": "elbow angle relative to the upper arm",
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
    _dragging = dict(_v) != dict(_v0)  # outside a drag the two are equal: then no dashed gray copy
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
        "line_speed": arm_defaults()["line_speed"],
        "line": straight_out_rates(_q[1], _l1, _l2, arm_defaults()["line_speed"]),
    }
    _grid = np.linspace(-180.0, 180.0, 361)
    _columns = []
    for _i, _name in enumerate(["shoulder only", "elbow only"]):
        _tip = _hand + _scale * _J[:, _i]
        _length = float(np.linalg.norm(_J[:, _i]))
        if _length <= 1e-9 * float(np.linalg.norm(_J, axis=0).max()):
            continue  # a zero column (l1 = l2 at q2 = 180 degrees) gets no arrow and no label
        _unit = _J[:, _i] / _length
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
                Plot.line(ellipse, { x: "x", y: "y", stroke: "#246bce", strokeWidth: 1.5, strokeOpacity: 0.7,
                                     fill: "#246bce", fillOpacity: 0.12, clip: true }),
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
                       for x, y in _hand0 + _scale * velocity_ellipse(jacobian(_q0, _v0["l1"], _v0["l2"]))] if _dragging else [],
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
                       for a in _grid] if _dragging else [],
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
                $J = \begin{{bmatrix}} {fixed(_J[0, 0])} & {fixed(_J[0, 1])} \\ {fixed(_J[1, 0])} & {fixed(_J[1, 1])} \end{{bmatrix}}$ m/rad.
                Its singular values are $\sigma_1 = {jac_live["s1"]:.3f}$ and $\sigma_2 = {jac_live["s2"]:.3f}$,
                so $w = \sigma_1 \sigma_2 = {jac_live["w"]:.3f}$. The closed form gives $l_1 l_2 |\sin q_2| = {jac_live["closed"]:.3f}$.
                Left: the light blue ellipse holds the hand speeds for $|\dot q| = 1$ rad/s, drawn at {_scale:g} times its size.
                The dark arrows are the columns of $J$: the hand velocity when only one joint turns.
                While you drag, the dashed gray ellipse shows the ellipse at the start of the drag.
                Right: $w$ against the elbow angle. The blue dot is your arm.
                """
            ),
        ],
        gap=0.6,
    )
    return (jac_live,)


@app.cell(hide_code=True)
def _(jac_live, mo):
    if jac_live["angle"] is None:
        _angle = r"The first column of $J$ is zero here, so the two columns form no angle."
    else:
        _angle = rf"The two columns of $J$ meet at ${jac_live['angle']:.0f}^\circ$."
    if jac_live["line"] is None:
        _line = (rf"Here no joint speed moves the hand straight away from the base at {jac_live['line_speed']:g} m/s. "
                 "A planner must not send the hand along that line from this pose.")
    else:
        _line = (rf"Move the hand straight away from the base at {jac_live['line_speed']:g} m/s. "
                 rf"At this pose the elbow then turns at ${{{tex_number(abs(jac_live['line'][0]))}}}$ rad/s. "
                 rf"It accelerates at ${{{tex_number(abs(jac_live['line'][1]))}}}$ rad/s².")
    mo.md(rf"""
    **Analogy.** Lay your straight arm flat on a table. Your hand can slide sideways.
    At this instant it can move neither further out nor back in.
    The ellipse has no width along the arm, so $w = 0$.

    **Do.** Predict first, then drag to check:

    1. Drag $q_2$ toward 0. What happens to the ellipse and to $w$?
    2. Drag only $q_1$. Does $w$ change?
    3. Which elbow angle gives the largest $w$? Check the right plot.
    4. Drag $q_2$ from 30° to 5°. How fast must the elbow turn for the same straight hand motion?

    **Observe.** Now $w = {jac_live["w"]:.3f}$.
    The short half-axis is ${jac_live["s2"] / jac_live["s1"]:.2f}$ times the long one.
    {_angle}
    For $l_1 \ne l_2$ the columns line up at $q_2 = 0^\circ$ or $180^\circ$, and $\det J = 0$.
    Then no joint speed moves the hand along the line from the base to the hand.
    For $l_1 = l_2$ at $q_2 = 180^\circ$ the hand sits on the base, and the first column vanishes.
    {_line}
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_jac = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_jac])
    return (check_jac,)


@app.cell(hide_code=True)
def _(check_jac, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_jac.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    _d, _repo = arm_defaults(), repository_dls_settings()
    mo.md(rf"""
    ## 3. Damped least squares: steer the hand to a target

    Section 1 maps joint angles to the hand. The task needs the reverse map.
    Inverse kinematics asks for the joint angles that put the hand at a target $t$.
    Newton's method linearizes $p$ with $J$ (section 2) and looks for a step $\Delta q$ with $J \Delta q \approx e$, where $e = t - p(q)$.
    Near a singular pose $\sigma_2$ is tiny (section 2), and the exact solve divides by it. How do you keep the step small?
    Damped least squares adds the penalty $\lambda^2 |\Delta q|^2$ to the squared error $|J \Delta q - e|^2$.
    The cost is a quadratic, so its minimizer is the point of zero gradient (T4):

    $$\Delta q = J^\top (J J^\top + \lambda^2 I)^{{-1}} e.$$

    Along a direction with singular value $\sigma$, the pseudoinverse uses the gain $1/\sigma$.
    DLS uses $\sigma/(\sigma^2 + \lambda^2)$ instead, and that gain never exceeds $1/(2\lambda)$.
    In this gain $\lambda^2$ adds to $\sigma^2$, so $\lambda$ has the unit of $\sigma$: m/rad.
    Here the arm repeats $q \leftarrow q + \alpha\,\Delta q$ with $\alpha = {_d["alpha"]:g}$.
    It starts at $q = ({_d["q_start_deg"][0]:.0f}^\circ, {_d["q_start_deg"][1]:.0f}^\circ)$
    with $l_1 = {_d["l1"]:g}$ m and $l_2 = {_d["l2"]:g}$ m.
    Sources: Wampler (1986), Nakamura and Hanafusa (1986), and the survey by Buss (2004).

    The SO-100 homework asks you to implement `ik_track` with `J @ J^T + damping * I`. So its `damping` is $\lambda^2$.
    Its default ${_repo["ex1_damping"]:g}$ means $\lambda = {_repo["ex1_lambda"]:.3f}$ m/rad on the position rows.
    Its step factor `pos_gain * dt` is ${_repo["ex1_alpha"]:g}$, the $\alpha$ of this section.
    `ik_track` also clips each joint speed at ${_repo["ex1_qdot_clip"]:g}$ rad/s.
    So one step turns a joint by at most ${_repo["ex1_step_clip"]:g}$ rad.
    It stacks the rotation rows under the position rows and sets their error to zero.
    The reach check of the VLA tutorial adds `damping**2 * I`, so there `damping` is $\lambda = {_repo["vla_lambda"]:g}$ m/rad.
    That solver takes full steps. It clips each joint step at ${_repo["vla_step_clip"]:g}$ rad and each joint at its limits.

    A fixed $\lambda$ damps the last small steps as much as the first big ones.
    One Levenberg-Marquardt rule ties the damping to the error instead: $\lambda^2 = \mu\,|e|^2$.
    Then the cap $|e|/(2\lambda) = 1/(2\sqrt{{\mu}})$ is the same at every step.
    Near a reachable target $\lambda \to 0$, and the last steps are Newton steps.
    Sugihara (2011) uses this rule and adds a small bias. The retargeting of human fingertips to gripper pads uses it with $\mu = {_repo["lm_mu"]:g}$.
    There the target is out of reach. The gripper is longer than the hand, so pads and wrist cannot both be right.
    Then $|e|$ ends at a gap $d > 0$, and $\lambda$ ends at $\sqrt{{\mu}}\,d$. The last derivation shows when that is too small.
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
                "n": {"value": 60, "min_value": 1, "max_value": 250, "step": 1, "digits": 0, "color": MODEL},
            },
            notes={
                "damp": r"damping in m/rad: $|\Delta q| \le |e|/(2\lambda)$",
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
    _dragging = dict(_v) != dict(_v0)  # outside a drag the two are equal: then no dashed gray copy
    _d = arm_defaults()
    _l1, _l2, _alpha = _d["l1"], _d["l2"], _d["alpha"]
    _smin = _d["gain_plot_sigma_min"]
    _start = (math.radians(_d["q_start_deg"][0]), math.radians(_d["q_start_deg"][1]))
    _target = (_v["tx"], _v["ty"])
    _run = ik_dls(_target, _start, _l1, _l2, _v["lam"], _alpha, int(_v["n"]))
    _run0 = ik_dls((_v0["tx"], _v0["ty"]), _start, _l1, _l2, _v0["lam"], _alpha, int(_v0["n"])) if _dragging else None
    _q_end = _run["q"][-1]
    _s = singular_values(jacobian(_q_end, _l1, _l2))
    _mu = repository_dls_settings()["lm_mu"]
    _lm = ik_dls(_target, _start, _l1, _l2, 0.0, _alpha, int(_v["n"]), mu=_mu)
    dls_live = {
        "lam": _v["lam"],
        "n": int(_v["n"]),
        "error": float(_run["error"][-1]),
        "closest": closest_distance(_target, _l1, _l2),
        "first": first_step_below(_run["error"], _d["tolerance"]),
        "tol_mm": 1000.0 * _d["tolerance"],
        "tail": run_tail(_run, _v["lam"], _alpha, _d["settle_deg"], _d["max_cycle"], _d["cycle_tol"]),
        "lam_crit": critical_damping(_target, _l1, _l2, _alpha),
        "cap": 1.0 / (2.0 * _v["lam"]),
        "ratio": float(_run["ratio"].max()),
        "s1": float(_s[0]),
        "s2": float(_s[1]),
        "straight": math.cos(float(_q_end[1])) > 0.0,
        "dls_gain": float(dls_gain(_s[1], _v["lam"])),
        "mu": _mu,
        "lm_first": first_step_below(_lm["error"], _d["tolerance"]),
        "lm_lam": float(_lm["lam"][-1]),
        # A floor keeps the cap of run_tail finite when the error, and so lambda, has reached exactly 0.
        "lm_tail": run_tail(_lm, max(float(_lm["lam"][-1]), 1e-12), _alpha, _d["settle_deg"], _d["max_cycle"], _d["cycle_tol"]),
    }
    _sigma = np.geomspace(_smin, 3.0, 300)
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
                Plot.line(arm, { x: "x", y: "y", stroke: "#246bce", strokeWidth: 5 }),
                Plot.line(previous, { x: "x", y: "y", stroke: "#246bce", strokeWidth: 3, strokeDasharray: "1,6",
                                      strokeLinecap: "round" }),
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
            "before": [{"x": float(x), "y": float(y)} for x, y in _run0["hand"]] if _dragging else [],
            "start": arm_rows(_start, _l1, _l2),
            "path": [{"x": float(x), "y": float(y)} for x, y in _run["hand"]],
            "previous": arm_rows(_run["q"][-2], _l1, _l2),
            "arm": arm_rows(_q_end, _l1, _l2),
            "target": {"x": float(_target[0]), "y": float(_target[1])},
        },
        width=400,
        height=400,
    )
    _marks = [{"s": max(float(s), _smin), "g": float(dls_gain(max(float(s), _smin), _v["lam"])), "name": name,
               "edge": bool(float(s) < _smin)} for s, name in zip(_s, ["σ₁", "σ₂"])]
    _gain_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            marginLeft: 56,
            x: { type: "log", domain: [smin, 3], ticks: [0.001, 0.01, 0.1, 1], tickFormat: "~g", grid: true,
                 label: "singular value σ (m/rad)" },
            y: { type: "log", domain: [0.001, 1000], ticks: [0.001, 0.01, 0.1, 1, 10, 100, 1000], tickFormat: "~g",
                 grid: true, label: "gain (rad/m)" },
            marks: [
                Plot.line(pinv, { x: "s", y: "g", stroke: "#444444", strokeWidth: 1.5 }),
                Plot.line(before, { x: "s", y: "g", stroke: "#888888", strokeWidth: 2, strokeDasharray: "4,4" }),
                Plot.ruleY([cap], { stroke: "#a23b78", strokeOpacity: 0.45 }),
                Plot.line(dls, { x: "s", y: "g", stroke: "#a23b78", strokeWidth: 2.5 }),
                Plot.dot(marks.filter((d) => !d.edge), { x: "s", y: "g", fill: "#246bce", r: 5 }),
                Plot.dot(marks.filter((d) => d.edge), { x: "s", y: "g", fill: "white", stroke: "#246bce", strokeWidth: 2, r: 5 }),
                Plot.text(marks, { x: "s", y: "g", text: "name", dy: 16, fill: "#246bce", fontSize: 13 }),
            ],
        })
        """,
        variables={
            "pinv": [{"s": float(s), "g": float(1.0 / s)} for s in _sigma],
            "dls": [{"s": float(s), "g": float(g)} for s, g in zip(_sigma, dls_gain(_sigma, _v["lam"]))],
            "before": [{"s": float(s), "g": float(g)} for s, g in zip(_sigma, dls_gain(_sigma, _v0["lam"]))] if _dragging else [],
            "cap": dls_live["cap"],
            "marks": _marks,
            "smin": _smin,
        },
        width=420,
        height=360,
    )
    if dls_live["closest"] == 0.0:
        _where = "The target lies inside the reach."
    else:
        _where = f"The target lies outside the reach: no pose brings the hand closer than {dls_live['closest']:.3f} m."
    if dls_live["first"] is None:
        _reached = f"The error never fell below {dls_live['tol_mm']:g} mm in this run."
    else:
        _reached = f"The error first fell below {dls_live['tol_mm']:g} mm at step {dls_live['first']}."
    if _marks[1]["edge"]:
        _edge = (rf"$\sigma_2$ lies below {_smin:g} m/rad, so its open dot sits at the left edge. "
                 rf"The dot shows the gain at $\sigma = {_smin:g}$ m/rad. The true gain of $\sigma_2$ is smaller.")
    else:
        _edge = ""
    _elbow = dls_live["tail"]["elbow_deg"]
    mo.vstack(
        [
            dls_formula,
            mo.hstack([_path_plot, _gain_plot], justify="start", align="center", gap=1),
            mo.md(
                rf"""
                After $N = {dls_live["n"]}$ {"step" if dls_live["n"] == 1 else "steps"} the hand is {dls_live["error"]:.3f} m from the target.
                {_where} {_reached}
                The last {len(_elbow)} elbow angles are {join_degrees(_elbow)}.
                Left: the start arm is dark gray, and the final arm is blue. The dotted blue arm is the pose one step earlier.
                Blue dots trace the hand at each step. The teal dot is the target, and purple circles bound the reach.
                While you drag, the dashed gray path shows the run at the start of the drag.
                Right: the gain along a direction with singular value $\sigma$, on log axes.
                Dark gray: the pseudoinverse, $1/\sigma$. Magenta: DLS, $\sigma/(\sigma^2 + \lambda^2)$, under its cap $1/(2\lambda)$.
                The blue dots mark $\sigma_1$ and $\sigma_2$ of the final pose. {_edge}
                """
            ),
        ],
        gap=0.6,
    )
    return (dls_live,)


@app.cell(hide_code=True)
def _(dls_live, mo):
    _d, _t = arm_defaults(), dls_live["tail"]
    _cap = rf"One step may turn them by up to $\alpha |e|/(2\lambda) = {{{tex_number(_t['cap_deg'])}}}^\circ$."
    if _t["state"] == "settled":
        _status = rf"The arm has settled: its last step turned the joints by less than ${_d['settle_deg']:g}^\circ$."
    elif _t["state"] == "cycle":
        _p = _t["cycle"]
        _status = f"The arm swings between {_p} poses" if _p == 2 else f"The arm runs through a cycle of {_p} poses"
        _status += (f": each pose returns {_p} steps later. "
                    f"Its last two steps turned the joints by {join_degrees(_t['last_deg'])}. {_cap}")
    elif _t["state"] == "swing":
        _status = (f"The arm swings back and forth: its last two steps turned the joints by "
                   f"{join_degrees(_t['last_deg'])} in opposite directions. {_cap} "
                   f"No cycle of up to {_d['max_cycle']} poses repeats at the end of the run.")
    else:
        _status = rf"The arm still moves: its last step turned the joints by ${{{tex_number(_t['last_deg'][-1])}}}^\circ$."
    if _t["state"] in ("cycle", "swing") and _t["flips"] >= 2:
        _status += f" The elbow flipped sides in each of the last {_t['flips']} steps."
    if dls_live["s2"] < _d["sigma_zero"]:
        _shape = "straight" if dls_live["straight"] else "folded"
        _sigma = (rf"At the final pose the arm is {_shape}, and $\sigma_2$ is below ${tex_number(_d['sigma_zero'], 1)}$ m/rad. "
                  rf"There $1/\sigma_2$ exceeds ${tex_number(1.0 / _d['sigma_zero'], 1)}$ rad/m, and it grows without bound as $\sigma_2 \to 0$. "
                  r"DLS multiplies that direction by almost 0.")
    else:
        _sigma = (rf"At the final pose $\sigma_2 = {tex_number(dls_live['s2'])}$ m/rad. "
                  rf"The pseudoinverse multiplies that direction by $1/\sigma_2 = {tex_number(1.0 / dls_live['s2'])}$ rad/m, "
                  rf"and DLS by ${tex_number(dls_live['dls_gain'])}$ rad/m.")
    if dls_live["lam_crit"] is None:
        _crit = ""
    else:
        _crit = rf"For this target the straight pose is stable only for $\lambda > {dls_live['lam_crit']:.3f}$ m/rad."
        if dls_live["lam"] > dls_live["lam_crit"]:
            _crit += r" Your $\lambda$ lies above that value, so a small swing near that pose dies out."
        else:
            _crit += r" Your $\lambda$ lies below that value, so the arm cannot settle on the straight pose."
    _rule = rf"The damping $\lambda = \sqrt{{\mu}}\,|e|$ with $\mu = {dls_live['mu']:g}$"
    _lt = dls_live["lm_tail"]
    if dls_live["closest"] == 0.0:
        _lm = f"{_rule} shrinks with the error. "
        if dls_live["lm_first"] is None:
            _lm += f"In {dls_live['n']} steps it does not get the error below {dls_live['tol_mm']:g} mm."
        else:
            _lm += f"It gets the error below {dls_live['tol_mm']:g} mm at step {dls_live['lm_first']}. "
            _lm += (r"Your fixed $\lambda$ does not get there in this run." if dls_live["first"] is None
                    else rf"Your fixed $\lambda$ needs {dls_live['first']} steps.")
    else:
        _floor = math.sqrt(dls_live["mu"]) * dls_live["closest"]
        _lm = rf"{_rule} cannot fall below $\sqrt{{\mu}}\,d = {_floor:.3f}$ m/rad here. "
        if _lt["state"] == "settled":
            _lm += rf"Its run has settled, with $\lambda = {dls_live['lm_lam']:.3f}$ m/rad at the last step."
        elif dls_live["lam_crit"] is not None and _floor <= dls_live["lam_crit"]:
            _lm += (r"That lies below $\lambda^*$, so its run cannot settle on the straight pose either. "
                    rf"Its last step turned the joints by ${{{tex_number(_lt['last_deg'][-1])}}}^\circ$.")
        else:
            _lm += rf"Its run still moves: its last step turned the joints by ${{{tex_number(_lt['last_deg'][-1])}}}^\circ$."
    mo.md(rf"""
    **Analogy.** Picture two springs. One pulls the hand toward the target with unit stiffness.
    The other holds back each joint with stiffness $\lambda^2$. The step stops where the two forces balance.
    Easy hand moves pass, but moves that need huge joint swings stay small.

    **Do.** Predict first, then drag to check:

    1. Move the target outside the purple circle, for example to $(2.00, 1.20)$. Where does the hand stop?
    2. Keep that target and drag $\lambda$ down to 0.10. Does the arm settle?
    3. Bring the target back inside and raise $\lambda$ to 1. Does the hand need more steps or fewer?
       If the error stays above {dls_live["tol_mm"]:g} mm, raise $N$.
    4. Set the target to $(1.70, 0.30)$, a little outside the reach. Does the damping $\sqrt{{\mu}}\,|e|$ let the arm settle?

    **Observe.** With $\lambda = {dls_live["lam"]:.2f}$ m/rad, no gain exceeds $1/(2\lambda) = {dls_live["cap"]:.2f}$ rad/m.
    The step closest to its cap $\alpha |e|/(2\lambda)$ used {100 * dls_live["ratio"]:.0f} % of it.
    {_status}
    {_sigma}
    {_crit}
    {_lm}
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_dls = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_dls])
    return (check_dls,)


@app.cell(hide_code=True)
def _(check_dls, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_dls.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    _d, _repo = arm_defaults(), repository_dls_settings()
    _edge = lm_swing_limit(_d["l1"], _d["l2"], _d["alpha"], _repo["lm_mu"])
    mo.accordion(
        {
            "Derivation: forward kinematics and the reach": mo.md(r"""
            Why walk along arrows? Each link is an arrow of fixed length (T1), and the arrows chain from base to hand.
            Start at the base. Walk $l_1$ along the angle $q_1$ to the elbow: $(l_1 c_1,\ l_1 s_1)$.
            The forearm turns with the upper arm, so its angle is $q_1 + q_2$. Walk $l_2$ along it:

            $$p = (l_1 c_1 + l_2 c_{12},\ l_1 s_1 + l_2 s_{12}).$$

            The chain of homogeneous transforms $R(q_1)\,T(l_1)\,R(q_2)\,T(l_2)$ gives the same point.
            The test `test_hand_position_matches_chained_transforms` checks this.
            Why square the coordinates? The reach $|p|$ drops the direction, and the direction is what $q_1$ sets.
            Now square both coordinates and add:

            $$|p|^2 = l_1^2 + l_2^2 + 2 l_1 l_2 (c_1 c_{12} + s_1 s_{12}) = l_1^2 + l_2^2 + 2 l_1 l_2 \cos q_2.$$

            The bracket is $\cos(q_1 + q_2 - q_1) = \cos q_2$, so $q_1$ drops out.
            The test `test_reach_follows_the_law_of_cosines` checks this on a grid.
            As $\cos q_2$ runs from $-1$ to $1$, $|p|$ runs from $|l_1 - l_2|$ to $l_1 + l_2$.
            The shoulder turns this reach to every direction, so the hand covers the ring $|l_1 - l_2| \le |p| \le l_1 + l_2$.
            For a target at the distance $r > l_1 + l_2$ from the base, the smallest gap is $r - (l_1 + l_2)$.
            For a target in the hole, $r < |l_1 - l_2|$, it is $|l_1 - l_2| - r$.
            The test `test_closest_distance_matches_a_grid_search` compares this gap with a search over both joint angles.

            Why look for a second shape? The hand point fixes the triangle base, elbow, hand, and that triangle has a mirror image.
            The second arm shape mirrors the elbow across the line from the base to the hand.
            In the frame of the upper arm the hand sits at $(l_1 + l_2 c_2,\ l_2 s_2)$.
            Its angle there is $\beta = \operatorname{atan2}(l_2 s_2,\ l_1 + l_2 c_2)$.
            The mirror keeps that line and flips the elbow: $q_2' = -q_2$ and $q_1' = q_1 + 2\beta$.
            This is the pair of elbow-up and elbow-down solutions at the start of chapter 6 of *Modern Robotics*.
            At $q_2 = 0^\circ$, and at $q_2 = 180^\circ$ with $l_1 \ne l_2$, the elbow lies on that line, and the two shapes merge.
            For $l_1 = l_2$ at $q_2 = 180^\circ$ the hand sits on the base, and every $q_1$ reaches it.
            The test `test_mirror_pose_is_the_second_analytic_solution` checks both shapes against the closed-form solutions.
            """),
            "Derivation: the Jacobian and the manipulability": mo.md(r"""
            Why differentiate? Column $i$ of $J$ is the derivative of $p$ by $q_i$ (T3).
            Differentiate $p$ by $q_1$ and by $q_2$:

            $$J = \begin{bmatrix} -l_1 s_1 - l_2 s_{12} & -l_2 s_{12} \\ l_1 c_1 + l_2 c_{12} & l_2 c_{12} \end{bmatrix}.$$

            The test `test_jacobian_matches_central_differences` compares $J$ with central differences.
            Why the determinant? A square $J$ has an inverse exactly when $\det J \neq 0$, so it marks the singular poses.
            Expand the determinant:

            $$\det J = -(l_1 s_1 + l_2 s_{12})\, l_2 c_{12} + l_2 s_{12}\,(l_1 c_1 + l_2 c_{12}) = l_1 l_2 (s_{12} c_1 - s_1 c_{12}) = l_1 l_2 \sin q_2.$$

            For a square $J$, $\det(J J^\top) = (\det J)^2$. So $w = |\det J| = l_1 l_2 |\sin q_2|$.
            Why the SVD? It splits $J$ into a turn, a stretch and a turn, and the stretch gives the ellipse (T5).
            Write $J = U \Sigma V^\top$. The orthogonal matrix $V^\top$, a rotation or a reflection, keeps the unit circle.
            Then $\Sigma$ stretches it to an ellipse, and the orthogonal matrix $U$ turns or flips that ellipse.
            If $q_2 < 0$, then $\det J < 0$, so one of $U$ and $V$ is a reflection.
            The half-axes are $\sigma_1$ and $\sigma_2$, so the area is $\pi \sigma_1 \sigma_2 = \pi w$.
            The tests `test_manipulability_matches_the_closed_form` and `test_ellipse_area_is_pi_times_w` check both claims.

            Why compare the columns? Two parallel columns push the hand along one line only.
            Column 1 of $J$ is $(-p_y,\ p_x)$: the hand position turned by $90^\circ$.
            Column 2 is the forearm turned by $90^\circ$.
            So the columns meet at the angle $\theta$ between $p$ and the forearm, with $\cos\theta = (l_1 c_2 + l_2)/|p|$.
            For $l_1 \ne l_2$ this angle is $0^\circ$ or $180^\circ$ at $q_2 = 0^\circ$ and at $q_2 = 180^\circ$: the columns line up.
            For $l_1 = l_2$ the angle is $|q_2|/2$, near $90^\circ$ when the arm folds.
            There $\det J \to 0$ because the first column shrinks to zero, not because the columns line up.
            The test `test_column_angle_is_the_angle_at_the_hand` checks $\theta$ and the case $l_1 = l_2$.
            """),
            "Derivation: a straight line toward the stretched arm": mo.md(r"""
            Why a straight line? An industrial arm gets requests such as a straight tool move (section 2).
            The hand moves straight away from the base at the speed $v$. So $r = |p|$ grows with $\dot r = v$.
            Differentiate $r^2 = l_1^2 + l_2^2 + 2 l_1 l_2 \cos q_2$ in time: $r\,v = -l_1 l_2 \sin q_2\,\dot q_2$. So

            $$\dot q_2 = -\frac{r\,v}{l_1 l_2 \sin q_2}.$$

            The second row of $J^{-1} \dot p$ gives the same value.
            Near the stretched arm $q_2$ is small, and $L - r \approx l_1 l_2\, q_2^2 / (2L)$ with $L = l_1 + l_2$. Then

            $$|\dot q_2| \approx v\,\sqrt{\frac{L}{2 l_1 l_2\,(L - r)}},$$

            $$|\ddot q_2| \approx \frac{v^2}{2}\,\sqrt{\frac{L}{2 l_1 l_2}}\,(L - r)^{-3/2}.$$

            Each halving of the gap $L - r$ multiplies the elbow speed by $\sqrt 2$ and its acceleration by $2\sqrt 2$.
            A speed factor $s$ on the whole path multiplies $\dot q$ by $s$ and $\ddot q$ by $s^2$.
            So a line that ends close enough to the stretched pose breaks every joint acceleration limit, at every speed.
            A planner of straight lines must check the joint limits along the line, and it can refuse the request.
            A DLS tracker caps the joint step instead. Near the singular pose its hand then falls behind the request.
            The test `test_straight_out_rates_match_differences_and_the_power_laws` checks both rates, both power laws and the factor $s^2$.
            """),
            "Derivation: the damped least-squares step": mo.md(r"""
            Why set the gradient to zero? The cost is a quadratic with the positive definite matrix $J^\top J + \lambda^2 I$ (T4).
            DLS minimizes $f(\Delta q) = |J \Delta q - e|^2 + \lambda^2 |\Delta q|^2$.
            Set the gradient to zero: $2 J^\top (J \Delta q - e) + 2 \lambda^2 \Delta q = 0$.
            So $(J^\top J + \lambda^2 I)\,\Delta q = J^\top e$.
            The identity $J^\top (J J^\top + \lambda^2 I) = (J^\top J + \lambda^2 I)\, J^\top$ moves the inverse to the right:

            $$\Delta q = (J^\top J + \lambda^2 I)^{-1} J^\top e = J^\top (J J^\top + \lambda^2 I)^{-1} e.$$

            The test `test_dls_is_the_regularized_least_squares_minimizer` solves the stacked system $[J;\ \lambda I]\,\Delta q \approx [e;\ 0]$.
            Why insert the SVD? It splits the step into separate directions, one for each singular value (T5).
            Insert $J = U \Sigma V^\top$:

            $$\Delta q = \sum_i \frac{\sigma_i}{\sigma_i^2 + \lambda^2}\, (u_i^\top e)\, v_i.$$

            The test `test_dls_matches_the_svd_gains` checks this form.
            Because $\sigma^2 + \lambda^2 \ge 2 \sigma \lambda$, each gain is at most $1/(2\lambda)$, and $|\Delta q| \le |e|/(2\lambda)$.
            The test `test_dls_step_never_exceeds_the_bound` checks the bound on random and rank-one matrices.
            The bound grows with the error. So a small $\lambda$ far from the target still allows big steps.
            With $\lambda = 0$ and an invertible $J$, the step is the Newton step $J^{-1} e$.
            At $\sigma = 0$ exactly, the Moore-Penrose pseudoinverse sets the gain to 0.
            Close to it, the gain $1/\sigma$ is huge. This jump makes the pseudoinverse unstable near a singular pose.
            Buss (2004) names the trade-off: $\lambda$ must keep the steps calm, but a large $\lambda$ slows convergence.
            The tests `test_ik_reaches_an_analytic_solution` and `test_ik_outside_the_reach_stops_at_the_closest_point` run the full loop.
            """),
            "Derivation: when the straight arm starts to swing": mo.md(r"""
            Why look at the straight arm? A target out of reach pulls the arm straight (first derivation).
            Take a target out of reach, at the distance $d$ beyond $L = l_1 + l_2$.
            The arm ends straight and points at the target. There $e$ lies along the arm, and $J^\top e = 0$.
            So the step is zero. Now bend the pose by a small $\delta$.
            The factor $(J^\top J + \lambda^2 I)^{-1}$ multiplies $J^\top e = 0$, so only the change of $J^\top e$ counts.
            One step then maps $\delta$ to $D\,\delta$:

            $$D = I - \alpha\,(g g^\top + \lambda^2 I)^{-1} (g g^\top + d K),\qquad g = \begin{bmatrix} L \\ l_2 \end{bmatrix},\quad K = \begin{bmatrix} L & l_2 \\ l_2 & l_2 \end{bmatrix}.$$

            Here $g g^\top$ is $J^\top J$ of the straight arm, and $-d K$ is the curvature of $p$ along $e$.
            Both matrices in brackets are positive definite, so the eigenvalues of $D$ are real and below 1.
            An eigenvalue below $-1$ flips the elbow to the other side at each step, and the bend grows.
            The eigenvalue reaches $-1$ where $\det(2 \lambda^2 I + B) = 0$:

            $$B = (2 - \alpha)\, g g^\top - \alpha d K,\qquad 4 \lambda^4 + 2 \lambda^2 \operatorname{tr} B + \det B = 0.$$

            The positive root gives the critical damping $\lambda^*$. Above $\lambda^*$ the straight pose is stable.
            The test `test_straight_pose_swings_below_the_critical_damping` compares $D$ with central differences of one step.
            It also runs the loop at $0.8\,\lambda^*$ and at $1.2\,\lambda^*$.

            The matrix $D$ tells only when the straight pose fails. It does not tell what the run does after that.
            Slightly below $\lambda^*$, the run swings between two poses, and the elbow flips sides at each step.
            Further below, the period doubles: the run cycles through four poses instead of two.
            Far below $\lambda^*$, most values of $\lambda$ give an irregular motion.
            In this range, two runs from almost the same start drift apart.
            The test `test_swing_doubles_then_turns_irregular` checks the three cases at the target $(2.0, 1.2)$.
            """ + rf"""
            Why let the damping follow the error? A fixed $\lambda$ damps the last small steps as much as the first big ones.
            Now let the damping follow the error: $\lambda^2 = \mu\,|e|^2$.
            At the straight pose $|e| = d$, and a small bend changes $|e|$ only by a term in $\delta^2$.
            So one step has the same matrix $D$, with $\lambda = \sqrt{{\mu}}\,d$.
            The straight pose is stable exactly when $\sqrt{{\mu}}\,d > \lambda^*(d)$.
            For a small $d$ the root of the quadratic gives $\lambda^{{*2}} \propto d$, so $\lambda^*$ shrinks like $\sqrt d$.
            But $\sqrt{{\mu}}\,d$ shrinks like $d$. So targets a little beyond the reach always make the arm swing.
            For this arm with $\alpha = {_d["alpha"]:g}$ and $\mu = {_repo["lm_mu"]:g}$, this holds for $d < {_edge:.4f}$ m.
            A floor removes the swing: $\lambda^2 = \lambda_0^2 + \mu\,|e|^2$ with $\lambda_0 \ge \sqrt{{\mu}}\,{_edge:.4f}$ m.
            Sugihara (2011) adds such a floor. A clip of the joint step only bounds the size of the swing.
            The test `test_error_scaled_damping_swings_close_beyond_the_reach` checks $D$, the swing limit and runs on both sides of it.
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
            How far do the joints turn with the pseudoinverse? How far with DLS at $\lambda = {_t["lam"]:g}$ m/rad?
            Which of the two steps would you send to the motors, and what does DLS give up?
            Answer aloud before you open the answer.
            """),
            mo.accordion(
                {
                    "Answer": mo.md(rf"""
                    The pseudoinverse divides by $\sigma_2$: $|\Delta q| = {_t["pinv"]:.2f}$ rad, about ${_t["pinv_deg"]:.0f}^\circ$.
                    DLS multiplies by $\sigma_2 / (\sigma_2^2 + \lambda^2)$ instead: $|\Delta q| = {_t["damped"]:.4f}$ rad,
                    about ${_t["damped_deg"]:.2f}^\circ$. The hand then moves only {_t["hand_mm"]:.2f} mm in that direction.
                    Send the DLS step. For now it gives up {_t["given_up_pct"]:.0f} % of the {_t["e_cm"]:g} cm.
                    In return it avoids a ${_t["pinv_deg"]:.0f}^\circ$ joint jump.
                    The linear model $J \Delta q$ holds only for small steps, so such a jump would miss the target anyway.
                    """)
                }
            ),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread section 3 and the derivation of the damped least-squares step.
            Then read the parts on the pseudoinverse and on damped least squares in Buss (2004).
            *Modern Robotics*, chapter 6, covers numerical inverse kinematics.
            For a target that the robot cannot reach, read Task 4 of [`integrations/video_to_data/README.md`](../../integrations/video_to_data/README.md).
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
