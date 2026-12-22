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
def gravity():
    """Standard gravity (m/s^2)."""
    return 9.81


@app.function
def frame_from_two_vectors(a1, a2):
    """One Gram-Schmidt step: q1 = a1/|a1|, v = a2 - (q1.a2) q1, q2 = v/|v|, q3 = q1 x q2.

    Returns (R with the columns q1 q2 q3, r12 = q1.a2, r22 = |v|).
    """
    a1, a2 = np.asarray(a1, dtype=float), np.asarray(a2, dtype=float)
    q1 = a1 / np.linalg.norm(a1)
    r12 = float(q1 @ a2)
    v = a2 - r12 * q1
    r22 = float(np.linalg.norm(v))
    q2 = v / r22
    return np.column_stack([q1, q2, np.cross(q1, q2)]), r12, r22


@app.function
def camera_gravity(theta_deg):
    """The optical axis a1 = (1, 0, 0) and the gravity reading a2 at the angle theta from it, in the x-y plane."""
    t = math.radians(theta_deg)
    return np.array([1.0, 0.0, 0.0]), gravity() * np.array([math.cos(t), math.sin(t), 0.0])


@app.function
def heading_wobble(theta_deg, sigma, n, seed=0):
    """Angles (rad) of q2 about the optical axis for n noisy gravity readings (noise sigma per axis), seeded.

    Also returns the tips of v in the plane normal to q1: (component along the true q2, component along q3).
    """
    a1, a2 = camera_gravity(theta_deg)
    rng = np.random.default_rng(seed)
    noisy = a2 + sigma * rng.normal(size=(n, 3))
    v = noisy - np.outer(noisy @ a1, a1)          # a1 is a unit vector
    tips = np.column_stack([v[:, 1], v[:, 2]])
    return np.arctan2(tips[:, 1], tips[:, 0]), tips


@app.function
def skew(w):
    """The cross-product matrix [w]x with [w]x v = w x v."""
    return np.array([[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]])


@app.function
def rotation_about(axis, angle):
    """Rodrigues: the rotation by angle (rad) about a unit axis."""
    K = skew(axis)
    return np.eye(3) + math.sin(angle) * K + (1.0 - math.cos(angle)) * K @ K


@app.function
def gram_schmidt3(M):
    """Gram-Schmidt on the three columns of M, in the order 1, 2, 3. Returns Q (orthonormal columns)."""
    Q = np.zeros((3, 3))
    for k in range(3):
        v = M[:, k] - Q[:, :k] @ (Q[:, :k].T @ M[:, k])
        Q[:, k] = v / np.linalg.norm(v)
    return Q


@app.function
def nearest_rotation(M):
    """The orthogonal matrix closest to M in the Frobenius norm: U V^T from the SVD M = U S V^T (polar factor)."""
    U, _, Vt = np.linalg.svd(M)
    return U @ Vt


@app.function
def rotation_angle_deg(R):
    """The rotation angle (degrees) of a rotation matrix, from its trace."""
    return math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(R) - 1.0) / 2.0))))


@app.function
def gyro_axis(tilt_deg):
    """A unit spin axis tilted from the body z axis by tilt_deg, halfway between the x and y axes."""
    b = math.radians(tilt_deg)
    return np.array([math.sin(b) / math.sqrt(2.0), math.sin(b) / math.sqrt(2.0), math.cos(b)])


@app.function
def integrate_attitude(rate_dps, dt_ms, tilt_deg, T=5.0, every=10):
    """Integrate a constant body rate with the first-order update R <- R (I + [w]x dt) for T seconds.

    Three copies: no fix, Gram-Schmidt after every step, nearest rotation after every step.
    Returns a list of samples (every `every` steps) with the time, the stretch sigma_max - 1 of the raw matrix,
    and the attitude errors (degrees) of the two fixed copies against the exact rotation.
    """
    axis = gyro_axis(tilt_deg)
    w = math.radians(rate_dps) * axis
    dt = dt_ms / 1000.0
    n = int(round(T / dt))
    step = np.eye(3) + skew(w) * dt
    raw, gs, near = np.eye(3), np.eye(3), np.eye(3)
    out = [{"t": 0.0, "stretch": 0.0, "gs": 0.0, "near": 0.0}]
    for k in range(1, n + 1):
        raw, gs, near = raw @ step, gram_schmidt3(gs @ step), nearest_rotation(near @ step)
        if k % every == 0 or k == n:
            truth = rotation_about(axis, math.radians(rate_dps) * k * dt)
            out.append({"t": k * dt, "stretch": float(np.linalg.norm(raw, 2) - 1.0),
                        "gs": rotation_angle_deg(truth.T @ gs), "near": rotation_angle_deg(truth.T @ near)})
    return out


@app.function
def orthogonality_loss(Q):
    """|| I - Q^T Q ||_2: 0 for exactly orthonormal columns."""
    return float(np.linalg.norm(np.eye(Q.shape[1]) - Q.T @ Q, 2))


@app.function
def arm_regressor(swing_deg, n=120):
    """The gravity regressor Y (2n x 5) of a two-link arm that moves along a fixed test trajectory.

    tau = Y p with p = (m1 c1, m2 l1, m2 c2, b1, b2): two mass-times-length terms of link 1, one of link 2,
    and the torque-sensor biases b1, b2. Joint 1 swings by +-swing_deg; joint 2 swings by +-52 degrees.
    """
    t = np.linspace(0.0, 6.0, n)
    q1 = math.radians(swing_deg) * np.sin(1.3 * t)
    q12 = q1 + 0.5 + 0.9 * np.sin(2.1 * t + 0.4)
    g, zero, one = gravity(), np.zeros(n), np.ones(n)
    top = np.column_stack([g * np.cos(q1), g * np.cos(q1), g * np.cos(q12), one, zero])
    bottom = np.column_stack([zero, zero, g * np.cos(q12), zero, one])
    return np.vstack([top, bottom])


@app.function
def true_parameters():
    """p = (m1 c1, m2 l1, m2 c2, b1, b2) of the test arm: kg m, kg m, kg m, N m, N m."""
    return np.array([0.6, 0.6, 0.3, 0.4, -0.2])


@app.function
def gram_schmidt_drop(A, tol):
    """Gram-Schmidt (two passes per column) that skips a column whose remainder is below tol * |a_k|.

    Returns (Q of the kept columns, the ratios |v_k| / |a_k| of all columns, the kept column indices).
    """
    m, n = A.shape
    Q, ratios, kept = np.zeros((m, 0)), np.zeros(n), []
    for k in range(n):
        v = np.array(A[:, k], dtype=float)
        for _ in range(2):
            v = v - Q @ (Q.T @ v)
        ratios[k] = np.linalg.norm(v) / np.linalg.norm(A[:, k])
        if ratios[k] > tol:
            Q = np.column_stack([Q, v / np.linalg.norm(v)])
            kept.append(k)
    return Q, ratios, kept


@app.function
def identify(swing_deg, tol, sigma, seed=1):
    """Fit the kept parameters to noisy torques tau = Y p + noise by QR: R x = Q^T tau. Returns (kept, x, ratios)."""
    Y = arm_regressor(swing_deg)
    Q, ratios, kept = gram_schmidt_drop(Y, tol)
    tau = Y @ true_parameters() + sigma * np.random.default_rng(seed).normal(size=len(Y))
    R = Q.T @ Y[:, kept]                               # upper triangular: Y_kept = Q R
    x = np.linalg.solve(R, Q.T @ tau)
    return kept, x, ratios


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("What does one Gram-Schmidt step do?",
         "It removes from a₂ its part along q₁: v = a₂ − (q₁·a₂) q₁, then q₂ = v/|v|. The length r₂₂ = |v| = |a₂| sin θ."),
        ("Why does a small r₂₂ make the new direction q₂ unreliable?",
         "Noise of size σ in a₂ turns q₂ by about σ/r₂₂ radians. When a₂ almost lines up with a₁, r₂₂ is small and q₂ wobbles."),
        ("Why does the update R ← R(I + [ω]× Δt) need a fix?",
         "I + [ω]× Δt is not a rotation: it stretches the plane normal to ω by √(1 + (|ω|Δt)²) at each step. "
         "Without a fix, R scales every vector it rotates."),
        ("Gram-Schmidt or the nearest rotation: which fix keeps the attitude better?",
         "The nearest rotation U Vᵀ from the SVD. Gram-Schmidt keeps column 1 exact and pushes the correction into the others. "
         "That tilts R by about θ² per step unless ω lies along a body axis."),
        ("What does Gram-Schmidt do with a dependent vector?",
         "Its remainder v is zero, or below a tolerance. Skip it: the kept q still span the same space, and their count is the rank."),
        ("Why can a robot not identify every mass parameter of its arm?",
         "Some regressor columns are equal or nearly dependent. Only their combination moves the torque, so only the combination is identifiable. "
         "A poor test motion makes more columns nearly dependent."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Orthonormal: unit length, right angles",
         r"Orthonormal vectors have length 1 and stand at right angles: $q_i \cdot q_j$ is 1 for $i = j$ and 0 otherwise."),
        ("T2", "Dot with a unit vector",
         r"For a unit vector $q$, the dot product $q \cdot a$ is the signed length of the part of $a$ along $q$."),
        ("T3", "Rotation: orthonormal columns, det 1",
         "A rotation matrix is a square matrix with orthonormal columns and the determinant 1."),
        ("T4", "Pythagoras: squared lengths add",
         r"For perpendicular vectors $u$ and $v$, $\lVert u + v \rVert^2 = \lVert u \rVert^2 + \lVert v \rVert^2$."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("S", "Gram-Schmidt step: remove the q1 part", ["T1", "T2"]),
        ("W", "Small r22: the heading wobbles", ["S", "T4"]),
        ("F", "Nearest rotation beats Gram-Schmidt", ["S", "T3"]),
        ("D", "Tiny remainder: skip the column", ["S"]),
        ("G", "Frames, attitudes, parameters a robot trusts", ["W", "F", "D"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "R is a 3 x 3 rotation matrix. What is the product of its transpose with R?",
         "The identity matrix", ["The rotation by twice the angle", "The zero matrix", "R itself"],
         r"The columns of $R$ are orthonormal (T3). Entry $(i, j)$ of $R^\top R$ is the dot product of columns $i$ and $j$. "
         r"Twice the angle is $R R$, not $R^\top R$: the transpose turns back. "
         "If this was new, read [Rotations and transforms](../foundations/02_rotations_transforms.py), section 1."),
        ("footing", "What is the part of a = (3, 4) along the unit vector q = (1, 0)?",
         "(3, 0)", ["(0, 4)", "(5, 0)", "(3, 4)"],
         r"The part along $q$ is $(q \cdot a)\, q = 3\,(1, 0)$ (T2). "
         "The answer (0, 4) is the other part, the remainder perpendicular to q. The answer (5, 0) uses the full length. "
         "If this was new, read [The projection theorem](../math_for_robotics/01_projection_theorem.py), section 1."),
        ("footing", "A matrix has three columns, and the third is the sum of the first two. What is its rank?",
         "2", ["3", "1", "0"],
         "The third column adds no new direction, so two independent columns remain. "
         "The answer 3 counts columns, not directions. "
         "If this was new, read [Rank and null space](03_rank_null_space.py), section 1."),
        (1, "You halve θ from 30 to 15 degrees. How much larger does the heading wobble get?",
         "About 1.9 times", ["About 3.7 times", "About 1.4 times", "It stays the same"],
         r"The wobble is $\sigma / r_{22}$ with $r_{22} = \lVert a_2 \rVert \sin\theta$, and $\sin 30^\circ / \sin 15^\circ = 1.93$. "
         "About 3.7 times squares that factor. Halving the angle does not halve the sine exactly, so the factor is not 2."),
        (1, "θ = 90 degrees. Which accelerometer noise σ gives a heading wobble of about 1 degree?",
         "About 0.17 m/s²", ["About 0.017 m/s²", "About 9.8 m/s²"],
         r"At $90^\circ$, $r_{22} = 9.81$ m/s². One degree is $0.01745$ rad, so $\sigma = 9.81 \cdot 0.01745 = 0.17$ m/s². "
         r"The answer 0.017 forgets to multiply by $r_{22}$. The answer 9.8 sets $\sigma$ equal to $r_{22}$."),
        (2, "Tilt β = 0: the spin axis is the body z axis. How do the errors of the two fixes compare?",
         "They are the same", ["Gram-Schmidt is far worse", "The nearest rotation is far worse"],
         r"Along a body axis the stretch $S$ is diagonal, so Gram-Schmidt returns $Q = I$ and adds no tilt. "
         "Both fixes then keep only the integration error. Gram-Schmidt is far worse only for a tilted axis."),
        (2, "β = 45 degrees. You double the spin rate. By what factor does the Gram-Schmidt error grow?",
         "About 4", ["About 2", "About 8", "It stays the same"],
         r"The Gram-Schmidt tilt adds up to about $n\theta^2 \propto T \lVert\omega\rVert^2 \Delta t$, so doubling the rate gives about 4. "
         "The answer 2 treats the error as proportional to the rate."),
        (3, "Gram-Schmidt runs over the columns m1 c1, m2 l1, m2 c2, b1, b2. Which column does it skip at every swing?",
         "m2 l1", ["m1 c1", "m2 c2", "b2"],
         "Columns 1 and 2 multiply the same function, so they are equal at every sample. "
         "Gram-Schmidt keeps the first one it meets. The second then has a zero remainder, so it skips m2 l1, not m1 c1."),
        (3, "You halve the swing of joint 1 from 2 to 1 degree. What happens to the remainder of the b1 column?",
         "It falls to a quarter", ["It falls to half", "It stays the same", "It doubles"],
         r"For a small swing $A$, $\cos q_1 = 1 - q_1^2/2 + O(A^4)$. "
         r"The part of the bias column outside column 1 scales like $A^2$. The answer half assumes a linear law."),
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
def test_one_step_builds_a_rotation():
    for theta in (5.0, 30.0, 90.0, 150.0):
        R, r12, r22 = frame_from_two_vectors(*camera_gravity(theta))
        assert np.allclose(R.T @ R, np.eye(3), atol=1e-14) and abs(np.linalg.det(R) - 1.0) < 1e-14
        assert abs(r12 - gravity() * math.cos(math.radians(theta))) < 1e-12
        assert abs(r22 - gravity() * math.sin(math.radians(theta))) < 1e-12


@app.function
def test_heading_wobble_is_noise_over_r22():
    # 20,000 seeded samples: deterministic. The small-angle law sigma / r22 holds when sigma / r22 < 0.05.
    for theta, sigma in ((30.0, 0.05), (5.0, 0.02), (90.0, 0.2)):
        angles, _ = heading_wobble(theta, sigma, 20000)
        r22 = gravity() * math.sin(math.radians(theta))
        assert abs(np.std(angles) / (sigma / r22) - 1.0) < 0.03


@app.function
def test_raw_update_stretches_by_the_known_factor():
    # (I + [w]x dt) scales the plane normal to w by sqrt(1 + (|w| dt)^2) and leaves w alone.
    for rate, dt_ms in ((180.0, 10.0), (90.0, 20.0)):
        theta = math.radians(rate) * dt_ms / 1000.0
        n = int(round(5.0 / (dt_ms / 1000.0)))
        last = integrate_attitude(rate, dt_ms, 45.0)[-1]
        assert abs(last["stretch"] - ((1.0 + theta * theta) ** (n / 2) - 1.0)) < 1e-9


@app.function
def test_nearest_rotation_keeps_only_the_integration_error():
    # Each fixed step turns by atan(|w| dt) instead of |w| dt, so after n steps the error is n (theta - atan theta).
    for rate, dt_ms, tilt in ((180.0, 10.0, 45.0), (360.0, 5.0, 70.0)):
        theta = math.radians(rate) * dt_ms / 1000.0
        n = int(round(5.0 / (dt_ms / 1000.0)))
        last = integrate_attitude(rate, dt_ms, tilt)[-1]
        assert abs(last["near"] - math.degrees(n * (theta - math.atan(theta)))) < 1e-6


@app.function
def test_gram_schmidt_adds_an_axis_dependent_error():
    assert abs(integrate_attitude(180.0, 10.0, 0.0)[-1]["gs"] - integrate_attitude(180.0, 10.0, 0.0)[-1]["near"]) < 1e-9
    e = {(r, d): integrate_attitude(r, d, 45.0)[-1]["gs"] for r, d in ((90.0, 10.0), (180.0, 10.0), (180.0, 5.0))}
    assert e[(180.0, 10.0)] > 5.0 * integrate_attitude(180.0, 10.0, 45.0)[-1]["near"]
    assert 3.5 < e[(180.0, 10.0)] / e[(90.0, 10.0)] < 4.5             # about rate squared
    assert 1.8 < e[(180.0, 10.0)] / e[(180.0, 5.0)] < 2.2              # about dt


@app.function
def test_nearest_rotation_is_nearest():
    # Brute force: 2000 seeded rotations near M are all farther than the polar factor; so is the Gram-Schmidt result.
    rng = np.random.default_rng(6)
    M = rotation_about(gyro_axis(30.0), 0.7) + 0.05 * rng.normal(size=(3, 3))
    P = nearest_rotation(M)
    assert orthogonality_loss(P) < 1e-14 and abs(np.linalg.det(P) - 1.0) < 1e-12
    best = np.linalg.norm(M - P)
    for _ in range(2000):
        a = rng.normal(size=3)
        R = P @ rotation_about(a / np.linalg.norm(a), 0.2 * rng.random())
        assert np.linalg.norm(M - R) >= best - 1e-12
    assert np.linalg.norm(M - gram_schmidt3(M)) > best


@app.function
def test_drop_keeps_the_rank_and_the_span():
    Y = arm_regressor(40.0)
    Q, ratios, kept = gram_schmidt_drop(Y, 1e-8)
    assert kept == [0, 2, 3, 4] and len(kept) == np.linalg.matrix_rank(Y)
    assert orthogonality_loss(Q) < 1e-14
    assert np.allclose(Q @ (Q.T @ Y), Y, atol=1e-10)                  # every column, kept or not, lies in span(Q)


@app.function
def test_noise_free_fit_recovers_the_base_parameters():
    p = true_parameters()
    kept, x, _ = identify(40.0, 1e-8, 0.0)
    assert np.allclose(x, [p[0] + p[1], p[2], p[3], p[4]], atol=1e-10)
    kept, x, _ = identify(0.0, 1e-8, 0.0)                              # no swing: the bias b1 merges into column 1
    assert kept == [0, 2, 4] and abs(x[0] - (p[0] + p[1] + p[3] / gravity())) < 1e-10


@app.function
def test_bias_column_separates_like_swing_squared():
    # For a small swing, cos q1 = 1 - q1^2/2: the bias column leaves span(cos q1) by a term in q1^2.
    r1, r2 = (gram_schmidt_drop(arm_regressor(a), 0.0)[1][3] for a in (1.0, 2.0))
    assert abs(r2 / r1 - 4.0) < 0.05


@app.function
def test_quiz_answers():
    # The numbers of quiz_cards(). Only the wobble check draws random numbers, and it is seeded.
    R = rotation_about(gyro_axis(30.0), 0.7)
    assert np.allclose(R.T @ R, np.eye(3), atol=1e-14)                           # footing 1: the identity
    assert not np.allclose(R @ R, np.eye(3), atol=1e-3)
    a, q = np.array([3.0, 4.0]), np.array([1.0, 0.0])
    assert np.allclose((q @ a) * q, [3.0, 0.0]) and np.allclose(a - (q @ a) * q, [0.0, 4.0])   # footing 2
    M = np.column_stack([[1.0, 0.0, 2.0], [0.0, 1.0, 1.0], [1.0, 1.0, 3.0]])     # footing 3: col 3 = col 1 + col 2
    assert len(gram_schmidt_drop(M, 1e-10)[2]) == 2 and np.linalg.matrix_rank(M) == 2
    factor = math.sin(math.radians(30.0)) / math.sin(math.radians(15.0))        # section 1: 1 / sin theta
    assert abs(factor - 1.93) < 0.005 and abs(factor ** 2 - 3.73) < 0.005 and abs(math.sqrt(factor) - 1.39) < 0.005
    sigma = frame_from_two_vectors(*camera_gravity(90.0))[2] * math.radians(1.0)
    assert abs(sigma - 0.17) < 0.005
    # The wobble for that sigma from 20,000 seeded readings: the sample standard deviation has a relative standard
    # error of about 1 / sqrt(2 * 20,000) = 0.5 %; a 3 % tolerance fails a correct law with p < 1e-8.
    assert abs(math.degrees(float(np.std(heading_wobble(90.0, sigma, 20000)[0]))) - 1.0) < 0.03
    flat = integrate_attitude(180.0, 10.0, 0.0)[-1]                              # section 2: beta = 0
    assert abs(flat["gs"] - flat["near"]) < 1e-9
    ratio = integrate_attitude(180.0, 10.0, 45.0)[-1]["gs"] / integrate_attitude(90.0, 10.0, 45.0)[-1]["gs"]
    assert 3.5 < ratio < 4.5                                                     # double rate: about 4
    for swing in (0.0, 5.0, 40.0, 90.0):                                         # section 3: m2 l1 always skipped
        assert 1 not in gram_schmidt_drop(arm_regressor(swing), 1e-8)[2]
    r1, r2 = (gram_schmidt_drop(arm_regressor(s), 0.0)[1][3] for s in (1.0, 2.0))
    assert abs(r1 / r2 - 0.25) < 0.005                                          # half the swing: a quarter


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


@app.cell(hide_code=True)
def _():
    import marimo as mo
    from wigglystuff import ObservablePlot, TangleLatex

    # Role palette of interactive_math/curriculum.json: one color for each role, in every notebook.
    STATE = {"light": "#246bce", "dark": "#75a7ff"}
    UNCERTAINTY = {"light": "#b45b1b", "dark": "#ffad66"}
    DATA = {"light": "#147a68", "dark": "#5ed5bd"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    return DATA, MODEL, ObservablePlot, STATE, TangleLatex, UNCERTAINTY, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Gram-Schmidt and QR: orthonormal vectors in floating point

    Orthonormal vectors make many problems easy: coordinates become dot products, and $Q^\top Q = I$ replaces an inverse.
    Gram-Schmidt builds them from any independent vectors, one at a time. Stacked, they give $A = Q R$.
    This notebook asks three robot questions. When does a frame built from two sensor vectors become unreliable?
    How should a robot keep its gyro-integrated attitude a rotation? Which mass parameters of an arm can a robot identify?

    | Where this idea lives in the repository | File |
    |---|---|
    | Independence, rank and the numerical tolerance | [`03_rank_null_space.py`](03_rank_null_space.py) |
    | Rotation matrices and frames | [`02_rotations_transforms.py`](../foundations/02_rotations_transforms.py) |
    | Least squares and the normal equations | [`07_least_squares.py`](../foundations/07_least_squares.py) |
    | Projection onto a subspace, Gram-Schmidt on functions | [`01_projection_theorem.py`](../math_for_robotics/01_projection_theorem.py) |
    | Classical against modified Gram-Schmidt in floating point, least squares by QR | [`04_qr_least_squares.py`](../math_for_robotics/04_qr_least_squares.py) |
    | QR of $A^\top$ gives the minimum-norm solution | [`05_minimum_norm_mpc.py`](05_minimum_norm_mpc.py) |

    | Source | Formulas in this notebook |
    |---|---|
    | ROB 101 textbook (Grizzle 2021), sections 9.5 to 9.8 and 9.11 | dot product, orthonormal vectors, the Gram-Schmidt step, $A = QR$ |
    | Bar-Itzhack (1975), *IEEE Transactions on Aerospace and Electronic Systems* 11(1), 30 to 37 | the orthogonalization of an attitude matrix |
    | Higham (1986), *SIAM Journal on Scientific and Statistical Computing* 7(4), 1160 to 1174 | the nearest orthogonal matrix is the polar factor $U V^\top$ |
    | ROB 101 Julia homework 6 | Gram-Schmidt that skips dependent vectors |
    | Gautier and Khalil (1990), *IEEE Transactions on Robotics and Automation* 6(3), 368 to 373 | identifiable base parameters of a robot arm |

    The ROB 101 material is GPL-3.0 code and CC BY-NC 4.0 text. This notebook copies none of it: the examples and the code are our own.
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
    ## 1. One Gram-Schmidt step: a camera frame from gravity

    A robot camera knows its optical axis $a_1$. Its accelerometer measures gravity $a_2$.
    The robot wants a level frame: three orthonormal axes (T1). But $a_1$ and $a_2$ need not meet at a right angle.
    How do we get a right angle out of them? Keep $q_1 = a_1 / \lVert a_1 \rVert$.
    The dot product $q_1 \cdot a_2$ is the length of the part of $a_2$ along $q_1$ (T2). Remove that part:
    $v = a_2 - (q_1 \cdot a_2)\, q_1$. Then $q_2 = v / \lVert v \rVert$ and $q_3 = q_1 \times q_2$.
    Pythagoras (T4) gives the length of the remainder: $r_{22} = \lVert v \rVert = \lVert a_2 \rVert \sin\theta$, with $\theta$ the angle between the two vectors.
    Accelerometer noise $\sigma$ moves the tip of $v$. When $r_{22}$ is small, that turns $q_2$ by a large angle.
    Source: ROB 101 textbook, sections 9.5 and 9.7.

    Drag the colored numbers sideways. Click a number to type a value.
    """)
    return


@app.cell(hide_code=True)
def _(STATE, TangleLatex, UNCERTAINTY, mo):
    step = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"r_{22} &= \lVert a_2 \rVert \sin\theta,\quad \theta = \note{th}{\tangle{theta}}^\circ \\"
                r"\sigma &= \note{sg}{\tangle{sigma}}\ \text{m/s}^2"
                r"\end{aligned}"
            ),
            parameters={
                "theta": {"value": 30, "min_value": 1, "max_value": 90, "step": 1, "digits": 0, "color": STATE},
                "sigma": {"value": 0.2, "min_value": 0.01, "max_value": 1.0, "step": 0.01, "digits": 2, "color": UNCERTAINTY},
            },
            notes={
                "th": "angle from optical axis to gravity",
                "sg": "accelerometer noise per axis",
            },
            theme="light",
        )
    )
    return (step,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, step):
    _v, _v0 = step.values, step.committed_values
    _theta, _sigma = float(_v["theta"]), float(_v["sigma"])
    _g = gravity()
    _t = math.radians(_theta)
    _R, _r12, _r22 = frame_from_two_vectors(*camera_gravity(_theta))
    _t0 = math.radians(float(_v0["theta"]))
    _side = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: [-1, 11], label: "along the optical axis q1 (m/s²)" },
            y: { domain: [-1, 11], grid: true, label: "across (m/s²)" },
            marks: [
                Plot.arrow(before, { x1: 0, y1: 0, x2: "x", y2: "y", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.arrow([{x: 10.5, y: 0}], { x1: 0, y1: 0, x2: "x", y2: "y", stroke: "#444444", strokeWidth: 1.5 }),
                Plot.arrow(a2, { x1: 0, y1: 0, x2: "x", y2: "y", stroke: "#147a68", strokeWidth: 2.5 }),
                Plot.link(proj, { x1: "x1", y1: "y1", x2: "x2", y2: "y2", stroke: "#888888", strokeDasharray: "2,3" }),
                Plot.arrow(resid, { x1: "x1", y1: "y1", x2: "x2", y2: "y2", stroke: "#246bce", strokeWidth: 3 }),
                Plot.text(labels, { x: "x", y: "y", text: "t", fontSize: 13, fill: "#111111", dx: -6, dy: -10, textAnchor: "end" }),
            ],
        })
        """,
        variables={
            "a2": [{"x": _g * math.cos(_t), "y": _g * math.sin(_t)}],
            "before": [{"x": _g * math.cos(_t0), "y": _g * math.sin(_t0)}],
            "proj": [{"x1": _g * math.cos(_t), "y1": _g * math.sin(_t), "x2": _r12, "y2": 0.0}],
            "resid": [{"x1": _r12, "y1": 0.0, "x2": _r12, "y2": _r22}],
            "labels": [{"x": _g * math.cos(_t), "y": _g * math.sin(_t), "t": "a2 (gravity)"}, {"x": _r12, "y": _r22 / 2, "t": "v, length r22"},
                       {"x": 9.0, "y": 0.5, "t": "q1"}],
        },
        width=330,
        height=330,
    )
    _angles, _tips = heading_wobble(_theta, _sigma, 300)
    _span = 1.15 * max(_r22 + 3 * _sigma, 3 * _sigma)
    _rays = [{"x1": 0.0, "y1": 0.0, "x2": float(_x), "y2": float(_y)} for _x, _y in _tips[:40]]
    _front = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: [-L, L], label: "along the true q2 (m/s²)" },
            y: { domain: [-L, L], grid: true, label: "along q3 (m/s²)" },
            marks: [
                Plot.link(rays, { x1: "x1", y1: "y1", x2: "x2", y2: "y2", stroke: "#246bce", strokeOpacity: 0.25 }),
                Plot.dot(tips, { x: "x", y: "y", r: 1.5, fill: "#b45b1b" }),
                Plot.dot([{x: 0, y: 0}], { x: "x", y: "y", r: 4, fill: "#444444" }),
                Plot.dot([{x: r22, y: 0}], { x: "x", y: "y", r: 5, stroke: "#222222", fill: "none", strokeWidth: 2 }),
            ],
        })
        """,
        variables={"tips": [{"x": float(_x), "y": float(_y)} for _x, _y in _tips], "rays": _rays, "L": _span, "r22": _r22},
        width=330,
        height=330,
    )
    _law = math.degrees(_sigma / _r22)
    _seen = math.degrees(float(np.std(_angles)))
    mo.vstack(
        [
            step,
            mo.hstack([_side, _front], justify="start", gap=1),
            mo.md(
                rf"""
                Left: the plane of $q_1$ and $a_2$. Green: gravity $a_2$. Blue: the remainder $v$ that Gram-Schmidt keeps.
                While you drag, a dashed gray arrow marks $a_2$ from before the drag.
                Right: the plane normal to the optical axis. Orange dots: the tip of $v$ for 300 noisy readings. Blue rays: the directions $q_2$ they give.
                Black circle: the noise-free tip at $r_{{22}} = {_r22:.2f}$ m/s².
                The heading of $q_2$ wobbles by {_seen:.2f}° (standard deviation of 300 samples). The law $\sigma / r_{{22}}$ predicts {_law:.2f}°.
                """
            ),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo, step):
    _theta, _sigma = float(step.values["theta"]), float(step.values["sigma"])
    _r22 = gravity() * math.sin(math.radians(_theta))
    mo.md(rf"""
    **Analogy.** You find "left" on a photo from the direction of gravity. If the camera looks almost straight down, gravity points into the photo. A tiny tilt then swings "left" around.

    **Do.** Predict first, then drag to check:

    1. Halve $\theta$ from 30° to 15°. How much larger does the wobble get?
    2. At $\theta = 90°$, which $\sigma$ gives a wobble of 1°?
    3. Drag $\theta$ to 1°. Do the rays still point in one direction?

    **Observe.** At $\theta = {_theta:.0f}°$ the remainder keeps {100 * _r22 / gravity():.1f} % of the length of $a_2$.
    The wobble grows like $1 / \sin\theta$, so it doubles when $\sin\theta$ halves.
    A robot should check $r_{{22}}$ before it trusts $q_2$. The same check finds dependent vectors in section 3.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_step = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_step])
    return (check_step,)


@app.cell(hide_code=True)
def _(check_step, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_step.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Keep an attitude matrix a rotation: Gram-Schmidt or the nearest rotation?

    A robot tracks its attitude $R$ from a gyroscope. The simplest update is $R \leftarrow R\,(I + [\omega]_\times \Delta t)$.
    Is the result still a rotation? A rotation needs orthonormal columns (T3).
    That matrix is not a rotation: it stretches the plane normal to $\omega$ by $\sqrt{1 + (\lVert\omega\rVert \Delta t)^2}$ at each step.
    After many steps, $R$ scales every LiDAR point it rotates. So a robot fixes $R$ after each step.
    Section 1 builds orthonormal vectors, so one fix runs Gram-Schmidt on the columns.
    The other takes the rotation nearest to $R$, from the SVD $R = U S V^\top$: $U V^\top$.
    Which fix turns $R$ less? That depends on the spin axis. It tilts from the body $z$ axis by the angle $\beta$.
    Source: ROB 101 textbook, section 9.7; Bar-Itzhack (1975); Higham (1986).
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, STATE, TangleLatex, mo):
    gyro = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\lVert\omega\rVert &= \note{ww}{\tangle{rate}}\ {}^\circ/\text{s},\quad \Delta t = \note{dt}{\tangle{dt}}\ \text{ms} \\"
                r"\beta &= \note{bb}{\tangle{tilt}}^\circ"
                r"\end{aligned}"
            ),
            parameters={
                "rate": {"value": 180, "min_value": 10, "max_value": 360, "step": 5, "digits": 0, "color": DATA},
                "dt": {"value": 10, "min_value": 5, "max_value": 50, "step": 1, "digits": 0, "color": MODEL},
                "tilt": {"value": 45, "min_value": 0, "max_value": 90, "step": 1, "digits": 0, "color": STATE},
            },
            notes={
                "ww": "spin rate",
                "dt": "update step",
                "bb": "tilt of the spin axis",
            },
            theme="light",
        )
    )
    return (gyro,)


@app.cell(hide_code=True)
def _(ObservablePlot, gyro, mo):
    _v, _v0 = gyro.values, gyro.committed_values
    _rate, _dt, _tilt = float(_v["rate"]), float(_v["dt"]), float(_v["tilt"])
    _every = max(1, int(round(50.0 / _dt)))
    _run = integrate_attitude(_rate, _dt, _tilt, every=_every)
    _prev = integrate_attitude(float(_v0["rate"]), float(_v0["dt"]), float(_v0["tilt"]), every=max(1, int(round(50.0 / float(_v0["dt"])))))
    _stretch = [{"t": _r["t"], "y": 100.0 * _r["stretch"]} for _r in _run]
    _stretch_prev = [{"t": _r["t"], "y": 100.0 * _r["stretch"]} for _r in _prev]
    _err = ([{"t": _r["t"], "y": _r["gs"], "c": "Gram-Schmidt"} for _r in _run]
            + [{"t": _r["t"], "y": _r["near"], "c": "nearest rotation (SVD)"} for _r in _run])
    _err_prev = [{"t": _r["t"], "y": _r["gs"]} for _r in _prev]
    _s_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: [0, 5], label: "time (s)" },
            y: { grid: true, label: "stretch of the raw R (%)" },
            marks: [
                Plot.line(prev, { x: "t", y: "y", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(rows, { x: "t", y: "y", stroke: "#b45b1b", strokeWidth: 2 }),
            ],
        })
        """,
        variables={"rows": _stretch, "prev": _stretch_prev},
        width=330,
        height=280,
    )
    _e_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: [0, 5], label: "time (s)" },
            y: { grid: true, label: "attitude error (degrees)" },
            color: { legend: true, domain: ["Gram-Schmidt", "nearest rotation (SVD)"], range: ["#6f5cbd", "#246bce"] },
            marks: [
                Plot.line(prev, { x: "t", y: "y", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(rows, { x: "t", y: "y", stroke: "c", strokeWidth: 2 }),
            ],
        })
        """,
        variables={"rows": _err, "prev": _err_prev},
        width=330,
        height=280,
    )
    _last = _run[-1]
    mo.vstack(
        [
            gyro,
            mo.hstack([_s_plot, _e_plot], justify="start", gap=1),
            mo.md(
                rf"""
                Left: how much the unfixed matrix stretches a vector, in percent. Right: the attitude error of the two fixed matrices against the exact rotation.
                While you drag, dashed gray lines show the stretch and the Gram-Schmidt error from before the drag.
                After 5 s the raw matrix stretches by {100 * _last["stretch"]:.2f} %.
                The Gram-Schmidt copy is off by {_last["gs"]:.3f}°, the nearest-rotation copy by {_last["near"]:.3f}°.
                """
            ),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(gyro, mo):
    _rate, _dt, _tilt = float(gyro.values["rate"]), float(gyro.values["dt"]), float(gyro.values["tilt"])
    _theta = math.radians(_rate) * _dt / 1000.0
    _n = int(round(5.0 / (_dt / 1000.0)))
    _law = math.degrees(_n * (_theta - math.atan(_theta)))
    mo.md(rf"""
    **Analogy.** A bent picture frame. You can push the first side straight and fix the others to it. Or you can share the correction over all four sides.
    Gram-Schmidt does the first. The nearest rotation does the second.

    **Do.** Predict first, then drag to check:

    1. Set the tilt $\beta = 0$. How do the two error curves compare?
    2. Double the spin rate. By what factor does the Gram-Schmidt error grow?
    3. Halve $\Delta t$. Which error shrinks faster?

    **Observe.** Both fixes remove the stretch completely. The nearest rotation keeps only the integration error $n(\theta - \operatorname{{atan}}\theta) = {_law:.3f}$°, with $\theta = \lVert\omega\rVert \Delta t$.
    Gram-Schmidt keeps column 1 exact and pushes all the correction into columns 2 and 3. That bias rotates $R$ a little at every step.
    It vanishes when the spin axis is a body axis. Otherwise it grows like $\lVert\omega\rVert^2 \Delta t$, much faster than the integration error.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_gyro = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_gyro])
    return (check_gyro,)


@app.cell(hide_code=True)
def _(check_gyro, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_gyro.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Skip dependent vectors: which arm parameters can a robot identify?

    A robot arm measures its joint torques while it moves slowly. Can it learn its own mass parameters from them?
    Gravity makes the torque linear in the mass parameters: $\tau = Y p$.
    Here $p$ holds three mass-times-length terms and two torque-sensor biases. Column $k$ of $Y$ shows how parameter $k$ moves the torques.
    Two equal columns move the torques in the same way, so the torques show only the sum of their parameters.
    Two columns of $Y$ are always equal, so only their sum is identifiable. A weak test motion makes more columns nearly dependent.
    How can the robot find such columns? Section 1 measured what a new vector adds: its remainder.
    Gram-Schmidt finds this: a column whose remainder $\lVert v_k \rVert / \lVert a_k \rVert$ falls below a tolerance adds nothing new. Skip it.
    The kept $q$ span the column space, and the fit $R x = Q^\top \tau$ gives the identifiable parameter combinations.
    Source: ROB 101 textbook, section 9.7; ROB 101 Julia homework 6; Gautier and Khalil (1990).
    """)
    return


@app.cell(hide_code=True)
def _(DATA, STATE, TangleLatex, UNCERTAINTY, mo):
    ident = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"q_1(t) &= \note{sw}{\tangle{swing}}^\circ \sin(1.3\, t) \\"
                r"\text{tol} &= 10^{-\note{tt}{\tangle{t}}},\quad \sigma_\tau = \note{ss}{\tangle{sigma}}\ \text{N m}"
                r"\end{aligned}"
            ),
            parameters={
                "swing": {"value": 20.0, "min_value": 0.0, "max_value": 90.0, "step": 0.5, "digits": 1, "color": STATE},
                "t": {"value": 6.0, "min_value": 1.0, "max_value": 15.0, "step": 0.5, "digits": 1, "color": DATA},
                "sigma": {"value": 0.02, "min_value": 0.0, "max_value": 0.2, "step": 0.005, "digits": 3, "color": UNCERTAINTY},
            },
            notes={
                "sw": "swing of joint 1",
                "tt": "skip tolerance",
                "ss": "torque sensor noise",
            },
            theme="light",
        )
    )
    return (ident,)


@app.cell(hide_code=True)
def _(ObservablePlot, ident, mo):
    _v = ident.values
    _swing, _tol, _sigma = float(_v["swing"]), 10.0 ** (-float(_v["t"])), float(_v["sigma"])
    _kept, _x, _ratios = identify(_swing, _tol, _sigma)
    _r0 = identify(float(ident.committed_values["swing"]), _tol, _sigma)[2]
    _names = ["m1 c1", "m2 l1", "m2 c2", "b1", "b2"]
    _bars = [{"p": _names[_k], "r": max(float(_ratios[_k]), 1e-18), "s": "kept" if _k in _kept else "skipped"} for _k in range(5)]
    _prev = [{"p": _names[_k], "r": max(float(_r0[_k]), 1e-18)} for _k in range(5)]
    _plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            marginLeft: 55,
            x: { domain: names, label: "column of Y (parameter)" },
            y: { type: "log", domain: [1e-18, 2], grid: true, label: "|v_k| / |a_k| (log scale)",
                 ticks: [1e-16, 1e-12, 1e-8, 1e-4, 1], tickFormat: (d) => "1e" + Math.round(Math.log10(d)) },
            color: { legend: true, domain: ["kept", "skipped"], range: ["#246bce", "#bbbbbb"] },
            marks: [
                Plot.barY(bars, { x: "p", y1: 1e-18, y2: "r", fill: "s" }),
                Plot.tickY(prev, { x: "p", y: "r", stroke: "#888888", strokeDasharray: "3,2", strokeWidth: 2 }),
                Plot.ruleY([tol], { stroke: "#147a68", strokeDasharray: "5,4", strokeWidth: 1.5 }),
            ],
        })
        """,
        variables={"bars": _bars, "prev": _prev, "names": _names, "tol": _tol},
        width=560,
        height=300,
    )
    _p = true_parameters()
    _truth = {0: _p[0] + _p[1], 2: _p[2], 3: _p[3], 4: _p[4]}
    if 3 not in _kept:
        _truth[0] = _p[0] + _p[1] + _p[3] / gravity()
    _label = {0: "m1 c1 + m2 l1" + ("" if 3 in _kept else " + b1/g"), 2: "m2 c2", 3: "b1", 4: "b2"}
    _table = "| Kept combination | Truth | Estimate |\n|---|---|---|\n" + "\n".join(
        f"| {_label[_k]} | {_truth[_k]:.3f} | {_xi:.3f} |" for _k, _xi in zip(_kept, _x))
    mo.vstack(
        [
            ident,
            _plot,
            mo.md(
                rf"""
                The remainder of each column after Gram-Schmidt removes the earlier kept directions, relative to the column length.
                Gray bars: skipped columns. Dashed green line: the tolerance. While you drag, dashed gray ticks mark the bars from before the drag.
                Gram-Schmidt keeps {len(_kept)} of 5 columns, so rank $Y$ = {len(_kept)}. The fit to noisy torques gives:
                """
            ),
            mo.md(_table),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(ident, mo):
    _v = ident.values
    _swing, _tol, _sigma = float(_v["swing"]), 10.0 ** (-float(_v["t"])), float(_v["sigma"])
    _kept, _x, _ratios = identify(_swing, _tol, _sigma)
    _b1 = f"{_x[_kept.index(3)]:.3f} N m (truth 0.400)" if 3 in _kept else "not estimated: Gram-Schmidt skipped it"
    mo.md(rf"""
    **Analogy.** Two people stand on one bathroom scale. You can weigh them together, but not apart. Only their sum is identifiable.

    **Do.** Predict first, then drag to check:

    1. Which column does Gram-Schmidt always skip? Why does that not depend on the motion?
    2. Shrink the swing of joint 1 toward 0. Which bar falls, and how fast?
    3. With a swing of 1°, raise the tolerance until that bar turns gray. What happens to the first estimate?

    **Observe.** The bias column $b_1$ keeps a remainder of {_ratios[3]:.1e}. Its estimate: {_b1}.
    For a small swing, $\cos q_1 \approx 1 - q_1^2/2$ looks like a constant. So the bias column almost lies in the span of column 1.
    Its remainder shrinks like the swing squared, and noise in its estimate grows like one over the remainder.
    Skipping the column is honest: the first estimate then carries the combination $m_1 c_1 + m_2 l_1 + b_1/g$.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_ident = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_ident])
    return (check_ident,)


@app.cell(hide_code=True)
def _(check_ident, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_ident.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: the step and the wobble": mo.md(r"""
            Why subtract $(q_1 \cdot a_2)\, q_1$? It is the part of $a_2$ along $q_1$ (T2), the part that spoils the right angle.
            $q_1 \cdot v = q_1 \cdot a_2 - (q_1 \cdot a_2)(q_1 \cdot q_1) = 0$, so $v \perp q_1$.
            Why Pythagoras? $a_2$ is the sum of two perpendicular parts (T4).
            Pythagoras: $\lVert a_2 \rVert^2 = (q_1 \cdot a_2)^2 + \lVert v \rVert^2 = \lVert a_2 \rVert^2 \cos^2\theta + r_{22}^2$, so $r_{22} = \lVert a_2 \rVert \sin\theta$.

            Why does noise turn $q_2$? It moves the tip of $v$ sideways, and a short $v$ turns more for the same push.
            Noise $n$ in $a_2$ adds the part of $n$ normal to $q_1$ to $v$. Its component along $q_3$ turns $q_2$ by $\operatorname{atan}(n_3 / (r_{22} + n_2))$.
            For $\sigma \ll r_{22}$ that angle has the standard deviation $\sigma / r_{22}$.

            Tests: `test_one_step_builds_a_rotation`, `test_heading_wobble_is_noise_over_r22`.
            Source: ROB 101 textbook, sections 9.5 and 9.7.
            """),
            "Derivation: why Gram-Schmidt tilts the attitude": mo.md(r"""
            Why split the update into two factors? The rotation part is harmless, so the other factor shows what breaks T3.
            With $\theta = \lVert\omega\rVert \Delta t$, the update $I + [\omega]_\times \Delta t$ equals a rotation by $\operatorname{atan}\theta$ about $\omega$ times a stretch $S$.
            $S$ scales the plane normal to $\omega$ by $\sqrt{1 + \theta^2}$ and leaves $\omega$ alone. So the raw matrix grows like $(1 + \theta^2)^{n/2}$.

            Why do the two fixes differ? Each one removes $S$ in its own way.
            The nearest rotation removes $S$ exactly, because $S$ is symmetric positive definite: the polar factor of (rotation)(S) is the rotation.
            Gram-Schmidt returns the $Q$ of $Q R = S$ instead. $S$ is not triangular unless $\omega$ lies along a body axis, so $Q \ne I$.
            That extra rotation is of order $\theta^2$, and the same at each step. It adds up to about $n \theta^2 \propto T \lVert\omega\rVert^2 \Delta t$.

            Tests: `test_raw_update_stretches_by_the_known_factor`, `test_nearest_rotation_keeps_only_the_integration_error`,
            `test_gram_schmidt_adds_an_axis_dependent_error`, `test_nearest_rotation_is_nearest`.
            Source: Bar-Itzhack (1975); Higham (1986).
            """),
            "Derivation: the arm regressor": mo.md(r"""
            Why write the torques out? The function that multiplies each parameter is one column of $Y$.
            With angles from the horizontal, gravity gives the joint torques
            $\tau_1 = g\,(m_1 c_1 + m_2 l_1) \cos q_1 + g\, m_2 c_2 \cos(q_1 + q_2) + b_1$ and $\tau_2 = g\, m_2 c_2 \cos(q_1 + q_2) + b_2$.
            $m_1 c_1$ and $m_2 l_1$ multiply the same function, so columns 1 and 2 of $Y$ are equal at every sample.
            For a swing of amplitude $A$, $\cos q_1 = 1 - q_1^2/2 + O(A^4)$. The part of the bias column outside span(column 1) scales like $A^2$.

            Why fit with QR? $Q^\top Q = I$ (T1), so one triangular solve replaces the normal equations.
            QR fit: $Y_{\text{kept}} = Q R$ with $R = Q^\top Y_{\text{kept}}$, then $R x = Q^\top \tau$ by back substitution.

            Tests: `test_drop_keeps_the_rank_and_the_span`, `test_noise_free_fit_recovers_the_base_parameters`, `test_bias_column_separates_like_swing_squared`.
            Source: Gautier and Khalil (1990); ROB 101 textbook, section 9.8.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _theta = 10.0
    _r22 = gravity() * math.sin(math.radians(_theta))
    mo.vstack(
        [
            mo.md(rf"""
            ## 4. Teach back

            **Teach back.** A camera looks {90 - _theta:.0f}° down from the horizon, so its axis is {_theta:.0f}° from gravity. Its accelerometer has a noise of 0.1 m/s² per axis.
            How much does the heading of its level frame wobble? What would a robot do about it?
            Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(rf"""
            $r_{{22}} = 9.81 \sin {_theta:.0f}° = {_r22:.2f}$ m/s², so the wobble is about $0.1 / {_r22:.2f}$ rad $= {math.degrees(0.1 / _r22):.2f}°$.
            The robot can average many readings, since the wobble falls like one over the square root of their count.
            Or it can take another vector for $q_2$, one that stays far from the optical axis.
            """)}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread section 1 and the derivation of the step.
            Then read ROB 101 textbook, sections 9.5 and 9.7.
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
