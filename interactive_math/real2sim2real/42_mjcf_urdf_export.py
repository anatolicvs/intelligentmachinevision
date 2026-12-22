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
def mujoco_doc(path, first, last):
    """Web address of lines first..last of a MuJoCo file at the commit of the mujoco_3.1.1 submodule."""
    return (f"https://github.com/google-deepmind/mujoco/blob/3ed81f864c75957b507a9f9453d112f2cb9d243f/"
            f"{path}#L{first}-L{last}")


@app.function
def quat_mul(a, b):
    """Hamilton product a * b of two quaternions in the order (w, x, y, z)."""
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ])


@app.function
def axis_angle_quat(axis, angle):
    """Unit quaternion (w, x, y, z) of a turn by `angle` (rad) about `axis` (MuJoCo doc/modeling.rst, 221-222)."""
    u = np.asarray(axis, dtype=float)
    u = u / np.linalg.norm(u)
    return np.array([math.cos(angle / 2.0), *(math.sin(angle / 2.0) * u)])


@app.function
def quat_matrix(q):
    """Rotation matrix of a unit quaternion (w, x, y, z), as in plugins/objects_r2s2r.py, lines 658 to 662."""
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


@app.function
def coordinate_counts(n_free, n_ball=0, n_scalar=0):
    """Lengths (nq, nv) of qpos and qvel. Free joint 7 and 6, ball joint 4 and 3, hinge or slide 1 and 1.

    MuJoCo doc/overview.rst, lines 954 to 955 (free joint) and doc/XMLreference.rst, lines 2258 to 2270.
    """
    return 7 * n_free + 4 * n_ball + n_scalar, 6 * n_free + 3 * n_ball + n_scalar


@app.function
def integrate_mujoco(q, omega, dt, n):
    """n steps of mju_quatIntegrate: q <- q * (turn by |omega| dt about omega), then normalize.

    omega is the angular velocity in the body frame (MuJoCo src/engine/engine_util_spatial.c, lines 236 to 245).
    """
    q = np.asarray(q, dtype=float)
    rate = float(np.linalg.norm(omega))
    step = axis_angle_quat(omega, rate * dt) if rate > 0 else np.array([1.0, 0.0, 0.0, 0.0])
    for _ in range(n):
        q = quat_mul(q, step)
        q = q / np.linalg.norm(q)
    return q


@app.function
def integrate_naive(q, omega, dt, n):
    """n steps of the naive update q <- q + dt q', with q' = q * (0, omega) / 2. No normalization."""
    q = np.asarray(q, dtype=float)
    pure = np.array([0.0, *omega])
    for _ in range(n):
        q = q + 0.5 * dt * quat_mul(q, pure)
    return q


@app.function
def naive_norm(rate, dt, n):
    """Length of q after n naive steps from a unit q: (1 + (dt |omega| / 2)^2)^(n / 2). n can be an array."""
    return (1.0 + (0.5 * dt * rate) ** 2) ** (0.5 * np.asarray(n, dtype=float))


@app.function
def tea_tin():
    """The tea tin of the synthetic scene: fixtures/tabletop.py, line 23 (radius 0.035 m, half height 0.06 m)."""
    return {"m": 0.25, "r": 0.035, "h": 0.12}


@app.function
def box_fixture():
    """The box of the synthetic scene: fixtures/tabletop.py, line 25 (half sizes in m, mass in kg)."""
    return {"m": 0.20, "half": (0.05, 0.035, 0.03)}


@app.function
def tabletop_free_bodies():
    """Free bodies of the synthetic tabletop: the four objects of fixtures/tabletop.py, lines 22 to 26."""
    return len(["tea_tin", "mug", "box", "block"])


@app.function
def export_test_rtol():
    """Relative tolerance of the tin inertia check in tests/test_export_audit.py, line 41."""
    return 0.015


@app.function
def cylinder_inertia(m, r, h):
    """Inertia tensor of a solid cylinder about its centre of mass, axis along z."""
    side = m * (3.0 * r * r + h * h) / 12.0
    return np.diag([side, side, 0.5 * m * r * r])


@app.function
def box_inertia(m, half):
    """Inertia tensor of a solid box with half sizes (a, b, c) about its centre of mass."""
    a, b, c = half
    return np.diag([m * (b * b + c * c) / 3.0, m * (a * a + c * c) / 3.0, m * (a * a + b * b) / 3.0])


@app.function
def parallel_axis(i_com, m, c):
    """Tensor about a point O from the tensor about the centre of mass; c points from O to the centre of mass."""
    c = np.asarray(c, dtype=float)
    return i_com + m * (float(c @ c) * np.eye(3) - np.outer(c, c))


@app.function
def mjcf_six(i):
    """fullinertia of plugins/export.py, lines 96 to 97: M(1,1), M(2,2), M(3,3), M(1,2), M(1,3), M(2,3)."""
    return [i[0, 0], i[1, 1], i[2, 2], i[0, 1], i[0, 2], i[1, 2]]


@app.function
def from_mjcf_six(v):
    """The symmetric matrix that MuJoCo builds from six fullinertia numbers (doc/XMLreference.rst, 2223-2228)."""
    a, b, c, d, e, f = v
    return np.array([[a, d, e], [d, b, f], [e, f, c]], dtype=float)


@app.function
def urdf_table_order(i):
    """The six numbers in the reading order of the URDF table: ixx, ixy, ixz, iyy, iyz, izz."""
    return [i[0, 0], i[0, 1], i[0, 2], i[1, 1], i[1, 2], i[2, 2]]


@app.function
def urdf_inertia(i):
    """The URDF inertia element of plugins/export.py, lines 160 to 161: named attributes."""
    return (f'ixx="{i[0, 0]:.4g}" iyy="{i[1, 1]:.4g}" izz="{i[2, 2]:.4g}" '
            f'ixy="{i[0, 1]:.4g}" ixz="{i[0, 2]:.4g}" iyz="{i[1, 2]:.4g}"')


@app.function
def wxyz_to_xyzw(q):
    """The reorder of plugins/export.py, lines 194 to 196: w, x, y, z = q, then [x, y, z, w]."""
    w, x, y, z = q
    return [x, y, z, w]


@app.function
def xyzw_to_wxyz(q):
    """The inverse reorder: [x, y, z, w] back to [w, x, y, z]."""
    x, y, z, w = q
    return [w, x, y, z]


@app.function
def turn_between(q, q0):
    """Smallest turn angle in degrees between two unit quaternions: 2 arccos |q . q0| (plugins/export.py, line 144)."""
    return math.degrees(2.0 * math.acos(min(1.0, abs(float(np.dot(q, q0))))))


@app.function
def body_quat(psi_deg, beta_deg):
    """Quaternion (w, x, y, z) of R = R_z(psi) R_x(beta)."""
    qz = axis_angle_quat((0.0, 0.0, 1.0), math.radians(psi_deg))
    qx = axis_angle_quat((1.0, 0.0, 0.0), math.radians(beta_deg))
    return quat_mul(qz, qx)


@app.function
def misread(q):
    """The turn that a loader applies when it reads the xyzw list of q as wxyz."""
    return np.asarray(wxyz_to_xyzw(q), dtype=float)


@app.function
def box_edges(q, half):
    """The 12 edges of a box with half sizes `half`, turned by q about its centre: list of (start, end) points."""
    corners = np.array([[sx * half[0], sy * half[1], sz * half[2]]
                        for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    world = corners @ quat_matrix(q).T
    pairs = [(a, b) for a in range(8) for b in range(a + 1, 8) if bin(a ^ b).count("1") == 1]
    return [(world[a], world[b]) for a, b in pairs]


@app.function
def measured():
    """Numbers of the public kitchen scan: results/public_scan_kitchen.json (key in each comment)."""
    return {
        "table_extent_x_m": 1.3960070296519336,     # assets[0].extent_m[0] (wooden_table)
        "table_volume_m3": 0.6735694266169941,      # assets[0].volume_m3
        "bulldozer_volume_m3": 0.007334963569651629,  # assets[1].volume_m3 (lego_bulldozer)
        "settle_bodies": 1,                          # len(settle.bodies): one free body, lego_bulldozer
        "movable_max_m3": 0.05,                      # plugins/segment_assets.py, line 252 (code default)
        "support_min_width_m": 0.3,                  # plugins/segment_assets.py, line 143 (code rule)
    }


@app.function
def kitchen_free_bodies():
    """Free bodies of the kitchen export from the curation rules: a support is static, a small object is Movable."""
    k = measured()
    table_is_support = k["table_extent_x_m"] > k["support_min_width_m"]
    bulldozer_movable = k["bulldozer_volume_m3"] < k["movable_max_m3"]
    return int(bulldozer_movable) + int(not table_is_support and k["table_volume_m3"] < k["movable_max_m3"])


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    nq, nv = coordinate_counts(1)
    return [
        ("How many numbers does a free joint store in qpos and in qvel, and why do they differ?",
         f"{nq} and {nv}. The orientation is a unit quaternion with 4 numbers; its rate has 3 (angular velocity)."),
        ("How does MuJoCo move a quaternion by one time step?",
         "q <- q * (turn by |omega| dt about omega), then it normalizes q (mju_quatIntegrate)."),
        ("About which point does MJCF fullinertia give the tensor, and where does that point go?",
         "About the centre of mass. The inertial pos attribute places that point in the body frame."),
        ("Write the parallel-axis shift from the centre of mass C to a point O.",
         "I_O = I_C + m (c.c E - c c^T), with c the vector from O to C. The tensor about C is the smallest."),
        ("In which order does fullinertia list the six numbers?",
         "M11, M22, M33, M12, M13, M23: first the diagonal, then the upper off-diagonal entries."),
        ("Which quaternion order do scene.xml and scene_layout.json use?",
         "scene.xml: w, x, y, z (MuJoCo). scene_layout.json: x, y, z, w (export.py, lines 194 to 196)."),
        ("What happens to the inertia tensor when the body turns by R, and what stays the same?",
         "It becomes R I R^T. Its eigenvalues stay: MuJoCo stores them as body_inertia."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Free body: six freedoms",
         "A rigid body that moves freely has six degrees of freedom: three for its position and three for its orientation."),
        ("T2", "Unit quaternion: one turn",
         r"A turn by the angle $a$ about the unit axis $u$ is the unit quaternion "
         r"$(\cos\tfrac{a}{2},\ \sin\tfrac{a}{2}\,u)$. The quaternions $q$ and $-q$ give the same turn."),
        ("T3", "Inertia tensor: the definition",
         r"The inertia tensor about a point O is $I_O = \int \rho\,(r^{\top} r\,E - r\,r^{\top})\,dV$, "
         r"where $r$ runs from O to the mass element and $E$ is the identity."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("Q", "Free joint: 7 positions, 6 velocities", ["T1", "T2"]),
        ("P", "Shift the tensor to the centre", ["T3"]),
        ("O", "Six numbers in a fixed order", ["P"]),
        ("W", "wxyz in MJCF, xyzw in layout", ["T2"]),
        ("R", "Turned body, turned tensor", ["T2", "T3"]),
        ("G", "scene.xml and URDF load right", ["Q", "O", "W", "R"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "How many degrees of freedom does a rigid body have when it moves freely?",
         "Six", ["Three", "Seven", "Twelve"],
         "Three for the position and three for the orientation (T1). Seven counts the stored numbers of a free "
         "joint, and section 1 shows why. If this was new, read "
         "[Rotations and transforms](../foundations/02_rotations_transforms.py), section 3."),
        ("footing", "Which unit quaternion (w, x, y, z) turns by 90 degrees about the z axis?",
         "(0.707, 0, 0, 0.707)", ["(0, 0, 0, 1)", "(0.707, 0.707, 0, 0)", "(0.866, 0, 0, 0.5)"],
         "w = cos 45° and z = sin 45° (T2). The list (0, 0, 0, 1) uses the full angle, not the half angle: "
         "it is a half turn. If this was new, read "
         "[Turning without fear](51_rotations_quaternions.py), section 1."),
        ("footing", "A point mass m sits at distance d from an axis. What is its moment of inertia about that axis?",
         "m d²", ["m d", "m d² / 2", "m² d"],
         "The definition (T3) weighs each mass by its squared distance from the axis. "
         "m d² / 2 belongs to a solid disc about its own axis. If this was new, read "
         "[Pendulum dynamics](../robotics/17_pendulum_dynamics.py), section 1."),
        (1, "A scene holds two free bodies and one hinge joint. How long are qpos and qvel?",
         "15 and 13", ["13 and 13", "14 and 12", "15 and 15"],
         "Each free joint stores 7 positions and 6 velocities, the hinge 1 and 1: 2 · 7 + 1 = 15 and 2 · 6 + 1 = 13. "
         "Equal lengths forget the fourth number of each quaternion."),
        (1, "You add dt times the quaternion rate at each step and never normalize. What happens to the length of q?",
         "It grows at every step", ["It stays exactly 1", "It shrinks at every step", "It swings around 1"],
         "The rate q * (0, ω) / 2 stands at a right angle to q. Each step adds the leg of a right triangle, "
         "so the length grows (first derivation). Only the MuJoCo rule keeps the length 1."),
        (2, "The tea tin's centre of mass sits 6 cm above O. You write the tensor about O as fullinertia. "
            "What is Ixx then?",
         "About 3.4 times too large", ["About 3.4 times too small", "Correct as it stands", "About 1.1 times too large"],
         "Ixx about O adds m · 0.06² to Ixx about the centre of mass (second derivation). For the tin that more "
         "than triples it. The tensor about the centre of mass is the smallest, never the largest."),
        (2, "You write the URDF table order ixx, ixy, ixz, iyy, iyz, izz into fullinertia of the tea tin. "
            "What does MuJoCo do?",
         "It stops with a compile error", ["It loads the correct tensor", "It loads a turned tensor silently"],
         "fullinertia reads its numbers by position: M(2,2) gets ixy = 0. A positive definite matrix needs positive "
         "diagonal entries, so the compiler stops (doc/XMLreference.rst, lines 2223 to 2228)."),
        (3, "scene_layout.json holds [0, 0, 0, 1] as x, y, z, w. A loader reads it as w, x, y, z. "
            "What turn does it apply?",
         "A half turn about z", ["No turn at all", "A quarter turn about z", "A half turn about x"],
         "Read as w, x, y, z, the list says w = 0 and axis (0, 0, 1). cos(a/2) = 0 gives a = 180° (T2). "
         "No turn is the meaning of the list in its own order x, y, z, w."),
        (3, "You turn the box by any rotation R. What happens to the eigenvalues of R I Rᵀ?",
         "They stay the same", ["They turn with R", "They grow with the angle", "They swap their order"],
         "R I Rᵀ and I are similar matrices and share their eigenvalues (third derivation). "
         "The axes turn, the three principal moments do not. MuJoCo stores them as body_inertia."),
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
def test_mujoco_rule_turns_by_rate_times_time():
    # Independent route: one turn by the whole angle |omega| T about the fixed axis, from the axis-angle formula.
    # Deterministic; 5000 steps of rounding stay far below 1e-10.
    q0 = axis_angle_quat((1.0, 2.0, 0.5), 0.7)
    omega = np.array([0.3, -1.1, 2.0])
    q = integrate_mujoco(q0, omega, 0.002, 5000)
    whole = quat_mul(q0, axis_angle_quat(omega, float(np.linalg.norm(omega)) * 0.002 * 5000))
    assert abs(np.linalg.norm(q) - 1.0) < 1e-12
    # Compare the four numbers up to sign (q and -q are one turn, T2): arccos near 1 would lose digits.
    assert min(np.abs(q - whole).max(), np.abs(q + whole).max()) < 1e-10


@app.function
def test_naive_length_matches_the_closed_form():
    # Independent route: run the naive update step by step and compare with (1 + (dt |omega| / 2)^2)^(n / 2).
    q0 = axis_angle_quat((0.0, 1.0, 1.0), 0.4)
    omega = np.array([0.0, 3.0, 4.0])
    for dt, n in [(0.002, 2500), (0.02, 400), (0.05, 100)]:
        q = integrate_naive(q0, omega, dt, n)
        assert abs(np.linalg.norm(q) / naive_norm(5.0, dt, n) - 1.0) < 1e-10


@app.function
def test_cylinder_inertia_on_a_grid():
    # Independent route: midpoint rule on a polar grid (r, phi, z) of the solid tin. The rule is second order;
    # with 400 x 360 x 400 cells the error is below 1e-5 relative. Deterministic.
    t = tea_tin()
    nr, nphi, nz = 400, 360, 400
    r = (np.arange(nr) + 0.5) * t["r"] / nr
    phi = (np.arange(nphi) + 0.5) * 2.0 * math.pi / nphi
    z = (np.arange(nz) + 0.5) * t["h"] / nz - t["h"] / 2.0
    rho = t["m"] / (math.pi * t["r"] ** 2 * t["h"])
    dv_r = r * (t["r"] / nr) * (2.0 * math.pi / nphi) * (t["h"] / nz)
    izz = rho * nphi * nz * float(np.sum(r ** 2 * dv_r))
    x2 = float(np.sum(np.outer(r ** 2 * dv_r, np.cos(phi) ** 2))) * nz
    z2 = float(np.sum(dv_r)) * nphi * float(np.sum(z ** 2))
    ixx = rho * (x2 + z2)  # y^2 + z^2 with y^2 integrating like x^2 by symmetry
    closed = cylinder_inertia(t["m"], t["r"], t["h"])
    assert abs(izz / closed[2, 2] - 1.0) < 1e-5
    assert abs(ixx / closed[0, 0] - 1.0) < 1e-5


@app.function
def test_parallel_axis_matches_the_definition():
    # Independent route: the definition (T3) summed over seeded point masses, once about O and once about
    # their centre of mass. For point masses the shift is an exact identity: false-failure probability 0.
    rng = np.random.default_rng(5)
    pts = rng.uniform(-1.0, 1.0, (2000, 3)) * np.array([0.05, 0.035, 0.03]) + np.array([0.02, -0.01, 0.06])
    masses = rng.uniform(0.5, 1.5, 2000) * 1e-4

    def tensor(points):
        return sum(w * (float(p @ p) * np.eye(3) - np.outer(p, p)) for w, p in zip(masses, points))

    com = (masses[:, None] * pts).sum(axis=0) / masses.sum()
    shifted = parallel_axis(tensor(pts - com), masses.sum(), com)
    assert np.allclose(shifted, tensor(pts), rtol=1e-12, atol=1e-18)


@app.function
def test_quaternion_matrix_matches_rodrigues():
    # Independent route: Rodrigues' formula R = E + sin(a) K + (1 - cos(a)) K^2 for the unit axis u.
    rng = np.random.default_rng(8)
    for _ in range(20):
        u = rng.normal(size=3)
        u /= np.linalg.norm(u)
        a = float(rng.uniform(-math.pi, math.pi))
        k = np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]])
        rodrigues = np.eye(3) + math.sin(a) * k + (1 - math.cos(a)) * (k @ k)
        assert np.allclose(quat_matrix(axis_angle_quat(u, a)), rodrigues, atol=1e-12)
        assert np.allclose(quat_matrix(-axis_angle_quat(u, a)), rodrigues, atol=1e-12)  # q and -q (T2)


@app.function
def test_turned_tensor_matches_turned_points():
    # Independent route: turn seeded point masses by R and apply the definition (T3) to the turned points.
    rng = np.random.default_rng(13)
    pts = rng.uniform(-1.0, 1.0, (1000, 3)) * np.array([0.05, 0.035, 0.03])
    pts -= pts.mean(axis=0)

    def tensor(points):
        return sum(float(p @ p) * np.eye(3) - np.outer(p, p) for p in points)

    rot = quat_matrix(body_quat(40.0, -25.0))
    assert np.allclose(rot @ tensor(pts) @ rot.T, tensor(pts @ rot.T), rtol=1e-10, atol=1e-12)
    assert np.allclose(np.linalg.eigvalsh(rot @ tensor(pts) @ rot.T), np.linalg.eigvalsh(tensor(pts)))


@app.function
def test_layout_order_and_misread():
    q = body_quat(37.0, 12.0)
    assert np.allclose(xyzw_to_wxyz(wxyz_to_xyzw(q)), q)
    # By hand: [1, 0, 0, 0] becomes [0, 0, 0, 1]; read as w, x, y, z it is w = 0, axis z: a half turn about z.
    identity = np.array([1.0, 0.0, 0.0, 0.0])
    assert wxyz_to_xyzw(identity) == [0.0, 0.0, 0.0, 1.0]
    assert np.allclose(quat_matrix(misread(identity)), np.diag([-1.0, -1.0, 1.0]))
    # Over all yaw angles the misread is at least 120 degrees away (|q . q_misread| = |sin(psi)| / 2 <= 1/2).
    worst = min(turn_between(misread(body_quat(p, 0.0)), body_quat(p, 0.0)) for p in range(-180, 181))
    assert abs(worst - 120.0) < 1e-6


@app.function
def test_mixed_order_is_rejected():
    # MuJoCo stops on a fullinertia that is not positive definite (doc/XMLreference.rst, 2223-2228).
    t = tea_tin()
    i_c = cylinder_inertia(t["m"], t["r"], t["h"])
    for cx in np.linspace(-0.1, 0.1, 9):
        for cz in np.linspace(-0.1, 0.15, 11):
            i_o = parallel_axis(i_c, t["m"], (cx, 0.0, cz))
            assert np.linalg.eigvalsh(from_mjcf_six(mjcf_six(i_o))).min() > 0.0
            assert np.linalg.eigvalsh(from_mjcf_six(urdf_table_order(i_o))).min() <= 0.0
            assert np.allclose(from_mjcf_six(mjcf_six(i_o)), i_o)


@app.function
def test_measured_kitchen_is_consistent():
    # The curation rules on the measured assets give one Movable body; the settle report lists one free body.
    k = measured()
    assert k["bulldozer_volume_m3"] < k["movable_max_m3"] < k["table_volume_m3"]
    assert kitchen_free_bodies() == k["settle_bodies"] == 1
    assert coordinate_counts(kitchen_free_bodies()) == (7, 6)


@app.function
def test_quiz_answers():
    # Footing: 90 degrees about z; the point mass m d^2 from the tensor definition.
    q = axis_angle_quat((0.0, 0.0, 1.0), math.pi / 2)
    assert np.allclose(np.round(q, 3), [0.707, 0.0, 0.0, 0.707])
    pt = np.array([0.0, 0.3, 0.0])
    assert abs((float(pt @ pt) * np.eye(3) - np.outer(pt, pt))[0, 0] - 0.3 ** 2) < 1e-15
    # Section 1: two free bodies and one hinge.
    assert coordinate_counts(2, 0, 1) == (15, 13)
    assert naive_norm(3.0, 0.01, 1) > 1.0 and naive_norm(3.0, 0.01, 2) > naive_norm(3.0, 0.01, 1)
    # Section 2: the tin with its centre of mass 6 cm above O.
    t = tea_tin()
    i_c = cylinder_inertia(t["m"], t["r"], t["h"])
    i_o = parallel_axis(i_c, t["m"], (0.0, 0.0, 0.06))
    assert round(i_o[0, 0] / i_c[0, 0], 1) == 3.4
    assert np.linalg.eigvalsh(from_mjcf_six(urdf_table_order(i_c))).min() <= 0.0
    # Section 3: misread of [0, 0, 0, 1] and the eigenvalues of a turned tensor.
    assert abs(turn_between(misread(np.array([1.0, 0, 0, 0])), np.array([1.0, 0, 0, 0])) - 180.0) < 1e-9
    b = box_fixture()
    i_b = box_inertia(b["m"], b["half"])
    rot = quat_matrix(body_quat(70.0, 35.0))
    assert np.allclose(np.linalg.eigvalsh(rot @ i_b @ rot.T), np.sort(np.diag(i_b)))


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

    # Role palette of interactive_math/curriculum.json: one color for each role, in every notebook.
    STATE = {"light": "#246bce", "dark": "#75a7ff"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    return MODEL, ObservablePlot, STATE, TangleLatex, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # MJCF and URDF export: free joints, inertia and quaternion order

    The export stage writes the scanned objects into files that a simulator loads.
    MuJoCo reads `scene.xml` in its MJCF format. Other simulators read one URDF file per object and `scene_layout.json`.
    Three details decide whether a body moves right: its free joint, its six inertia numbers and its quaternion order.

    | Where this idea lives in the repository | File |
    |---|---|
    | MJCF writer: free joint, inertial element, fullinertia | [`real2sim2real/plugins/export.py`](../../real2sim2real/plugins/export.py), lines 93 to 99 |
    | Mass, centre of mass and tensor from the convex parts | [`real2sim2real/plugins/export.py`](../../real2sim2real/plugins/export.py), lines 38 to 47 |
    | URDF writer and `scene_layout.json` | [`real2sim2real/plugins/export.py`](../../real2sim2real/plugins/export.py), lines 153 to 168 and 194 to 197 |
    | Body origin at the bottom centre of a scanned object | [`real2sim2real/plugins/segment_assets.py`](../../real2sim2real/plugins/segment_assets.py), lines 165 to 174 |
    | Inertia check of the exported tea tin | [`real2sim2real/tests/test_export_audit.py`](../../real2sim2real/tests/test_export_audit.py), lines 31 to 41 |
    | Tea tin and box of the synthetic scene | [`real2sim2real/fixtures/tabletop.py`](../../real2sim2real/fixtures/tabletop.py), lines 20 to 26 |

    The export then lets the scene settle under gravity: [the settle test](43_settle_test.py) explains that check.
    Notation: $q$ is a unit quaternion, $\omega$ an angular velocity, $I$ an inertia tensor and $E$ the identity matrix.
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
            Read the map from the top. An arrow means: the lower box needs the upper box.
            The bottom box is the goal of this notebook.
            """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _nq, _nv = coordinate_counts(1)
    mo.md(rf"""
    ## 1. The free joint: seven positions, six velocities

    The export gives every Movable body a `<freejoint>` (export.py, line 98). The body can then fall, slide and tip.
    How many numbers does MuJoCo keep for it? A free body has six degrees of freedom (T1).
    But MuJoCo stores the orientation as a unit quaternion with four numbers (T2).
    So `qpos` holds {_nq} numbers per free joint and `qvel` holds {_nv}
    ([overview.rst, lines 954 to 955]({mujoco_doc("doc/overview.rst", 954, 955)})).
    The two vectors then have different lengths, and `qpos += dt * qvel` makes no sense.

    How does a velocity with three numbers move a quaternion with four?
    MuJoCo turns $q$ by the small angle $\theta = \lVert\omega\rVert\,\Delta t$ about $\omega$, then normalizes.
    The code is [engine_util_spatial.c, lines 236 to 245]({mujoco_doc("src/engine/engine_util_spatial.c", 236, 245)}).
    [engine_support.c, lines 1696 to 1726]({mujoco_doc("src/engine/engine_support.c", 1696, 1726)}) calls it for each free joint.
    The naive rule adds the time derivative $\dot q = \tfrac{{1}}{{2}}\, q \otimes (0, \omega)$ instead.
    Drag the numbers and compare the length of $q$ under both rules.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, STATE, TangleLatex, mo):
    spin = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\theta &= \note{w}{\tangle{w}}\,\tfrac{\text{rad}}{\text{s}} \cdot \note{dt}{\tangle{dt}}\,\text{s} \\"
                r"q_{k+1} &= q_k \otimes \big(\cos\tfrac{\theta}{2},\ \sin\tfrac{\theta}{2}\,\hat z\big) \\"
                r"\text{naive: } q_{k+1} &= q_k + \tfrac{\Delta t}{2}\; q_k \otimes (0, \omega) \\"
                r"\text{spin time } T &= \note{T}{\tangle{T}}\ \text{s}"
                r"\end{aligned}"
            ),
            parameters={
                "w": {"value": 2.0, "min_value": 0.5, "max_value": 20, "step": 0.5, "digits": 1, "color": STATE},
                "dt": {"value": 0.002, "min_value": 0.001, "max_value": 0.05, "step": 0.001, "digits": 3, "color": MODEL},
                "T": {"value": 5.0, "min_value": 0.5, "max_value": 10, "step": 0.5, "digits": 1, "color": MODEL},
            },
            notes={
                "w": "turn rate about the z axis",
                "dt": "time step of the integrator",
                "T": "how long the body spins",
            },
            theme="light",
        )
    )
    return (spin,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, spin):
    _v, _v0 = spin.values, spin.committed_values
    spin_steps = int(round(_v["T"] / _v["dt"]))
    spin_naive = float(naive_norm(_v["w"], _v["dt"], spin_steps))
    _ts = np.linspace(0.0, _v["T"], 121)
    _rows = [{"t": float(_t), "len": float(naive_norm(_v["w"], _v["dt"], _t / _v["dt"])), "rule": "naive: add the rate"}
             for _t in _ts]
    _rows += [{"t": float(_t), "len": 1.0, "rule": "MuJoCo: turn, then normalize"} for _t in _ts]
    _ts0 = np.linspace(0.0, _v0["T"], 121)
    _before = [{"t": float(_t), "len": float(naive_norm(_v0["w"], _v0["dt"], _t / _v0["dt"]))} for _t in _ts0]
    _plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            color: { legend: true, domain: ["naive: add the rate", "MuJoCo: turn, then normalize"],
                     range: ["#b45b1b", "#246bce"] },
            y: { type: "log", grid: true, label: "length of q" },
            x: { label: "time (s)" },
            marks: [
                Plot.line(before, { x: "t", y: "len", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(rows, { x: "t", y: "len", stroke: "rule", strokeWidth: 2 }),
            ],
        })
        """,
        variables={"rows": _rows, "before": _before},
        width=620,
        height=280,
    )
    _turns = _v["w"] * _v["T"] / (2.0 * math.pi)
    mo.vstack(
        [
            spin,
            _plot,
            mo.md(
                rf"""
                $T / \Delta t = {spin_steps}$ steps. After them the naive $q$ has length ${spin_naive:.4g}$.
                The MuJoCo rule keeps length 1 and turns the body by ${_v["w"] * _v["T"]:.2f}$ rad, or {_turns:.2f} turns.
                Orange: naive rule. Blue: MuJoCo rule. The dashed gray curve is the naive rule before your last drag.
                """
            ),
        ],
        gap=0.6,
    )
    return spin_naive, spin_steps


@app.cell(hide_code=True)
def _(mo, spin, spin_naive, spin_steps):
    _v = spin.values
    _free = kitchen_free_bodies()
    _nq, _nv = coordinate_counts(_free)
    _tq, _tv = coordinate_counts(tabletop_free_bodies())
    mo.md(rf"""
    **Analogy.** A compass needle has one direction, but you write it as two numbers: east and north.
    Push both numbers with a velocity and the needle grows longer. Turn the needle, and it keeps its length.

    **Do.** Predict first, then drag to check:

    1. Halve $\Delta t$ and keep $T$. Does the naive length grow more or less?
    2. Drag $\omega$ to 20. How long does the naive $q$ stay near 1?
    3. Set $\Delta t$ to 0.05. How many steps does the integrator take in $T$?

    **Observe.** Now the naive rule ends at length ${spin_naive:.4g}$ after {spin_steps} steps.
    Each step multiplies the length by $\sqrt{{1 + (\Delta t\,\omega/2)^2}} = {math.sqrt(1 + (0.5 * _v["dt"] * _v["w"]) ** 2):.8f}$.
    The kitchen export has {_free} free body, so its `qpos` has {_nq} numbers and its `qvel` has {_nv}.
    The synthetic tabletop has {tabletop_free_bodies()} free bodies (tabletop.py, lines 20 to 26): {_tq} and {_tv}.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_free = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_free])
    return (check_free,)


@app.cell(hide_code=True)
def _(check_free, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_free.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    _t = tea_tin()
    mo.md(rf"""
    ## 2. Inertia: about the centre of mass, six numbers in a fixed order

    A scanned object gets its body origin at the bottom centre of its hull (segment_assets.py, lines 165 to 167).
    Its centre of mass sits higher. Which point should the inertia tensor refer to?
    MJCF puts the inertial frame at the centre of mass
    ([XMLreference.rst, lines 2180 to 2184]({mujoco_doc("doc/XMLreference.rst", 2180, 2184)})).
    The export asks trimesh for both (export.py, lines 38 to 47).
    It reads `center_mass` and `moment_inertia`, the tensor about that point.
    Version 5.2.5 of trimesh integrates over the mesh and shifts the result to the centre of mass.
    The shift is in its file triangles.py, lines 325 to 337.

    The shift follows from the definition (T3). Move the reference point from the centre of mass C to a point O.
    With $c$ the vector from O to C, the tensor gains $m\,(c^{{\top}}c\,E - c\,c^{{\top}})$.
    Below, the tea tin has mass {_t["m"]} kg, radius {_t["r"]} m and height {_t["h"]} m (tabletop.py, line 23).

    The export then writes six numbers. MJCF `fullinertia` reads them by position: $M_{{11}}, M_{{22}}, M_{{33}}, M_{{12}}, M_{{13}}, M_{{23}}$
    ([XMLreference.rst, lines 2223 to 2228]({mujoco_doc("doc/XMLreference.rst", 2223, 2228)})).
    URDF names each number as an attribute, `ixx` to `izz`. It puts the centre of mass into `<origin>`.
    The sources are the [ROS 2 URDF guide, lines 112 to 130](https://github.com/ros2/ros2_documentation/blob/6c95872402aefa0ae767831e68b03684cd0f166e/source/Capabilities/Simulation/URDF/Adding-Physical-and-Collision-Properties-to-a-URDF-Model.rst#L112-L130)
    and the [urdfdom parser, lines 269 to 345](https://github.com/ros/urdfdom/blob/bfcf29f39cc3e0fa13e5572f36b4b8c42d4f5ce1/urdf_parser/src/link.cpp#L269-L345).
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, STATE, TangleLatex, mo):
    shift = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"m &= \note{m}{\tangle{m}}\ \text{kg} \\"
                r"I_O &= I_C + m\,\big(c^{\top} c\,E - c\,c^{\top}\big) \\"
                r"c &= \big(\note{cx}{\tangle{cx}},\ 0,\ \note{cz}{\tangle{cz}}\big)\ \text{m}"
                r"\end{aligned}"
            ),
            parameters={
                "m": {"value": 0.25, "min_value": 0.05, "max_value": 2.0, "step": 0.05, "digits": 2, "color": MODEL},
                "cx": {"value": 0.0, "min_value": -0.1, "max_value": 0.1, "step": 0.005, "digits": 3, "color": STATE},
                "cz": {"value": 0.06, "min_value": -0.1, "max_value": 0.15, "step": 0.005, "digits": 3, "color": STATE},
            },
            notes={
                "m": "mass of the tea tin",
                "cx": "sideways offset from O",
                "cz": "height above O",
            },
            theme="light",
        )
    )
    return (shift,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, shift):
    _v, _v0 = shift.values, shift.committed_values
    _t = tea_tin()
    shift_ic = cylinder_inertia(_v["m"], _t["r"], _t["h"])
    shift_io = parallel_axis(shift_ic, _v["m"], (_v["cx"], 0.0, _v["cz"]))
    _zs = np.linspace(-0.1, 0.15, 101)
    _rows = []
    for _z in _zs:
        _i = parallel_axis(shift_ic, _v["m"], (_v["cx"], 0.0, float(_z)))
        _rows += [{"cz": float(_z), "val": 1e4 * float(_i[0, 0]), "entry": "Ixx"},
                  {"cz": float(_z), "val": 1e4 * float(_i[1, 1]), "entry": "Iyy"},
                  {"cz": float(_z), "val": 1e4 * float(_i[2, 2]), "entry": "Izz"},
                  {"cz": float(_z), "val": 1e4 * float(_i[0, 2]), "entry": "Ixz"}]
    _ic0 = cylinder_inertia(_v0["m"], _t["r"], _t["h"])
    _before = [{"cz": float(_z), "val": 1e4 * float(parallel_axis(_ic0, _v0["m"], (_v0["cx"], 0.0, float(_z)))[0, 0])}
               for _z in _zs]
    _now = [{"cz": _v["cz"], "val": 1e4 * float(shift_io[k, l])} for k, l in [(0, 0), (1, 1), (2, 2), (0, 2)]]
    _plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            color: { legend: true, domain: ["Ixx", "Iyy", "Izz", "Ixz"],
                     range: ["#6f5cbd", "#a99be0", "#3b2c80", "#a23b78"] },
            y: { grid: true, label: "entry of I about O (10⁻⁴ kg m²)" },
            x: { label: "height of the centre of mass above O (m)" },
            marks: [
                Plot.ruleY([0]),
                Plot.ruleX([0], { stroke: "#444444", strokeDasharray: "2,3" }),
                Plot.line(before, { x: "cz", y: "val", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(rows, { filter: (d) => d.entry === "Iyy", x: "cz", y: "val", stroke: "entry", strokeWidth: 6 }),
                Plot.line(rows, { filter: (d) => d.entry !== "Iyy", x: "cz", y: "val", stroke: "entry", strokeWidth: 2 }),
                Plot.dot(now, { x: "cz", y: "val", fill: "#246bce", r: 4 }),
            ],
        })
        """,
        variables={"rows": _rows, "before": _before, "now": _now},
        width=620,
        height=300,
    )
    _six = ", ".join(f"{1e4 * x:.3f}" for x in mjcf_six(shift_io))
    _mixed = np.linalg.eigvalsh(from_mjcf_six(urdf_table_order(shift_io)))
    mo.vstack(
        [
            shift,
            _plot,
            mo.md(
                rf"""
                About the centre of mass: $I_{{xx}} = {1e4 * shift_ic[0, 0]:.3f}$ and $I_{{zz}} = {1e4 * shift_ic[2, 2]:.3f}$ (units of $10^{{-4}}$ kg m²).
                About O: $I_{{xx}} = {1e4 * shift_io[0, 0]:.3f}$, which is {shift_io[0, 0] / shift_ic[0, 0]:.2f} times the value about C.
                The export writes $I_C$ with `pos` $= c$. Writing $I_O$ instead would give, in MJCF order: {_six}.
                The URDF table order, read as `fullinertia`, has the smallest eigenvalue ${1e4 * _mixed.min():.3f}$: MuJoCo stops.
                Blue dots: your offset. Dashed gray: $I_{{xx}}$ before your last drag.
                """
            ),
        ],
        gap=0.6,
    )
    return shift_ic, shift_io


@app.cell(hide_code=True)
def _(mo, shift, shift_ic, shift_io):
    _v = shift.values
    mo.md(rf"""
    **Analogy.** A door swings on hinges at its edge. Spun about a line through its middle, the same push turns it faster.
    The tensor about the centre of mass belongs to that middle line: it is the smallest for every axis direction.

    **Do.** Predict first, then drag to check:

    1. Set both offsets to 0. Which tensor do you get?
    2. Drag $c_z$ from 0.06 to $-0.06$. Does $I_{{xx}}$ change?
    3. Make $c_x$ and $c_z$ both nonzero. Which off-diagonal entry appears, and with which sign?

    **Observe.** $I_{{xz}} = -m\,c_x c_z = {1e4 * shift_io[0, 2]:.3f} \times 10^{{-4}}$ kg m².
    $I_{{zz}}$ grows only with $c_x$: ${1e4 * shift_ic[2, 2]:.3f} \to {1e4 * shift_io[2, 2]:.3f}$.
    The URDF line of the export reads: `<inertia {urdf_inertia(shift_ic)}/>` with `<origin xyz="{_v["cx"]:.3g} 0 {_v["cz"]:.3g}"/>`.
    The export test checks the tin's smallest principal moment $m r^2 / 2$ within {100 * export_test_rtol():.1f} % (test_export_audit.py, line 41).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_inertia = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_inertia])
    return (check_inertia,)


@app.cell(hide_code=True)
def _(check_inertia, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_inertia.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    _b = box_fixture()
    mo.md(rf"""
    ## 3. Quaternion order, and a turned inertia tensor

    One rotation leaves the export in two orders. `scene.xml` writes `quat` as $(w, x, y, z)$, the MuJoCo order
    ([modeling.rst, lines 221 to 230]({mujoco_doc("doc/modeling.rst", 221, 230)})).
    `scene_layout.json` writes `orientation_xyzw` as $(x, y, z, w)$ (export.py, lines 194 to 196).
    What does a loader do when it takes one order for the other? The list still has length 1, so no check fails.
    The loader applies a different rotation (T2).

    The same rotation $R$ also turns the inertia tensor. A point $r$ of the body moves to $R\,r$.
    Put $R\,r$ into the definition (T3): the tensor about the centre of mass becomes $R\,I_C\,R^{{\top}}$.
    The entries change, but the eigenvalues stay. The MuJoCo compiler diagonalizes `fullinertia`.
    It keeps the eigenvalues as `body_inertia` and the principal axes as a quaternion
    ([XMLreference.rst, lines 2223 to 2228]({mujoco_doc("doc/XMLreference.rst", 2223, 2228)})).
    Below, the box of the synthetic scene has mass {_b["m"]} kg and half sizes {_b["half"]} m (tabletop.py, line 25).
    """)
    return


@app.cell(hide_code=True)
def _(STATE, TangleLatex, mo):
    turn = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"R &= R_z\big(\note{psi}{\tangle{psi}}^{\circ}\big)\,R_x\big(\note{beta}{\tangle{beta}}^{\circ}\big) \\"
                r"I_{\text{world}} &= R\,I_C\,R^{\top}"
                r"\end{aligned}"
            ),
            parameters={
                "psi": {"value": 30, "min_value": -180, "max_value": 180, "step": 1, "digits": 0, "color": STATE},
                "beta": {"value": 20, "min_value": -90, "max_value": 90, "step": 1, "digits": 0, "color": STATE},
            },
            notes={
                "psi": "turn about the vertical axis",
                "beta": "tilt about the x axis",
            },
            theme="light",
        )
    )
    return (turn,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, turn):
    _v, _v0 = turn.values, turn.committed_values
    _b = box_fixture()
    _quat = body_quat(_v["psi"], _v["beta"])
    _bad = misread(_quat)
    turn_err = turn_between(_bad, _quat)
    _ic = box_inertia(_b["m"], _b["half"])
    turn_world = quat_matrix(_quat) @ _ic @ quat_matrix(_quat).T
    _shape = []
    for _pose, _qq in [("true pose", _quat), ("misread pose", _bad)]:
        for _k, (_p, _r) in enumerate(box_edges(_qq, _b["half"])):
            for _view, (_a, _c) in [("top view (x, y)", (0, 1)), ("side view (x, z)", (0, 2))]:
                _key = f"{_pose}{_k}{_view}"
                _shape += [{"view": _view, "pose": _pose, "key": _key, "h": float(_p[_a]), "v": float(_p[_c])},
                           {"view": _view, "pose": _pose, "key": _key, "h": float(_r[_a]), "v": float(_r[_c])}]
    _box_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            color: { legend: true, domain: ["true pose", "misread pose"], range: ["#246bce", "#b45b1b"] },
            fx: { label: null, domain: ["top view (x, y)", "side view (x, z)"] },
            x: { domain: [-0.07, 0.07], label: "x (m)", ticks: 3 },
            y: { domain: [-0.07, 0.07], label: "y or z (m)", ticks: 5 },
            marks: [
                Plot.frame({ stroke: "#cccccc" }),
                Plot.line(shape, { fx: "view", x: "h", y: "v", z: "key", stroke: "pose", strokeWidth: 1.6 }),
            ],
        })
        """,
        variables={"shape": _shape},
        width=440,
        height=280,
    )
    _rows = []
    _names = [("Ixx", 0, 0), ("Iyy", 1, 1), ("Izz", 2, 2), ("Ixy", 0, 1), ("Ixz", 0, 2), ("Iyz", 1, 2)]
    for _psi in range(-180, 181, 5):
        _rq = quat_matrix(body_quat(_psi, _v["beta"]))
        _iw = _rq @ _ic @ _rq.T
        _rows += [{"psi": _psi, "val": 1e4 * float(_iw[_a, _c]), "entry": _n} for _n, _a, _c in _names]
    _eig = [{"val": 1e4 * float(e)} for e in np.linalg.eigvalsh(turn_world)]
    _tensor_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            color: { legend: true, domain: ["Ixx", "Iyy", "Izz", "Ixy", "Ixz", "Iyz"],
                     range: ["#3b2c80", "#6f5cbd", "#a99be0", "#a23b78", "#d27bb0", "#5f1f45"] },
            y: { grid: true, label: "entry (10⁻⁴ kg m²)" },
            x: { label: "ψ (degrees)", ticks: 5 },
            marks: [
                Plot.ruleY(eig, { y: "val", stroke: "#444444", strokeDasharray: "2,3" }),
                Plot.ruleX([psi0], { stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.ruleX([psi], { stroke: "#246bce", strokeWidth: 2 }),
                Plot.line(rows, { x: "psi", y: "val", stroke: "entry", strokeWidth: 1.8 }),
            ],
        })
        """,
        variables={"rows": _rows, "eig": _eig, "psi": _v["psi"], "psi0": _v0["psi"]},
        width=420,
        height=280,
    )
    _q = ", ".join(f"{x:.3f}" for x in _quat)
    _qx = ", ".join(f"{x:.3f}" for x in wxyz_to_xyzw(_quat))
    _six = ", ".join(f"{1e4 * x:.3f}" for x in mjcf_six(turn_world))
    _ev = ", ".join(f"{1e4 * x:.3f}" for x in np.linalg.eigvalsh(turn_world))
    mo.vstack(
        [
            turn,
            mo.hstack([_box_plot, _tensor_plot], justify="start", gap=1),
            mo.md(
                rf"""
                `quat` in `scene.xml`: ({_q}). `orientation_xyzw` in `scene_layout.json`: [{_qx}].
                A loader that reads the second list as $(w, x, y, z)$ is off by {turn_err:.1f}° (orange box).
                Right: the six entries of $R\,I_C\,R^{{\top}}$ as $\psi$ sweeps, at your tilt; MJCF order now: {_six}.
                Dotted gray: the eigenvalues {_ev}. Blue line: your $\psi$. Dashed gray: $\psi$ before your last drag.
                """
            ),
        ],
        gap=0.6,
    )
    return turn_err, turn_world


@app.cell(hide_code=True)
def _(mo, turn, turn_err, turn_world):
    _v = turn.values
    _worst = min(turn_between(misread(body_quat(p, 0.0)), body_quat(p, 0.0)) for p in range(-180, 181))
    mo.md(rf"""
    **Analogy.** A date like 03/04 means March 4 in one country and 3 April in another.
    Both readings are valid dates, so nothing warns you. Only the agreed order makes the date right.

    **Do.** Predict first, then drag to check:

    1. Set $\psi$ and $\beta$ to 0. Where does the misread box land?
    2. Drag $\psi$ with $\beta = 0$. Does the misread error ever fall below 100°?
    3. Drag $\beta$. Which entries of the tensor start to move?

    **Observe.** Now the misread is {turn_err:.1f}° away from the true pose.
    With $\beta = 0$, the error never falls below {_worst:.0f}° for any $\psi$ (test_layout_order_and_misread).
    The sum of the diagonal entries stays {1e4 * np.trace(turn_world):.3f}, like the sum of the eigenvalues.
    The kitchen bulldozer has `quaternion_wxyz` [1, 0, 0, 0] (segment_assets.py, line 174).
    So its layout row holds [0, 0, 0, 1].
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
            "Derivation: why the naive rule grows the length": mo.md(r"""
            Why look at the length? A turn is a unit quaternion (T2), so any rule must keep the length 1.
            The naive rule adds $\Delta t\,\dot q$ with $\dot q = \tfrac{1}{2}\, q \otimes (0, \omega)$.
            Why does this sum grow? Multiplication by a unit quaternion keeps dot products. So
            $\langle q,\ q \otimes p \rangle = \lVert q\rVert^2 \langle 1, p \rangle = \lVert q\rVert^2\, p_w$, and $p_w = 0$ for $p = (0, \omega)$.
            The step stands at a right angle to $q$. Pythagoras then gives
            $\lVert q_{k+1}\rVert^2 = \lVert q_k\rVert^2 \big(1 + (\Delta t\,\lVert\omega\rVert/2)^2\big)$.
            After $n$ steps the length is $(1 + (\Delta t\,\lVert\omega\rVert/2)^2)^{n/2}$.
            The test `test_naive_length_matches_the_closed_form` runs the steps and compares.
            The MuJoCo rule multiplies by a unit quaternion instead. Its length stays 1 up to rounding, and it normalizes after each step.
            `test_mujoco_rule_turns_by_rate_times_time` checks that 5000 small turns equal one turn by $\lVert\omega\rVert\,T$.
            """),
            "Derivation: the parallel-axis shift": mo.md(r"""
            Why shift at all? trimesh integrates about one point, but MJCF wants the tensor about the centre of mass.
            Start from the definition (T3) about O. Write each position as $r_O = c + r_C$, with $c$ from O to the centre of mass.
            Expand $r_O^{\top} r_O\,E - r_O r_O^{\top}$. It gives the terms in $r_C$ alone, the terms in $c$ alone, and mixed terms.
            Why do the mixed terms vanish? Each one holds $\int \rho\, r_C\, dV$, and that integral is zero at the centre of mass.
            What stays is $I_O = I_C + m\,(c^{\top} c\,E - c\,c^{\top})$.
            The added matrix is positive semidefinite, so $I_C$ is the smallest tensor for every axis.
            `test_parallel_axis_matches_the_definition` checks the identity on 2000 seeded point masses.
            `test_cylinder_inertia_on_a_grid` checks the closed form of the tin on a polar grid.
            """),
            "Derivation: turning a tensor keeps its eigenvalues": mo.md(r"""
            Why does the tensor turn at all? Its definition (T3) holds the positions $r$, and a turn moves every $r$ to $R\,r$.
            Insert $R\,r$: $(R r)^{\top}(R r) = r^{\top} r$ and $(R r)(R r)^{\top} = R\, r\, r^{\top} R^{\top}$.
            Since $E = R\,E\,R^{\top}$, the integral becomes $R\,I_C\,R^{\top}$.
            Why do the eigenvalues stay? If $I v = \lambda v$, then $(R I R^{\top})(R v) = \lambda\,(R v)$.
            So the same $\lambda$ belongs to the turned axis $R v$.
            `test_turned_tensor_matches_turned_points` checks both claims on seeded points.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.vstack(
        [
            mo.md(r"""
            ## 4. Teach back

            **Teach back.** The bulldozer has `quat="1 0 0 0"` in `scene.xml` and [0, 0, 0, 1] in `scene_layout.json`.
            Explain why both lists describe one pose. Then say what a loader shows if it reads the second list as $(w, x, y, z)$.
            """),
            mo.accordion({"Answer": mo.md(r"""
            Both lists hold the identity turn. MJCF puts $w$ first, the layout puts it last (export.py, lines 194 to 196).
            Read as $(w, x, y, z)$, the layout list has $w = 0$ and axis $z$: a half turn about the vertical axis.
            """)}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread section 3 and the truth T2.
            Then read the MuJoCo section on frame orientations, `doc/modeling.rst`, lines 212 to 233.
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
