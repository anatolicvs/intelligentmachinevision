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
def code():
    """Constants of the code that this notebook explains, with the file that sets each one."""
    return {
        "dot_fallback": 0.9995,       # real2sim2real/robots/tidybot.py, slerp: straight blend above this dot product
        "angular_speed": 1.0,         # real2sim2real/robots/tidybot.py, Expert.ANGULAR_SPEED in rad/s
        "control_hz": 10.0,           # real2sim2real/robots/tidybot.py, CONTROL_HZ
        "cam_rise": 0.6,              # real2sim2real/robots/tidybot.py, exterior_camera: eye z = table z + 0.6 * distance
        "cam_side_deg": 35.0,         # real2sim2real/robots/tidybot.py, exterior_camera: 35 degrees to the side
        "tilts_deg": (0.0, 15.0, 30.0, 45.0, 60.0),  # real2sim2real/robots/tidybot.py, TILTS_DEG
        "shoulder_m": 0.49,           # real2sim2real/robots/tidybot.py, docstring of Expert: shoulder height
    }


@app.function
def measured():
    """Measured numbers. Source: real2sim2real/results/tidybot_expert_synthetic.json, keys named per line."""
    return {
        "tilt_recorded": {0: 0, 15: 0, 30: 24, 45: 16, 60: 10},  # recorded_seeds_0_49.tilt_deg_counts
        "tilt_heldout": {0: 0, 15: 0, 30: 90, 45: 59, 60: 51},   # heldout_seeds_1000_1199.tilt_deg_counts
        "episodes_recorded": 50,                                  # recorded_seeds_0_49.episodes
        "episodes_heldout": 200,                                  # heldout_seeds_1000_1199.episodes
        "table_z_m": 0.74,                                        # goal_region.z (0.7400000095), the table top
    }


@app.function
def axis_from_tilt(beta_deg):
    """Unit axis tilted by beta degrees from straight up toward +x: (sin beta, 0, cos beta)."""
    b = math.radians(beta_deg)
    return np.array([math.sin(b), 0.0, math.cos(b)])


@app.function
def quat_from_axis_angle(axis, angle):
    """Unit quaternion (w, x, y, z) = (cos(angle/2), sin(angle/2) u) of a turn by `angle` radians about `axis`."""
    u = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    return np.r_[math.cos(angle / 2.0), math.sin(angle / 2.0) * u]


@app.function
def quat2mat(q):
    """Rotation matrix of a unit quaternion (w, x, y, z), the convention of MuJoCo (mju_quat2Mat)."""
    w, x, y, z = np.asarray(q, dtype=float)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


@app.function
def rodrigues(axis, angle):
    """Rotation matrix by Rodrigues' formula: I + sin(a) K + (1 - cos(a)) K^2, K = cross-product matrix of u."""
    u = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    k = np.array([[0.0, -u[2], u[1]], [u[2], 0.0, -u[0]], [-u[1], u[0], 0.0]])
    return np.eye(3) + math.sin(angle) * k + (1.0 - math.cos(angle)) * (k @ k)


@app.function
def mat2quat(R):
    """A unit quaternion of the rotation matrix R (Shepperd's method). Its sign is either one: q and -q."""
    R = np.asarray(R, dtype=float)
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    k = int(np.argmax([tr, R[0, 0], R[1, 1], R[2, 2]]))
    if k == 0:
        w = 0.5 * math.sqrt(1.0 + tr)
        q = [w, (R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w)]
    elif k == 1:
        x = 0.5 * math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        q = [(R[2, 1] - R[1, 2]) / (4 * x), x, (R[0, 1] + R[1, 0]) / (4 * x), (R[0, 2] + R[2, 0]) / (4 * x)]
    elif k == 2:
        y = 0.5 * math.sqrt(1.0 - R[0, 0] + R[1, 1] - R[2, 2])
        q = [(R[0, 2] - R[2, 0]) / (4 * y), (R[0, 1] + R[1, 0]) / (4 * y), y, (R[1, 2] + R[2, 1]) / (4 * y)]
    else:
        z = 0.5 * math.sqrt(1.0 - R[0, 0] - R[1, 1] + R[2, 2])
        q = [(R[1, 0] - R[0, 1]) / (4 * z), (R[0, 2] + R[2, 0]) / (4 * z), (R[1, 2] + R[2, 1]) / (4 * z), z]
    q = np.array(q)
    return q / np.linalg.norm(q)


@app.function
def rotvec(R):
    """Axis times angle of the rotation R, as robots/tidybot.py rotvec: flip to w >= 0, angle 2 atan2(|v|, w)."""
    q = mat2quat(R)
    if q[0] < 0:
        q = -q
    s = float(np.linalg.norm(q[1:]))
    if s < 1e-12:
        return np.zeros(3)
    return q[1:] / s * 2.0 * math.atan2(s, q[0])


@app.function
def slerp(q0, q1, t):
    """Spherical blend of two unit quaternions, as robots/tidybot.py slerp (short way, straight blend near 1)."""
    q0, q1 = np.asarray(q0, dtype=float), np.asarray(q1, dtype=float)
    d = float(q0 @ q1)
    if d < 0:
        q1, d = -q1, -d
    if d > code()["dot_fallback"]:
        q = q0 + t * (q1 - q0)
        return q / np.linalg.norm(q)
    th = math.acos(d)
    return (math.sin((1 - t) * th) * q0 + math.sin(t * th) * q1) / math.sin(th)


@app.function
def nlerp(q0, q1, t):
    """Straight-line blend of the four numbers, then scaled back to length 1 (same short-way flip as slerp)."""
    q0, q1 = np.asarray(q0, dtype=float), np.asarray(q1, dtype=float)
    if float(q0 @ q1) < 0:
        q1 = -q1
    q = q0 + t * (q1 - q0)
    return q / np.linalg.norm(q)


@app.function
def signed_angle(q, axis):
    """Signed turn angle in radians of a unit quaternion whose vector part lies along `axis`: 2 atan2(v . u, w)."""
    return 2.0 * math.atan2(float(np.dot(q[1:], axis)), float(q[0]))


@app.function
def turn_angle(q0, q1):
    """Angle in radians of the shortest turn from q0 to q1, between 0 and pi.

    It equals 2 arccos(|q0 . q1|); the form 4 atan2(|q0 - q1|, |q0 + q1|) keeps its digits for small turns.
    """
    q0, q1 = np.asarray(q0, dtype=float), np.asarray(q1, dtype=float)
    if float(q0 @ q1) < 0:
        q1 = -q1
    return 4.0 * math.atan2(float(np.linalg.norm(q0 - q1)), float(np.linalg.norm(q0 + q1)))


@app.function
def covered(phi_deg, t, how):
    """Angle covered in degrees at blend fraction t on the way from no turn to a turn by phi about one axis."""
    u = np.array([0.0, 0.0, 1.0])
    q0, q1 = np.array([1.0, 0.0, 0.0, 0.0]), quat_from_axis_angle(u, math.radians(phi_deg))
    q = slerp(q0, q1, t) if how == "slerp" else nlerp(q0, q1, t)
    return math.degrees(signed_angle(q, u))


@app.function
def nlerp_peak_ratio(phi):
    """Peak turning speed of normalized lerp over its mean speed, for a shortest turn of phi radians: 4 tan(phi/4) / phi."""
    return 4.0 * math.tan(phi / 4.0) / phi


@app.function
def fallback_turn_deg():
    """Turn angle in degrees at which the dot product of two unit quaternions equals the slerp fallback 0.9995."""
    return math.degrees(2.0 * math.acos(code()["dot_fallback"]))


@app.function
def look_at_frame(eye, target, up=(0.0, 0.0, 1.0)):
    """Columns x, y, z of a camera that looks from eye to target along its -z axis (robots/tidybot.py look_at_quat).

    Returns None when up x z is the zero vector (the camera looks straight up or down).
    """
    z = np.asarray(eye, dtype=float) - np.asarray(target, dtype=float)
    z = z / np.linalg.norm(z)
    x = np.cross(np.asarray(up, dtype=float), z)
    if np.linalg.norm(x) < 1e-9:
        return None
    x = x / np.linalg.norm(x)
    return np.c_[x, np.cross(z, x), z]


@app.function
def grasp_frame(closing_axis, tilt_dir, alpha):
    """Rotation of the grip site, as robots/tidybot.py grasp_frame: z = approach tilted by alpha, x = closing axis."""
    u = np.r_[np.asarray(tilt_dir, dtype=float)[:2], 0.0]
    u = u / np.linalg.norm(u)
    z = math.sin(alpha) * u + math.cos(alpha) * np.array([0.0, 0.0, -1.0])
    x = np.r_[np.asarray(closing_axis, dtype=float)[:2], 0.0]
    x = x - z * (x @ z)
    x = x / np.linalg.norm(x)
    return np.c_[x, np.cross(z, x), z]


@app.function
def project(points, az_deg=30.0, el_deg=20.0):
    """Page coordinates (right, up) of 3D points seen from azimuth az and elevation el (an oblique view)."""
    a, e = math.radians(az_deg), math.radians(el_deg)
    right = np.array([-math.sin(a), math.cos(a), 0.0])
    up = np.array([-math.sin(e) * math.cos(a), -math.sin(e) * math.sin(a), math.cos(e)])
    p = np.atleast_2d(np.asarray(points, dtype=float))
    return np.c_[p @ right, p @ up]


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("What do the four numbers of a unit quaternion store?",
         "w = cos(theta/2) and v = sin(theta/2) u: the axis u and half the angle theta of one turn."),
        ("Why do q and -q give the same orientation?",
         "The turn q p q* uses q twice, so the two minus signs cancel. A full turn of 360 degrees takes q to -q."),
        ("How does rotvec in robots/tidybot.py read a turn back from a matrix?",
         "Matrix to quaternion, flip to w >= 0, then angle 2 atan2(|v|, w) and axis v / |v|. It returns axis times angle."),
        ("What does slerp do better than a straight blend that we scale back to length 1?",
         "It turns at an even rate: the angle grows in proportion to t. The straight blend turns fastest in the middle."),
        ("When does slerp flip q1, and when does it blend in a straight line?",
         "Flip when q0 . q1 < 0, so it turns the short way. Straight blend when the dot is above 0.9995, a turn below 3.6 degrees."),
        ("How does look_at_quat build a camera frame from an eye and a target?",
         "z = (eye - target) scaled to length 1, x = up x z scaled to length 1, y = z x x. The camera looks along -z."),
        ("When does the look-at construction fail, and why does the code never meet it?",
         "When the camera looks straight up or down: up x z is zero. The camera always stands to the side of the table."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Every turn has one axis",
         "Euler's rotation theorem: every turn about a fixed point is a turn about one axis, by one angle."),
        ("T2", "Quaternion: axis and half angle",
         r"The unit quaternion $q = (\cos\frac{\theta}{2},\ \sin\frac{\theta}{2}\,u)$ turns every vector $p$ "
         r"to $q\,p\,q^*$: a turn by $\theta$ about the unit axis $u$."),
        ("T3", "Matrix columns are the turned axes",
         "The columns of a rotation matrix are the turned x, y and z axes. "
         "Each has length 1, and each pair stands at a right angle."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("Q", "Four numbers, two signs", ["T1", "T2"]),
        ("S", "Slerp turns at even speed", ["Q"]),
        ("L", "Look-at frame from crosses", ["T3"]),
        ("G", "Smooth hand turn for IK", ["S", "L"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "You turn the x axis by 90° about the z axis, counterclockwise seen from above. Where does it point?",
         "Along the y axis", ["Along the z axis", "Along minus the y axis", "Along the x axis, unchanged"],
         "A turn about z moves x toward y and keeps z in place. Minus y is the clockwise turn. "
         "If this was new, read [Rotations and transforms](../foundations/02_rotations_transforms.py), section 1."),
        ("footing", "Two unit vectors stand at a right angle. What is their dot product?",
         "0", ["1", "-1", "0.5"],
         "The dot product is the cosine of the angle between two unit vectors, and cos 90° = 0. "
         "The answer 1 belongs to two parallel vectors. "
         "If this was new, read [Rotations and transforms](../foundations/02_rotations_transforms.py), section 1."),
        ("footing", "What is the cross product x × y of the x axis and the y axis?",
         "The z axis", ["Minus the z axis", "The zero vector", "The x axis"],
         "The cross product stands at a right angle to both inputs, with the right-hand rule: x × y = z. "
         "Minus z is y × x; the zero vector belongs to two parallel vectors. "
         "If this was new, read [Rotations and transforms](../foundations/02_rotations_transforms.py), section 3."),
        (1, "The hand turns by 360° about some axis. What is w = cos(θ/2) of its quaternion?",
         "-1", ["1", "0", "0.5"],
         "Half of 360° is 180°, and cos 180° = -1: q became -q. The answer 1 uses the full angle. "
         "Both q and -q stand for the same orientation (T2), so the hand looks as before."),
        (1, "q and -q go into quat2mat. How do the two matrices compare?",
         "They are equal", ["They turn the opposite way", "One turns by twice the angle"],
         "Each entry of the matrix multiplies two numbers of q, so the minus signs cancel. "
         "An opposite turn needs -u with the same w, which is another quaternion."),
        (2, "Two orientations differ by a turn of 180°. Normalized lerp has a peak speed of how many times its mean?",
         "1.27 times", ["1.00 times", "2.00 times", "0.50 times"],
         "The peak ratio is 4 tan(φ/4) / φ = 4 / π for φ = 180°. The answer 1.00 holds for slerp only. "
         "Normalized lerp rushes through the middle of the turn."),
        (2, "The dot product of q0 and q1 is -0.8. Which way does slerp turn?",
         "The short way, after it flips q1", ["The long way, past 180°", "In a straight line, then it scales"],
         "A negative dot means the long way round. Slerp flips q1 to -q1, the same orientation (T2), "
         "and turns the short way. The straight blend acts only for a dot above 0.9995."),
        (3, "A camera at (0, 0, 2) looks straight down at the origin. What is up × z?",
         "The zero vector", ["The x axis", "The y axis", "Minus the z axis"],
         "Here z = (0, 0, 1) is parallel to up, and the cross product of two parallel vectors is zero. "
         "Scaling it to length 1 divides by zero, so look-at needs a camera off to the side."),
        (3, "The approach axis leans α = 60° away from straight down. How long is its downward part?",
         "0.50", ["0.87", "0.60", "1.00"],
         "The downward part is cos α = cos 60° = 0.50. The answer 0.87 is sin 60°, the sideways part."),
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


# flow figure: begin (generated by interactive_math/real2sim2real/robot_policy_flows.py, do not edit)
@app.function
def flow_svg():
    """The tile flow picture of this notebook (tools/flow_figure.py style)."""
    return """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 110 1210 278" width="100%" style="max-width:1210px;height:auto" role="img" aria-labelledby="r2s51-turn-title r2s51-turn-desc">
<title id="r2s51-turn-title">From a target point to a smooth turn</title>
<desc id="r2s51-turn-desc">A target point fixes a look-at frame for the camera or the grasp. The start and the end orientation become quaternions. Slerp turns from one to the other at an even rate, one tick at a time.</desc>
<defs><marker id="r2s51-turn-head" viewBox="0 0 12 12" refX="11" refY="6" markerWidth="12" markerHeight="12" markerUnits="userSpaceOnUse" orient="auto"><path d="M0 0 L12 6 L0 12 Z" fill="#1b1b1b"/></marker></defs>
<rect y="110" width="100%" height="100%" fill="#ffffff"/>
<line x1="185.0" y1="210.0" x2="301.0" y2="210.0" stroke="#1b1b1b" stroke-width="3" marker-end="url(#r2s51-turn-head)"/>
<line x1="425.0" y1="210.0" x2="541.0" y2="210.0" stroke="#1b1b1b" stroke-width="3" marker-end="url(#r2s51-turn-head)"/>
<line x1="665.0" y1="210.0" x2="781.0" y2="210.0" stroke="#1b1b1b" stroke-width="3" marker-end="url(#r2s51-turn-head)"/>
<line x1="905.0" y1="210.0" x2="1031.0" y2="210.0" stroke="#1b1b1b" stroke-width="3" marker-end="url(#r2s51-turn-head)"/>
<rect x="65.0" y="150.0" width="120" height="120" fill="#db6a2a"/>
<g transform="translate(84.2 169.2) scale(0.8160)"><g fill="none" stroke="#fff" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"><circle cx="50" cy="50" r="38"/><circle cx="50" cy="50" r="24"/><circle cx="50" cy="50" r="9" fill="#fff"/><path d="M50 50 L88 12 M76 12 H88 V24" stroke-width="5"/></g></g>
<text x="125" y="310.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="24" font-weight="400" fill="#1b1b1b" text-anchor="middle">Target point</text>
<text x="125" y="338.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="18" font-weight="400" fill="#5b5b5b" text-anchor="middle">what to face</text>
<rect x="305.0" y="150.0" width="120" height="120" fill="#f2b200"/>
<g transform="translate(324.2 169.2) scale(0.8160)"><g fill="none" stroke="#fff" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"><path d="M10 32 H32 L40 20 H60 L68 32 H90 V82 H10 Z"/><circle cx="50" cy="56" r="17" fill="#f2b200"/><circle cx="50" cy="56" r="7"/><path d="M76 42 H82" stroke-width="4"/></g></g>
<text x="365" y="310.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="24" font-weight="400" fill="#1b1b1b" text-anchor="middle">Look-at frame</text>
<text x="365" y="338.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="18" font-weight="400" fill="#5b5b5b" text-anchor="middle">camera, grasp</text>
<rect x="545.0" y="150.0" width="120" height="120" fill="#f2b200"/>
<g transform="translate(564.2 169.2) scale(0.8160)"><g stroke="none"><rect x="44" y="6" width="12" height="18" rx="2" fill="#fff" transform="rotate(0 50 50)"/><rect x="44" y="6" width="12" height="18" rx="2" fill="#fff" transform="rotate(45 50 50)"/><rect x="44" y="6" width="12" height="18" rx="2" fill="#fff" transform="rotate(90 50 50)"/><rect x="44" y="6" width="12" height="18" rx="2" fill="#fff" transform="rotate(135 50 50)"/><rect x="44" y="6" width="12" height="18" rx="2" fill="#fff" transform="rotate(180 50 50)"/><rect x="44" y="6" width="12" height="18" rx="2" fill="#fff" transform="rotate(225 50 50)"/><rect x="44" y="6" width="12" height="18" rx="2" fill="#fff" transform="rotate(270 50 50)"/><rect x="44" y="6" width="12" height="18" rx="2" fill="#fff" transform="rotate(315 50 50)"/><circle cx="50" cy="50" r="28" fill="#fff"/><circle cx="50" cy="50" r="12" fill="#f2b200"/></g></g>
<text x="605" y="310.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="24" font-weight="400" fill="#1b1b1b" text-anchor="middle">Quaternions</text>
<text x="605" y="338.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="18" font-weight="400" fill="#5b5b5b" text-anchor="middle">axis, half angle</text>
<rect x="785.0" y="150.0" width="120" height="120" fill="#f2b200"/>
<g transform="translate(804.2 169.2) scale(0.8160)"><g fill="none" stroke="#fff" stroke-linecap="round"><path d="M12 88 C30 88 32 60 50 58 S70 30 90 28" stroke-width="3" opacity=".7"/><path d="M12 80 C28 80 28 52 46 50 S66 22 88 20" stroke-width="5" stroke-dasharray="9 7"/><circle cx="12" cy="80" r="7" fill="#fff"/><circle cx="46" cy="50" r="7" fill="#fff"/><circle cx="88" cy="20" r="7" fill="#fff"/></g></g>
<text x="845" y="310.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="24" font-weight="400" fill="#1b1b1b" text-anchor="middle">Slerp</text>
<text x="845" y="338.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="18" font-weight="400" fill="#5b5b5b" text-anchor="middle">even turning</text>
<rect x="1035.0" y="160.0" width="100" height="100" fill="#5ba829"/>
<g transform="translate(1051.0 176.0) scale(0.6800)"><g fill="none" stroke="#fff" stroke-width="5" stroke-linecap="round"><ellipse cx="50" cy="22" rx="30" ry="10"/><path d="M20 22 V76 C20 90 80 90 80 76 V22"/><path d="M20 40 C20 54 80 54 80 40"/><path d="M20 58 C20 72 80 72 80 58"/></g></g>
<text x="1085" y="310.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="24" font-weight="400" fill="#1b1b1b" text-anchor="middle">Hand path</text>
<text x="1085" y="338.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="18" font-weight="400" fill="#5b5b5b" text-anchor="middle">for the IK</text>
</svg>
"""
# flow figure: end


@app.function
def test_flow_figure_is_current():
    # flow_svg() must equal a fresh render of its spec in robot_policy_flows.py (same folder).
    import importlib.util
    import pathlib
    path = pathlib.Path(__file__).resolve().parent / "robot_policy_flows.py"
    if not path.exists():
        return
    spec = importlib.util.spec_from_file_location("robot_policy_flows", path)
    flows = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(flows)
    assert flows.svg("51_rotations_quaternions") == flow_svg()


@app.function
def test_quat2mat_equals_rodrigues_and_ignores_the_sign():
    # Independent route: Rodrigues' formula from the axis and the full angle. Seeded axes and angles,
    # exact identities up to round-off: a correct helper never fails (false-failure probability 0).
    rng = np.random.default_rng(1)
    for _ in range(200):
        u, a = rng.normal(size=3), rng.uniform(-2 * math.pi, 2 * math.pi)
        q = quat_from_axis_angle(u, a)
        assert np.allclose(quat2mat(q), rodrigues(u, a), atol=1e-12)
        assert np.array_equal(quat2mat(q), quat2mat(-q))
        R = quat2mat(q)
        assert np.allclose(R.T @ R, np.eye(3), atol=1e-12) and abs(np.linalg.det(R) - 1) < 1e-12


@app.function
def test_rotvec_returns_the_axis_and_the_angle():
    # rotvec(Rodrigues(u, a)) = a u for 0 < a < pi; a turn past pi comes back as the shorter turn about -u.
    rng = np.random.default_rng(2)
    for _ in range(200):
        u = rng.normal(size=3)
        u /= np.linalg.norm(u)
        a = rng.uniform(1e-3, math.pi - 1e-3)
        assert np.allclose(rotvec(rodrigues(u, a)), a * u, atol=1e-9)
        assert np.allclose(rotvec(rodrigues(u, 2 * math.pi - a)), -a * u, atol=1e-9)
    assert np.allclose(rotvec(rodrigues([0, 0, 1], 2 * math.pi)), 0.0, atol=1e-12)


@app.function
def test_slerp_angle_grows_in_proportion_to_t():
    # The angle from q0 to slerp(q0, q1, t) equals t times the whole turn, for any axis and t.
    rng = np.random.default_rng(3)
    for _ in range(100):
        q0 = quat_from_axis_angle(rng.normal(size=3), rng.uniform(0, 2 * math.pi))
        q1 = quat_from_axis_angle(rng.normal(size=3), rng.uniform(0, 2 * math.pi))
        whole = turn_angle(q0, q1)
        if whole < math.radians(5):
            continue
        for t in np.linspace(0, 1, 11):
            assert abs(turn_angle(q0, slerp(q0, q1, t)) - t * whole) < 1e-9


@app.function
def test_nlerp_peak_speed_by_finite_differences():
    # Central differences of the covered angle, on a fine grid of t, against 4 tan(phi/4) / phi.
    for phi_deg in (30.0, 90.0, 150.0, 180.0):
        h = 1e-5
        speeds = [(covered(phi_deg, t + h, "nlerp") - covered(phi_deg, t - h, "nlerp")) / (2 * h)
                  for t in np.linspace(0.01, 0.99, 99)]
        assert abs(max(speeds) / phi_deg - nlerp_peak_ratio(math.radians(phi_deg))) < 1e-6
        assert int(np.argmax(speeds)) == 49  # the peak sits at t = 0.5


@app.function
def test_slerp_between_q_and_minus_q_stays_still():
    # q and -q are one orientation: after the flip the dot is 1, and every t returns q itself.
    q = quat_from_axis_angle([1.0, 2.0, 3.0], 1.1)
    for t in np.linspace(0, 1, 11):
        assert np.allclose(slerp(q, -q, t), q, atol=1e-15)


@app.function
def test_look_at_and_grasp_frames_are_rotations():
    # Orthonormal columns, determinant +1, and -z points from the eye to the target. Seeded, exact identities.
    rng = np.random.default_rng(4)
    for _ in range(200):
        eye, target = rng.normal(size=3) * 2, rng.normal(size=3)
        F = look_at_frame(eye, target)
        assert np.allclose(F.T @ F, np.eye(3), atol=1e-12) and abs(np.linalg.det(F) - 1) < 1e-12
        view = (target - eye) / np.linalg.norm(target - eye)
        assert np.allclose(-F[:, 2], view, atol=1e-12)
        assert abs(F[2, 0]) < 1e-12  # x lies flat: the image is not rolled
        alpha = rng.uniform(0, math.radians(80))
        G = grasp_frame(rng.normal(size=2), rng.normal(size=2), alpha)
        assert np.allclose(G.T @ G, np.eye(3), atol=1e-12) and abs(np.linalg.det(G) - 1) < 1e-12
        assert abs(-G[2, 2] - math.cos(alpha)) < 1e-12  # the downward part of the approach is cos(alpha)
    assert look_at_frame([0, 0, 2], [0, 0, 0]) is None


@app.function
def test_measured_tilt_counts():
    # The counts add up to the episodes, and no plan used a tilt below 30 degrees (docstring of Expert).
    m = measured()
    for counts, n in ((m["tilt_recorded"], m["episodes_recorded"]), (m["tilt_heldout"], m["episodes_heldout"])):
        assert sum(counts.values()) == n
        assert counts[0] == counts[15] == 0
        assert set(counts) == {int(t) for t in code()["tilts_deg"]}


@app.function
def test_quiz_answers():
    # Footing: R_z(90) e_x = e_y; dot of perpendicular unit vectors; x cross y = z.
    assert np.allclose(rodrigues([0, 0, 1], math.pi / 2) @ [1, 0, 0], [0, 1, 0], atol=1e-15)
    assert np.dot([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]) == 0.0
    assert np.array_equal(np.cross([1, 0, 0], [0, 1, 0]), [0, 0, 1])
    # Section 1: w = -1 at 360 degrees; q and -q give equal matrices.
    assert abs(quat_from_axis_angle([0, 0, 1], 2 * math.pi)[0] + 1.0) < 1e-15
    q = quat_from_axis_angle([0.3, -0.2, 0.9], 0.7)
    assert np.array_equal(quat2mat(q), quat2mat(-q))
    # Section 2: peak ratio 4 / pi = 1.27 at 180 degrees, and 1 for slerp; the flip on a negative dot.
    assert f"{nlerp_peak_ratio(math.pi):.2f}" == "1.27"
    q0, q1 = np.array([1.0, 0, 0, 0]), np.array([-0.8, 0.6, 0, 0])
    assert turn_angle(q0, slerp(q0, q1, 1.0)) < math.pi / 2 + 1e-12
    assert abs(turn_angle(q0, q1) - 2 * math.acos(0.8)) < 1e-12
    # Section 3: up x z = 0 for a camera straight above; cos 60 = 0.50, sin 60 = 0.87.
    assert look_at_frame([0, 0, 2], [0, 0, 0]) is None
    G = grasp_frame([0, 1], [1, 0], math.radians(60))
    assert f"{-G[2, 2]:.2f}" == "0.50" and f"{G[0, 2]:.2f}" == "0.87"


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
    DATA = {"light": "#147a68", "dark": "#5ed5bd"}
    WEIGHT = {"light": "#a23b78", "dark": "#f08bc2"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    return DATA, MODEL, ObservablePlot, STATE, TangleLatex, WEIGHT, mo


@app.cell(hide_code=True)
def _(mo):
    mo.vstack(
        [
            mo.md(r"""
            # Turning without fear: quaternions, slerp and a frame that looks at a point

            **Analogy.** Turn a doorknob. It turns about one line, by one angle.
            Now turn your head to look at a friend. Your nose points at the friend, and your head stays level.

            TidyBot is a robot with a wheeled base and one arm. Its hand must face the tea tin from a slant.
            Then the hand must turn smoothly on its way to the goal.
            The way a thing faces is its orientation. The code needs three tools for orientations.
            A quaternion stores one orientation in four numbers. Slerp turns from one quaternion to another at an even rate.
            A look-at frame turns a camera or a hand toward a point.
            """),
            mo.Html(flow_svg()),
            mo.md(r"""
            Read the picture from left to right. A target point gives a frame, and the frame becomes a quaternion.
            Slerp cuts the turn into even ticks for the arm solver.

            | Where this idea lives in the repository | File |
            |---|---|
            | `rotvec`, `slerp`, `look_at_quat` | [`real2sim2real/robots/tidybot.py`](../../real2sim2real/robots/tidybot.py), lines 69 to 98 |
            | `exterior_camera`, `grasp_frame` | [`real2sim2real/robots/tidybot.py`](../../real2sim2real/robots/tidybot.py), lines 277 to 296 and 365 to 373 |
            | The expert: tilt choice and moves | [`real2sim2real/robots/tidybot.py`](../../real2sim2real/robots/tidybot.py), `Expert.plan` and `Expert.run` |
            | The same tools on the G1 humanoid | [`real2sim2real/robots/g1.py`](../../real2sim2real/robots/g1.py), `ArmIK` and `Expert.run` |
            | Measured tilt counts | [`real2sim2real/results/tidybot_expert_synthetic.json`](../../real2sim2real/results/tidybot_expert_synthetic.json) |

            | Notebooks that go deeper | Topic |
            |---|---|
            | [Rotations and transforms](../foundations/02_rotations_transforms.py) | turns in 2D and 3D, why the order of turns matters |
            | [Moving the hand to a point](52_hand_to_point_ik.py) | the arm solver that follows the turned frames |
            | [Soft motors](53_soft_motors_pd.py) | the smoothstep that sets the pace of each move |
            """),
        ]
    )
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
    ## 1. A quaternion: one axis and half the angle

    The hand must turn from one orientation to another. How do we write an orientation down?
    A rotation matrix has 9 numbers, but a turn has only 3 free choices.
    Euler found a shorter description (T1). Every turn is a turn about one axis, by one angle.
    The axis is the line that stays in place.
    A quaternion stores that axis and that angle in 4 numbers (T2).
    Its first number is $w = \cos(\theta/2)$. The other three are $v = \sin(\theta/2)\,u$.
    Why half the angle? The turn $q\,p\,q^*$ uses $q$ twice, so each copy carries half.

    **Analogy.** A clock hand turns about the pin at the centre of the clock.
    The pin is the axis. The sweep of the hand is the angle.
    """)
    return


@app.cell(hide_code=True)
def _(ObservablePlot, mo, quat):
    _th, _be = quat.values["theta"], quat.values["beta"]
    _u = axis_from_tilt(_be)
    q_now = quat_from_axis_angle(_u, math.radians(_th))
    _half = math.radians(_th) / 2
    _arc = [{"x": math.cos(s), "y": math.sin(s)} for s in np.linspace(0, _half, 60)]
    _circle = [{"x": math.cos(s), "y": math.sin(s)} for s in np.linspace(0, 2 * math.pi, 121)]
    _pts = [{"x": math.cos(_half), "y": math.sin(_half), "c": "#246bce", "t": "q"},
            {"x": -math.cos(_half), "y": -math.sin(_half), "c": "#888888", "t": "-q"}]
    circle_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 36, marginBottom: 36, marginTop: 14, marginRight: 14,
            color: { type: "identity" },
            x: { domain: [-1.3, 1.3], label: "w = cos(θ/2)", ticks: 5 },
            y: { domain: [-1.3, 1.3], label: "sin(θ/2), along u", ticks: 5 },
            marks: [
                Plot.ruleX([0], { stroke: "#dddddd" }), Plot.ruleY([0], { stroke: "#dddddd" }),
                Plot.line(circle, { x: "x", y: "y", stroke: "#bbbbbb", strokeDasharray: "4,4" }),
                Plot.line(arc, { x: "x", y: "y", stroke: "#246bce", strokeWidth: 3 }),
                Plot.link(pts, { x1: 0, y1: 0, x2: "x", y2: "y", stroke: "c", strokeWidth: 1.5 }),
                Plot.dot(pts, { x: "x", y: "y", fill: "c", r: 6 }),
                Plot.text(pts, { x: "x", y: "y", text: "t", fill: "c", dx: 14, dy: -10, fontSize: 15 }),
            ],
        })
        """,
        variables={"circle": _circle, "arc": _arc, "pts": _pts},
        width=300,
        height=300,
    )
    _p = np.array([0.0, 1.0, 0.0])
    _full = project([rodrigues(_u, s) @ _p for s in np.linspace(0, 2 * math.pi, 121)])
    _swept = project([rodrigues(_u, s) @ _p for s in np.linspace(0, math.radians(_th), 80)])
    _end = project(rodrigues(_u, math.radians(_th)) @ _p)[0]
    _ax = project(np.vstack([-1.3 * _u, 1.3 * _u]))
    _world = project(1.15 * np.eye(3))
    turn_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, margin: 14,
            color: { type: "identity" },
            x: { domain: [-1.45, 1.45], axis: null },
            y: { domain: [-1.45, 1.45], axis: null },
            marks: [
                Plot.link(world, { x1: 0, y1: 0, x2: "x", y2: "y", stroke: "#dddddd" }),
                Plot.line(full, { x: "x", y: "y", stroke: "#bbbbbb", strokeDasharray: "4,4" }),
                Plot.line(swept, { x: "x", y: "y", stroke: "#246bce", strokeWidth: 3 }),
                Plot.link([axis], { x1: "x1", y1: "y1", x2: "x2", y2: "y2", stroke: "#6f5cbd", strokeWidth: 2.5 }),
                Plot.text([axis], { x: "x2", y: "y2", text: () => "axis u", fill: "#6f5cbd", dx: -6, textAnchor: "end" }),
                Plot.link([start], { x1: 0, y1: 0, x2: "x", y2: "y", stroke: "#444444", strokeWidth: 2, markerEnd: "arrow" }),
                Plot.link([end], { x1: 0, y1: 0, x2: "x", y2: "y", stroke: "#246bce", strokeWidth: 2.5, markerEnd: "arrow" }),
                Plot.text([start], { x: "lx", y: "ly", text: () => "p", fill: "#444444" }),
                Plot.text([end], { x: "lx", y: "ly", text: () => "turned p", fill: "#246bce" }),
            ],
        })
        """,
        variables={
            "full": [{"x": float(a), "y": float(b)} for a, b in _full],
            "swept": [{"x": float(a), "y": float(b)} for a, b in _swept],
            "axis": {"x1": float(_ax[0, 0]), "y1": float(_ax[0, 1]), "x2": float(_ax[1, 0]), "y2": float(_ax[1, 1])},
            "start": {"x": float(project(_p)[0, 0]), "y": float(project(_p)[0, 1]),
                      "lx": float(1.18 * project(_p)[0, 0]), "ly": float(1.18 * project(_p)[0, 1])},
            "end": {"x": float(_end[0]), "y": float(_end[1]), "lx": float(1.25 * _end[0]), "ly": float(1.25 * _end[1] + 0.06)},
            "world": [{"x": float(a), "y": float(b), "t": t} for (a, b), t in zip(_world, "xyz")],
        },
        width=320,
        height=320,
    )
    _rv = rotvec(quat2mat(q_now))
    back_deg = math.degrees(float(np.linalg.norm(_rv)))
    axis_back = _rv / np.linalg.norm(_rv) if np.linalg.norm(_rv) > 0 else np.zeros(3)
    _diff = float(np.max(np.abs(quat2mat(q_now) - quat2mat(-q_now))))
    diff_text = "exactly 0" if _diff == 0 else f"{_diff:.1e}"
    mo.vstack(
        [
            mo.hstack([circle_plot, turn_plot], justify="start", gap=1),
            mo.md(r"""
            Left: $w$ and $\sin(\theta/2)$ lie on a circle of radius 1. The blue arc is half the turn.
            The gray point $-q$ sits opposite. Right: the turn itself. The vector $p$ sweeps the blue arc about the axis.
            """),
        ]
    )
    return axis_back, back_deg, diff_text, q_now


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The rule as a recipe:

    1. Find the axis $u$ and the angle $\theta$ of the turn (T1).
    2. Take half the angle.
    3. Write $w = \cos(\theta/2)$ and $v = \sin(\theta/2)\,u$.
    4. To read it back, flip $q$ to $-q$ if $w < 0$.
    5. Then $\theta = 2\,\mathrm{atan2}(\lVert v\rVert, w)$ and $u = v / \lVert v\rVert$.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, STATE, TangleLatex, mo):
    quat = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\theta &= \note{th}{\tangle{theta}}^\circ \\"
                r"q &= \big(\cos\tfrac{\theta}{2},\ \sin\tfrac{\theta}{2}\,u\big) \\"
                r"u &= (\sin\beta,\ 0,\ \cos\beta),\ \ \beta = \note{b}{\tangle{beta}}^\circ"
                r"\end{aligned}"
            ),
            parameters={
                "theta": {"value": 120.0, "min_value": 0.0, "max_value": 360.0, "step": 5.0, "digits": 0, "color": STATE},
                "beta": {"value": 30.0, "min_value": 0.0, "max_value": 90.0, "step": 5.0, "digits": 0, "color": MODEL},
            },
            notes={"th": "how far the hand turns", "b": "axis tilt from straight up"},
            theme="light",
        )
    )
    return (quat,)


@app.cell(hide_code=True)
def _(axis_back, back_deg, diff_text, mo, q_now, quat):
    mo.vstack(
        [
            quat,
            mo.md(
                rf"""
                Now $q = ({q_now[0]:.3f},\ {q_now[1]:.3f},\ {q_now[2]:.3f},\ {q_now[3]:.3f})$.
                `rotvec` reads back a turn of {back_deg:.1f}° about $({axis_back[0]:.2f},\ {axis_back[1]:.2f},\ {axis_back[2]:.2f})$.
                The matrices of $q$ and $-q$ differ by {diff_text}.
                """
            ),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    How our code does it. `rotvec` in
    [`tidybot.py`](../../real2sim2real/robots/tidybot.py) (lines 69 to 77) follows steps 4 and 5.
    It gets the quaternion of a matrix from MuJoCo, flips it to $w \ge 0$, and returns the axis times the angle.
    The arm solver uses it to measure how far the hand still has to turn (line 333).
    The expert uses it to measure how far each move turns (line 865).

    **Do.** Predict first, then drag to check:

    1. Predict $w$ at $\theta = 360°$. Then drag $\theta$ there.
    2. Drag $\theta$ past 180°. Which angle does `rotvec` read back, and about which axis?
    3. Change the tilt $\beta$. Does $w$ change?
    """)
    return


@app.cell(hide_code=True)
def _(mo, q_now, quat):
    _th = quat.values["theta"]
    mo.md(rf"""
    **Observe.** At $\theta$ = {_th:.0f}°, $w$ = {q_now[0]:.3f} and $\lVert v\rVert$ = {float(np.linalg.norm(q_now[1:])):.3f}.
    The tilt moves only $v$. Past 180°, `rotvec` reports the shorter turn the other way round.

    **Gap check.** Each orientation has two quaternions, $q$ and $-q$, so code that compares or blends them must pick one.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_quat = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_quat])
    return (check_quat,)


@app.cell(hide_code=True)
def _(check_quat, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_quat.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Slerp: turn at an even pace, the short way

    The hand must turn from $q_0$ to $q_1$ in many small ticks.
    A first idea mixes the four numbers in a straight line, then scales the mix back to length 1.
    We call this normalized lerp. It ends at the right orientation, but its pace is uneven.
    Why? Unit quaternions lie on a sphere of radius 1 in four dimensions (T2).
    A straight line cuts through the inside of that sphere.
    Equal steps on the line make unequal steps on the sphere.
    Slerp walks on the sphere itself, by equal angles (section 1).

    **Analogy.** A lamp stands in the middle of a round room. You walk straight across the room at an even pace.
    Your shadow on the wall moves fastest when you pass closest to the lamp.
    """)
    return


@app.cell(hide_code=True)
def _(ObservablePlot, blend, mo):
    _phi, _t = blend.values["phi"], blend.values["t"]
    _ts = np.linspace(0, 1, 101)
    _rows = []
    for _how in ("slerp", "normalized lerp"):
        _key = "slerp" if _how == "slerp" else "nlerp"
        _rows += [{"t": float(s), "a": covered(_phi, float(s), _key), "curve": _how} for s in _ts]
    _now = [{"t": _t, "a": covered(_phi, _t, "slerp"), "c": "#246bce"},
            {"t": _t, "a": covered(_phi, _t, "nlerp"), "c": "#444444"}]
    blend_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            color: { legend: true, domain: ["slerp", "normalized lerp"], range: ["#246bce", "#444444"] },
            x: { label: "t, share of the move", domain: [0, 1] },
            y: { label: "angle covered (degrees)", grid: true },
            marks: [
                Plot.ruleY([0]),
                Plot.ruleX([t], { stroke: "#a23b78", strokeDasharray: "4,4" }),
                Plot.line(rows, { x: "t", y: "a", stroke: "curve", strokeWidth: 2 }),
                Plot.dot(now, { x: "t", y: "a", fill: "c", r: 5 }),
            ],
        })
        """,
        variables={"rows": _rows, "now": _now, "t": _t},
        width=620,
        height=280,
    )
    turn_eff = min(_phi, 360.0 - _phi)
    mo.vstack(
        [
            blend_plot,
            mo.md(r"""
            Blue: slerp, a straight line. Black: normalized lerp, slow at the ends and fast in the middle.
            The dashed line marks your $t$.
            """),
        ]
    )
    return (turn_eff,)


@app.cell(hide_code=True)
def _(mo):
    _c = code()
    mo.md(rf"""
    The rule as a recipe:

    1. Take the dot product $d = q_0 \cdot q_1$.
    2. If $d < 0$, replace $q_1$ by $-q_1$. It is the same orientation (section 1), and the turn is now the short one.
    3. If $d$ is above {_c["dot_fallback"]}, blend in a straight line and scale to length 1. The two paths are then almost equal.
    4. Otherwise set $\Omega = \arccos d$ and mix with the weights of the formula below.
    """)
    return


@app.cell(hide_code=True)
def _(STATE, TangleLatex, WEIGHT, mo):
    blend = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"q(t) &= \frac{\sin\big((1-t)\,\Omega\big)\,q_0 + \sin(t\,\Omega)\,q_1}{\sin\Omega} \\"
                r"\Omega &= \tfrac{\varphi}{2} \\"
                r"\varphi &= \note{ph}{\tangle{phi}}^\circ,\quad t = \note{tt}{\tangle{t}}"
                r"\end{aligned}"
            ),
            parameters={
                "phi": {"value": 150.0, "min_value": 10.0, "max_value": 350.0, "step": 5.0, "digits": 0, "color": STATE},
                "t": {"value": 0.30, "min_value": 0.0, "max_value": 1.0, "step": 0.01, "digits": 2, "color": WEIGHT},
            },
            notes={"ph": "turn from start to end", "tt": "share of the move done"},
            theme="light",
        )
    )
    return (blend,)


@app.cell(hide_code=True)
def _(blend, mo, turn_eff):
    _phi, _t = blend.values["phi"], blend.values["t"]
    _sl, _nl = covered(_phi, _t, "slerp"), covered(_phi, _t, "nlerp")
    mo.vstack(
        [
            blend,
            mo.md(
                rf"""
                At $t$ = {_t:.2f}, slerp has covered {_sl:.1f}° and normalized lerp {_nl:.1f}°.
                The shortest turn is {turn_eff:.0f}°. Normalized lerp peaks at
                {nlerp_peak_ratio(math.radians(turn_eff)):.3f} times its mean speed.
                """
            ),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _c = code()
    mo.md(rf"""
    How our code does it. `slerp` in [`tidybot.py`](../../real2sim2real/robots/tidybot.py) (lines 80 to 88)
    follows the recipe step for step. `Expert.run` turns the hand with it (`move`, lines 860 to 876).
    Each move gets $n$ ticks at {_c["control_hz"]:.0f} Hz. At tick $k$ the hand target turns by slerp to $s = \operatorname{{smoothstep}}(k/n)$.
    The G1 expert does the same (`move` in [`g1.py`](../../real2sim2real/robots/g1.py), lines 770 to 781).
    The straight blend acts only below a turn of {fallback_turn_deg():.2f}°.

    **Do.** Predict first, then drag to check:

    1. Set $\varphi$ to 180°. Predict the peak speed of normalized lerp against its mean, then check.
    2. Make $\varphi$ small, like 20°. How far apart are the two curves now?
    3. Drag $\varphi$ above 180°. Which way does slerp turn now, and by how much?
    """)
    return


@app.cell(hide_code=True)
def _(blend, mo, turn_eff):
    _phi = blend.values["phi"]
    _dir = "the same way as" if _phi <= 180 else "the other way round from"
    mo.md(rf"""
    **Observe.** Your $\varphi$ = {_phi:.0f}° gives a shortest turn of {turn_eff:.0f}°.
    Slerp turns {_dir} your $\varphi$. Small turns leave the two curves almost on top of each other.

    **Gap check.** The expert feeds slerp a smoothstep $s$ instead of $t$, for a soft start and stop ([notebook 53](53_soft_motors_pd.py)).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_slerp = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_slerp])
    return (check_slerp,)


@app.cell(hide_code=True)
def _(check_slerp, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_slerp.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. A frame that looks at a point

    Slerp needs an end orientation. Where does it come from? Often from a point to face.
    The fixed camera must look at the work area. The hand must come down on the tin at a slant.
    Both need a frame: three axes of length 1, each pair at a right angle.
    The columns of a rotation matrix are such axes (T3). So we build the three axes one by one.
    A MuJoCo camera looks along its own $-z$ axis. So $z$ points from the target back to the eye.
    A cross product gives a vector at a right angle to both of its inputs.
    So $x = \text{up} \times z$ lies flat, and $y = z \times x$ points up in the image.

    **Analogy.** You turn your head to look at a friend. Your nose points at the friend.
    Your eyes stay level, so the friend does not look tilted.
    """)
    return


@app.cell(hide_code=True)
def _(ObservablePlot, frame, mo):
    _d, _h, _al = frame.values["d"], frame.values["h"], frame.values["alpha"]
    _eye, _target = np.array([_d, 0.0, _h]), np.zeros(3)
    cam = look_at_frame(_eye, _target)
    _arrows, _labels = [], []
    if cam is not None:
        for _k, (_name, _c) in enumerate((("y", "#147a68"), ("z", "#246bce"))):
            _tip = _eye + 0.35 * cam[:, _k + 1]
            _arrows.append({"x1": _d, "y1": _h, "x2": float(_tip[0]), "y2": float(_tip[2]), "c": _c})
            _labels.append({"x": float(_tip[0]), "y": float(_tip[2]), "t": _name, "c": _c})
        _labels.append({"x": _d, "y": _h - 0.22, "t": "x: out of the page", "c": "#6f5cbd"})
    else:
        _labels.append({"x": _d, "y": _h, "t": "up × z = 0: no x axis", "c": "#b45b1b"})
    cam_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 40, marginBottom: 36, marginTop: 14, marginRight: 14,
            color: { type: "identity" },
            x: { domain: [-0.3, 1.9], label: "distance (m)" },
            y: { domain: [-0.3, 1.9], label: "height (m)" },
            marks: [
                Plot.ruleY([0], { stroke: "#cccccc" }),
                Plot.link([eye], { x1: "x", y1: "y", x2: 0, y2: 0, stroke: "#999999", strokeDasharray: "5,4" }),
                Plot.dot([{x: 0, y: 0}], { x: "x", y: "y", fill: "#444444", r: 5 }),
                Plot.text([{x: 0, y: 0}], { x: "x", y: "y", text: () => "target", dy: 14, fill: "#444444" }),
                Plot.link(arrows, { x1: "x1", y1: "y1", x2: "x2", y2: "y2", stroke: "c", strokeWidth: 2.5, markerEnd: "arrow" }),
                Plot.dot([eye], { x: "x", y: "y", fill: "#6f5cbd", r: 6 }),
                Plot.text(labels, { x: "x", y: "y", text: "t", fill: "c", dx: 8, dy: -10, textAnchor: "start" }),
            ],
        })
        """,
        variables={"eye": {"x": _d, "y": _h}, "arrows": _arrows, "labels": _labels},
        width=330,
        height=330,
    )
    grip = grasp_frame([0.0, 1.0], [1.0, 0.0], math.radians(_al))
    _zg = grip[:, 2]
    _pre = -0.10 * _zg
    grip_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 44, marginBottom: 36, marginTop: 28, marginRight: 14,
            color: { type: "identity" },
            x: { domain: [-0.16, 0.06], label: "toward the object (m)" },
            y: { domain: [-0.04, 0.18], label: "height (m)" },
            marks: [
                Plot.rect([{x1: -0.02, x2: 0.02, y1: -0.04, y2: 0.0}], { x1: "x1", x2: "x2", y1: "y1", y2: "y2", fill: "#dddddd" }),
                Plot.ruleX([0], { stroke: "#bbbbbb", strokeDasharray: "4,4" }),
                Plot.link([pre], { x1: "x", y1: "y", x2: 0, y2: 0, stroke: "#246bce", strokeWidth: 3, markerEnd: "arrow" }),
                Plot.dot([pre], { x: "x", y: "y", fill: "#246bce", r: 5 }),
                Plot.text([pre], { x: "x", y: "y", text: () => "pre-grasp", dy: -12, fill: "#246bce" }),
                Plot.text([{x: 0, y: 0}], { x: "x", y: "y", text: () => "tin", dx: 18, dy: -8, fill: "#444444" }),
                Plot.text([{x: -0.155, y: -0.03}], { x: "x", y: "y", text: () => "robot side", fill: "#999999", textAnchor: "start" }),
            ],
        })
        """,
        variables={"pre": {"x": float(_pre[0]), "y": float(_pre[2])}},
        width=330,
        height=330,
    )
    mo.vstack(
        [
            mo.hstack([cam_plot, grip_plot], justify="start", gap=1),
            mo.md(r"""
            Left: the camera seen from the side. Blue is $z$, teal is $y$; the camera looks along the dashed line.
            Right: the hand comes down from the robot side, along the blue approach axis, tilted by $\alpha$.
            """),
        ]
    )
    return cam, grip


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The rule as a recipe:

    1. Point $z$ from the target to the eye, and scale it to length 1.
    2. Set $x = \text{up} \times z$, scaled to length 1. It lies flat.
    3. Set $y = z \times x$. It points up in the image.
    4. Put $x$, $y$, $z$ side by side as the columns of the rotation matrix (T3).
    5. For the hand: lean $z$ by $\alpha$ from straight down, and remove from $x$ its part along $z$.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, STATE, TangleLatex, mo):
    frame = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\text{eye} &: \note{dd}{\tangle{d}}\ \text{m away},\ \note{hh}{\tangle{h}}\ \text{m up} \\"
                r"z &= \frac{\text{eye} - \text{target}}{\lVert \text{eye} - \text{target} \rVert} \\"
                r"x &= \frac{\text{up} \times z}{\lVert \text{up} \times z \rVert},\quad y = z \times x \\"
                r"z_{\text{grip}} &= \sin\alpha\, u + \cos\alpha\,(0, 0, -1) \\"
                r"\alpha &= \note{al}{\tangle{alpha}}^\circ"
                r"\end{aligned}"
            ),
            parameters={
                "d": {"value": 1.00, "min_value": 0.0, "max_value": 1.5, "step": 0.05, "digits": 2, "color": MODEL},
                "h": {"value": 0.55, "min_value": 0.1, "max_value": 1.5, "step": 0.05, "digits": 2, "color": MODEL},
                "alpha": {"value": 30.0, "min_value": 0.0, "max_value": 80.0, "step": 5.0, "digits": 0, "color": STATE},
            },
            notes={"dd": "flat distance to the target", "hh": "height above the target", "al": "grasp tilt from straight down"},
            theme="light",
        )
    )
    return (frame,)


@app.cell(hide_code=True)
def _(cam, frame, grip, mo):
    _d, _h, _al = frame.values["d"], frame.values["h"], frame.values["alpha"]
    _cross = float(np.linalg.norm(np.cross([0.0, 0.0, 1.0], np.array([_d, 0.0, _h]) / math.hypot(_d, _h))))
    if cam is None:
        _check = "The frame is undefined: no flat direction is left for $x$."
    else:
        _check = (rf"The frame checks out: $x \cdot y$ = {abs(cam[:, 0] @ cam[:, 1]):.3f}, "
                  rf"$\det$ = {np.linalg.det(cam):.3f}.")
    mo.vstack(
        [
            frame,
            mo.md(
                rf"""
                Now $\lVert \text{{up}} \times z \rVert$ = {_cross:.3f}. {_check}
                At $\alpha$ = {_al:.0f}°, the approach axis points {-grip[2, 2]:.2f} down and {grip[0, 2]:.2f} toward the object.
                """
            ),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _c, _m = code(), measured()
    _rec, _held = _m["tilt_recorded"], _m["tilt_heldout"]
    mo.md(rf"""
    How our code does it. `look_at_quat` in [`tidybot.py`](../../real2sim2real/robots/tidybot.py) (lines 91 to 98)
    is steps 1 to 4. `exterior_camera` (lines 277 to 296) puts the eye {_c["cam_side_deg"]:.0f}° to the side.
    The eye rises {_c["cam_rise"]} m for each metre away from the table centre.
    `grasp_frame` (lines 365 to 373) is step 5: `x -= z * (x @ z)`, then scale.
    `Expert.plan` tries the tilts {", ".join(f"{t:.0f}" for t in _c["tilts_deg"])}° in this order.
    It keeps the first tilt where every key pose of the plan solves.
    On the {_m["episodes_recorded"]} recorded plans it chose 30° {_rec[30]} times, 45° {_rec[45]} times and 60° {_rec[60]} times.
    On {_m["episodes_heldout"]} held-out plans: {_held[30]}, {_held[45]} and {_held[60]} times. No plan used 0° or 15°.
    The docstring of `Expert` gives the reason: the shoulder sits only {_c["shoulder_m"]} m above the floor.
    The table top is at {_m["table_z_m"]} m (`goal_region.z` in the results file).

    **Do.** Predict first, then drag to check:

    1. Drag $d$ to 0, so the camera sits straight above the target. What happens to $x$?
    2. Set $h$ to {_c["cam_rise"]} times $d$, as in the code. Is the frame well defined?
    3. Drag $\alpha$ from 30° to 60°. Predict the downward part of the approach axis.
    """)
    return


@app.cell(hide_code=True)
def _(frame, mo):
    _d, _h = frame.values["d"], frame.values["h"]
    _angle = math.degrees(math.atan2(_h, _d))
    mo.md(rf"""
    **Observe.** Your camera looks {_angle:.0f}° below the horizon. At 90° it looks straight down, and $x$ is lost.
    The downward part of the approach axis is $\cos\alpha$; the part toward the object is $\sin\alpha$.

    **Gap check.** Looking straight down makes up × z zero; the code never does it, because its cameras stand off to the side.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_frame = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_frame])
    return (check_frame,)


@app.cell(hide_code=True)
def _(check_frame, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_frame.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: why the angle is halved": mo.md(r"""
            Why look at the product? A quaternion turns $p$ to $q\,p\,q^*$ (T2), and $q$ appears twice.
            Write $q = (c, s\,u)$ with $c = \cos(\theta/2)$ and $s = \sin(\theta/2)$. Multiply out:

            $$q\,p\,q^* = (c^2 - s^2)\,p + 2cs\,(u \times p) + 2s^2\,u\,(u \cdot p).$$

            Why the double-angle rules? Each term holds a product of two half-angle factors.
            $c^2 - s^2 = \cos\theta$, $2cs = \sin\theta$ and $2s^2 = 1 - \cos\theta$. So

            $$q\,p\,q^* = p\cos\theta + (u \times p)\sin\theta + u\,(u \cdot p)(1 - \cos\theta),$$

            which is Rodrigues' formula for a turn by the full angle $\theta$.
            Replace $q$ by $-q$: every term has two factors of $q$, so nothing changes.
            The test `test_quat2mat_equals_rodrigues_and_ignores_the_sign` checks both claims.
            """),
            "Derivation: normalized lerp is fastest in the middle": mo.md(r"""
            Why a plane? $q_0$ and $q_1$ span a plane, and every blend stays in it.
            Put $q_0 = (1, 0)$ and $q_1 = (\cos\Omega, \sin\Omega)$ in that plane.
            The blend $(1-t)\,q_0 + t\,q_1$ has the angle $a(t) = \operatorname{atan2}\big(t\sin\Omega,\ 1 - t(1-\cos\Omega)\big)$.
            Why differentiate? The pace is $da/dt$:

            $$\frac{da}{dt} = \frac{\sin\Omega}{\big(1 - t(1-\cos\Omega)\big)^2 + t^2\sin^2\Omega}.$$

            The denominator is smallest at $t = 1/2$, where it equals $(1 + \cos\Omega)/2$.
            So the peak pace is $2\sin\Omega/(1+\cos\Omega) = 2\tan(\Omega/2)$, against the mean pace $\Omega$.
            The turn is $\varphi = 2\Omega$, so the ratio is $4\tan(\varphi/4)/\varphi$.
            The test `test_nlerp_peak_speed_by_finite_differences` checks it with central differences.
            """),
            "Derivation: the look-at frame is a rotation": mo.md(r"""
            Why check this? A camera frame must be a rotation (T3). Any other matrix stretches or mirrors the image.
            $x = \text{up} \times z$ stands at a right angle to $z$, and step 2 scales it to length 1.
            $y = z \times x$ stands at a right angle to $z$ and to $x$. Its length is $1 \cdot 1 \cdot \sin 90° = 1$.
            The determinant is $x \cdot (y \times z)$. With $y = z \times x$, the cross product $y \times z$ equals $x$, so the determinant is 1.
            The test `test_look_at_and_grasp_frames_are_rotations` checks this, and that $-z$ points at the target.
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

            **Teach back.** Explain to a friend why slerp flips $q_1$ when $q_0 \cdot q_1 < 0$.
            Why does the flip never change where the hand ends? Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(r"""
            $q_1$ and $-q_1$ are the same orientation (T2 and section 1).
            The flip picks the copy on the same side of the sphere as $q_0$.
            The turn is then the short one, at most 180°. The end orientation is the same either way.
            """)}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread section 1 (why $-q$ is the same turn).
            Then reread the recipe of section 2.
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
