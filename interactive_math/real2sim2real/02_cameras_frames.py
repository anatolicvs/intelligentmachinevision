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
def measured():
    """Numbers of the kitchen scan, from real2sim2real/results/public_scan_kitchen.json (key in each comment)."""
    return {
        "width": 779,  # stages["capture.images"].result.width
        "height": 520,  # stages["capture.images"].result.height
        "frames": 25,  # stages["capture.images"].result.frames
        "registered": 24,  # stages["poses.colmap"].result.registered
        "focal_px": 808.8805256953618,  # stages["poses.colmap"].result.focal_px
    }


@app.function
def guessed_principal_point(width, height):
    """Principal point of the photo import: the middle of the picture (plugins/capture.py, lines 129 to 130)."""
    return (width - 1) / 2.0, (height - 1) / 2.0


@app.function
def intrinsics(fx, fy, cx, cy):
    """Pinhole matrix K. Pixel centres follow the OpenCV rule: the first pixel centre is at (0, 0)."""
    return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])


@app.function
def kitchen_K():
    """K of the kitchen photos: the COLMAP focal length and the guessed principal point."""
    m = measured()
    cx, cy = guessed_principal_point(m["width"], m["height"])
    return intrinsics(m["focal_px"], m["focal_px"], cx, cy)


@app.function
def pixel_of(K, p_cam):
    """Pixel (u, v) of a point in OpenCV camera axes (T1). Returns None for a point at or behind the camera."""
    x, y, z = (float(c) for c in p_cam)
    if z <= 1e-9:
        return None
    return K[0, 0] * x / z + K[0, 2], K[1, 1] * y / z + K[1, 2]


@app.function
def scale_intrinsics(K, sx, sy):
    """K after an image resize by sx (width) and sy (height): c' = (c + 0.5) s - 0.5 (core/frames.py, lines 107 to 117)."""
    K2 = np.array(K, float)
    K2[0, 0] *= sx
    K2[1, 1] *= sy
    K2[0, 2] = (K[0, 2] + 0.5) * sx - 0.5
    K2[1, 2] = (K[1, 2] + 0.5) * sy - 0.5
    return K2


@app.function
def naive_scale_intrinsics(K, s):
    """The wrong rule: multiply every entry of the first two rows by s."""
    K2 = np.array(K, float)
    K2[:2] *= s
    return K2


@app.function
def invert_rigid(T):
    """Inverse of a rigid 4 x 4 pose: [R^T, -R^T t] (core/frames.py, lines 60 to 69)."""
    R, t = T[:3, :3], T[:3, 3]
    out = np.eye(4)
    out[:3, :3] = R.T
    out[:3, 3] = -R.T @ t
    return out


@app.function
def homogeneous(R, t=None):
    """4 x 4 matrix from a 3 x 3 rotation and a translation."""
    T = np.eye(4)
    T[:3, :3] = R
    if t is not None:
        T[:3, 3] = t
    return T


@app.function
def zup_from_yup():
    """Rotation from the y-up world (ARKit, glTF) into the z-up testbed: (x, y, z) -> (x, -z, y) (core/frames.py, lines 37 to 43)."""
    return np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])


@app.function
def cv_from_gl():
    """Camera axes: OpenGL (x right, y up, z backward) into OpenCV (x right, y down, z forward) (core/frames.py, lines 31 to 34)."""
    return np.diag([1.0, -1.0, -1.0])


@app.function
def heading_camera(psi_deg, height):
    """T_world_from_camera (OpenCV axes, z-up world) of a level camera at (0, 0, height) that looks along heading psi."""
    a = math.radians(psi_deg)
    z = np.array([math.cos(a), math.sin(a), 0.0])  # optical axis
    x = np.array([math.sin(a), -math.cos(a), 0.0])  # image right
    y = np.cross(z, x)  # image down: (0, 0, -1)
    return homogeneous(np.stack([x, y, z], axis=1), np.array([0.0, 0.0, height]))


@app.function
def point_in_frames(psi_deg, height, p_world):
    """One testbed point in four frames, and its pixel in the kitchen camera."""
    p = np.asarray(p_world, float)
    T_cw = invert_rigid(heading_camera(psi_deg, height))
    p_cv = T_cw[:3, :3] @ p + T_cw[:3, 3]
    return {
        "world_zup": p,
        "world_yup": zup_from_yup().T @ p,
        "cam_cv": p_cv,
        "cam_gl": cv_from_gl().T @ p_cv,
        "pixel": pixel_of(kitchen_K(), p_cv),
    }


@app.function
def convert_world_from_camera(T_wc, R_world, C_cam):
    """Re-express a pose: world change on the left, camera-axes change on the right (core/frames.py, lines 86 to 94).

    R_world maps points of the old world into the new world. C_cam maps new camera axes into old camera axes.
    """
    return homogeneous(R_world) @ np.asarray(T_wc, float) @ homogeneous(C_cam)


@app.function
def fov_edges(K, width):
    """Directions X/Z of the left and right image edges (u = -0.5 and u = width - 0.5)."""
    return (-0.5 - K[0, 2]) / K[0, 0], (width - 0.5 - K[0, 2]) / K[0, 0]


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("Write the pinhole projection of a camera point (X, Y, Z).",
         "u = fx X / Z + cx, v = fy Y / Z + cy, for Z > 0. Depth divides; the focal length scales."),
        ("An image shrinks by s. How do fx and cx change under the OpenCV pixel-centre rule?",
         "fx' = s fx and cx' = (cx + 0.5) s - 0.5. The edge -0.5 stays at -0.5."),
        ("How do you invert a rigid pose [R, t] without a general matrix inverse?",
         "[$R^{\\top}$, -$R^{\\top}$ t]. The inverse of a rotation is its transpose."),
        ("How do OpenGL camera axes differ from OpenCV camera axes?",
         "OpenGL: x right, y up, looks along -z. OpenCV: x right, y down, looks along +z. The map is diag(1, -1, -1)."),
        ("Map a y-up (ARKit) point into the z-up testbed.",
         "(x, y, z) -> (x, -z, y). ARKit up (+y) becomes testbed up (+z)."),
        ("A pose changes its world axes and its camera axes. On which sides do the two rotations multiply?",
         "World change on the left, camera-axes change on the right: T' = W T C."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Pinhole: divide by depth",
         "The pinhole model maps a camera point (X, Y, Z) with Z > 0 to the pixel (fx X/Z + cx, fy Y/Z + cy)."),
        ("T2", "Rotation inverse is its transpose",
         "Every rotation matrix R keeps lengths and angles, and its inverse is its transpose $R^{\\top}$."),
        ("T3", "Poses chain by multiplication",
         "The pose T_a_from_b maps points of frame b into frame a, and T_a_from_c = T_a_from_b T_b_from_c."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("P", "Pixel from a camera point", ["T1"]),
        ("S", "Resize moves the pixel centres", ["P"]),
        ("I", "Invert a pose by transposing", ["T2", "T3"]),
        ("A", "Axis swaps are fixed rotations", ["T2"]),
        ("G", "ARKit pose into the testbed", ["S", "I", "A"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "A rotation matrix R turns a vector. Which matrix turns it back?",
         "R transposed", ["R itself, applied again", "Minus R", "R with its diagonal negated"],
         "Rotations keep lengths, so $R^{\\top}$ R = I and $R^{\\top}$ undoes R (T2). Applying R again turns further. "
         "If this was new, read [Rotations and homogeneous transforms](../foundations/02_rotations_transforms.py), section 1."),
        ("footing", "A camera has f = 800 px. A point lies 2 m ahead and 0.5 m to the right. "
                    "How far right of the principal point is its pixel?",
         "200 px", ["400 px", "1600 px", "100 px"],
         "u - cx = f X / Z = 800 x 0.5 / 2 = 200 px (T1). The answer 400 px forgets the division by the depth. "
         "If this was new, read [Which camera motion shows the focal length](../robotics/22_focal_from_motion.py), section 1."),
        ("footing", "T_a_from_b maps points of frame b into frame a. Which product maps points of frame c into frame a?",
         "T_a_from_b T_b_from_c", ["T_b_from_c T_a_from_b", "T_a_from_b + T_b_from_c", "T_c_from_b T_b_from_a"],
         "The inner frame names must touch: a from b, then b from c (T3). The swapped order applies the maps backwards. "
         "If this was new, read [Rotations and homogeneous transforms](../foundations/02_rotations_transforms.py), section 2."),
        (1, "You halve the width and the height of a photo. What happens to fx?",
         "It halves", ["It stays the same", "It doubles", "It drops by 0.5 px"],
         "fx counts pixels for one unit of X/Z. Half as many pixels now span the same angle, so fx halves. "
         "The lens did not change, and that tempts the answer that fx stays the same."),
        (1, "A depth map is 4 times smaller than its photo (s = 0.25). The photo has cx = 389 px. "
            "What is cx of the depth map?",
         "96.875 px", ["97.25 px", "97.375 px", "389 px"],
         "c' = (c + 0.5) s - 0.5 = 389.5 x 0.25 - 0.5 = 96.875 px. The answer 97.25 px is s c: "
         "it puts the first pixel centre of the small map at the corner of the photo."),
        (2, "A point has z = -1 m in OpenGL camera axes. Where is it?",
         "1 m in front of the camera", ["1 m behind the camera", "1 m below the camera", "1 m above the camera"],
         "An OpenGL camera looks along its -z axis, so negative z lies in front. In OpenCV axes the same point "
         "has z = +1 (core/frames.py, lines 31 to 34). The answer 'behind' reads the OpenGL z as OpenCV z."),
        (2, "You invert T_world_from_camera = [R, t]. What is the translation of T_camera_from_world?",
         "-Rᵀ t", ["-t", "Rᵀ t", "-R t"],
         "Solve $p_{w}$ = R $p_{c}$ + t for $p_{c}$: $p_{c}$ = $R^{\\top}$ $p_{w}$ - $R^{\\top}$ t (T2). The answer -t forgets that the camera axes are turned."),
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
def test_pixel_matches_the_matrix_form():
    # Independent route: K p, then divide by the third entry (core/frames.py project, lines 120 to 125).
    rng = np.random.default_rng(0)
    K = kitchen_K()
    for _ in range(50):
        p = rng.uniform([-1, -1, 0.5], [1, 1, 5])
        h = K @ p
        u, v = pixel_of(K, p)
        assert abs(u - h[0] / h[2]) < 1e-9 and abs(v - h[1] / h[2]) < 1e-9
    assert pixel_of(K, [0.1, 0.1, -1.0]) is None


@app.function
def test_invert_rigid_matches_numpy_inverse():
    # Independent route: numpy's general inverse (LU) of the same 4 x 4 matrix. Seeded: deterministic.
    rng = np.random.default_rng(1)
    for _ in range(20):
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        q *= np.sign(np.linalg.det(q))
        T = homogeneous(q, rng.normal(size=3))
        assert np.allclose(invert_rigid(T), np.linalg.inv(T), atol=1e-12)


@app.function
def test_y_up_to_z_up_is_a_proper_rotation():
    # By hand: ARKit up (+y) must become testbed up (+z); the ARKit axis toward the viewer (+z) becomes -y.
    R = zup_from_yup()
    assert np.allclose(R.T @ R, np.eye(3)) and abs(np.linalg.det(R) - 1.0) < 1e-12
    assert np.allclose(R @ [0, 1, 0], [0, 0, 1]) and np.allclose(R @ [0, 0, 1], [0, -1, 0])
    C = cv_from_gl()
    assert abs(np.linalg.det(C) - 1.0) < 1e-12 and np.allclose(C @ [0, 0, -1], [0, 0, 1])


@app.function
def test_resize_rule_matches_a_box_average():
    # Independent route: an image whose value is its own column u. Shrink it by an integer k with a box average.
    # Small pixel i then holds the mean column of its k photo pixels. The rule must map that mean to i.
    width = 779 - 779 % 4
    for k in (2, 3, 4, 5):
        s = 1.0 / k
        cols = np.arange(width - width % k, dtype=float)
        small = cols.reshape(-1, k).mean(axis=1)
        K = scale_intrinsics(intrinsics(1.0, 1.0, 0.0, 0.0), s, s)
        assert np.allclose((small + 0.5) * s - 0.5, np.arange(len(small)))
        assert abs(K[0, 2] - (0.5 * s - 0.5)) < 1e-12


@app.function
def test_opengl_pose_sees_the_same_pixel():
    # Build an ARKit-style pose by hand: OpenGL camera (looks along -z, y up) in a y-up world, aimed at a target.
    # After W T C the OpenCV camera must see the target at the principal point, and a point to its right right of it.
    eye_y, target_y = np.array([1.0, 1.5, 2.0]), np.array([0.0, 0.8, 0.0])
    back = (eye_y - target_y) / np.linalg.norm(eye_y - target_y)  # OpenGL +z points backward
    right = np.cross([0.0, 1.0, 0.0], back)
    right /= np.linalg.norm(right)
    up = np.cross(back, right)
    T_gl = homogeneous(np.stack([right, up, back], axis=1), eye_y)
    T_cv = convert_world_from_camera(T_gl, zup_from_yup(), cv_from_gl())
    K = kitchen_K()
    T_cw = invert_rigid(T_cv)
    target = zup_from_yup() @ target_y
    u, v = pixel_of(K, T_cw[:3, :3] @ target + T_cw[:3, 3])
    assert abs(u - K[0, 2]) < 1e-9 and abs(v - K[1, 2]) < 1e-9
    side = zup_from_yup() @ (target_y + 0.1 * right)
    u2, _ = pixel_of(K, T_cw[:3, :3] @ side + T_cw[:3, 3])
    assert u2 > u


@app.function
def test_measured_numbers_agree():
    # Relations inside the results file: COLMAP registers at most the frames it gets; the photos are landscape;
    # the import kept the size: 779 px is below max_side 1920 (plugins/capture.py, line 124).
    m = measured()
    assert m["registered"] <= m["frames"] and m["width"] > m["height"]
    assert min(1.0, 1920 / max(m["width"], m["height"])) == 1.0


@app.function
def test_quiz_answers():
    # Footing: 800 x 0.5 / 2 = 200 px; the chain T_a_from_b T_b_from_c; the inverse of a rotation.
    K = intrinsics(800.0, 800.0, 0.0, 0.0)
    assert abs(pixel_of(K, [0.5, 0.0, 2.0])[0] - 200.0) < 1e-12
    rng = np.random.default_rng(2)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    assert np.allclose(q.T @ q, np.eye(3))
    T_ab, T_bc = homogeneous(q, [1.0, 2.0, 3.0]), homogeneous(q.T, [0.5, -1.0, 0.0])
    p_c = np.array([0.3, 0.2, 0.1, 1.0])
    assert np.allclose((T_ab @ T_bc) @ p_c, T_ab @ (T_bc @ p_c))
    # Section 1: fx halves; cx 389 -> 96.875 (rule) against 97.25 (naive s c) and 97.375 (no -0.5).
    K0 = intrinsics(808.88, 808.88, 389.0, 259.5)
    assert abs(scale_intrinsics(K0, 0.5, 0.5)[0, 0] - 404.44) < 1e-9
    assert abs(scale_intrinsics(K0, 0.25, 0.25)[0, 2] - 96.875) < 1e-12
    assert abs(naive_scale_intrinsics(K0, 0.25)[0, 2] - 97.25) < 1e-12 and abs(389.5 * 0.25 - 97.375) < 1e-12
    # Section 2: OpenGL z = -1 is OpenCV z = +1 (in front); the inverse translation is -R^T t.
    assert np.allclose(cv_from_gl() @ [0.0, 0.0, -1.0], [0.0, 0.0, 1.0])
    T = homogeneous(q, [1.0, 2.0, 3.0])
    assert np.allclose(invert_rigid(T)[:3, 3], -q.T @ np.array([1.0, 2.0, 3.0]))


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
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    return MODEL, ObservablePlot, STATE, TangleLatex, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Cameras and frames: intrinsics, camera_from_world, y-up against z-up

    The chain turns phone photos into a MuJoCo scene. A phone, COLMAP, gsplat and MuJoCo each name their axes differently.
    One wrong sign puts the table upside down. This notebook builds the pinhole camera and the fixed rotations that keep all tools in one world.

    | Where this idea lives in the repository | File |
    |---|---|
    | Axis table and every conversion | [`real2sim2real/core/frames.py`](../../real2sim2real/core/frames.py) |
    | ARKit pose import (OpenGL camera, y-up world) | [`real2sim2real/plugins/capture.py`](../../real2sim2real/plugins/capture.py) |
    | Tests of the conversions | [`real2sim2real/tests/test_frames_geometry.py`](../../real2sim2real/tests/test_frames_geometry.py) |
    | Kitchen scan numbers | [`real2sim2real/results/public_scan_kitchen.json`](../../real2sim2real/results/public_scan_kitchen.json) |

    Notation: $T_{a\leftarrow b}$ is the pose `T_a_from_b`. It maps points of frame $b$ into frame $a$ (core/frames.py, line 21).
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
    _m = measured()
    _cx, _cy = guessed_principal_point(_m["width"], _m["height"])
    mo.md(rf"""
    ## 1. From a camera point to a pixel, and an image resize

    Every later stage asks one question: where does this 3D point land in this photo?
    The pinhole model (T1) answers it: divide by the depth, scale by the focal length, add the principal point.
    The kitchen photos are {_m["width"]} by {_m["height"]} px. COLMAP found $f = {_m["focal_px"]:.2f}$ px for them.
    The import put the principal point in the middle, $c_x = {_cx:.1f}$ px (plugins/capture.py, lines 129 to 130).
    One camera often has two image sizes: a depth map is smaller than its photo.
    Each size needs its own $K$. The focal length scales with the image.
    The principal point does not simply scale: OpenCV puts pixel centres at whole numbers (core/frames.py, lines 102 to 117).

    Drag the colored numbers sideways. Click a number to type a value.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, STATE, TangleLatex, mo):
    pinhole = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"u &= \note{ff}{\tangle{f}}\cdot\frac{\note{xx}{\tangle{X}}}{\note{zz}{\tangle{Z}}} + c_x \\[4pt]"
                r"c_x' &= (c_x + 0.5)\cdot\note{ss}{\tangle{s}} - 0.5"
                r"\end{aligned}"
            ),
            parameters={
                "f": {"value": 808.9, "min_value": 200, "max_value": 2000, "step": 0.1, "digits": 1, "color": MODEL},
                "X": {"value": 0.30, "min_value": -2, "max_value": 2, "step": 0.01, "digits": 2, "color": STATE},
                "Z": {"value": 1.50, "min_value": 0.2, "max_value": 5, "step": 0.01, "digits": 2, "color": STATE},
                "s": {"value": 0.25, "min_value": 0.1, "max_value": 1.0, "step": 0.05, "digits": 2, "color": MODEL},
            },
            notes={
                "ff": "focal length in pixels",
                "xx": "metres to the right",
                "zz": "metres ahead: the depth",
                "ss": "resize factor of the image",
            },
            theme="light",
        )
    )
    return (pinhole,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, pinhole):
    _v = pinhole.values
    _m = measured()
    _cx, _cy = guessed_principal_point(_m["width"], _m["height"])
    _K = intrinsics(_v["f"], _v["f"], _cx, _cy)
    _uv = pixel_of(_K, [_v["X"], 0.0, _v["Z"]])
    _left, _right = fov_edges(_K, _m["width"])
    _zmax = 5.0
    _edges = [{"x1": 0.0, "y1": 0.0, "x2": _left * _zmax, "y2": _zmax},
              {"x1": 0.0, "y1": 0.0, "x2": _right * _zmax, "y2": _zmax}]
    top_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: [-2.5, 2.5], grid: true, label: "X: metres to the right" },
            y: { domain: [0, 5], grid: true, label: "Z: metres ahead" },
            marks: [
                Plot.link(edges, { x1: "x1", y1: "y1", x2: "x2", y2: "y2", stroke: "#6f5cbd", strokeWidth: 1.5, clip: true }),
                Plot.link(ray, { x1: "x1", y1: "y1", x2: "x2", y2: "y2", stroke: "#246bce", strokeDasharray: "4,3" }),
                Plot.dot([{x: 0, y: 0}], { x: "x", y: "y", fill: "#222222", r: 5, symbol: "triangle" }),
                Plot.dot(point, { x: "x", y: "y", fill: "#246bce", r: 6 }),
            ],
        })
        """,
        variables={
            "edges": _edges,
            "ray": [{"x1": 0.0, "y1": 0.0, "x2": _v["X"], "y2": _v["Z"]}],
            "point": [{"x": _v["X"], "y": _v["Z"]}],
        },
        width=330,
        height=300,
    )
    _s = _v["s"]
    _n_small = 3
    _span = _n_small / _s
    _photo = [{"x1": u - 0.5, "x2": u + 0.5, "y1": 1.1, "y2": 2.0} for u in range(int(math.ceil(_span)))]
    _small = [{"x1": i / _s - 0.5, "x2": (i + 1) / _s - 0.5, "y1": 0.0, "y2": 0.9} for i in range(_n_small)]
    _right_c = [{"x": (i + 0.5) / _s - 0.5, "y": 0.45, "rule": "rule (c + 0.5) s - 0.5"} for i in range(_n_small)]
    _naive_c = [{"x": i / _s, "y": 0.45, "rule": "naive s c"} for i in range(_n_small)]
    _photo_c = [{"x": float(u), "y": 1.55} for u in range(int(math.ceil(_span)))]
    cell_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: [-0.5, span - 0.5], grid: false, label: "photo pixel coordinate u" },
            y: { domain: [-0.3, 2.3], axis: null },
            color: { legend: true, domain: ["rule (c + 0.5) s - 0.5", "naive s c"], range: ["#147a68", "#b45b1b"] },
            marks: [
                Plot.rect(photo, { x1: "x1", x2: "x2", y1: "y1", y2: "y2", stroke: "#999999", fill: "#f4f4f4" }),
                Plot.rect(small, { x1: "x1", x2: "x2", y1: "y1", y2: "y2", stroke: "#6f5cbd", strokeWidth: 2, fill: "none" }),
                Plot.dot(photoc, { x: "x", y: "y", fill: "#444444", r: 2 }),
                Plot.dot(rightc, { x: "x", y: "y", fill: "rule", r: 6 }),
                Plot.dot(naivec, { x: "x", y: "y", fill: "rule", r: 5, symbol: "diamond" }),
                Plot.text([{x: -0.5, y: 2.15}], { x: "x", y: "y", text: () => "photo pixels", textAnchor: "start", fill: "#444444" }),
                Plot.text([{x: -0.5, y: -0.15}], { x: "x", y: "y", text: () => "pixels of the resized image", textAnchor: "start", fill: "#6f5cbd" }),
            ],
        })
        """,
        variables={"photo": _photo, "small": _small, "photoc": _photo_c, "rightc": _right_c, "naivec": _naive_c,
                   "span": _span},
        width=330,
        height=300,
    )
    _K2 = scale_intrinsics(_K, _s, _s)
    _gap = _K2[0, 2] - naive_scale_intrinsics(_K, _s)[0, 2]
    if _uv is None:
        _where = "The point lies behind the camera: it has no pixel."
    else:
        _inside = -0.5 <= _uv[0] <= _m["width"] - 0.5
        _where = (f"Its pixel column is $u = {_uv[0]:.1f}$ px, "
                  + ("inside the photo." if _inside else f"outside the photo (0 to {_m['width'] - 1} px)."))
    mo.vstack(
        [
            pinhole,
            mo.hstack([top_plot, cell_plot], justify="start", gap=1),
            mo.md(
                rf"""
                Left: top view of the camera (black), the two image edges (purple) and the point (blue). {_where}
                Right: the first three pixels of the image resized by $s = {_s:.2f}$, drawn over the photo pixels.
                The rule puts each small pixel centre in the middle of its cell. The naive rule $s\,c$ puts it at the left side.
                Resized: $f' = {_K2[0, 0]:.1f}$ px and $c_x' = {_K2[0, 2]:.3f}$ px. The naive rule is {abs(_gap):.3f} small pixels off.
                """
            ),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo, pinhole):
    _v = pinhole.values
    _m = measured()
    _cx, _ = guessed_principal_point(_m["width"], _m["height"])
    _K = intrinsics(_v["f"], _v["f"], _cx, 0.0)
    _left, _right = fov_edges(_K, _m["width"])
    _fov = math.degrees(math.atan(_right) - math.atan(_left))
    _gap = 0.5 * (1.0 - _v["s"])
    mo.md(rf"""
    **Analogy.** A photo is a grid of floor tiles. A tile is named by its centre, not by its left edge.
    Shrink the grid, and the new tile centres sit in the middle of groups of old tiles.

    **Do.** Predict first, then drag to check:

    1. Double $Z$. How far does the pixel move towards $c_x$?
    2. Drag $f$ down to 400 px. Do the image edges open or close?
    3. Drag $s$ to 1.00. How far off is the naive rule now?

    **Observe.** At $f = {_v["f"]:.1f}$ px the photo spans {_fov:.1f} degrees from edge to edge.
    The naive rule is off by $0.5\,(1 - s) = {_gap:.3f}$ small pixels, which is {_gap / _v["s"]:.2f} photo pixels.
    Near the edge of an object, such an offset gives photo pixels the depth of the surface next to it.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_pinhole = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_pinhole])
    return (check_pinhole,)


@app.cell(hide_code=True)
def _(check_pinhole, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_pinhole.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. camera_from_world and the axis conventions

    The projection of section 1 needs the point in camera axes. But each tool stores poses its own way.
    COLMAP stores camera_from_world. ARKit stores world_from_camera, with an OpenGL camera in a y-up world.
    The testbed wants an OpenCV camera in a z-up world. MuJoCo and ROS use the same z-up world (core/frames.py, line 17).
    Three facts settle every case. First, a pose inverse needs only a transpose (T2): $T_{c\leftarrow w} = [R^\top,\ -R^\top t]$.
    Second, an OpenGL camera is an OpenCV camera with $y$ and $z$ flipped: $\operatorname{diag}(1, -1, -1)$ (core/frames.py, lines 31 to 34).
    Third, the y-up world turns into z-up by $(x, y, z) \mapsto (x, -z, y)$ (lines 37 to 43).
    Each conversion is one fixed rotation, and poses chain by multiplication (T3).

    The widget places a level camera at height $h$ with heading $\psi$, and one point in the testbed world.
    """)
    return


@app.cell(hide_code=True)
def _(STATE, TangleLatex, mo):
    frames = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"p_w &= (\note{px}{\tangle{x}},\ \note{py}{\tangle{y}},\ \note{pz}{\tangle{z}}) \\[4pt]"
                r"p_c &= R^\top (p_w - c) \\[4pt]"
                r"c &= (0,\ 0,\ \note{hh}{\tangle{h}}),\quad \psi = \note{ps}{\tangle{psi}}^\circ"
                r"\end{aligned}"
            ),
            parameters={
                "h": {"value": 1.40, "min_value": 0.2, "max_value": 2.5, "step": 0.01, "digits": 2, "color": STATE},
                "psi": {"value": 30.0, "min_value": -180, "max_value": 180, "step": 1, "digits": 0, "color": STATE},
                "x": {"value": 1.50, "min_value": -3, "max_value": 3, "step": 0.01, "digits": 2, "color": STATE},
                "y": {"value": 1.20, "min_value": -3, "max_value": 3, "step": 0.01, "digits": 2, "color": STATE},
                "z": {"value": 0.75, "min_value": 0, "max_value": 2.5, "step": 0.01, "digits": 2, "color": STATE},
            },
            notes={
                "hh": "camera height",
                "ps": "heading of the lens",
                "px": "east",
                "py": "north",
                "pz": "up",
            },
            theme="light",
        )
    )
    return (frames,)


@app.cell(hide_code=True)
def _(ObservablePlot, frames, mo):
    _v = frames.values
    out = point_in_frames(_v["psi"], _v["h"], [_v["x"], _v["y"], _v["z"]])
    _K = kitchen_K()
    _left, _right = fov_edges(_K, measured()["width"])
    _T = heading_camera(_v["psi"], _v["h"])
    _edges = []
    for _e in (_left, _right):
        _d = _T[:3, :3] @ np.array([_e, 0.0, 1.0])
        _d = 4.0 * _d / np.linalg.norm(_d)
        _edges.append({"x1": 0.0, "y1": 0.0, "x2": float(_d[0]), "y2": float(_d[1])})
    _axis = _T[:3, 2] * 0.8
    view_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: [-3, 3], grid: true, label: "x: east (m)" },
            y: { domain: [-3, 3], grid: true, label: "y: north (m)" },
            marks: [
                Plot.link(edges, { x1: "x1", y1: "y1", x2: "x2", y2: "y2", stroke: "#6f5cbd", strokeWidth: 1.5, clip: true }),
                Plot.arrow(axis, { x1: "x1", y1: "y1", x2: "x2", y2: "y2", stroke: "#222222", strokeWidth: 2.5, headLength: 10 }),
                Plot.dot([{x: 0, y: 0}], { x: "x", y: "y", fill: "#222222", r: 5 }),
                Plot.dot(point, { x: "x", y: "y", fill: "#246bce", r: 6 }),
                Plot.text(point, { x: "x", y: "y", text: () => "p", dy: -12, fill: "#246bce", fontSize: 14, fontWeight: "bold" }),
            ],
        })
        """,
        variables={
            "edges": _edges,
            "axis": [{"x1": 0.0, "y1": 0.0, "x2": float(_axis[0]), "y2": float(_axis[1])}],
            "point": [{"x": _v["x"], "y": _v["y"]}],
        },
        width=340,
        height=340,
    )

    def _fmt(p):
        return "(" + ", ".join(f"{c:+.2f}" for c in p) + ")"

    _px = out["pixel"]
    _pix = "behind the camera: no pixel" if _px is None else f"({_px[0]:.1f}, {_px[1]:.1f}) px"
    _table = mo.md(
        "| Frame | The same point |\n|---|---|\n"
        f"| Testbed world, z up | {_fmt(out['world_zup'])} m |\n"
        f"| ARKit world, y up | {_fmt(out['world_yup'])} m |\n"
        f"| OpenCV camera | {_fmt(out['cam_cv'])} m |\n"
        f"| OpenGL camera | {_fmt(out['cam_gl'])} m |\n"
        f"| Pixel in the kitchen camera | {_pix} |\n"
    )
    mo.vstack(
        [
            frames,
            mo.hstack([view_plot, _table], justify="start", gap=1.5),
            mo.md(
                r"""
                Top view of the testbed world. The black arrow is the optical axis; the purple lines are the image edges.
                The table lists one point in four frames. Only the fixed rotations of core/frames.py connect the rows.
                """
            ),
        ],
        gap=0.6,
    )
    return (out,)


@app.cell(hide_code=True)
def _(frames, mo, out):
    _v = frames.values
    _c = out["cam_cv"]
    _ahead = "in front of" if _c[2] > 0 else "behind"
    mo.md(rf"""
    **Analogy.** One house has a street address, map coordinates and a room number. Each name is right in its own system.
    A fixed rule converts between them; the house never moves.

    **Do.** Predict first, then drag to check:

    1. Turn $\psi$ until the point lies straight ahead. Which camera coordinates go to zero?
    2. Raise the point $z$ above the camera height $h$. Which sign flips in the OpenCV row, and which in the OpenGL row?
    3. Turn $\psi$ by 180 degrees. What happens to the pixel?

    **Observe.** The point lies {abs(_c[2]):.2f} m {_ahead} the camera: OpenCV $z = {_c[2]:+.2f}$, OpenGL $z = {-_c[2]:+.2f}$.
    The ARKit row holds the height {_v["z"]:.2f} m in its $y$ entry. Its $z$ entry is minus the testbed north, ${-_v["y"]:+.2f}$.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_frames = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_frames])
    return (check_frames,)


@app.cell(hide_code=True)
def _(check_frames, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_frames.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: the inverse of a pose": mo.md(r"""
            Why look for a cheap inverse? The chain inverts thousands of poses, and a general inverse loses digits.
            A pose maps a camera point into the world: $p_w = R\,p_c + t$.
            Subtract $t$ and multiply by $R^\top$ from the left. $R^\top R = I$ (T2), so $p_c = R^\top p_w - R^\top t$.
            So $T_{c\leftarrow w} = [R^\top,\ -R^\top t]$ (core/frames.py, lines 60 to 69).
            The test `test_invert_rigid_matches_numpy_inverse` compares it with a general inverse.
            """),
            "Derivation: one ARKit pose into the testbed": mo.md(r"""
            Why two rotations on two sides? A pose $T_{w\leftarrow c}$ takes camera points on the right and returns world points on the left.
            A new world name acts on the output: multiply by $W = T_{\text{zup}\leftarrow\text{yup}}$ from the left.
            New camera axes act on the input: multiply by $C = T_{\text{gl}\leftarrow\text{cv}}$ from the right.
            By T3, $T_{\text{zup}\leftarrow\text{cv}} = T_{\text{zup}\leftarrow\text{yup}}\,T_{\text{yup}\leftarrow\text{gl}}\,T_{\text{gl}\leftarrow\text{cv}}$.
            Both $W$ and $C$ are fixed (core/frames.py, lines 86 to 94).
            The Polycam import applies $C$ only (plugins/capture.py, lines 86 to 87). The metric stage applies $W$ (plugins/metric.py, line 132).
            The test `test_opengl_pose_sees_the_same_pixel` builds an ARKit pose by hand and checks the pixel of its target.
            """),
            "Derivation: the resize rule": mo.md(r"""
            Why not $c' = s\,c$? Pixel $u$ covers the interval from $u - 0.5$ to $u + 0.5$ (OpenCV rule).
            The left edge of the image, $-0.5$, must stay at $-0.5$ after a resize.
            So the distance from that edge scales: $u' + 0.5 = s\,(u + 0.5)$, and $u' = (u + 0.5)\,s - 0.5$.
            The principal point is a pixel coordinate, so the same rule moves it.
            The depth stage uses this rule to match a small depth map to its photo (plugins/metric.py, line 60).
            The test `test_resize_rule_matches_a_box_average` shrinks an image of its own column numbers and checks the rule.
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

            **Teach back.** A Polycam keyframe stores $T_{w\leftarrow c}$ with an OpenGL camera in a y-up world.
            Name the two fixed rotations that bring it into an OpenCV camera in the z-up testbed. On which side does each multiply?
            Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(r"""
            $W$ maps y-up world points to z-up: $(x, y, z) \mapsto (x, -z, y)$. It multiplies from the left.
            $C = \operatorname{diag}(1, -1, -1)$ maps OpenCV camera axes to OpenGL axes. It multiplies from the right: $T' = W\,T\,C$.
            """)}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread section 2 and the second derivation.
            Then read the axis table at the top of [`core/frames.py`](../../real2sim2real/core/frames.py).
            Next in the chain: [Poses from photos](03_poses_sfm.py) uses this projection for the reprojection error.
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
