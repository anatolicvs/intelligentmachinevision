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
def quat_to_matrix(q):
    """Rotation matrix of the quaternion q = (w, x, y, z). q needs no unit length: it is normalised first."""
    w, x, y, z = np.asarray(q, dtype=float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


@app.function
def quat_multiply(a, b):
    """Hamilton product a b of two quaternions (w, x, y, z): first rotate by b, then by a."""
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw])


@app.function
def quat_about_z(angle_deg):
    """Unit quaternion of a turn by angle_deg about +z."""
    h = math.radians(angle_deg) / 2
    return np.array([math.cos(h), 0.0, 0.0, math.sin(h)])


@app.function
def activate(raw_q, log_scales, logit):
    """Raw parameters of a splat file to a Gaussian: unit quaternion, standard deviations (m), opacity.

    The activations of 3DGS and 3DGRUT: normalize, exp, sigmoid (real2sim2real/core/gaussian_data.py).
    """
    q = np.asarray(raw_q, dtype=float)
    return q / np.linalg.norm(q), np.exp(np.asarray(log_scales, dtype=float)), 1.0 / (1.0 + math.exp(-logit))


@app.function
def covariance(q, s):
    """Covariance of a Gaussian with rotation q and standard deviations s: R diag(s^2) R^T (T1)."""
    R = quat_to_matrix(q)
    return R @ np.diag(np.asarray(s, dtype=float) ** 2) @ R.T


@app.function
def move_arrays(mean, q, s, A_q, t):
    """Bake a rigid motion (rotation A_q, translation t) into the arrays: new mean, new quaternion, same scales."""
    A = quat_to_matrix(A_q)
    return A @ np.asarray(mean, dtype=float) + np.asarray(t, dtype=float), quat_multiply(A_q, q), np.asarray(s, float)


@app.function
def ellipse_xy(mean, cov, k=2.0, n=96):
    """Top view: points of the k-sigma ellipse of the x, y marginal of a 3D Gaussian."""
    vals, vecs = np.linalg.eigh(np.asarray(cov, dtype=float)[:2, :2])
    a = np.linspace(0.0, 2.0 * math.pi, n)
    circle = np.stack([np.cos(a), np.sin(a)], axis=0)
    pts = vecs @ (k * np.sqrt(np.maximum(vals, 0.0))[:, None] * circle)
    return pts.T + np.asarray(mean, dtype=float)[:2]


@app.function
def sh_constants():
    """Real SH constants of degree 0 and 1 used by 3DGS: C0 = 1 / (2 sqrt(pi)), C1 = sqrt(3) / (2 sqrt(pi))."""
    return 0.28209479177387814, 0.4886025119029199


@app.function
def sh_colour(k0, k1, d):
    """One colour channel seen from the unit direction d (Gaussian to camera), SH degree 0 and 1.

    The 3DGS order of the degree-1 band: c = C0 k0 - C1 y k[0] + C1 z k[1] - C1 x k[2] (+ 0.5 offset).
    """
    c0, c1 = sh_constants()
    x, y, z = d
    return c0 * k0 + 0.5 - c1 * y * k1[0] + c1 * z * k1[1] - c1 * x * k1[2]


@app.function
def sh1_lobe(k1):
    """The degree-1 band as one vector w: colour = C0 k0 + 0.5 + w . d."""
    _, c1 = sh_constants()
    return c1 * np.array([-k1[2], -k1[0], k1[1]])


@app.function
def rotate_sh1(k1, A):
    """Degree-1 coefficients whose lobe is A w: the band turns like a vector."""
    _, c1 = sh_constants()
    w = np.asarray(A, dtype=float) @ sh1_lobe(k1)
    return np.array([-w[1] / c1, w[2] / c1, -w[0] / c1])


@app.function
def azimuth_dir(phi_deg):
    """Horizontal unit direction at azimuth phi (degrees) in the x, y plane."""
    p = math.radians(phi_deg)
    return np.array([math.cos(p), math.sin(p), 0.0])


@app.function
def colour_curves(theta_deg, k0, k1, n=73):
    """Colour against the view azimuth: before the turn, after a correct turn, after a turn without SH rotation."""
    A = quat_to_matrix(quat_about_z(theta_deg))
    k1_turned = rotate_sh1(k1, A)
    phis = np.linspace(-180.0, 180.0, n)
    before = np.array([sh_colour(k0, k1, azimuth_dir(p)) for p in phis])
    right = np.array([sh_colour(k0, k1_turned, azimuth_dir(p)) for p in phis])
    wrong = np.array([sh_colour(k0, k1, azimuth_dir(p)) for p in phis])   # arrays turned, SH left alone
    return phis, before, right, wrong


@app.function
def colmap_to_usd_turn():
    """The fixed turn of the 3DGRUT exporter (usd_util.py lines 143 to 145): (x, y, z) to (-x, -z, -y)."""
    return np.array([[-1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, -1.0, 0.0]])


@app.function
def tex_sci(x):
    """A number as LaTeX, scientific below 1e-3: 2.6e-18 becomes 2.6 \\times 10^{-18}."""
    if x == 0 or abs(x) >= 1e-3:
        return f"{x:.4f}"
    mant, exp = f"{x:.1e}".split("e")
    return rf"{mant} \times 10^{{{int(exp)}}}"


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("Which raw numbers does a splat file store for one Gaussian, and how does the renderer activate them?",
         "Mean, quaternion, log scales, opacity logit, SH colour. Normalize the quaternion, exp the scales, sigmoid the logit."),
        ("Why does multiplying a raw quaternion by 2 change nothing?",
         "The renderer divides q by its length before it builds R."),
        ("A rigid motion A, t moves a Gaussian. What happens to mean, quaternion and scales?",
         "Mean becomes A mu + t, quaternion becomes $q_{A}$ q, scales stay. The covariance becomes A Sigma $A^{\\top}$."),
        ("Why does the export put the turn into a USD prim transform instead of into the arrays?",
         "The renderer applies the prim transform to the whole Gaussian, its view directions included. Baked arrays also need a rotation of the SH."),
        ("How does the degree-1 SH band change under a turn A of the world?",
         "It turns like a vector: its lobe w becomes A w."),
        ("What does the 3DGRUT exporter turn do to a COLMAP world?",
         "(x, y, z) becomes (-x, -z, -y): COLMAP up (-y) becomes USD up (+z)."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Gaussian from rotation and scales",
         r"A 3D Gaussian with rotation $R$ and standard deviations $s_1, s_2, s_3$ along its own axes has the "
         r"covariance $\Sigma = R\,\mathrm{diag}(s_1^2, s_2^2, s_3^2)\,R^\top$."),
        ("T2", "Linear map of a Gaussian",
         r"The map $p \mapsto A p + t$ sends a Gaussian with mean $\mu$ and covariance $\Sigma$ to the Gaussian "
         r"with mean $A\mu + t$ and covariance $A \Sigma A^\top$."),
        ("T3", "Quaternion product composes turns",
         r"For unit quaternions $a$ and $b$, the product $a\,b$ is the quaternion of the turn $R(a)\,R(b)$."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("D", "Raw numbers to a Gaussian", ["T1"]),
        ("M", "Move mean and quaternion only", ["D", "T2", "T3"]),
        ("S", "Turn the colour lobe too", ["M", "T2"]),
        ("U", "Prim transform moves everything", ["M", "S"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "A Gaussian has covariance Sigma. You apply the linear map A to all its points. What is the new covariance?",
         "A Sigma Aᵀ", ["A Sigma", "Sigma, unchanged", "Aᵀ Sigma A"],
         "A linear map of a Gaussian gives a Gaussian with covariance A Sigma $A^{\\top}$ (T2). The order matters: "
         "$A^{\\top}$ Sigma A belongs to the inverse direction. If this was new, read "
         "[Gaussian splatting](30_gaussian_splatting.py), section 1."),
        ("footing", "The testbed world is +Z up. An ARKit world is +Y up. Which axis of the testbed is ARKit up?",
         "+z", ["+y", "-y", "-z"],
         "core/frames.py maps (x, y, z) of a y-up world to (x, -z, y), so ARKit +y lands on testbed +z. "
         "If this was new, read [Cameras and frames](02_cameras_frames.py), section 2."),
        (1, "A raw quaternion (2, 0, 0, 0) comes from the file. Which turn does the renderer use?",
         "No turn at all", ["A turn by 180 degrees", "A turn twice as large", "A stretch by a factor of 2"],
         "The renderer divides q by its length (activation normalize): (2, 0, 0, 0) becomes (1, 0, 0, 0), the identity. "
         "The size of a raw quaternion carries no meaning."),
        (1, "The file stores the log scale -3 for one axis. What is the standard deviation along that axis?",
         "0.0498 m", ["-3 m", "0.001 m", "0.95 m"],
         "The activation is exp: $e^{-3}$ = 0.0498 m. Reading -3 as metres skips the activation; 0.95 is the sigmoid of 3, "
         "the opacity rule."),
        (2, "You turn the world by 90 degrees about z. What happens to the three standard deviations of a Gaussian?",
         "They stay the same", ["They swap x and y", "They turn into negative numbers", "They grow by the factor sqrt(2)"],
         "A rigid turn moves the axes of the Gaussian, not their lengths: s stays and the quaternion takes the turn. "
         "Swapping $s_{x}$ and $s_{y}$ would also need a change of R: that bookkeeping is the quaternion's job."),
        (3, "You turn the arrays of a splat by 90 degrees but keep its SH coefficients. A camera looks from where the bright side now is. What does it see?",
         "The colour of a side 90 degrees away",
         ["The bright side, as before the turn", "A black spot where the lobe was", "The mean colour from every side"],
         "The degree-1 band is a lobe in world axes. Without its own turn, the lobe still points the old way. "
         "The camera sees the colour that the old model showed 90 degrees away."),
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
def test_covariance_matches_samples():
    # Monte Carlo: points R (s * z), z ~ N(0, I). 400,000 draws estimate each variance with a relative standard
    # error of sqrt(2 / n) = 0.22 %; a 3 % tolerance on the largest entry fails a correct claim with p < 1e-9.
    rng = np.random.default_rng(5)
    q, s = np.array([0.9, 0.2, -0.3, 0.4]), np.array([0.05, 0.02, 0.01])
    pts = (rng.standard_normal((400_000, 3)) * s) @ quat_to_matrix(q).T
    sample = np.cov(pts.T)
    assert np.max(np.abs(sample - covariance(q, s))) < 0.03 * np.max(s) ** 2


@app.function
def test_quaternion_product_composes_turns():
    rng = np.random.default_rng(1)
    for _ in range(20):
        a, b = rng.standard_normal(4), rng.standard_normal(4)
        a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
        assert np.allclose(quat_to_matrix(quat_multiply(a, b)), quat_to_matrix(a) @ quat_to_matrix(b), atol=1e-12)


@app.function
def test_baked_arrays_equal_the_transformed_gaussian():
    rng = np.random.default_rng(2)
    mean, q, s = rng.standard_normal(3), rng.standard_normal(4), np.exp(rng.uniform(-5, -2, 3))
    A_q, t = quat_about_z(37.0), np.array([0.4, -1.0, 0.2])
    m2, q2, s2 = move_arrays(mean, q, s, A_q, t)
    A = quat_to_matrix(A_q)
    assert np.allclose(m2, A @ mean + t) and np.allclose(s2, s)
    assert np.allclose(covariance(q2, s2), A @ covariance(q, s) @ A.T, atol=1e-15)


@app.function
def test_raw_quaternion_length_does_not_matter():
    q = np.array([0.3, -0.1, 0.5, 0.2])
    assert np.allclose(covariance(activate(q, [0, 0, 0], 0)[0], [1, 2, 3]),
                       covariance(activate(7.5 * q, [0, 0, 0], 0)[0], [1, 2, 3]))


@app.function
def test_sh1_rotation_keeps_the_colour_seen_from_each_direction():
    # Independent route: the colour of the turned model seen from A d equals the colour of the old model from d.
    rng = np.random.default_rng(4)
    k0, k1 = 0.3, rng.standard_normal(3)
    A = quat_to_matrix(rng.standard_normal(4))
    k1_turned = rotate_sh1(k1, A)
    for _ in range(20):
        d = rng.standard_normal(3)
        d /= np.linalg.norm(d)
        assert abs(sh_colour(k0, k1_turned, A @ d) - sh_colour(k0, k1, d)) < 1e-12


@app.function
def test_colmap_turn_is_a_rotation_with_up_to_up():
    T = colmap_to_usd_turn()
    assert np.allclose(T @ T.T, np.eye(3)) and np.isclose(np.linalg.det(T), 1.0)
    assert np.allclose(T @ np.array([0.0, -1.0, 0.0]), [0.0, 0.0, 1.0])


@app.function
def test_quiz_answers():
    # The numbers of quiz_cards(): the identity from (2, 0, 0, 0), e^-3 = 0.0498, the sigmoid of 3 = 0.95,
    # the unchanged scales, the 90 degree shift of the colour lobe.
    assert np.allclose(quat_to_matrix([2.0, 0, 0, 0]), np.eye(3))
    assert abs(math.exp(-3.0) - 0.0498) < 5e-5 and abs(activate([1, 0, 0, 0], [0, 0, 0], 3.0)[2] - 0.95) < 5e-3
    _, _, s2 = move_arrays([0, 0, 0], [1, 0, 0, 0], [0.1, 0.2, 0.3], quat_about_z(90.0), [0, 0, 0])
    assert np.allclose(s2, [0.1, 0.2, 0.3])
    k1 = np.array([0.0, 0.0, -1.0])     # lobe along +x
    phis, before, right, wrong = colour_curves(90.0, 0.0, k1, n=361)
    assert abs(phis[int(np.argmax(before))] - 0.0) < 1.01 and abs(phis[int(np.argmax(right))] - 90.0) < 1.01
    assert np.allclose(wrong, before)
    yup_to_zup = np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])   # core/frames.py, y_up to z_up
    assert np.allclose(yup_to_zup @ [0, 1.0, 0], [0, 0, 1.0])
    # Footing: points L z with Sigma = L L^T map to (A L) z, whose covariance is A Sigma A^T, not A^T Sigma A.
    A, L = np.array([[1.0, 2.0], [0.0, 1.0]]), np.array([[1.0, 0.0], [0.5, 2.0]])
    S = L @ L.T
    assert np.allclose((A @ L) @ (A @ L).T, A @ S @ A.T) and not np.allclose(A @ S @ A.T, A.T @ S @ A)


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

    # One color for each role, the same in every chapter (AUTHORING.md).
    STATE = {"light": "#246bce", "dark": "#75a7ff"}
    UNCERTAINTY = {"light": "#b45b1b", "dark": "#ffad66"}
    DATA = {"light": "#147a68", "dark": "#5ed5bd"}
    WEIGHT = {"light": "#a23b78", "dark": "#f08bc2"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    return DATA, MODEL, ObservablePlot, STATE, TangleLatex, UNCERTAINTY, WEIGHT, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # From a splat to a USD stage: one Gaussian as data, and the frame change

    The testbed builds its scene in a metric world with +Z up. Isaac Sim reads the same scene as a USD stage.
    Each Gaussian of the splat must arrive with its place, its shape and its view-dependent colour intact.
    This notebook opens one Gaussian, moves it into another frame, and shows which numbers must change.

    | Where this idea lives in the repository | File |
    |---|---|
    | Reader of gsplat PLY files and 3DGRUT checkpoints | [`real2sim2real/core/gaussian_data.py`](../../real2sim2real/core/gaussian_data.py) |
    | Export plugin `export.isaac_usd` | [`real2sim2real/plugins/export_isaac.py`](../../real2sim2real/plugins/export_isaac.py) |
    | Tests of values, frames and cameras | [`real2sim2real/tests/test_export_isaac_usd.py`](../../real2sim2real/tests/test_export_isaac_usd.py) |
    | Web viewer of a splat | [`real2sim2real/tools/view_splat.py`](../../real2sim2real/tools/view_splat.py) |

    Notation: $q$ is a quaternion $(w, x, y, z)$, $s$ the three standard deviations, $\alpha$ the opacity.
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
    ## 1. Raw numbers in the file, a Gaussian in the renderer

    A splat file holds numbers that an optimizer can change freely. The optimizer must never create a broken
    Gaussian, so the file keeps unconstrained values. A quaternion of any length, a log scale, an opacity logit.
    The renderer turns them into a valid Gaussian with fixed activations:
    $\hat q = q/\lVert q\rVert$, $s = e^{\ell}$, $\alpha = 1/(1 + e^{-o})$.
    Then T1 gives the shape: $\Sigma = R(\hat q)\,\mathrm{diag}(s^2)\,R(\hat q)^\top$.
    The plot shows the Gaussian from above: its two-sigma ellipse in the $x, y$ plane.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, UNCERTAINTY, WEIGHT, mo):
    raw = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"q &= \big(\note{qw}{\tangle{qw}},\ 0,\ 0,\ \note{qz}{\tangle{qz}}\big) \\"
                r"s &= \big(e^{\note{lx}{\tangle{lx}}},\ e^{\note{ly}{\tangle{ly}}},\ e^{-5}\big) \\"
                r"\alpha &= \sigma(\note{oo}{\tangle{o}})"
                r"\end{aligned}"
            ),
            parameters={
                "qw": {"value": 1.0, "min_value": -2.0, "max_value": 2.0, "step": 0.05, "digits": 2, "color": MODEL},
                "qz": {"value": 0.4, "min_value": -2.0, "max_value": 2.0, "step": 0.05, "digits": 2, "color": MODEL},
                "lx": {"value": -2.5, "min_value": -5.0, "max_value": -1.0, "step": 0.1, "digits": 1, "color": UNCERTAINTY},
                "ly": {"value": -3.5, "min_value": -5.0, "max_value": -1.0, "step": 0.1, "digits": 1, "color": UNCERTAINTY},
                "o": {"value": 1.0, "min_value": -6.0, "max_value": 8.0, "step": 0.1, "digits": 1, "color": WEIGHT},
            },
            notes={
                "qw": "raw real part, any size",
                "qz": "raw z part: turn about up",
                "lx": "log of the x spread",
                "ly": "log of the y spread",
                "oo": "opacity logit",
            },
            theme="light",
        )
    )
    return (raw,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, raw):
    _v, _v0 = raw.values, raw.committed_values

    def _gauss(v):
        q = [v["qw"], 0.0, 0.0, v["qz"]] if abs(v["qw"]) + abs(v["qz"]) > 0 else [1.0, 0.0, 0.0, 0.0]
        uq, s, a = activate(q, [v["lx"], v["ly"], -5.0], v["o"])
        return uq, s, a, ellipse_xy([0.0, 0.0, 0.0], covariance(uq, s))

    unit_q, spreads, alpha, _pts = _gauss(_v)
    _pts0 = _gauss(_v0)[3]
    yaw = math.degrees(2.0 * math.atan2(unit_q[3], unit_q[0]))
    _rows = [{"x": float(p[0]), "y": float(p[1]), "i": i} for i, p in enumerate(_pts)]
    _before = [{"x": float(p[0]), "y": float(p[1]), "i": i} for i, p in enumerate(_pts0)]
    _lim = 0.75
    ellipse_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, aspectRatio: 1,
            x: { domain: [-lim, lim], label: "x (m)", grid: true },
            y: { domain: [-lim, lim], label: "y (m)", grid: true },
            marks: [
                Plot.line(before, { x: "x", y: "y", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(rows, { x: "x", y: "y", stroke: "#246bce", strokeWidth: 2, fill: "#246bce",
                                  fillOpacity: alpha * 0.5 }),
                Plot.dot([{x: 0, y: 0}], { x: "x", y: "y", fill: "#222222" }),
            ],
        })
        """,
        variables={"rows": _rows, "before": _before, "lim": _lim, "alpha": float(alpha)},
        width=380,
        height=380,
    )
    mo.vstack(
        [
            raw,
            ellipse_plot,
            mo.md(
                rf"""
                $\lVert q\rVert = {math.hypot(_v["qw"], _v["qz"]):.3f}$, so $\hat q = ({unit_q[0]:.3f}, 0, 0, {unit_q[3]:.3f})$:
                a turn by ${yaw:.1f}^\circ$ about $z$.
                Standard deviations: $s_x = {spreads[0] * 100:.2f}$ cm, $s_y = {spreads[1] * 100:.2f}$ cm.
                Opacity $\alpha = {alpha:.3f}$ sets the fill. The dashed gray ellipse is the state before your last drag.
                """
            ),
        ],
        gap=0.6,
    )
    return alpha, spreads, unit_q, yaw


@app.cell(hide_code=True)
def _(alpha, mo, raw, yaw):
    _v = raw.values
    mo.md(rf"""
    **Analogy.** A thermostat dial can turn forever, yet the room stays between its limits.
    The raw numbers are the dial; the activation is the room.

    **Do.** Predict first, then drag to check:

    1. Double both $q_w$ and $q_z$. Does the ellipse turn?
    2. Drag $q_w$ through zero to a negative value. Where does the ellipse point?
    3. Drag the logit $o$ to 8. How close does $\alpha$ get to 1?

    **Observe.** The ratio $q_z/q_w = {(_v["qz"] / _v["qw"]) if _v["qw"] else float("inf"):.3f}$ alone sets the turn, now ${yaw:.1f}^\circ$.
    The opacity is $\alpha = {alpha:.4f}$; no logit reaches 0 or 1 exactly.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_raw = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_raw])
    return (check_raw,)


@app.cell(hide_code=True)
def _(check_raw, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_raw.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Move the Gaussian into another frame

    The splat lives in the testbed world. A USD stage can sit in another frame, for example the COLMAP frame of
    3DGRUT (y down). So the export must move each Gaussian by a rigid motion $p \mapsto A p + t$.
    T2 says what the result must be: mean $A\mu + t$, covariance $A\Sigma A^\top$.
    Which stored numbers give that? With $\Sigma = R\,\mathrm{diag}(s^2)R^\top$ (T1),
    $A\Sigma A^\top = (AR)\,\mathrm{diag}(s^2)\,(AR)^\top$. So the scales stay and the turn becomes $A R$.
    T3 turns $A R$ into the quaternion product $q_A\,q$.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, TangleLatex, mo):
    motion = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"A &= R_z(\note{th}{\tangle{theta}}^\circ),\quad t = (\note{tx}{\tangle{tx}},\ 0,\ 0) \\"
                r"q' &= q_A\, q(\note{ps}{\tangle{psi}}^\circ),\quad s' = s"
                r"\end{aligned}"
            ),
            parameters={
                "theta": {"value": 60.0, "min_value": -180.0, "max_value": 180.0, "step": 5.0, "digits": 0, "color": MODEL},
                "tx": {"value": 0.3, "min_value": -0.5, "max_value": 0.5, "step": 0.05, "digits": 2, "color": MODEL},
                "psi": {"value": 20.0, "min_value": -90.0, "max_value": 90.0, "step": 5.0, "digits": 0, "color": DATA},
            },
            notes={"th": "turn of the frame", "tx": "shift of the frame", "ps": "own turn in the file"},
            theme="light",
        )
    )
    return (motion,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, motion):
    _v = motion.values
    _mean, _s = np.array([0.25, 0.1, 0.0]), np.array([0.18, 0.05, 0.02])
    _q = quat_about_z(_v["psi"])
    _Aq, _t = quat_about_z(_v["theta"]), np.array([_v["tx"], 0.0, 0.0])
    _A = quat_to_matrix(_Aq)
    m2, q2, s2 = move_arrays(_mean, _q, _s, _Aq, _t)
    _target = _A @ covariance(_q, _s) @ _A.T
    route_error = float(np.max(np.abs(covariance(q2, s2) - _target)))
    _wrong = ellipse_xy(m2, covariance(_q, _s))               # mean moved, quaternion left alone
    _rows = []
    for _name, _pts in (("file frame", ellipse_xy(_mean, covariance(_q, _s))), ("moved: q_A q", ellipse_xy(m2, covariance(q2, s2))),
                        ("moved: mean only", _wrong)):
        _rows += [{"x": float(p[0]), "y": float(p[1]), "i": i, "curve": _name} for i, p in enumerate(_pts)]
    move_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, aspectRatio: 1,
            color: { legend: true, domain: ["file frame", "moved: q_A q", "moved: mean only"],
                     range: ["#888888", "#246bce", "#b45b1b"] },
            x: { domain: [-0.8, 0.8], label: "x (m)", grid: true },
            y: { domain: [-0.8, 0.8], label: "y (m)", grid: true },
            marks: [
                Plot.line(rows, { x: "x", y: "y", z: "curve", stroke: "curve", strokeWidth: 2 }),
                Plot.dot([{x: 0, y: 0}], { x: "x", y: "y", fill: "#222222" }),
            ],
        })
        """,
        variables={"rows": _rows},
        width=420,
        height=420,
    )
    mo.vstack(
        [
            motion,
            move_plot,
            mo.md(
                rf"""
                New mean $({m2[0]:.3f}, {m2[1]:.3f}, {m2[2]:.3f})$ m. Scales stay $({s2[0]:.2f}, {s2[1]:.2f}, {s2[2]:.2f})$ m.
                $\max\lvert\Sigma(q', s') - A\Sigma A^\top\rvert = {tex_sci(route_error)}$: the baked arrays and T2 agree.
                The orange ellipse moved its mean but kept $q$: it points the wrong way unless $\theta = 0$.
                """
            ),
        ],
        gap=0.6,
    )
    return m2, q2, route_error, s2


@app.cell(hide_code=True)
def _(mo, motion, route_error):
    mo.md(rf"""
    **Analogy.** Carry a tilted picture frame into the next room. Its size does not change; its tilt adds to the turn of your walk.

    **Do.** Predict first, then drag to check:

    1. Set $\theta = 0$. Which two ellipses overlap?
    2. Set $\theta = 90^\circ$. By how much does the blue ellipse turn against the gray one?
    3. Drag $t_x$. Does the shape of any ellipse change?

    **Observe.** The frame turn is now ${motion.values["theta"]:.0f}^\circ$, and the two routes differ by ${tex_sci(route_error)}$.
    The blue ellipse turns by $\theta + \psi$ in total; the orange one keeps only $\psi$.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_move = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_move])
    return (check_move,)


@app.cell(hide_code=True)
def _(check_move, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_move.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. The colour lobe must turn too, so a prim transform does the move

    Section 2 moved the shape. But a Gaussian also has a view-dependent colour: spherical harmonics (SH).
    The degree-1 band is one vector $w$ in world axes: colour $= C_0 k_0 + 0.5 + w\cdot d$, with $d$ the view direction.
    After the turn $A$ (T2), a camera at $A d$ must see what a camera at $d$ saw before. That needs $w' = A w$.
    Baked arrays therefore also need a turned SH band, and higher bands need larger turn matrices.
    A USD prim transform avoids all of it. The renderer applies $A, t$ to the whole Gaussian, view rays included.
    The plugin `export.isaac_usd` writes the arrays unchanged and puts the frame on the prim.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, TangleLatex, mo):
    lobe = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"A &= R_z(\note{th}{\tangle{theta}}^\circ) \\"
                r"w &= C_1\,(\note{kx}{\tangle{kx}},\ \note{ky}{\tangle{ky}},\ 0)"
                r"\end{aligned}"
            ),
            parameters={
                "theta": {"value": 90.0, "min_value": -180.0, "max_value": 180.0, "step": 5.0, "digits": 0, "color": MODEL},
                "kx": {"value": 0.8, "min_value": -1.0, "max_value": 1.0, "step": 0.05, "digits": 2, "color": DATA},
                "ky": {"value": 0.2, "min_value": -1.0, "max_value": 1.0, "step": 0.05, "digits": 2, "color": DATA},
            },
            notes={"th": "turn of the frame", "kx": "lobe toward +x", "ky": "lobe toward +y"},
            theme="light",
        )
    )
    return (lobe,)


@app.cell(hide_code=True)
def _(ObservablePlot, lobe, mo):
    _v = lobe.values
    _k1 = np.array([-_v["ky"], 0.0, -_v["kx"]])     # w = C1 (kx, ky, 0) in the 3DGS order of the band
    phis, _before, _right, _wrong = colour_curves(_v["theta"], 0.0, _k1)
    wrong_error = float(np.max(np.abs(_wrong - _right)))
    _rows = []
    for _name, _c in (("before the turn", _before), ("prim transform", _right), ("arrays, SH not turned", _wrong)):
        _rows += [{"phi": float(p), "c": float(c), "curve": _name} for p, c in zip(phis, _c)]
    colour_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            color: { legend: true, domain: ["before the turn", "prim transform", "arrays, SH not turned"],
                     range: ["#888888", "#246bce", "#b45b1b"] },
            x: { domain: [-180, 180], label: "view azimuth (degrees)", grid: true },
            y: { label: "colour channel", grid: true },
            marks: [
                Plot.line(rows.filter(d => d.curve !== "arrays, SH not turned"),
                          { x: "phi", y: "c", z: "curve", stroke: "curve", strokeWidth: 2 }),
                Plot.line(rows.filter(d => d.curve === "arrays, SH not turned"),
                          { x: "phi", y: "c", stroke: "curve", strokeWidth: 2, strokeDasharray: "6,4" }),
            ],
        })
        """,
        variables={"rows": _rows},
        width=620,
        height=280,
    )
    mo.vstack(
        [
            lobe,
            colour_plot,
            mo.md(
                rf"""
                Colour of one channel seen from each horizontal direction. The blue curve is the gray one shifted by
                $\theta = {_v["theta"]:.0f}^\circ$. The dashed orange curve did not move: it lies on the gray one.
                Its largest error against the blue curve is ${wrong_error:.3f}$.
                """
            ),
        ],
        gap=0.6,
    )
    return (wrong_error,)


@app.cell(hide_code=True)
def _(lobe, mo, wrong_error):
    mo.md(rf"""
    **Analogy.** A lamp shade with one bright side. Turn the room, and the bright side must face the new window, not the old one.

    **Do.** Predict first, then drag to check:

    1. Set $k_x = k_y = 0$. Do the three curves differ?
    2. Set $\theta = 180^\circ$. Where does the bright side of the blue curve go?
    3. Set $\theta = 0$. Which curves overlap?

    **Observe.** At $\theta = {lobe.values["theta"]:.0f}^\circ$ the untouched SH band is off by up to ${wrong_error:.3f}$.
    Isaac Sim's own converter had this fault until version 0.1.23 (its changelog, 2026-08-11).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_lobe = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_lobe])
    return (check_lobe,)


@app.cell(hide_code=True)
def _(check_lobe, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_lobe.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: why the scales stay and the quaternion multiplies": mo.md(r"""
            Why start from T1? The renderer builds $\Sigma$ from $R$ and $s$, so the file can only store those.
            T2 asks for $A\Sigma A^\top = A R\,\mathrm{diag}(s^2)R^\top A^\top$.
            Why group it this way? $A R$ is again a turn, because a product of turns is a turn.
            So the new Gaussian has the turn $A R$ and the same $\mathrm{diag}(s^2)$: the scales stay.
            Why the quaternion product? T3 says $R(q_A\,q) = R(q_A)R(q) = A R$.
            The test `test_baked_arrays_equal_the_transformed_gaussian` checks this to $10^{-15}$.
            """),
            "Derivation: why the degree-1 band turns like a vector": mo.md(r"""
            Why look at directions? The degree-1 basis functions are $-C_1 y$, $C_1 z$, $-C_1 x$ of the unit direction $d$.
            So the band is linear in $d$: colour $= C_0 k_0 + 0.5 + w\cdot d$ with $w = C_1(-k_3, -k_1, k_2)$.
            What must hold after the turn? A camera at $A d$ sees the old colour from $d$: $w'\cdot(A d) = w\cdot d$.
            For every $d$ this means $A^\top w' = w$, so $w' = A w$.
            The test `test_sh1_rotation_keeps_the_colour_seen_from_each_direction` checks it for random turns.
            Degree 2 and 3 need a 5 by 5 and a 7 by 7 turn matrix (Wigner matrices).
            """),
            "Derivation: the turn of the 3DGRUT exporter": mo.md(r"""
            Why a fixed turn? 3DGRUT trains in the COLMAP frame, where y points down.
            USD in Isaac Sim has +Z up. The exporter puts $(x, y, z) \mapsto (-x, -z, -y)$ on the volume prim
            (third_party/3DGRUT-ArtiFixer, `threedgrut/export/usd_util.py`, lines 143 to 145).
            COLMAP up is $-y$; the map sends it to $+z$.
            The testbed splat is already +Z up, so `export.isaac_usd` writes the identity there instead.
            The test `test_colmap_turn_is_a_rotation_with_up_to_up` checks the turn.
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

            **Teach back.** A colleague turns a splat by 90 degrees with numpy: new positions and new quaternions,
            nothing else. In Isaac Sim the shapes look right, but a shiny cup now glints on the wrong side. Explain why, and name two fixes.
            """),
            mo.accordion({"Answer": mo.md(r"""
            Positions and quaternions carry the shape (sections 1 and 2). The SH bands carry the view-dependent colour,
            and they still point the old way (section 3). Fix one: turn the SH bands too, degree 1 like a vector.
            Fix two: keep the arrays and put the turn on the USD prim; the renderer then turns everything.
            """)}),
            mo.md(r"""
            **Gap check.** If the shape part did not come, reread section 2 and the first derivation.
            If the colour part did not come, reread section 3 and the second derivation.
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
