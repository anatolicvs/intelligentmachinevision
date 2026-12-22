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
def field_setup():
    """Goal, obstacle center and obstacle width (m) of the potential field of section 1."""
    return np.array([5.0, 0.0]), np.array([2.5, 0.0]), 0.6


@app.function
def potential(p, kr):
    """f(p) = |p - goal|^2 / 2 + kr exp(-|p - obstacle|^2 / (2 w^2)): a bowl at the goal plus a bump at the obstacle.

    Works on arrays of points with the last axis of length 2.
    """
    goal, obst, w = field_setup()
    p = np.asarray(p, dtype=float)
    d2 = np.sum((p - obst) ** 2, axis=-1)
    return 0.5 * np.sum((p - goal) ** 2, axis=-1) + kr * np.exp(-d2 / (2.0 * w * w))


@app.function
def gradient(p, kr):
    """The gradient of the potential: (p - goal) - kr e (p - obstacle) / w^2, with e the bump value."""
    goal, obst, w = field_setup()
    d = np.asarray(p, dtype=float) - obst
    e = math.exp(-(d @ d) / (2.0 * w * w))
    return (np.asarray(p, dtype=float) - goal) - kr * e * d / (w * w)


@app.function
def hessian(p, kr):
    """The Hessian of the potential: I + kr e (d d^T / w^4 - I / w^2)."""
    goal, obst, w = field_setup()
    d = np.asarray(p, dtype=float) - obst
    e = math.exp(-(d @ d) / (2.0 * w * w))
    return np.eye(2) + kr * e * (np.outer(d, d) / w ** 4 - np.eye(2) / w ** 2)


@app.function
def newton_path(p0, kr, steps=30):
    """Newton on the gradient: p <- p - H^-1 grad f. Finds any critical point, not only minima."""
    path = [np.asarray(p0, dtype=float)]
    for _ in range(steps):
        p = path[-1]
        g = gradient(p, kr)
        if np.linalg.norm(g) < 1e-12:
            break
        H = hessian(p, kr)
        if abs(np.linalg.det(H)) < 1e-12:
            break
        q = p - np.linalg.solve(H, g)
        if np.linalg.norm(q) > 50.0:
            path.append(q)
            break
        path.append(q)
    return path


@app.function
def descent_path(p0, kr, alpha=0.05, steps=400):
    """Gradient descent with a fixed step alpha."""
    path = [np.asarray(p0, dtype=float)]
    for _ in range(steps):
        path.append(path[-1] - alpha * gradient(path[-1], kr))
    return path


@app.function
def classify(H):
    """'minimum', 'maximum' or 'saddle' from the signs of the Hessian eigenvalues."""
    lam = np.linalg.eigvalsh(H)
    if lam[0] > 0:
        return "minimum"
    if lam[-1] < 0:
        return "maximum"
    return "saddle"


@app.function
def critical_points(kr):
    """All critical points with their type. grad f = 0 needs p - goal parallel to p - obstacle,
    so every critical point lies on the axis through both. Scan the axis for sign changes of df/dx, then bisect.
    """
    goal, obst, w = field_setup()
    xs = np.linspace(-3.0, 9.0, 2401)
    dfdx = lambda x: (x - goal[0]) - kr * np.exp(-((x - obst[0]) ** 2) / (2.0 * w * w)) * (x - obst[0]) / (w * w)
    g = dfdx(xs)
    found = [(np.array([x, 0.0]), classify(hessian((x, 0.0), kr))) for x in xs[g == 0.0]]
    for k in np.nonzero(np.sign(g[:-1]) * np.sign(g[1:]) < 0)[0]:
        a, b = xs[k], xs[k + 1]
        for _ in range(60):
            m = 0.5 * (a + b)
            if np.sign(dfdx(m)) == np.sign(dfdx(a)):
                a = m
            else:
                b = m
        q = np.array([0.5 * (a + b), 0.0])
        found.append((q, classify(hessian(q, kr))))
    return found


@app.function
def terrain_patches(seed=8):
    """Seeded features (slope in degrees, step height in cm) of 10 drivable and 10 blocked LiDAR patches."""
    rng = np.random.default_rng(seed)
    good = np.column_stack([rng.normal(5.0, 2.0, 10), rng.normal(4.0, 1.5, 10)])
    bad = np.column_stack([rng.normal(14.0, 2.5, 10), rng.normal(12.0, 2.5, 10)])
    return np.clip(good, 0.3, 19.7), np.clip(bad, 0.3, 19.7)


@app.function
def max_margin_line(X, y):
    """The separating line n.x + b = 0 (|n| = 1) with the widest margin, by enumeration of support sets.

    In the plane the widest line touches one point of each class (normal along their difference),
    or two points of one class and one of the other (line parallel to the two). Each candidate is scored
    by its smallest signed distance y_i (n.x_i + b); the best positive score is the margin.
    Returns (n, b, margin), or None when no line separates the classes.
    """
    P, N = X[y > 0], X[y < 0]
    normals, offsets = [], []
    for p in P:
        for q in N:
            n = (p - q) / np.linalg.norm(p - q)
            normals.append(n)
            offsets.append(-n @ (p + q) / 2.0)
    for S, other, sign in ((P, N, 1.0), (N, P, -1.0)):
        for i in range(len(S)):
            for k in range(i + 1, len(S)):
                t = S[k] - S[i]
                n = np.array([-t[1], t[0]]) / np.linalg.norm(t)
                for o in other:
                    b = -(n @ S[i] + n @ o) / 2.0
                    if sign * (n @ S[i] + b) < 0:
                        n, b = -n, -b
                    normals.append(n)
                    offsets.append(b)
    Nm, B = np.array(normals), np.array(offsets)
    scores = (y[:, None] * (X @ Nm.T + B[None, :])).min(axis=0)
    k = int(np.argmax(scores))
    if scores[k] <= 0:
        return None
    return Nm[k], float(B[k]), float(scores[k])


@app.function
def brute_margin(X, y, step_deg=0.05):
    """Widest margin over a dense fan of directions: (min over class +1 of u.x - max over class -1 of u.x) / 2."""
    phi = np.radians(np.arange(0.0, 360.0, step_deg))
    U = np.column_stack([np.cos(phi), np.sin(phi)])
    proj = X @ U.T
    return float(((proj[y > 0].min(axis=0) - proj[y < 0].max(axis=0)) / 2.0).max())


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("How does the Hessian classify a critical point (∇f = 0)?",
         "All eigenvalues positive: a minimum. All negative: a maximum. Mixed signs: a saddle."),
        ("What does Newton's method for optimization solve, and what is its trap?",
         "It solves ∇f = 0 with steps −H⁻¹∇f. It finds any critical point, so it can converge to a saddle or a maximum."),
        ("Where does a potential-field planner get stuck?",
         "At critical points other than the goal. Behind an obstacle, attraction and repulsion cancel on a saddle."),
        ("What is the signed distance of a point x to the line n·x + b = 0 with |n| = 1?",
         "n·x + b. Its sign tells the side, its size the distance."),
        ("What is the max-margin classifier?",
         "The separating line that keeps the largest smallest distance to the data. Only the closest points, the support vectors, decide it."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Critical point: zero gradient",
         r"A critical point of $f$ is a point where the gradient $\nabla f$ is zero."),
        ("T2", "Hessian: the second derivatives",
         r"The Hessian $H$ of $f$ is the matrix of second partial derivatives, $H_{ij} = \partial^2 f / \partial p_i \partial p_j$."),
        ("T3", "Symmetric: real eigenvalues, orthonormal eigenvectors",
         "Every symmetric matrix has real eigenvalues and an orthonormal basis of eigenvectors."),
        ("T4", "Dot with a unit vector",
         r"For a unit vector $n$, the dot product $n \cdot q$ is the signed length of the part of $q$ along $n$."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("C", "Hessian signs: minimum, maximum, saddle", ["T1", "T2", "T3"]),
        ("N", "Newton finds any critical point", ["T1", "T2"]),
        ("S", "Strong obstacle adds a saddle", ["C"]),
        ("D", "Signed distance tells the side", ["T4"]),
        ("M", "Widest gap: two or three supports", ["D"]),
        ("G", "Check what the optimizer found", ["S", "N", "M"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "Newton's method solves g(x) = 0. What is its step?",
         "x ← x − g(x) / g'(x)", ["x ← x − g'(x) / g(x)", "x ← x − g(x)", "x ← x − g'(x)"],
         r"The step goes to the root of the tangent $g(x) + g'(x)\,\Delta = 0$. "
         "The answer x − g(x) forgets to divide by the slope, so it ignores how steep g is. "
         "If this was new, read [Root finding](07_root_finding.py), section 1."),
        ("footing", "What are the eigenvalues of the symmetric matrix with the rows (1, 2) and (2, 1)?",
         "3 and −1", ["1 and 1", "2 and 2", "3 and 1"],
         r"The matrix stretches $(1, 1)$ by $1 + 2 = 3$ and $(1, -1)$ by $1 - 2 = -1$. "
         "The answer 1 and 1 reads the diagonal, which gives the eigenvalues only when the other entries are zero. "
         "If this was new, read [Matrices as maps](../foundations/01_linear_maps.py), section 2."),
        ("footing", "Which way does gradient descent move from a point?",
         "Against the gradient", ["Along the gradient", "Across the gradient", "To the nearest critical point"],
         r"$-\nabla f$ points downhill the fastest, so a small step lowers $f$. "
         "Moving to the nearest critical point of any type is what Newton does, the trap of section 1. "
         "If this was new, read [Least squares](../foundations/07_least_squares.py), section 3."),
        (1, "k_r = 6. At the stop behind the obstacle, H has the eigenvalues −2.32 and 8.39. What kind of point is it?",
         "A saddle", ["A minimum", "A maximum"],
         "Mixed signs: f climbs along one eigenvector and falls along the other. "
         "A minimum needs every eigenvalue positive. A zero gradient alone does not make the goal."),
        (1, "k_r = 6. Newton starts a little off the axis, behind the obstacle. Where does it end?",
         "On the saddle", ["On the goal", "On the maximum"],
         r"Newton solves $\nabla f = 0$, and the saddle is the nearest solution. "
         "Gradient descent from the same start escapes sideways and reaches the goal. Newton does not tell a minimum from a saddle."),
        (2, "The line n · x + b = 0 has |n| = 1, and n · q + b = −1.5 for a patch q. What does that say?",
         "Blocked side, 1.5 units away", ["Drivable side, 1.5 units away", "Blocked side, 2.25 units away", "On the line itself"],
         r"$n \cdot q + b$ is the signed distance (T4): its size is the distance, its sign the side. "
         "Here the drivable patches give positive values. The answer 2.25 squares the distance."),
        (2, "You move one drivable patch that is no support vector deeper into its cluster. What does the line do?",
         "It stays the same", ["It moves toward that patch", "It moves away from that patch"],
         "Only the closest points, the support vectors, decide the widest line. "
         "Every other point can move freely as long as it stays farther away than the margin."),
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
def test_gradient_and_hessian_match_finite_differences():
    rng = np.random.default_rng(2)
    h = 1e-6
    for _ in range(20):
        p, kr = rng.uniform(-1, 7, 2) * np.array([1.0, 0.5]), rng.uniform(0, 8)
        fd_g = np.array([(potential(p + h * e, kr) - potential(p - h * e, kr)) / (2 * h) for e in np.eye(2)])
        fd_H = np.column_stack([(gradient(p + h * e, kr) - gradient(p - h * e, kr)) / (2 * h) for e in np.eye(2)])
        assert np.allclose(gradient(p, kr), fd_g, atol=1e-7) and np.allclose(hessian(p, kr), fd_H, atol=1e-6)


@app.function
def test_without_obstacle_newton_takes_one_step():
    goal = field_setup()[0]
    path = newton_path((-1.0, 2.0), 0.0)
    assert np.allclose(path[1], goal, atol=1e-12) and len(path) == 2
    assert np.allclose(hessian((0.3, -0.4), 0.0), np.eye(2))


@app.function
def test_strong_obstacle_adds_a_saddle_and_a_maximum():
    weak, strong = critical_points(3.0), critical_points(6.0)
    assert [k for _, k in weak] == ["minimum"]
    assert sorted(k for _, k in strong) == ["maximum", "minimum", "saddle"]
    saddle = next(q for q, k in strong if k == "saddle")
    assert saddle[0] < field_setup()[1][0] and abs(saddle[1]) < 1e-9     # behind the obstacle, on the axis


@app.function
def test_newton_from_a_grid_finds_no_other_critical_points():
    # Independent 2D search: Newton from 221 starts. Every point it reaches is one of the axis points.
    for kr in (3.0, 4.0, 6.0, 9.0):
        axis = [q for q, _ in critical_points(kr)]
        for x in np.linspace(-1.0, 7.0, 17):
            for y in np.linspace(-3.0, 3.0, 13):
                q = newton_path((x, y), kr)[-1]
                if np.linalg.norm(gradient(q, kr)) < 1e-9:
                    assert min(np.linalg.norm(q - r) for r in axis) < 1e-7


@app.function
def test_newton_converges_to_the_saddle_but_descent_escapes():
    saddle = next(q for q, k in critical_points(6.0) if k == "saddle")
    end = newton_path(saddle + np.array([0.15, 0.3]), 6.0)[-1]
    assert np.linalg.norm(end - saddle) < 1e-9
    goal_min = next(q for q, k in critical_points(6.0) if k == "minimum")
    assert np.linalg.norm(descent_path(saddle + np.array([0.15, 0.3]), 6.0)[-1] - goal_min) < 1e-3
    # Exactly on the axis, gradient descent has no sideways push and stops at the saddle too.
    assert np.linalg.norm(descent_path((0.0, 0.0), 6.0)[-1] - saddle) < 1e-6


@app.function
def test_enumeration_finds_the_widest_margin():
    good, bad = terrain_patches()
    X, y = np.vstack([good, bad]), np.array([1.0] * 10 + [-1.0] * 10)
    n, b, m = max_margin_line(X, y)
    brute = brute_margin(X, y)
    assert m >= brute - 1e-9 and m - brute < 1e-3 * max(1.0, m)
    dist = y * (X @ n + b)
    assert np.min(dist) > 0 and abs(np.min(dist) - m) < 1e-12
    assert 2 <= int(np.sum(np.abs(dist - m) < 1e-9)) <= 3               # two or three support vectors


@app.function
def test_overlapping_classes_have_no_separating_line():
    good, bad = terrain_patches()
    X = np.vstack([good, bad, [[14.0, 12.0]]])
    y = np.array([1.0] * 10 + [-1.0] * 10 + [1.0])
    assert max_margin_line(X, y) is None and brute_margin(X, y) < 0


@app.function
def test_signed_distance_is_the_euclidean_distance_to_the_line():
    good, bad = terrain_patches()
    X, y = np.vstack([good, bad]), np.array([1.0] * 10 + [-1.0] * 10)
    n, b, _ = max_margin_line(X, y)
    q = np.array([10.0, 3.0])
    foot = q - (n @ q + b) * n                                          # the closest point of the line
    assert abs(n @ foot + b) < 1e-12 and abs(np.linalg.norm(q - foot) - abs(n @ q + b)) < 1e-12


@app.function
def test_quiz_answers():
    # The numbers of quiz_cards(). The terrain patches are seeded, so no check can fail by chance.
    assert len(newton_path((-1.0, 2.0), 0.0)) == 2                                   # footing 1: one Newton step
    assert np.allclose(np.linalg.eigvalsh(np.array([[1.0, 2.0], [2.0, 1.0]])), [-1.0, 3.0])   # footing 2
    p = np.array([0.6, 0.4])                                                         # footing 3: against the gradient
    assert potential(p - 0.01 * gradient(p, 6.0), 6.0) < potential(p, 6.0) < potential(p + 0.01 * gradient(p, 6.0), 6.0)
    saddle = next(q for q, k in critical_points(6.0) if k == "saddle")               # section 1: -2.32 and 8.39
    lam = np.linalg.eigvalsh(hessian(saddle, 6.0))
    assert abs(lam[0] + 2.32) < 0.005 and abs(lam[1] - 8.39) < 0.005 and classify(hessian(saddle, 6.0)) == "saddle"
    start = saddle + np.array([0.15, 0.3])
    assert np.linalg.norm(newton_path(start, 6.0)[-1] - saddle) < 1e-9               # Newton: the saddle
    goal_min = next(q for q, k in critical_points(6.0) if k == "minimum")
    assert np.linalg.norm(descent_path(start, 6.0)[-1] - goal_min) < 1e-3            # descent: the goal
    good, bad = terrain_patches()                                                    # section 2
    X, y = np.vstack([good, bad]), np.array([1.0] * 10 + [-1.0] * 10)
    n, b, m = max_margin_line(X, y)
    assert min(good @ n + b) > 0 > max(bad @ n + b)                                  # drivable side: positive
    foot = X[0] - (n @ X[0] + b) * n
    q = foot - 1.5 * n
    assert abs(n @ q + b + 1.5) < 1e-12 and abs(np.linalg.norm(q - foot) - 1.5) < 1e-12
    assert y[0] * (X[0] @ n + b) > m + 1.0                                           # patch 0 is no support vector
    moved = X.copy()
    moved[0] = X[0] + 1.0 * n                                                        # one unit deeper into its cluster
    n2, b2, m2 = max_margin_line(moved, y)
    assert np.allclose(n2, n, atol=1e-12) and abs(b2 - b) < 1e-12 and abs(m2 - m) < 1e-12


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
    DATA = {"light": "#147a68", "dark": "#5ed5bd"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    return DATA, MODEL, ObservablePlot, STATE, TangleLatex, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # The Hessian and the margin: what optimization finds

    The last part of computational linear algebra turns to optimization. Where the gradient vanishes, the Hessian tells what kind of point it is.
    A robot that plans with a potential field learns this the hard way. It can stop on a saddle behind an obstacle.
    Then we turn to a different optimum, the widest gap between two classes of terrain: the max-margin line.

    | Where this idea lives in the repository | File |
    |---|---|
    | Gradient descent, the condition number, Gauss-Newton | [`07_least_squares.py`](../foundations/07_least_squares.py) |
    | Newton-Raphson: the root finder behind Newton's optimization step | [`07_root_finding.py`](07_root_finding.py) |
    | Path planning on a grid | [`13_path_planning.py`](../robotics/13_path_planning.py) |
    | Eigenvalues of a symmetric 2 x 2 matrix | [`01_linear_maps.py`](../foundations/01_linear_maps.py) |

    | Source | Formulas in this notebook |
    |---|---|
    | ROB 101 textbook (Grizzle 2021), sections 12.2 to 12.6 | contour plots, gradient descent, the Hessian, Newton's method for a minimum, local and global |
    | ROB 101 textbook, sections 13.1 to 13.3 | separating lines, signed distance, the max-margin classifier |
    | Khatib (1986), *The International Journal of Robotics Research* 5(1), 90 to 98 | potential fields for obstacle avoidance |
    | Koditschek and Rimon (1990), *Advances in Applied Mathematics* 11(4), 412 to 442 | why potential fields have saddles |
    | Cortes and Vapnik (1995), *Machine Learning* 20, 273 to 297 | support vectors and the maximum margin |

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
    ## 1. Minimum, maximum or saddle: a potential field with one obstacle

    A mobile robot follows a potential. A bowl $\tfrac12 \lVert p - g \rVert^2$ pulls it to the goal $g$. A bump of height $k_r$ pushes it off the obstacle.
    The robot stops where the gradient vanishes, at a critical point (T1). Is every stop the goal? Behind an obstacle it need not be.
    The first derivatives are all zero there, so the second derivatives must decide (T2).
    The Hessian $H$ is symmetric, so its eigenvalues are real (T3). It decides the type of the point by their signs.
    Gradient descent steps downhill, $p \leftarrow p - \alpha \nabla f$.
    Newton's method solves $\nabla f = 0$ with steps $p \leftarrow p - H^{-1} \nabla f$: the Newton-Raphson of notebook 07, applied to the gradient.
    Newton does not care whether the point is a minimum. It goes to the nearest critical point of any type.
    Source: ROB 101 textbook, sections 12.2 to 12.6; Khatib (1986).

    Drag the colored numbers sideways. Click a number to type a value.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, STATE, TangleLatex, mo):
    field = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"f(p) &= \tfrac12 \lVert p - g \rVert^2 + \note{kk}{\tangle{kr}}\, e^{-\lVert p - o \rVert^2 / 2w^2} \\"
                r"p_0 &= (\note{xx}{\tangle{x0}},\ \note{yy}{\tangle{y0}})"
                r"\end{aligned}"
            ),
            parameters={
                "kr": {"value": 6.0, "min_value": 0.0, "max_value": 10.0, "step": 0.1, "digits": 1, "color": MODEL},
                "x0": {"value": 0.6, "min_value": -1.0, "max_value": 7.0, "step": 0.05, "digits": 2, "color": STATE},
                "y0": {"value": 0.4, "min_value": -3.0, "max_value": 3.0, "step": 0.05, "digits": 2, "color": STATE},
            },
            notes={
                "kk": "obstacle strength",
                "xx": "start x (m)",
                "yy": "start y (m)",
            },
            theme="light",
        )
    )
    return (field,)


@app.cell(hide_code=True)
def _(ObservablePlot, field, mo):
    _v, _v0 = field.values, field.committed_values
    _kr, _p0 = float(_v["kr"]), np.array([float(_v["x0"]), float(_v["y0"])])
    _nx, _ny = 81, 61
    _xs, _ys = np.linspace(-1.0, 7.0, _nx), np.linspace(3.0, -3.0, _ny)
    _X, _Y = np.meshgrid(_xs, _ys)
    _F = potential(np.stack([_X, _Y], axis=-1), _kr).ravel().tolist()
    _newton = newton_path(_p0, _kr)
    _descent = descent_path(_p0, _kr)
    _crit = critical_points(_kr)
    _end = _newton[-1]
    _converged = np.linalg.norm(gradient(_end, _kr)) < 1e-9
    _kind = classify(hessian(_end, _kr)) if _converged else None
    _plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: [-1, 7], label: "x (m)" },
            y: { domain: [-3, 3], label: "y (m)" },
            color: { legend: true, domain: ["gradient descent", "Newton", "start before the drag"], range: ["#147a68", "#246bce", "#888888"] },
            symbol: { legend: true, domain: ["minimum", "maximum", "saddle"], range: ["circle", "triangle", "times"] },
            marks: [
                Plot.contour(F, { width: nx, height: ny, x1: -1, y1: 3, x2: 7, y2: -3, thresholds: 24, stroke: "#bbbbbb", fill: "none" }),
                Plot.line(descent, { x: "x", y: "y", stroke: "#147a68", strokeWidth: 2, clip: true }),
                Plot.line(newton, { x: "x", y: "y", stroke: "#246bce", strokeWidth: 2, strokeDasharray: "5,3", clip: true }),
                Plot.dot(newton, { x: "x", y: "y", fill: "#246bce", r: 2.5, clip: true }),
                Plot.dot(crit, { x: "x", y: "y", symbol: "k", stroke: "#222222", fill: "white", r: 7, strokeWidth: 2 }),
                Plot.dot([before], { x: "x", y: "y", stroke: "#888888", strokeDasharray: "2,2", r: 6 }),
                Plot.dot([start], { x: "x", y: "y", fill: "#6f5cbd", r: 6 }),
            ],
        })
        """,
        variables={
            "F": _F, "nx": _nx, "ny": _ny,
            "descent": [{"x": float(_p[0]), "y": float(_p[1])} for _p in _descent[::4]],
            "newton": [{"x": float(_p[0]), "y": float(_p[1])} for _p in _newton],
            "crit": [{"x": float(_q[0]), "y": float(_q[1]), "k": _k} for _q, _k in _crit],
            "start": {"x": float(_p0[0]), "y": float(_p0[1])},
            "before": {"x": float(_v0["x0"]), "y": float(_v0["y0"])},
        },
        width=600,
        height=450,
    )
    _list = "; ".join(f"{_k} at ({_q[0]:.2f}, {_q[1]:.2f})" for _q, _k in _crit)
    _gd_end = _descent[-1]
    _gd_gap = float(np.linalg.norm(_gd_end - field_setup()[0]))
    _nt = (f"Newton from your start ends on the {_kind} at ({_end[0]:.2f}, {_end[1]:.2f}) after {len(_newton) - 1} steps."
           if _converged else "Newton from your start does not settle in 30 steps.")
    mo.vstack(
        [
            field,
            _plot,
            mo.md(
                rf"""
                Gray: level lines of $f$. Green: 400 steps of gradient descent with $\alpha = 0.05$. Blue dashed: Newton's iterates.
                Black symbols: every critical point, typed by the Hessian. While you drag, a dashed gray circle marks the start from before the drag.
                Critical points: {_list}.
                {_nt} Gradient descent ends {_gd_gap:.3f} m from the goal.
                """
            ),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(field, mo):
    _kr = float(field.values["kr"])
    _crit = critical_points(_kr)
    _saddle = [_q for _q, _k in _crit if _k == "saddle"]
    if _saddle:
        _lam = np.linalg.eigvalsh(hessian(_saddle[0], _kr))
        _obs = (f"With $k_r = {_kr:.1f}$ the saddle sits at ({_saddle[0][0]:.2f}, {_saddle[0][1]:.2f}). "
                f"Its Hessian has the eigenvalues {_lam[0]:.2f} and {_lam[1]:.2f}: downhill sideways, uphill along the axis.")
    else:
        _obs = f"With $k_r = {_kr:.1f}$ the bump is too weak to bend the bowl: the goal is the only critical point."
    mo.md(rf"""
    **Analogy.** A mountain pass. Along the road the pass is the lowest point, across the road it is the highest. A ball placed exactly on it stays, but any nudge sends it down one side.

    **Do.** Predict first, then drag to check:

    1. Put the start behind the obstacle, at $y = 0$. Where do the two methods end?
    2. Move the start a little off the axis. What changes for each method?
    3. Lower $k_r$ until the saddle disappears. At which strength does that happen?

    **Observe.** {_obs}
    Newton aims at the nearest critical point of any type, so near the saddle it converges to the saddle.
    Gradient descent stops there only when it starts exactly on the axis. A robot must check the Hessian before it trusts a stop.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_field = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_field])
    return (check_field,)


@app.cell(hide_code=True)
def _(check_field, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_field.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. The widest gap: a max-margin line between drivable and blocked terrain

    Section 1 searched a smooth function for its lowest point. A different question has an optimum too: which line separates two classes best?
    A robot labels LiDAR patches by two features: the slope and the height of the largest step.
    A line $n \cdot x + b = 0$ with $\lVert n \rVert = 1$ separates the classes.
    $n \cdot x$ is the signed length of $x$ along $n$ (T4), so $n \cdot x + b$ is the signed distance to the line. Its sign tells the side.
    Many lines separate the data. Which one leaves the most room for new patches? The max-margin line keeps the smallest distance to the data as large as possible.
    Only the closest points decide it: the support vectors. In the plane there are two or three of them, so a short enumeration finds the line.
    Source: ROB 101 textbook, sections 13.1 to 13.3; Cortes and Vapnik (1995).
    """)
    return


@app.cell(hide_code=True)
def _(DATA, STATE, TangleLatex, mo):
    margin = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"x_{\text{new}} &= (\note{px}{\tangle{px}}^\circ,\ \note{py}{\tangle{py}}\ \text{cm}) \\"
                r"q &= (\note{qx}{\tangle{qx}}^\circ,\ \note{qy}{\tangle{qy}}\ \text{cm})"
                r"\end{aligned}"
            ),
            parameters={
                "px": {"value": 7.0, "min_value": 0.0, "max_value": 20.0, "step": 0.1, "digits": 1, "color": DATA},
                "py": {"value": 7.0, "min_value": 0.0, "max_value": 20.0, "step": 0.1, "digits": 1, "color": DATA},
                "qx": {"value": 10.0, "min_value": 0.0, "max_value": 20.0, "step": 0.1, "digits": 1, "color": STATE},
                "qy": {"value": 6.0, "min_value": 0.0, "max_value": 20.0, "step": 0.1, "digits": 1, "color": STATE},
            },
            notes={
                "px": "new drivable patch: slope",
                "py": "its step height",
                "qx": "query patch: slope",
                "qy": "its step height",
            },
            theme="light",
        )
    )
    return (margin,)


@app.cell(hide_code=True)
def _(ObservablePlot, margin, mo):
    _v, _v0 = margin.values, margin.committed_values
    _good, _bad = terrain_patches()
    _new = np.array([float(_v["px"]), float(_v["py"])])
    _X = np.vstack([_good, [_new], _bad])
    _y = np.array([1.0] * 11 + [-1.0] * 10)
    _res = max_margin_line(_X, _y)
    _q = np.array([float(_v["qx"]), float(_v["qy"])])
    _old = max_margin_line(np.vstack([_good, [[float(_v0["px"]), float(_v0["py"])]], _bad]), _y)

    def _segment(_n, _b, _shift):
        _t = np.array([-_n[1], _n[0]])
        _c = -(_b - _shift) * _n
        return [{"x": float(_p[0]), "y": float(_p[1])} for _p in (_c - 40 * _t, _c + 40 * _t)]

    _lines = []
    if _res is not None:
        _n, _b, _m = _res
        _lines = ([dict(_p, id="line") for _p in _segment(_n, _b, 0.0)]
                  + [dict(_p, id="m+") for _p in _segment(_n, _b, _m)] + [dict(_p, id="m-") for _p in _segment(_n, _b, -_m)])
        _sv = [{"x": float(_X[_i, 0]), "y": float(_X[_i, 1])} for _i in range(len(_X)) if abs(_y[_i] * (_X[_i] @ _n + _b) - _m) < 1e-9]
    else:
        _sv = []
    _prev = [] if _old is None else _segment(_old[0], _old[1], 0.0)
    _pts = ([{"x": float(_p[0]), "y": float(_p[1]), "c": "drivable"} for _p in _good]
            + [{"x": float(_p[0]), "y": float(_p[1]), "c": "blocked"} for _p in _bad])
    _plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: [0, 20], label: "slope (degrees)" },
            y: { domain: [0, 20], grid: true, label: "largest step (cm)" },
            color: { legend: true, domain: ["drivable", "blocked"], range: ["#246bce", "#a23b78"] },
            marks: [
                Plot.line(prev, { x: "x", y: "y", stroke: "#888888", strokeDasharray: "4,4", clip: true }),
                Plot.line(lines.filter((d) => d.id === "line"), { x: "x", y: "y", stroke: "#222222", strokeWidth: 2, clip: true }),
                Plot.line(lines.filter((d) => d.id !== "line"), { x: "x", y: "y", z: "id", stroke: "#6f5cbd", strokeDasharray: "5,4", clip: true }),
                Plot.dot(sv, { x: "x", y: "y", r: 10, stroke: "#6f5cbd", strokeWidth: 2 }),
                Plot.dot(pts, { x: "x", y: "y", fill: "c", r: 5 }),
                Plot.dot([newp], { x: "x", y: "y", fill: "#147a68", symbol: "square", r: 6 }),
                Plot.dot([q], { x: "x", y: "y", stroke: "#246bce", symbol: "star", r: 8, strokeWidth: 2 }),
            ],
        })
        """,
        variables={"lines": _lines, "prev": _prev, "sv": _sv, "pts": _pts,
                   "newp": {"x": float(_new[0]), "y": float(_new[1])}, "q": {"x": float(_q[0]), "y": float(_q[1])}},
        width=480,
        height=440,
    )
    if _res is None:
        _text = "No line separates the two classes now: the new drivable patch sits among the blocked ones. The max-margin line does not exist."
    else:
        _sd = float(_n @ _q + _b)
        _text = (f"The margin is {_m:.2f} units, decided by {len(_sv)} support vectors (purple rings). "
                 f"The query patch has the signed distance {_sd:+.2f}, so the robot calls it {'drivable' if _sd > 0 else 'blocked'}.")
    mo.vstack(
        [
            margin,
            _plot,
            mo.md(
                rf"""
                Blue dots: drivable patches. Purple dots: blocked patches. Green square: the new drivable patch that you drag. Blue star: the query patch.
                Black: the max-margin line. Dashed purple: the two margin lines. While you drag, a dashed gray line shows the line from before the drag.
                {_text}
                """
            ),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(margin, mo):
    _good, _bad = terrain_patches()
    _base = max_margin_line(np.vstack([_good, _bad]), np.array([1.0] * 10 + [-1.0] * 10))
    mo.md(rf"""
    **Analogy.** A road between two rows of parked cars. The widest straight road touches only the cars that stick out the most. Moving any other car changes nothing.

    **Do.** Predict first, then drag to check:

    1. Move the new patch deep into the drivable cluster. Does the line move?
    2. Move it toward the blocked cluster. When does it become a support vector?
    3. Put the query patch on a margin line. What is its signed distance?

    **Observe.** Without the new patch the margin is {_base[2]:.2f} units. A new point changes the line only when it comes closer than that.
    The signed distance $n \cdot q + b$ needs no search: one dot product classifies a new patch.
    The units matter: a centimeter of step counts as much as a degree of slope here. Rescale the features, and the widest line changes.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_margin = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_margin])
    return (check_margin,)


@app.cell(hide_code=True)
def _(check_margin, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_margin.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: the Hessian test and Newton's trap": mo.md(r"""
            Why look at the second-order term? At a critical point the first-order term of Taylor is zero (T1).
            Near a critical point $p^*$, Taylor gives $f(p^* + h) \approx f(p^*) + \tfrac12 h^\top H h$, because $\nabla f(p^*) = 0$.
            Why the eigenvectors? In them the quadratic becomes a weighted sum of squares (T3).
            Write $h$ in the eigenvectors of the symmetric $H$: $h^\top H h = \sum_i \lambda_i c_i^2$. All $\lambda_i > 0$: every direction climbs, a minimum. Mixed signs: a saddle.

            Why does Newton fall into the trap? A saddle solves $\nabla f = 0$ as well as the goal does.
            Newton's step $-H^{-1} \nabla f$ is the Newton-Raphson step for the equation $\nabla f = 0$. It jumps to the critical point of the local quadratic model, whatever its type.
            Without the obstacle, $f$ is exactly quadratic with $H = I$, and Newton lands on the goal in one step.

            Tests: `test_gradient_and_hessian_match_finite_differences`, `test_without_obstacle_newton_takes_one_step`,
            `test_strong_obstacle_adds_a_saddle_and_a_maximum`, `test_newton_converges_to_the_saddle_but_descent_escapes`.
            Source: ROB 101 textbook, sections 12.5 and 12.6; Koditschek and Rimon (1990).
            """),
            "Derivation: why two or three support vectors suffice": mo.md(r"""
            Why fix the direction first? For a fixed $n$ the best offset is easy, so only the direction remains to search.
            For a unit normal $n$, the best offset puts the line halfway between the two classes along $n$. The margin is
            $m(n) = \tfrac12 (\min_{y_i = 1} n \cdot x_i - \max_{y_i = -1} n \cdot x_i)$.
            Why only a few points? Turning $n$ a little helps unless the closest points block every turn.
            At the best $n$ the active points balance. Either one point of each class is active, and $n$ points from one to the other.
            Or two points of one class are active, and the line runs parallel to them. Enumeration covers both cases.
            The signed distance of $q$ to $n \cdot x + b = 0$ is $n \cdot q + b$, because $q - (n \cdot q + b)\, n$ lies on the line.

            Tests: `test_enumeration_finds_the_widest_margin` (against a fan of 7200 directions), `test_overlapping_classes_have_no_separating_line`,
            `test_signed_distance_is_the_euclidean_distance_to_the_line`.
            Source: ROB 101 textbook, sections 13.2 and 13.3; Cortes and Vapnik (1995).
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _crit = critical_points(6.0)
    _saddle = next(_q for _q, _k in _crit if _k == "saddle")
    _lam = np.linalg.eigvalsh(hessian(_saddle, 6.0))
    mo.vstack(
        [
            mo.md(r"""
            ## 3. Teach back

            **Teach back.** A robot planner runs Newton's method on a potential field and stops where the gradient vanishes, behind an obstacle.
            How does it find out whether it reached the goal? What should it do if it did not? Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(rf"""
            It computes the Hessian at the stop and its eigenvalues. For $k_r = 6$ the stop behind the obstacle is at ({_saddle[0]:.2f}, {_saddle[1]:.2f}).
            There the eigenvalues are {_lam[0]:.2f} and {_lam[1]:.2f}: mixed signs, a saddle.
            The eigenvector of the negative eigenvalue points downhill. The robot steps along it and continues with gradient descent.
            """)}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread section 1 and the derivation of the Hessian test.
            Then read ROB 101 textbook, sections 12.5 and 12.6.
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
