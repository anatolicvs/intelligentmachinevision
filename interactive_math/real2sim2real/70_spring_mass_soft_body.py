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
def spring_force(x1, x2, v1, v2, Y, L, c=0.0):
    """Force on node 1 from a spring to node 2, as in the PhysTwin kernel eval_springs (spring_mass_warp.py:62-104).

    Y (ell / L - 1) d + c ((v2 - v1) . d) d, with d the unit vector from node 1 to node 2. Node 2 gets the opposite force.
    """
    x1, x2, v1, v2 = (np.asarray(a, dtype=float) for a in (x1, x2, v1, v2))
    dis = x2 - x1
    ell = float(np.linalg.norm(dis))
    d = dis / max(ell, 1e-9)
    return Y * (ell / L - 1.0) * d + c * float(np.dot(v2 - v1, d)) * d


@app.function
def spring_energy(ell, Y, L):
    """Stored energy of the spring at length ell: (Y L / 2) (ell / L - 1)^2. Its slope in ell is the force size."""
    return 0.5 * Y * L * (ell / L - 1.0) ** 2


@app.function
def oscillate(Y, L, m, dt, t_end, x0=0.02, drag=0.0):
    """One mass on one spring (other end fixed), semi-implicit Euler as in PhysTwin: velocity first, then position.

    x is the stretch beyond the rest length. The spring constant in N/m is k = Y / L. Returns times and stretches.
    """
    k = Y / L
    n = int(round(t_end / dt))
    x, v = x0, 0.0
    xs = np.empty(n + 1)
    xs[0] = x
    damp = math.exp(-dt * drag)
    for i in range(n):
        v = (v + dt * (-k * x / m)) * damp
        x = x + dt * v
        xs[i + 1] = x
        if abs(x) > 1e6:  # unstable: stop before an overflow
            xs[i + 2:] = np.sign(x) * 1e6
            break
    return np.arange(n + 1) * dt, xs


@app.function
def stable_dt(Y, L, m):
    """Largest stable step of semi-implicit Euler for one mass on a spring: dt < 2 / omega, omega = sqrt(Y / (L m))."""
    return 2.0 / math.sqrt(Y / (L * m))


@app.function
def chain_static_lengths(n_free, Y, L, m, g=9.8):
    """Lengths of the springs of a hanging chain at rest: the top node is fixed, n_free nodes of mass m hang below.

    Spring i (from the top) carries the weight of the n_free - i nodes below it: Y (ell / L - 1) = (n_free - i) m g.
    """
    loads = (n_free - np.arange(n_free)) * m * g
    return L * (1.0 + loads / Y)


@app.function
def chain_settle(n_free, Y, L, m, c=0.5, drag=2.0, dt=2e-4, t_end=6.0, g=9.8):
    """Simulate the hanging chain with springs, dashpots and drag until it rests. Returns the spring lengths."""
    z = -L * np.arange(1, n_free + 1, dtype=float)  # free nodes, top node fixed at z = 0
    v = np.zeros(n_free)
    damp = math.exp(-dt * drag)
    for _ in range(int(t_end / dt)):
        above = np.concatenate([[0.0], z[:-1]])
        vabove = np.concatenate([[0.0], v[:-1]])
        ell = above - z  # length of the spring above each node
        f_up = Y * (ell / L - 1.0) + c * (vabove - v)  # pull of the spring above, upward positive
        f_down = np.concatenate([f_up[1:], [0.0]])  # each spring below pulls the node down
        v = (v + dt * ((f_up - f_down) / m - g)) * damp
        z = z + dt * v
    return np.concatenate([[0.0], z[:-1]]) - z


@app.function
def video_track(Y_true=2.0, L=0.1, m=0.2, fps=30, seconds=2.0, noise=0.0005, seed=0):
    """Synthetic "video": the stretch of a released spring-mass, sampled at the camera rate, with tracking noise."""
    t, x = oscillate(Y_true, L, m, 1e-3, seconds, drag=0.8)
    step = int(round(1.0 / fps / 1e-3))
    rng = np.random.default_rng(seed)
    return t[::step], x[::step] + rng.normal(0.0, noise, size=x[::step].size)


@app.function
def track_loss(Y, t_obs, x_obs, L=0.1, m=0.2):
    """Mean squared error between the observed track and the simulated stretch for a guessed stiffness Y."""
    t, x = oscillate(Y, L, m, 1e-3, float(t_obs[-1]) + 1e-9, drag=0.8)
    sim = np.interp(t_obs, t, x)
    return float(np.mean((sim - x_obs) ** 2))


@app.function
def fit_stiffness(t_obs, x_obs, grid=None):
    """Grid search over Y on a log scale: the gradient-free first stage of a PhysTwin-like fit."""
    grid = np.geomspace(0.5, 8.0, 121) if grid is None else grid
    losses = np.array([track_loss(Y, t_obs, x_obs) for Y in grid])
    return float(grid[int(np.argmin(losses))]), grid, losses


@app.function
def upstream_numbers():
    """Settings of real2sim-eval cfg/physics/default.yaml (commit 8bd7091) and phystwin.py:223."""
    fps, dt = 30, 5e-5
    return {"fps": fps, "dt": dt, "substeps": round(1.0 / fps / dt), "init_spring_Y": 3e4, "dashpot": 100.0,
            "drag": 3.0, "spring_Y_max": 1e5}


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("What force does one PhysTwin spring put on its two nodes?",
         "Y (ell / L - 1) along the spring, plus a dashpot term c times the closing speed. The two nodes get opposite forces."),
        ("How do the stiffness Y of the code and the spring constant k in N/m relate?",
         "k = Y / L. The code multiplies Y by the strain, not by the stretch in metres."),
        ("When does semi-implicit Euler blow up for a mass on a spring?",
         "When omega dt is larger than 2, with omega = sqrt(k / m). Stiffer springs need smaller steps."),
        ("Why does the simulator take 667 substeps for each camera frame?",
         "The upstream time step is dt = 5e-5 s, and one frame at 30 fps lasts 1/30 s. 1/30 divided by 5e-5 rounds to 667."),
        ("What does the sag of a still hanging chain tell you?",
         "Only the ratio of weight to stiffness. Motion, such as an oscillation, is needed to separate mass and stiffness."),
        ("How does PhysTwin find the stiffness of a real rope?",
         "It simulates the rope with guessed springs and compares with tracked points of a video. Then it changes the guesses to cut the error."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Acceleration is force over mass",
         "Every point mass accelerates by the net force on it divided by its mass."),
        ("T2", "Ideal spring pulls with its strain",
         "An ideal spring pulls with a force proportional to its stretch beyond the rest length."),
        ("T3", "Equal and opposite pulls",
         "A spring pulls its two ends with forces of equal size and opposite direction."),
        ("T4", "Least squares: smallest summed error",
         "The least-squares fit is the parameter value with the smallest sum of squared errors."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("F", "Spring force from strain", ["T2", "T3"]),
        ("E", "One explicit time step", ["T1", "F"]),
        ("S", "Step size limit for stability", ["E"]),
        ("C", "Chain sags under its weight", ["F", "T1"]),
        ("Y", "Stiffness from a tracked video", ["E", "T4"]),
        ("G", "A rope twin for policy tests", ["S", "C", "Y"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "A spring of rest length 0.10 m and constant 50 N/m is pulled to 0.12 m. How large is its force?",
         "1.0 N", ["6.0 N", "0.02 N"],
         "The stretch is 0.02 m, and 50 N/m times 0.02 m is 1.0 N. "
         "The answer 6.0 N multiplies by the whole length, not by the stretch. "
         "If this was new, read [PID control](../robotics/14_pid_control.py), section 1."),
        ("footing", "A net force of 1 N acts on a mass of 0.2 kg. What is its acceleration?",
         "5 m/s²", ["0.2 m/s²", "1.2 m/s²"],
         "Acceleration is force over mass: 1 / 0.2 = 5. The answer 0.2 multiplies instead of dividing. "
         "If this was new, read [PID control](../robotics/14_pid_control.py), section 1."),
        (1, "The code uses Y (ell / L - 1) with Y = 30000, L = 0.020 m and ell = 0.021 m. How large is the force?",
         "1500 N", ["30 N", "600 N"],
         "The strain is 0.021 / 0.020 - 1 = 0.05, and 30000 times 0.05 is 1500. "
         "The answer 30 N treats Y as a constant in N/m and multiplies it by the stretch of 0.001 m."),
        (1, "You halve the rest length L of a spring and keep Y. What happens to its constant k in N/m?",
         "It doubles", ["It halves", "It stays the same"],
         "k = Y / L, so a shorter spring of the same material is stiffer. "
         "That is why a fine rope twin with short springs needs smaller time steps."),
        (2, "A mass on a spring has omega = 100 rad/s. What is the largest stable step of semi-implicit Euler?",
         "0.02 s", ["0.063 s", "0.2 s"],
         "The limit is omega dt < 2, so dt < 0.02 s. The answer 0.063 s is one full period, 2 pi / omega."),
        (2, "The simulator runs at 30 frames per second with dt = 5e-5 s. How many substeps does one frame take?",
         "667", ["30", "1500"],
         "One frame lasts 1/30 s, and 1/30 divided by 5e-5 is 666.7, rounded to 667 (phystwin.py:223). "
         "The answer 30 confuses the frame rate with the step count."),
        (3, "A fitted stiffness is 4 times too high. How does the bounce frequency of the twin change?",
         "It doubles", ["It grows by 4", "It stays the same"],
         "omega = sqrt(k / m), so 4 times k gives 2 times omega. A twin rope then whips back too fast."),
        (3, "A rope hangs still. What can its sag alone tell you?",
         "Weight over stiffness", ["Stiffness on its own", "The rope damping"],
         "At rest Y (ell / L - 1) equals the weight below, so only m g / Y appears. "
         "Doubling both mass and stiffness gives the same sag. Damping needs motion to show."),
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
def test_force_is_the_slope_of_the_energy():
    # Independent: a central finite difference of spring_energy in the length.
    for Y, L in [(3e4, 0.02), (2.0, 0.1), (500.0, 0.05)]:
        for ell in (0.5 * L, 0.9 * L, 1.3 * L):
            h = 1e-7 * L
            slope = (spring_energy(ell + h, Y, L) - spring_energy(ell - h, Y, L)) / (2 * h)
            f = spring_force([0, 0, 0], [ell, 0, 0], [0, 0, 0], [0, 0, 0], Y, L)
            assert abs(f[0] - slope) < 1e-5 * max(1.0, abs(slope))


@app.function
def test_forces_are_equal_and_opposite_and_damping_resists_closing():
    rng = np.random.default_rng(0)  # exact identities; the seed only picks positions
    for _ in range(50):
        x1, x2, v1, v2 = rng.normal(size=(4, 3))
        f12 = spring_force(x1, x2, v1, v2, 7.0, 0.8, c=3.0)
        f21 = spring_force(x2, x1, v2, v1, 7.0, 0.8, c=3.0)
        assert np.allclose(f12, -f21, atol=1e-12)
    # Nodes at rest length that approach each other: the dashpot pushes node 1 away from node 2.
    f = spring_force([0, 0, 0], [1, 0, 0], [0, 0, 0], [-1, 0, 0], 5.0, 1.0, c=2.0)
    assert abs(f[0] + 2.0) < 1e-12


@app.function
def test_semi_implicit_euler_is_stable_only_below_omega_dt_two():
    Y, L, m = 3.0, 0.1, 0.05
    limit = stable_dt(Y, L, m)
    for factor, bounded in [(0.5, True), (0.95, True), (1.05, False), (1.5, False)]:
        _, x = oscillate(Y, L, m, factor * limit, 400 * limit)
        assert (np.max(np.abs(x)) < 1.0) == bounded
    # Without damping the stable scheme keeps the amplitude: no growth, no decay below 80 % over many periods.
    _, x = oscillate(Y, L, m, 0.1 * limit, 300 * limit)
    assert 0.016 < np.max(np.abs(x[-200:])) < 0.03


@app.function
def test_hanging_chain_rests_at_the_closed_form():
    for n, Y, m in [(5, 40.0, 0.02), (8, 25.0, 0.01)]:
        sim = chain_settle(n, Y, 0.05, m)
        assert np.allclose(sim, chain_static_lengths(n, Y, 0.05, m), rtol=0, atol=2e-5)


@app.function
def test_fit_recovers_the_stiffness_of_the_video():
    for Y_true, seed in [(2.0, 0), (3.5, 1), (1.2, 2)]:
        t, x = video_track(Y_true, seed=seed)
        Y_hat, _, _ = fit_stiffness(t, x)
        assert abs(Y_hat / Y_true - 1.0) < 0.03  # grid step 2.3 %; noise 0.5 mm against a 20 mm swing


@app.function
def test_upstream_substeps():
    u = upstream_numbers()
    assert u["substeps"] == 667 and abs(u["substeps"] * u["dt"] - 1 / 30) < 1e-4


@app.function
def test_widget_edges_stay_finite():
    for Y in (0.5, 8.0):
        for dt in (0.005, 0.2):
            _, x = oscillate(Y, 0.1, 0.2, dt, 2.0)
            assert np.all(np.isfinite(x))
    for n in (2, 12):
        assert np.all(np.isfinite(chain_static_lengths(n, 5.0, 0.05, 0.05)))


@app.function
def test_quiz_answers():
    # Footing: 50 N/m x 0.02 m = 1.0 N; 1 N / 0.2 kg = 5 m/s^2.
    assert abs(50 * (0.12 - 0.10) - 1.0) < 1e-12 and abs(1 / 0.2 - 5.0) < 1e-12
    # Section 1: 1500 N from the code formula, 30 N from the misreading; k doubles when L halves.
    assert abs(np.linalg.norm(spring_force([0, 0, 0], [0.021, 0, 0], [0, 0, 0], [0, 0, 0], 3e4, 0.02)) - 1500) < 1e-6
    assert abs(3e4 * 0.001 - 30) < 1e-9 and abs((5.0 / 0.05) / (5.0 / 0.1) - 2.0) < 1e-12
    # Section 2: omega = 100 gives dt < 0.02; one period 0.063; 667 substeps.
    Y, L = 100.0**2 * 0.1 * 0.2, 0.1
    assert abs(stable_dt(Y, L, 0.2) - 0.02) < 1e-12 and round(2 * math.pi / 100, 3) == 0.063
    assert upstream_numbers()["substeps"] == 667
    # Section 3: 4 x k gives 2 x omega; the sag depends on m g / Y only.
    assert abs(math.sqrt(4.0) - 2.0) < 1e-12
    assert np.allclose(chain_static_lengths(4, 10.0, 0.05, 0.02), chain_static_lengths(4, 20.0, 0.05, 0.04))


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

    # Role palette of AUTHORING.md. Stiffness and rest length are model, the length and the
    # track are data, the time step is a weight, noise is uncertainty.
    DATA = {"light": "#147a68", "dark": "#5ed5bd"}
    WEIGHT = {"light": "#a23b78", "dark": "#f08bc2"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    UNC = {"light": "#b45b1b", "dark": "#ffad66"}
    return DATA, MODEL, ObservablePlot, TangleLatex, UNC, WEIGHT, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # A soft rope from springs: the PhysTwin spring-mass model

    A robot that routes a rope must predict how the rope bends and swings.
    Real2Sim-Eval tests rope policies in a simulator instead of on the robot.
    Its rope is a cloud of small masses joined by springs: a PhysTwin.
    This notebook builds that model from one spring. It checks when the time step is safe and fits a stiffness to a video.

    | Where this idea lives in the repository | File |
    |---|---|
    | The soft-body evaluation stage | [`real2sim2real/softbody_eval/README.md`](../../real2sim2real/softbody_eval/README.md) |
    | Its runner: policies against the rope twin | [`real2sim2real/softbody_eval/run_eval.py`](../../real2sim2real/softbody_eval/run_eval.py) |
    | Mass and settling of rigid assets in MuJoCo | [`08_physics_mass_settle.py`](08_physics_mass_settle.py) |
    | Splats that follow the springs | [`71_splats_follow_the_springs.py`](71_splats_follow_the_springs.py) |

    | Term | Meaning |
    |---|---|
    | node | One small mass of the twin; the released rope twin has 2,002 |
    | spring | A link between two nearby nodes, with a rest length $L$ and a stiffness $Y$ |
    | strain | Relative stretch: $\ell / L - 1$ |
    | time step $\Delta t$ | The time that one update of all velocities and positions covers |
    | twin | The simulated copy of a real object, fitted to its motion |

    Sources: Zhang et al., [arXiv 2511.04665](https://arxiv.org/abs/2511.04665) (Real2Sim-Eval),
    Jiang et al., [arXiv 2503.17973](https://arxiv.org/abs/2503.17973) (PhysTwin), and the
    [real2sim-eval code](https://github.com/kywind/real2sim-eval/tree/8bd70918307aa23d0ebdd3c231aac18300533dab) at commit `8bd7091`.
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
    ## 1. One spring: force from strain

    A rope bends and stretches because its parts pull on each other. The twin needs one rule for that pull.
    PhysTwin uses an ideal spring (T2) between two nodes, plus a dashpot that resists fast closing or opening.
    The code writes the pull with the strain, not with the stretch in metres:

    $$\mathbf f_1 = Y\Big(\frac{\ell}{L} - 1\Big)\hat{\mathbf d} + c\,\big((\mathbf v_2 - \mathbf v_1)\cdot\hat{\mathbf d}\big)\hat{\mathbf d}, \qquad \mathbf f_2 = -\mathbf f_1 .$$

    The minus sign is T3. So the constant in N/m is $k = Y / L$: a short spring of the same $Y$ is stiffer.
    Drag the stiffness, the rest length and the current length.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, TangleLatex, mo):
    force_widget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"f &= \note{nY}{\tangle{Y}}\Big(\frac{\note{nl}{\tangle{ell}}}{\note{nL}{\tangle{L}}} - 1\Big) \\"
                r"k &= Y / L"
                r"\end{aligned}"
            ),
            parameters={
                "Y": {"value": 3.0, "min_value": 0.5, "max_value": 10.0, "step": 0.1, "digits": 1, "color": MODEL},
                "ell": {"value": 0.12, "min_value": 0.05, "max_value": 0.2, "step": 0.005, "digits": 3, "color": DATA},
                "L": {"value": 0.10, "min_value": 0.05, "max_value": 0.15, "step": 0.005, "digits": 3, "color": MODEL},
            },
            notes={"nY": "stiffness Y in N", "nl": "current length in m", "nL": "rest length in m"},
            theme="light",
        )
    )
    return (force_widget,)


@app.cell(hide_code=True)
def _(ObservablePlot, force_widget, mo):
    def _curve(_v):
        _Y, _L = float(_v["Y"]), float(_v["L"])
        return [{"ell": float(_e), "f": _Y * (_e / _L - 1.0), "E": spring_energy(_e, _Y, _L)}
                for _e in np.linspace(0.04, 0.22, 91)]

    _v = force_widget.values
    force_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginTop: 28, marginBottom: 40, marginLeft: 48,
            x: { label: "spring length ℓ (m)" },
            y: { grid: true, label: "pull f (N), positive = pulls together" },
            marks: [
                Plot.ruleY([0]),
                Plot.line(before, { x: "ell", y: "f", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(rows, { x: "ell", y: "f", stroke: "#6f5cbd", strokeWidth: 2.5 }),
                Plot.dot(point, { x: "ell", y: "f", fill: "#147a68", r: 6 }),
            ],
        })
        """,
        variables={"rows": _curve(_v), "before": _curve(force_widget.committed_values),
                   "point": [{"ell": float(_v["ell"]), "f": float(_v["Y"]) * (float(_v["ell"]) / float(_v["L"]) - 1.0)}]},
        width=330,
        height=280,
    )
    energy_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginTop: 28, marginBottom: 40, marginLeft: 48,
            x: { label: "spring length ℓ (m)" },
            y: { grid: true, label: "stored energy (J)" },
            marks: [ Plot.line(rows, { x: "ell", y: "E", stroke: "#246bce", strokeWidth: 2.5 }),
                     Plot.dot(point, { x: "ell", y: "E", fill: "#147a68", r: 6 }) ],
        })
        """,
        variables={"rows": _curve(_v), "point": [{"ell": float(_v["ell"]),
                   "E": spring_energy(float(_v["ell"]), float(_v["Y"]), float(_v["L"]))}]},
        width=300,
        height=280,
    )
    mo.vstack(
        [
            force_widget,
            mo.hstack([force_plot, energy_plot], justify="start", align="end", gap=1),
            mo.md(
                r"""
                Left: the pull of the spring over its length (purple), the current length (teal dot).
                The dashed gray line keeps the curve from before the drag.
                Right: the stored energy. The pull is the slope of this curve.
                """
            ),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(force_widget, mo):
    _Y, _ell, _L = (float(force_widget.values[_k]) for _k in ("Y", "ell", "L"))
    _f = _Y * (_ell / _L - 1.0)
    _u = upstream_numbers()
    mo.md(rf"""
    **Analogy.** A rubber band twice as long stretches twice as far under the same pull.
    So a short piece of the same rubber feels stiffer.

    **Do.** Predict first, then drag to check:

    1. Set $\ell = L$. What is the pull, and where is the energy smallest?
    2. Halve $L$ and keep $\ell / L$. Does the pull change? Does $k$ change?
    3. Push $\ell$ below $L$. Which way does the spring push now?

    **Observe.** The strain is ${_ell / _L - 1:+.3f}$ and the pull is ${_f:+.3f}$ N.
    The constant in N/m is $k = Y / L = {_Y / _L:.1f}$.
    The stored energy is ${spring_energy(_ell, _Y, _L) * 1000:.3f}$ mJ.

    The upstream config starts with $Y = {_u["init_spring_Y"]:.0f}$, dashpot $c = {_u["dashpot"]:.0f}$ and drag {_u["drag"]:.0f} per second.
    The fit of a twin replaces these values.
    Each spring of the rope gets its own fitted $Y$. The kernel stores $\log Y$ and clamps $Y$ at {_u["spring_Y_max"]:.0e}.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_force = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_force])
    return (check_force,)


@app.cell(hide_code=True)
def _(check_force, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_force.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. One time step, and the step that is too long

    Forces alone do not move the rope. The simulator must turn them into motion, frame by frame.
    It uses semi-implicit Euler: first the velocity from the acceleration (T1), then the position from the new velocity:

    $$\mathbf v \leftarrow \mathbf v + \Delta t\,\frac{\mathbf f}{m}, \qquad \mathbf x \leftarrow \mathbf x + \Delta t\,\mathbf v .$$

    For one mass on a spring this is stable only if $\omega\,\Delta t < 2$, with $\omega = \sqrt{k/m}$.
    A step beyond that limit makes each swing larger than the last. The rope then explodes.
    Drag the stiffness, the mass and the step.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, WEIGHT, mo):
    step_widget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\omega &= \sqrt{\note{nY}{\tangle{Y}} / (0.1 \cdot \note{nm}{\tangle{m}})} \\"
                r"\omega\,\Delta t &= \omega \cdot \note{ndt}{\tangle{dt}} \ \text{ (stable below 2)}"
                r"\end{aligned}"
            ),
            parameters={
                "Y": {"value": 2.0, "min_value": 0.5, "max_value": 8.0, "step": 0.1, "digits": 1, "color": MODEL},
                "m": {"value": 0.2, "min_value": 0.02, "max_value": 0.5, "step": 0.01, "digits": 2, "color": MODEL},
                "dt": {"value": 0.05, "min_value": 0.005, "max_value": 0.2, "step": 0.005, "digits": 3, "color": WEIGHT},
            },
            notes={"nY": "stiffness Y in N (L = 0.1 m)", "nm": "node mass in kg", "ndt": "time step in s"},
            theme="light",
        )
    )
    return (step_widget,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, step_widget):
    def _track(_v):
        _t, _x = oscillate(float(_v["Y"]), 0.1, float(_v["m"]), float(_v["dt"]), 2.0)
        return [{"t": float(_a), "x": float(np.clip(_b, -0.1, 0.1))} for _a, _b in zip(_t, _x)]

    _v = step_widget.values
    _tf, _xf = oscillate(float(_v["Y"]), 0.1, float(_v["m"]), 1e-3, 2.0)
    step_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginTop: 28, marginBottom: 40, marginLeft: 52,
            x: { label: "time (s)" },
            y: { domain: [-0.1, 0.1], grid: true, label: "stretch (m), clipped at ±0.1" },
            marks: [
                Plot.line(fine, { x: "t", y: "x", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(rows, { x: "t", y: "x", stroke: "#a23b78", strokeWidth: 2 }),
                Plot.dot(rows, { x: "t", y: "x", fill: "#a23b78", r: 2.5 }),
            ],
        })
        """,
        variables={"rows": _track(_v), "fine": [{"t": float(_a), "x": float(_b)} for _a, _b in zip(_tf[::10], _xf[::10])]},
        width=620,
        height=280,
    )
    mo.vstack(
        [
            step_widget,
            step_plot,
            mo.md(
                r"""
                Pink: the stretch that the simulator computes with your step. Dashed gray: the same motion with a 1 ms step.
                The pink dots mark the steps. A pink curve that grows has crossed the stability limit.
                """
            ),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo, step_widget):
    _Y, _m, _dt = (float(step_widget.values[_k]) for _k in ("Y", "m", "dt"))
    _w = math.sqrt(_Y / (0.1 * _m))
    _lim = stable_dt(_Y, 0.1, _m)
    _u = upstream_numbers()
    _state = "stable" if _w * _dt < 2 else "unstable: each swing grows"
    mo.md(rf"""
    **Analogy.** Steering a car with your eyes shut for one second at a time works on a straight road.
    On a tight bend you overshoot more with each correction.

    **Do.** Predict first, then drag to check:

    1. Raise $\Delta t$ slowly. At which value does the pink curve start to grow?
    2. Double $Y$. Does the safe step get longer or shorter?
    3. Make the mass light. Why does a fine rope with light nodes need tiny steps?

    **Observe.** $\omega = {_w:.1f}$ rad/s and $\omega\,\Delta t = {_w * _dt:.2f}$: {_state}.
    The largest stable step here is ${_lim:.3f}$ s.

    The upstream simulator runs at {_u["fps"]} frames per second with $\Delta t = {_u["dt"]:.0e}$ s.
    So one camera frame takes {_u["substeps"]} substeps (phystwin.py:223). Stiff springs, short springs and light nodes all shorten the stable step.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_step = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_step])
    return (check_step,)


@app.cell(hide_code=True)
def _(check_step, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_step.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Stiffness from a tracked video

    Sections 1 and 2 need a value of $Y$ for every spring. Nobody can measure that with a ruler.
    PhysTwin films a hand that moves the object, tracks points in the video, and simulates the same motion.
    It then changes the stiffness until simulated and tracked points agree (T4):

    $$\hat Y = \arg\min_Y \frac1N\sum_{n} \big(x_{sim}(t_n; Y) - x_{video}(t_n)\big)^2 .$$

    Here one released mass on a spring stands in for the rope. Its "video" is the stretch at 30 frames per second.
    Drag your guess of $Y$ and the tracking noise.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, UNC, mo):
    fit_widget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\text{guess } Y &= \note{nY}{\tangle{Y}} \\"
                r"\text{tracking noise } &= \note{ns}{\tangle{s}}\ \text{mm}"
                r"\end{aligned}"
            ),
            parameters={
                "Y": {"value": 4.0, "min_value": 0.5, "max_value": 8.0, "step": 0.1, "digits": 1, "color": MODEL},
                "s": {"value": 0.5, "min_value": 0.1, "max_value": 5.0, "step": 0.1, "digits": 1, "color": UNC},
            },
            notes={"nY": "guessed stiffness in N", "ns": "error of the tracked points"},
            theme="light",
        )
    )
    return (fit_widget,)


@app.cell(hide_code=True)
def _(ObservablePlot, fit_widget, mo):
    _Yg, _s = float(fit_widget.values["Y"]), float(fit_widget.values["s"])
    _t, _x = video_track(2.0, noise=_s / 1000.0)
    _Yhat, _grid, _loss = fit_stiffness(_t, _x)
    _tg, _xg = oscillate(_Yg, 0.1, 0.2, 1e-3, float(_t[-1]), drag=0.8)
    fit_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginTop: 28, marginBottom: 40, marginLeft: 52,
            x: { label: "time (s)" },
            y: { grid: true, label: "stretch (m)" },
            marks: [
                Plot.dot(obs, { x: "t", y: "x", fill: "#147a68", r: 3 }),
                Plot.line(guess, { x: "t", y: "x", stroke: "#6f5cbd", strokeWidth: 2 }),
            ],
        })
        """,
        variables={"obs": [{"t": float(_a), "x": float(_b)} for _a, _b in zip(_t, _x)],
                   "guess": [{"t": float(_a), "x": float(_b)} for _a, _b in zip(_tg[::10], _xg[::10])]},
        width=360,
        height=280,
    )
    loss_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginTop: 28, marginBottom: 40, marginLeft: 60,
            x: { type: "log", label: "stiffness Y (N)" },
            y: { type: "log", grid: true, label: "mean squared error (m²)" },
            marks: [
                Plot.line(rows, { x: "Y", y: "e", stroke: "#246bce", strokeWidth: 2 }),
                Plot.ruleX([guess], { stroke: "#6f5cbd", strokeWidth: 2 }),
                Plot.ruleX([best], { stroke: "#147a68", strokeDasharray: "4,4" }),
            ],
        })
        """,
        variables={"rows": [{"Y": float(_a), "e": float(_b) + 1e-12} for _a, _b in zip(_grid, _loss)],
                   "guess": _Yg, "best": _Yhat},
        width=300,
        height=280,
    )
    mo.vstack(
        [
            fit_widget,
            mo.hstack([fit_plot, loss_plot], justify="start", align="end", gap=1),
            mo.md(
                r"""
                Left: the tracked points (teal) and the motion with your guess (purple).
                Right: the error over all guesses on a log scale. Purple marks your guess, dashed teal the best guess.
                """
            ),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(fit_widget, mo):
    _Yg, _s = float(fit_widget.values["Y"]), float(fit_widget.values["s"])
    _t, _x = video_track(2.0, noise=_s / 1000.0)
    _Yhat, _, _ = fit_stiffness(_t, _x)
    mo.md(rf"""
    **Analogy.** You tune a guitar string by ear: pluck, compare the pitch, turn the peg, pluck again.
    The pitch tells you the tension, because a tighter string vibrates faster.

    **Do.** Predict first, then drag to check:

    1. Move your guess to 4 times the true value 2.0. Does the purple curve swing twice as fast, or 4 times?
    2. Raise the tracking noise to 5 mm. Does the best guess move far?
    3. Look at the error curve. Why does it have more than one dip?

    **Observe.** Your guess $Y = {_Yg:.1f}$ gives the error ${track_loss(_Yg, _t, _x) * 1e6:.2f}$ mm².
    The best guess on the grid is $\hat Y = {_Yhat:.2f}$; the video came from $Y = 2.0$.
    The error has side dips where the guessed swing lines up again with the video after one extra period.
    PhysTwin starts with a search without gradients and then refines with gradients.
    Its paper names a reason: some parameters, such as the spring radius, have no gradient.

    A still photo cannot do this job. At rest the sag only fixes the weight over the stiffness (third derivation).
    PhysTwin fits its twins to a video of a hand that moves the object (Zhang et al., section III-B).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_fit = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_fit])
    return (check_fit,)


@app.cell(hide_code=True)
def _(check_fit, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_fit.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    _rows = "\n            ".join(
        f"| {_i + 1} | {_l * 1000:.2f} |" for _i, _l in enumerate(chain_static_lengths(5, 40.0, 0.05, 0.02)))
    mo.accordion(
        {
            "Derivation: the pull is the slope of the stored energy": mo.md(r"""
            Why energy? A force that comes from an energy cannot create energy from nothing.
            Take $E(\ell) = \frac{YL}{2}(\ell/L - 1)^2$. Its slope is $dE/d\ell = Y(\ell/L - 1)$: the pull of the code.
            At $\ell = L$ both are zero. The constant in N/m follows from the second slope: $d^2E/d\ell^2 = Y/L = k$.
            Test: `test_force_is_the_slope_of_the_energy`. Equal and opposite pulls (T3): `test_forces_are_equal_and_opposite_and_damping_resists_closing`.
            """),
            "Derivation: why semi-implicit Euler needs omega dt below 2": mo.md(r"""
            Why look at one spring? It is the smallest case that shows the limit. Joined springs lower the limit further.
            One step maps $(x, v)$ to $v' = v - \Delta t\,\omega^2 x$, then $x' = x + \Delta t\,v'$.
            Write $u = v / \omega$ and $h = \omega\,\Delta t$. Then $u' = u - h x$ and $x' = (1 - h^2)\,x + h u$. As a matrix:
            $$\begin{pmatrix}x'\\ u'\end{pmatrix} = \begin{pmatrix}1 - h^2 & h\\ -h & 1\end{pmatrix}\begin{pmatrix}x\\ u\end{pmatrix}.$$
            Its determinant is 1 and its trace is $2 - h^2$. The eigenvalues lie on the unit circle while $|2 - h^2| \le 2$, that is $h \le 2$.
            For $h > 2$ one eigenvalue has a size above 1, and every swing grows by it.
            Test: `test_semi_implicit_euler_is_stable_only_below_omega_dt_two`.
            """),
            "Derivation: the sag of a hanging chain": mo.md(rf"""
            Why a chain? It is the simplest rope, and its rest shape has a closed form.
            Fix the top node and hang $n$ free nodes of mass $m$. At rest each spring carries all the nodes below it (T1).
            So spring $i$ from the top meets $Y(\ell_i / L - 1) = (n - i + 1) m g$, and $\ell_i = L(1 + (n - i + 1)mg/Y)$.
            For $n = 5$, $Y = 40$, $L = 0.05$ m and $m = 0.02$ kg the lengths in mm are:

            | Spring | Length (mm) |
            |---|---|
            {_rows}

            Only $m g / Y$ appears. Doubling mass and stiffness together gives the same shape.
            Test: `test_hanging_chain_rests_at_the_closed_form` simulates the chain with dashpots until it rests.
            """),
            "Derivation: fitting the stiffness": mo.md(r"""
            Why a grid first? The error curve has several dips (section 3), so a gradient step can stop in the wrong one.
            The function `fit_stiffness` tries 121 values of $Y$ between 0.5 and 8 on a log scale and keeps the best.
            PhysTwin also works in two stages: a search without gradients for the global values, then gradients for each spring.
            Test: `test_fit_recovers_the_stiffness_of_the_video` (three true values, error below 3 %).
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

            **Teach back.** Your rope twin explodes after a few frames when the gripper closes on it.
            Name two causes from this notebook, and one fix for each.
            Answer aloud before you open the answer.
            """),
            mo.accordion(
                {
                    "Answer": mo.md(r"""
                    First cause: a time step too long for the stiffest spring. A closing gripper compresses short springs, and $k = Y/L$ is large.
                    Fix: more substeps for each frame, or a lower clamp of $Y$ (the upstream clamp is $10^5$).
                    Second cause: a fitted stiffness far too high for some springs, from a fit that stopped in a wrong dip.
                    Fix: a coarse search first, then a gradient refinement, as PhysTwin does.
                    Light nodes make both worse, because $\omega = \sqrt{k/m}$ grows when $m$ shrinks.
                    """)
                }
            ),
            mo.md(r"""
            **Gap check.** If the time-step cause did not come, reread section 2 and its derivation.
            If the fit cause did not come, rerun section 3 with a guess far from 2.0.
            Then read the stage README, [`real2sim2real/softbody_eval/README.md`](../../real2sim2real/softbody_eval/README.md).
            The next step is [`71_splats_follow_the_springs.py`](71_splats_follow_the_springs.py): how the picture follows the nodes.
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
