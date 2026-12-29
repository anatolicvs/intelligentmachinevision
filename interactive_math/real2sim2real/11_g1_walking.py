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
def obs_fields():
    """The 89 observation numbers of the walking policy, in order (real2sim2real/robots/g1_loco/layout.py, OBS_FIELDS)."""
    return [
        ("body speed (pelvis)", 3),
        ("gyro: turn rate", 3),
        ("gravity direction", 3),
        ("command: forward, sideways, turn", 3),
        ("leg and waist angles minus default", 15),
        ("leg and waist speeds", 15),
        ("arm angles minus default", 14),
        ("arm speeds", 14),
        ("last action", 15),
        ("clock: cos and sin of both phases", 4),
    ]


@app.function
def controller():
    """Fixed numbers of the controller, from the code of real2sim2real/robots/g1_loco/.

    ctrl_dt, action_scale, freq_range: layout.py (CTRL_DT, ACTION_SCALE, GAIT_FREQ_RANGE).
    swing_height, sigma, weights: env.py, default_config() (max_foot_height, tracking_sigma, reward scales).
    knee_default: layout.py, the "knees_bent" pose (_LEG[3]). settle_s, hold_s: evaluate.py (SETTLE_S, CMD_HOLD_S).
    """
    return {
        "ctrl_dt": 0.02,
        "n_actions": 15,
        "action_scale": 0.5,
        "freq_range": (1.25, 1.5),
        "swing_height": 0.15,
        "sigma": 0.25,
        "w_walk": 1.0,
        "w_turn": 0.75,
        "n_reward_terms": 15,
        "knee_default": 0.669,
        "settle_s": 1.0,
        "hold_s": (3.0, 8.0),
    }


@app.function
def measured():
    """Measured numbers of the walking stage. Each value names its results file and key."""
    return {
        "seeds": 4,                  # results/g1_loco.json runs (seed0 to seed3)
        "train_steps": 600_000_000,  # results/g1_loco.json runs[*].num_timesteps
        "selected": "seed3",         # results/g1_loco.json selected_policy.run
        "episodes": 100,             # results/g1_loco.json runs[seed3].eval.conditions.no_payload.episodes
        "seconds": 20.0,             # results/g1_loco.json runs[seed3].eval.seconds
        "falls": 0,                  # results/g1_loco.json runs[seed3].eval.conditions.no_payload.falls
        "falls_payload": 0,          # results/g1_loco.json runs[seed3].eval.conditions.payload_0.3kg_one_hand.falls
        "fall_ci_high": 0.037,       # results/g1_loco.json runs[seed3].eval.conditions.*.fall_rate_ci95[1]
        "seg_xy": 0.0557,            # results/g1_loco.json runs[seed3].eval.conditions.no_payload.segment_err_xy_l2_mean
        "seg_yaw": 0.0272,           # results/g1_loco.json runs[seed3].eval.conditions.no_payload.segment_err_yaw_mean
        "payload_kg": 0.3,           # results/g1_loco.json runs[seed3].eval.conditions.payload_0.3kg_one_hand.payload_kg
        "seg_xy_payload": 0.056,     # results/g1_loco.json ...payload_0.3kg_one_hand.segment_err_xy_l2_mean
        "seg_yaw_payload": 0.0276,   # results/g1_loco.json ...payload_0.3kg_one_hand.segment_err_yaw_mean
    }


@app.function
def joint_target(default, action, scale=0.5):
    """Joint target of one step: default angle + scale * action (env.py, motor_targets)."""
    return default + scale * action


@app.function
def wrap(phi):
    """Angle into [-pi, pi): fmod(phi + pi, 2 pi) - pi, as layout.advance_phase for phi + pi >= 0."""
    return np.fmod(np.asarray(phi, dtype=float) + math.pi, 2.0 * math.pi) - math.pi


@app.function
def phases(f, t):
    """Left and right phase after t seconds of walking at f Hz: start (0, pi), plus 2 pi f t, wrapped."""
    return wrap(np.array([0.0, math.pi]) + 2.0 * math.pi * f * t)


@app.function
def smoothstep(u):
    """s(u) = 3 u^2 - 2 u^3: rises from 0 to 1 with zero slope at both ends."""
    u = np.asarray(u, dtype=float)
    return 3.0 * u * u - 2.0 * u ** 3


@app.function
def bezier(u):
    """The cubic of MuJoCo Playground gait.py (get_rz): u^3 + 3 u^2 (1 - u)."""
    u = np.asarray(u, dtype=float)
    return u ** 3 + 3.0 * u * u * (1.0 - u)


@app.function
def swing_height(phi, h=0.15):
    """Target foot height of the gait clock (Playground gait.py, get_rz): up from 0 to h and down again per cycle."""
    x = (np.asarray(phi, dtype=float) + math.pi) / (2.0 * math.pi)
    return np.where(x <= 0.5, h * bezier(2.0 * x), h - h * bezier(2.0 * x - 1.0))


@app.function
def steps_per_cycle(f, dt=0.02):
    """Control steps in one full turn of the clock: 2 pi / (2 pi f dt) = 1 / (f dt)."""
    return 1.0 / (f * dt)


@app.function
def tracking_reward(e, sigma=0.25):
    """Tracking reward of one step: exp(-e^2 / sigma) (Playground joystick.py, _reward_tracking_lin_vel)."""
    e = np.asarray(e, dtype=float)
    return np.exp(-e * e / sigma)


@app.function
def reward_slope(e, sigma=0.25):
    """dr/de = -(2 e / sigma) r: how fast the pay falls when the error grows."""
    return -2.0 * e / sigma * float(tracking_reward(e, sigma))


@app.function
def half_pay_error(sigma=0.25):
    """The error where the pay falls to one half: exp(-e^2 / sigma) = 1/2, so e = sqrt(sigma ln 2)."""
    return math.sqrt(sigma * math.log(2.0))


@app.function
def sway_mean(amplitude, f, seconds):
    """Mean of A sin(2 pi f t) over [0, T]: A (1 - cos(2 pi f T)) / (2 pi f T). It never exceeds A / (pi f T)."""
    w = 2.0 * math.pi * f * seconds
    return amplitude * (1.0 - math.cos(w)) / w


@app.function
def wilson(k, n, z=1.96):
    """Wilson 95 % interval for k successes in n tries, as policy/rollout.py and robots/g1_loco/evaluate.py."""
    p = k / n
    d = 1.0 + z * z / n
    c = (p + z * z / (2.0 * n)) / d
    h = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("How many numbers does the G1 walking policy read, and how many does it write?",
         "89 in, 15 out (12 leg and 3 waist targets), every 0.02 s."),
        ("How does an action become a joint target?",
         "Target = default angle + 0.5 x action. An action of 0 asks for the default pose."),
        ("Why does the policy see cos(phase) and sin(phase), not the phase itself?",
         "The phase jumps from pi to -pi once per cycle. cos and sin repeat each full turn, so they never jump."),
        ("What foot height does the clock ask for at phase 0, and at phase -pi or pi?",
         "At 0 the top of the bump, 0.15 m. At -pi and pi the floor."),
        ("Write the tracking reward. Where does it fall to one half?",
         "r = exp(-$e^{2}$ / sigma) with sigma = 0.25. It halves at e = sqrt(sigma ln 2), about 0.42 m/s."),
        ("What is the segment error of the walking test?",
         "The distance from the mean speed of a command segment to the command, after 1 s to settle. The mean removes the sway."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "89 numbers in, 15 out",
         "Every 0.02 s the walking policy reads 89 numbers and writes 15 joint targets: 12 for the legs, 3 for the waist."),
        ("T2", "Target: default plus half action",
         r"Each joint target is the default angle plus half the action: $q^* = q_0 + 0.5\,a$."),
        ("T3", "cos and sin repeat each turn",
         r"For every angle $\varphi$: $\cos(\varphi + 2\pi) = \cos\varphi$ and $\sin(\varphi + 2\pi) = \sin\varphi$."),
        ("T4", "Tracking pay: exp of minus error",
         r"The tracking reward of one step is $\exp(-e^2/\sigma)$ for the speed error $e$, with $\sigma = 0.25$."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("C", "Clock turns f times per second", ["T3"]),
        ("H", "Phase sets the foot height", ["C"]),
        ("R", "Small errors cost almost nothing", ["T4"]),
        ("M", "Test: mean speed error, falls", ["T1", "T2", "H", "R"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "A clock hand moves from 179 degrees to -179 degrees in one small step. How far did it turn?",
         "2 degrees", ["358 degrees", "179 degrees"],
         "The angle -179 degrees points the same way as 181 degrees. So the hand turned 2 degrees. "
         "The number jumped by 358, the hand did not. "
         "If this was new, read [Rotations and transforms](../foundations/02_rotations_transforms.py), section 1."),
        ("footing", "A learning robot gets a reward at every step. What does training try to make large?",
         "The sum of the rewards of an episode", ["The reward of the last step only", "The reward of the first step only"],
         "Training pushes up the sum of the rewards, the return. One step alone says little. "
         "If this was new, read [MDPs and the Bellman equation](../rl/01_mdp_bellman.py), section 1."),
        ("footing", "What is exp(-x) at x = 0, and what does it do as x grows?",
         "It is 1 and falls toward 0", ["It is 0 and grows toward 1", "It is 1 and grows without end"],
         "exp(0) = 1, and exp(-x) shrinks toward 0 for large x. The Gaussian bell has this shape. "
         "If this was new, read [Gaussians](../foundations/05_gaussians.py), section 1."),
        (1, "The clock runs at 1.25 Hz and the controller acts every 0.02 s. How many control steps make one cycle?",
         "40", ["50", "62.5"],
         "One cycle takes 1 / 1.25 = 0.8 s, and 0.8 / 0.02 = 40 steps. "
         "50 is the number of steps in one second; 62.5 multiplies by the frequency instead of dividing."),
        (1, "The left phase is 0. What height does the clock ask of the left foot?",
         "0.15 m, the top of the bump", ["0 m, flat on the floor", "0.075 m, half way up"],
         "At phase 0, x = (0 + pi) / (2 pi) = 1/2: the top of the bump. "
         "The cycle runs from -pi to pi, so 0 is its middle, not its start."),
        (2, "The speed error grows from 0.1 to 0.2 m/s, with sigma = 0.25. What happens to the pay?",
         "It falls from 0.96 to 0.85", ["It falls from 0.96 to 0.48", "It stays at 0.96"],
         "exp(-0.01 / 0.25) = 0.96 and exp(-0.04 / 0.25) = 0.85. The curve is flat near 0. "
         "So twice the error does not halve the pay."),
        (2, "The robot sways 0.1 m/s above and below the commanded speed in each step, with no offset. "
            "What segment error does the test report?",
         "Close to 0 m/s", ["Close to 0.1 m/s", "Close to 0.2 m/s"],
         "The test averages the speed over the segment first. The sway cancels in the mean; only a steady offset stays. "
         "0.1 m/s is the sway itself, which an error of single steps would count."),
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
def test_observation_has_89_numbers_and_15_actions():
    # The layout of layout.py: 3 + 3 + 3 + 3 + 15 + 15 + 14 + 14 + 15 + 4. The last action has one number per target.
    sizes = dict(obs_fields())
    assert sum(sizes.values()) == 89
    assert sizes["last action"] == controller()["n_actions"] == 15
    assert abs(joint_target(0.669, 0.0) - 0.669) < 1e-12 and abs(joint_target(0.669, 1.0) - 1.169) < 1e-12


@app.function
def test_bump_is_a_smooth_step_up_and_down():
    # Grid check of the identity u^3 + 3 u^2 (1 - u) = 3 u^2 - 2 u^3 and of the bump at its key phases.
    u = np.linspace(0.0, 1.0, 100_001)
    assert np.max(np.abs(bezier(u) - smoothstep(u))) < 1e-12
    h = controller()["swing_height"]
    assert abs(float(swing_height(-math.pi, h))) < 1e-12 and abs(float(swing_height(math.pi - 1e-12, h))) < 1e-9
    assert abs(float(swing_height(0.0, h)) - h) < 1e-12
    # Zero slope at both ends of the smooth step: central differences of s at 0 and 1 (one-sided at the ends).
    eps = 1e-6
    assert abs((smoothstep(eps) - smoothstep(0.0)) / eps) < 1e-5 and abs((smoothstep(1.0) - smoothstep(1 - eps)) / eps) < 1e-5


@app.function
def test_clock_returns_after_one_cycle_and_inputs_never_jump():
    # Step the clock as layout.advance_phase does: add 2 pi f dt, wrap. After 1 / (f dt) steps it is back at the start.
    f, dt = 1.25, controller()["ctrl_dt"]
    n = steps_per_cycle(f, dt)
    assert abs(n - 40.0) < 1e-9
    p = np.array([0.0, math.pi])
    cs = [np.r_[np.cos(p), np.sin(p)]]
    for _ in range(40):
        p = wrap(p + 2.0 * math.pi * f * dt)
        cs.append(np.r_[np.cos(p), np.sin(p)])
    back = np.r_[np.cos([0.0, math.pi]), np.sin([0.0, math.pi])]
    assert np.max(np.abs(cs[-1] - back)) < 1e-9
    # The phase itself jumps by about 2 pi at the wrap; cos and sin move at most 2 sin(dphi / 2) per step (T3).
    steps = np.abs(np.diff(np.array(cs), axis=0))
    assert np.max(steps) <= 2.0 * math.sin(math.pi * f * dt) + 1e-12


@app.function
def test_wrap_agrees_with_atan2():
    # atan2(sin, cos) returns the same angle in (-pi, pi]: an independent way to wrap. Seeded, no tolerance issue.
    rng = np.random.default_rng(5)
    phi = rng.uniform(0.0, 60.0, 10_000)
    assert np.max(np.abs(wrap(phi) - np.arctan2(np.sin(phi), np.cos(phi)))) < 1e-9


@app.function
def test_reward_slope_and_half_pay():
    # Slope against a central difference; the half-pay error against bisection on the reward itself.
    for e, s in [(0.1, 0.25), (0.42, 0.25), (0.8, 0.5)]:
        h = 1e-6
        fd = (float(tracking_reward(e + h, s)) - float(tracking_reward(e - h, s))) / (2 * h)
        assert abs(fd - reward_slope(e, s)) < 1e-6
    lo, hi = 0.0, 2.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if tracking_reward(mid, 0.25) > 0.5 else (lo, mid)
    assert abs(lo - half_pay_error(0.25)) < 1e-12


@app.function
def test_segment_mean_removes_the_sway():
    # Midpoint grid integral of A sin(2 pi f t) over [0, T] against the closed form; whole cycles give 0.
    for a, f, T in [(0.1, 1.25, 4.0), (0.1, 1.375, 3.3), (0.2, 1.5, 2.0)]:
        n = 200_000
        t = (np.arange(n) + 0.5) * T / n
        grid = float(np.mean(a * np.sin(2.0 * math.pi * f * t)))
        assert abs(grid - sway_mean(a, f, T)) < 1e-8
        assert abs(sway_mean(a, f, T)) <= a / (math.pi * f * T) + 1e-15
    assert abs(sway_mean(0.1, 1.25, 4.0)) < 1e-12


@app.function
def test_measured_numbers_agree():
    # The fall interval of the results file is the Wilson interval of 0 falls in 100 episodes (evaluate.py _wilson),
    # in both conditions. The selected seed is one of the 4 trained seeds.
    m = measured()
    for falls in (m["falls"], m["falls_payload"]):
        lo, hi = wilson(falls, m["episodes"])
        assert lo == 0.0 and round(hi, 3) == m["fall_ci_high"]
    assert int(m["selected"].removeprefix("seed")) < m["seeds"]
    assert m["seg_xy"] < half_pay_error() and m["seg_xy_payload"] < half_pay_error()


@app.function
def test_quiz_answers():
    # Section 1: 40 steps per cycle at 1.25 Hz; the top of the bump at phase 0.
    assert abs(steps_per_cycle(1.25) - 40.0) < 1e-9 and abs(1.0 / 0.02 - 50.0) < 1e-12
    assert abs(float(swing_height(0.0)) - 0.15) < 1e-12
    # Section 2: pay 0.96 and 0.85; a sway without offset averages to about 0 over a segment.
    assert round(float(tracking_reward(0.1)), 2) == 0.96 and round(float(tracking_reward(0.2)), 2) == 0.85
    assert abs(sway_mean(0.1, 1.375, 4.0)) < 0.01
    # Footing: -179 and 181 degrees are the same direction; exp(0) = 1.
    assert abs(math.cos(math.radians(-179)) - math.cos(math.radians(181))) < 1e-12 and math.exp(0.0) == 1.0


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
    UNCERTAINTY = {"light": "#b45b1b", "dark": "#ffad66"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    return MODEL, ObservablePlot, STATE, TangleLatex, UNCERTAINTY, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # The G1 walking controller: observation, gait clock and tracking error

    **Analogy.** A marching band walks to a drum. Each beat tells one foot to lift.
    A leader calls how fast to march. Good marchers keep the speed and never trip.

    The G1 is a humanoid robot with two arms and two hands. In this benchmark it walks to a table.
    Its arms move at the same time. A learned controller keeps the legs walking.
    This notebook shows what the controller reads and writes, and how we test it.

    | Where this idea lives in the repository | File |
    |---|---|
    | Observation, timing and gait clock | [`real2sim2real/robots/g1_loco/layout.py`](../../real2sim2real/robots/g1_loco/layout.py) |
    | Training task: targets and rewards | [`real2sim2real/robots/g1_loco/env.py`](../../real2sim2real/robots/g1_loco/env.py) |
    | Test in MuJoCo on the CPU | [`real2sim2real/robots/g1_loco/evaluate.py`](../../real2sim2real/robots/g1_loco/evaluate.py) |
    | Measured results | [`real2sim2real/results/g1_loco.json`](../../real2sim2real/results/g1_loco.json) |
    | Stage summary | [`real2sim2real/docs/robots.md`](../../real2sim2real/docs/robots.md), "G1 walking controller" |

    Notation: $\varphi$ is the phase of one foot, $f$ the clock frequency, $e$ the speed error.
    $\sigma$ sets the width of the reward.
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
    _c = controller()
    _table = "| What the controller reads | Numbers |\n|---|---|\n" + "\n".join(
        f"| {_name} | {_n} |" for _name, _n in obs_fields()
    )
    mo.vstack(
        [
            mo.md(rf"""
    ## 1. Each foot follows a clock

    **Analogy.** Picture a clock with two hands. One hand belongs to the left foot, one to the right.
    The two hands stay half a turn apart.

    First, the loop. Every {_c["ctrl_dt"]} s the controller reads {sum(n for _, n in obs_fields())} numbers (T1).
    It writes {_c["n_actions"]} actions, one for each leg or waist joint.
    A target is the default angle plus {_c["action_scale"]} times the action (T2).
    So an action of 0 asks for the default pose.
    The knee, for example, has the default angle {_c["knee_default"]} rad.
    An action of 1 asks for {joint_target(_c["knee_default"], 1.0):.3f} rad
    ([`env.py`](../../real2sim2real/robots/g1_loco/env.py), method `step`).
    """),
            mo.md(_table),
            mo.md(rf"""
    Now the clock. The legs must lift in turn. Who tells a foot when to lift?
    A clock inside the controller. The angle of one hand is the phase $\varphi$.
    One full turn is $2\pi$. The hand turns $f$ times per second.
    Training draws $f$ between {_c["freq_range"][0]} and {_c["freq_range"][1]} Hz for each robot
    ([`env.py`](../../real2sim2real/robots/g1_loco/env.py), method `reset`). The recipe:

    1. Start the left hand at 0 and the right hand at $\pi$.
    2. Every {_c["ctrl_dt"]} s, add $2\pi f \cdot {_c["ctrl_dt"]}$ to both hands.
    3. When a hand passes $\pi$, continue at $-\pi$.
    4. Read a target foot height from each hand.

    Steps 1 to 3 are `advance_phase` in [`layout.py`](../../real2sim2real/robots/g1_loco/layout.py).
    Step 3 makes $\varphi$ jump from near $\pi$ to near $-\pi$. A network would see a big jump for a tiny move.
    So the controller reads $\cos\varphi$ and $\sin\varphi$ instead
    ([`env.py`](../../real2sim2real/robots/g1_loco/env.py), method `_get_obs`).
    They repeat each full turn (T3), so they never jump.

    The target height is a smooth bump. It goes up from the floor to {_c["swing_height"]} m, then down again.
    With $x = (\varphi + \pi)/(2\pi)$ and the smooth step $s(u) = 3u^2 - 2u^3$:
    $h = {_c["swing_height"]}\,s(2x)$ for $x \le 1/2$, else $h = {_c["swing_height"]}\,\big(1 - s(2x - 1)\big)$.
    The source is `get_rz` in MuJoCo Playground
    ([`gait.py`](https://github.com/google-deepmind/mujoco_playground/blob/ed49b250021e827ef1bb296e66df6b1e80b2794f/rss2025/mujoco_playground/_src/gait.py), lines 32 to 43).

    Drag the colored numbers sideways. Click a number to type a value.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(MODEL, STATE, TangleLatex, mo):
    clock = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\varphi_L &= 2\pi \cdot \note{ff}{\tangle{f}} \cdot \note{tt}{\tangle{t}} \\"
                r"\varphi_R &= \varphi_L + \pi \\"
                r"h &= 0.15\,\text{m} \cdot \operatorname{bump}(\varphi)"
                r"\end{aligned}"
            ),
            parameters={
                "f": {"value": 1.25, "min_value": 0.5, "max_value": 2.5, "step": 0.05, "digits": 2, "color": MODEL},
                "t": {"value": 0.3, "min_value": 0.0, "max_value": 2.0, "step": 0.02, "digits": 2, "color": STATE},
            },
            notes={"ff": "clock speed: turns per second", "tt": "seconds since walking began"},
            theme="light",
        )
    )
    return (clock,)


@app.cell(hide_code=True)
def _(ObservablePlot, clock, mo):
    _f, _t = clock.values["f"], clock.values["t"]
    _f0 = clock.committed_values["f"]
    _ts = np.linspace(0.0, 2.0, 401)
    _rows = []
    for _side, _k in (("left foot", 0), ("right foot", 1)):
        _ph = np.array([phases(_f, _x)[_k] for _x in _ts])
        _rows += [{"t": float(_x), "h": float(_y), "foot": _side} for _x, _y in zip(_ts, swing_height(_ph))]
    _before = [{"t": float(_x), "h": float(swing_height(phases(_f0, _x)[0]))} for _x in _ts]
    _now = phases(_f, _t)
    _dots = [{"t": _t, "h": float(swing_height(_now[0])), "foot": "left foot"},
             {"t": _t, "h": float(swing_height(_now[1])), "foot": "right foot"}]
    height_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            color: { legend: true, domain: ["left foot", "right foot"], range: ["#147a68", "#444444"] },
            x: { label: "time (s)", domain: [0, 2] },
            y: { label: "target foot height (m)", domain: [0, 0.17], grid: true },
            marks: [
                Plot.line(before, { x: "t", y: "h", stroke: "#999999", strokeDasharray: "4,4" }),
                Plot.line(rows, { x: "t", y: "h", stroke: "foot", strokeWidth: 2 }),
                Plot.ruleX([now], { stroke: "#246bce", strokeWidth: 1.5 }),
                Plot.dot(dots, { x: "t", y: "h", fill: "foot", r: 5 }),
            ],
        })
        """,
        variables={"rows": _rows, "before": _before, "now": _t, "dots": _dots},
        width=430,
        height=260,
    )
    _circle = [{"x": math.cos(_a), "y": math.sin(_a)} for _a in np.linspace(0.0, 2.0 * math.pi, 121)]
    _hands = [{"x1": 0.0, "y1": 0.0, "x2": float(math.cos(_p)), "y2": float(math.sin(_p)), "foot": _s}
              for _p, _s in zip(_now, ("left foot", "right foot"))]
    clock_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            marginLeft: 45, marginRight: 15, marginTop: 25, marginBottom: 35,
            color: { domain: ["left foot", "right foot"], range: ["#147a68", "#444444"] },
            x: { domain: [-1.25, 1.25], label: "cos of phase" },
            y: { domain: [-1.25, 1.25], label: "sin of phase" },
            marks: [
                Plot.line(circle, { x: "x", y: "y", stroke: "#bbbbbb" }),
                Plot.link(hands, { x1: "x1", y1: "y1", x2: "x2", y2: "y2", stroke: "foot", strokeWidth: 3 }),
                Plot.dot(hands, { x: "x2", y: "y2", fill: "foot", r: 5 }),
            ],
        })
        """,
        variables={"circle": _circle, "hands": _hands},
        width=260,
        height=260,
    )
    _n = steps_per_cycle(_f)
    mo.vstack(
        [
            clock,
            mo.hstack([clock_plot, height_plot], justify="start", gap=1),
            mo.md(
                rf"""
                Now $\varphi_L = {_now[0]:.2f}$ and $\varphi_R = {_now[1]:.2f}$ rad. The left foot should be at
                {float(swing_height(_now[0])):.3f} m, the right foot at {float(swing_height(_now[1])):.3f} m.
                The policy sees $\cos\varphi_L = {math.cos(_now[0]):.2f}$, $\sin\varphi_L = {math.sin(_now[0]):.2f}$,
                $\cos\varphi_R = {math.cos(_now[1]):.2f}$ and $\sin\varphi_R = {math.sin(_now[1]):.2f}$:
                the last 4 of its 89 numbers. Left: the two clock hands. Right: the height bumps over time.
                The blue line marks $t$; the dashed gray curve is the left foot before your last drag.
                One cycle takes {1.0 / _f:.2f} s, that is {_n:.1f} control steps.
                """
            ),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(clock, mo):
    _c = controller()
    _lo, _hi = _c["freq_range"]
    mo.md(rf"""
    **Do.** Predict first, then drag to check:

    1. Drag $t$ to 0. Which foot is up, and which is on the floor?
    2. Raise $f$. Do the bumps come closer together or move apart?
    3. Drag $t$ slowly past the moment a hand crosses the left side of the circle. Does any hand jump?

    **Observe.** At $f$ = {clock.values["f"]:.2f} Hz a cycle has {steps_per_cycle(clock.values["f"]):.1f} steps.
    Training uses {steps_per_cycle(_hi):.1f} to {steps_per_cycle(_lo):.1f} steps per cycle.
    The hands turn smoothly, while $\varphi$ jumps from $\pi$ to $-\pi$.
    A reward term pays when the real foot follows the bump: $\exp\!\big(-\sum (z - h)^2 / 0.01\big)$
    ([`env.py`](../../real2sim2real/robots/g1_loco/env.py), method `_feet_phase`).
    When the command says "stand", both hands stop at $\pi$, so both feet stay down
    ([`layout.py`](../../real2sim2real/robots/g1_loco/layout.py), `STAND_PHASE`).

    **Gap check.** The clock only sets a target height. The policy still has to learn how to lift the leg.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_clock = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_clock])
    return (check_clock,)


@app.cell(hide_code=True)
def _(check_clock, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_clock.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    _c = controller()
    mo.md(rf"""
    ## 2. Paid for following the command, then tested

    **Analogy.** A coach calls a speed: "walk at half a metre per second". You get a coin at every step.
    The closer your speed, the bigger the coin. Near the right speed, the coin hardly shrinks.

    A command $c$ asks for a speed: forward, sideways and turning. The robot moves at the speed $v$.
    The error is $e = \lVert c - v \rVert$. How do we pay the robot during training? The recipe:

    1. Measure the speed of the pelvis.
    2. Subtract it from the command, and square the difference.
    3. Divide by $\sigma$ = {_c["sigma"]}.
    4. Take $\exp$ of minus that number. This is the pay $r$ (T4).

    The code is `_reward_tracking_lin_vel` of MuJoCo Playground
    ([`joystick.py`](https://github.com/google-deepmind/mujoco_playground/blob/ed49b250021e827ef1bb296e66df6b1e80b2794f/rss2025/mujoco_playground/_src/locomotion/g1/joystick.py), lines 674 to 688).
    Our task keeps it ([`env.py`](../../real2sim2real/robots/g1_loco/env.py), function `default_config`).
    Walking speed has the weight {_c["w_walk"]}; turning has the weight {_c["w_turn"]}.
    At $e = 0$ the pay is 1, and the curve is flat there.
    So a tiny error costs almost nothing. Far away, the pay falls toward 0.

    $$r = \exp\!\left(-\frac{{e^2}}{{\sigma}}\right)$$
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, UNCERTAINTY, mo):
    pay = mo.ui.anywidget(
        TangleLatex(
            latex=r"r = \exp\!\left(-\frac{\note{ee}{\tangle{e}}^{\,2}}{\note{ss}{\tangle{sigma}}}\right)",
            parameters={
                "e": {"value": 0.20, "min_value": 0.0, "max_value": 1.0, "step": 0.01, "digits": 2, "color": UNCERTAINTY},
                "sigma": {"value": 0.25, "min_value": 0.05, "max_value": 1.0, "step": 0.01, "digits": 2, "color": MODEL},
            },
            notes={"ee": "speed error in m/s", "ss": "width: how forgiving the pay is"},
            theme="light",
        )
    )
    return (pay,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, pay):
    _e, _s = pay.values["e"], pay.values["sigma"]
    _s0 = pay.committed_values["sigma"]
    _m = measured()
    _es = np.linspace(0.0, 1.0, 201)
    _rows = [{"e": float(_x), "r": float(_y)} for _x, _y in zip(_es, tracking_reward(_es, _s))]
    _before = [{"e": float(_x), "r": float(_y)} for _x, _y in zip(_es, tracking_reward(_es, _s0))]
    pay_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { label: "speed error e (m/s)", domain: [0, 1] },
            y: { label: "pay r", domain: [0, 1.05], grid: true },
            marks: [
                Plot.ruleX([test], { stroke: "#444444", strokeDasharray: "2,3", strokeWidth: 1.5 }),
                Plot.line(before, { x: "e", y: "r", stroke: "#999999", strokeDasharray: "4,4" }),
                Plot.line(rows, { x: "e", y: "r", stroke: "#147a68", strokeWidth: 2 }),
                Plot.dot([dot], { x: "e", y: "r", fill: "#b45b1b", r: 6 }),
            ],
        })
        """,
        variables={"rows": _rows, "before": _before, "test": _m["seg_xy"],
                   "dot": {"e": _e, "r": float(tracking_reward(_e, _s))}},
        width=620,
        height=280,
    )
    mo.vstack(
        [
            pay,
            pay_plot,
            mo.md(
                rf"""
                At $e$ = {_e:.2f} m/s the pay is {float(tracking_reward(_e, _s)):.3f}. The slope there is
                {reward_slope(_e, _s):.3f} per m/s. The pay halves at $e = \sqrt{{\sigma \ln 2}}$ = {half_pay_error(_s):.3f} m/s.
                Teal: the pay curve. Orange dot: your error. Dashed gray curve: the width before your last drag.
                The dotted vertical line marks the measured segment error, {_m["seg_xy"]} m/s.
                """
            ),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo, pay):
    _c, _m = controller(), measured()
    _lo, _hi = wilson(_m["falls"], _m["episodes"])
    mo.md(rf"""
    **Do.** Predict first, then drag to check:

    1. Drag $e$ from 0 to 0.1. Does the pay drop much?
    2. Make $\sigma$ small. Where does the pay halve now?
    3. Set $e$ to the measured {_m["seg_xy"]} m/s. How much pay is left?

    **Observe.** With your $\sigma$ = {pay.values["sigma"]:.2f}, the measured error would still earn
    {float(tracking_reward(_m["seg_xy"], pay.values["sigma"])):.3f} of the full pay.

    How do we test the trained policy? Not with the reward. Training ran on a GPU, inside MuJoCo Playground.
    The test runs the saved policy in plain MuJoCo on the CPU
    ([`evaluate.py`](../../real2sim2real/robots/g1_loco/evaluate.py), the text at the top).
    So it also checks the move to a second simulator. The recipe:

    1. Play one episode of {_m["seconds"]:.0f} s.
    2. Draw a new random command every {_c["hold_s"][0]:.0f} to {_c["hold_s"][1]:.0f} s.
    3. Skip the first {_c["settle_s"]:.0f} s after each change.
    4. Average the speed over the rest of the segment.
    5. Take the distance from that mean to the command (function `summarize`).

    The mean removes the sway inside each step. The trainer ran {_m["seeds"]} seeds of PPO,
    {_m["train_steps"] / 1e6:.0f} million steps each. The test picked {_m["selected"]}.
    Its walking error is {_m["seg_xy"]} m/s; its turning error is {_m["seg_yaw"]} rad/s.
    With {_m["payload_kg"]} kg in one hand: {_m["seg_xy_payload"]} m/s and {_m["seg_yaw_payload"]} rad/s.
    It fell {_m["falls"]} times in {_m["episodes"]} episodes, in each condition.
    For 0 falls in {_m["episodes"]}, the Wilson interval is {_lo:.0f} to {_hi:.3f}
    ([13 evaluation](13_evaluation.py) explains it).

    **Gap check.** The full reward has {_c["n_reward_terms"]} weighted terms, for example a cost for tilting.
    This picture shows one of them.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_pay = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_pay])
    return (check_pay,)


@app.cell(hide_code=True)
def _(check_pay, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_pay.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: steps in one cycle": mo.md(rf"""
            Why count steps? The policy acts only every 0.02 s, so the clock moves in jumps of equal size.
            Each step adds $2\pi f\,\Delta t$. A full turn is $2\pi$.
            So one cycle needs $2\pi / (2\pi f\,\Delta t) = 1/(f\,\Delta t)$ steps.
            At $f$ = 1.25 Hz that is {steps_per_cycle(1.25):.0f} steps.
            The test `test_clock_returns_after_one_cycle_and_inputs_never_jump` steps the clock and checks it.
            """),
            "Derivation: the bump starts and ends gently": mo.md(r"""
            Why care about the ends? A jump in the target height would jerk the foot.
            Playground writes the cubic as $u^3 + 3u^2(1 - u)$. Expand it: $u^3 + 3u^2 - 3u^3 = 3u^2 - 2u^3$.
            Its slope is $6u - 6u^2$, which is 0 at $u = 0$ and at $u = 1$.
            So the target leaves the floor, reaches the top and lands with zero speed.
            The test `test_bump_is_a_smooth_step_up_and_down` checks this on a grid.
            """),
            "Derivation: where the pay halves": mo.md(rf"""
            Why ask? The half-pay error tells how forgiving the reward is (T4).
            Set $\exp(-e^2/\sigma) = 1/2$. Take the log: $e^2/\sigma = \ln 2$. So $e = \sqrt{{\sigma \ln 2}}$.
            With $\sigma$ = 0.25 this is {half_pay_error(0.25):.3f} m/s.
            The test `test_reward_slope_and_half_pay` finds the same point by bisection.
            """),
            "Derivation: the mean removes the sway": mo.md(r"""
            Why average? The pelvis speeds up and slows down in every step. A single step mixes this sway with a real error.
            Model the sway as $A \sin(2\pi f t)$. Its mean over $[0, T]$ is $A\,\big(1 - \cos 2\pi f T\big)/(2\pi f T)$.
            Over whole cycles this is 0. Otherwise it stays below $A/(\pi f T)$, which shrinks as the segment grows.
            A steady offset does not shrink: it stays in the mean, and the test reports it.
            The test `test_segment_mean_removes_the_sway` checks the formula with a grid integral.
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

            **Teach back.** A friend asks why the controller reads $\cos\varphi$ and $\sin\varphi$, and not $\varphi$.
            Explain it in two sentences. Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(r"""
            The phase jumps from $\pi$ to $-\pi$ once per cycle, while the foot barely moves.
            $\cos$ and $\sin$ repeat each full turn (T3), so nearby moments give nearby inputs.
            """)}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread section 1.
            For tracking rewards in depth, read [tracking rewards](../rl/11_tracking_rewards_multi_critic.py).
            For how PPO turns these rewards into a policy, read [PPO clip](../rl/08_ppo_clip.py).
            [Learning to walk by trial and error](56_ppo_trial_and_error.py) builds PPO from the score card of this walker.
            [Walking with surprises](57_walking_with_surprises.py) covers the moving arms, the heavy hand and the pushes.
            [Practice in many worlds](58_many_worlds_onnx.py) covers the parallel training and the export of the policy.
            [Sim2sim](59_sim2sim.py) tests the walker in a second simulator.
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
