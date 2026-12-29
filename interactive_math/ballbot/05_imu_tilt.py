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
def num(x, digits=2):
    """Format a number for the text: no "-0.00", and powers of ten for huge values."""
    x = float(x)
    if not math.isfinite(x):
        return "undefined" if math.isnan(x) else ("∞" if x > 0 else "-∞")
    if abs(x) >= 1e5:
        return f"{x:.2e}"
    return f"{round(x, digits) + 0.0:.{digits}f}"


@app.function
def imu_example():
    """Example numbers of a common 6-axis IMU: the MPU-6050 product specification (InvenSense, rev. 3.4).

    Accelerometer: 16384 counts per g at +-2 g, noise density 400 ug/sqrt(Hz).
    Gyroscope: 131 counts per deg/s at +-250 deg/s, noise density 0.005 deg/s/sqrt(Hz), zero-rate offset up to +-20 deg/s.
    The loop rate 200 Hz is the one of ROB 311 Lecture 21, p. 15. The noise bandwidth of 100 Hz is an example value.
    """
    return {"acc_lsb": 16384.0, "acc_nd": 400e-6, "gyro_lsb": 131.0, "gyro_nd": 0.005, "rate": 200.0, "bw": 100.0, "g": 9.81}


@app.function
def tilt_from_accel(fx, fz):
    """Tilt estimate (rad) from the specific force along the body x and z axes: atan2(-f_x, f_z)."""
    return np.arctan2(-np.asarray(fx, dtype=float), np.asarray(fz, dtype=float))


@app.function
def specific_force(theta, acc, g=9.81):
    """Specific force (f_x, f_z) in the body frame when the body leans forward by theta and its mount accelerates forward at acc.

    In the world frame the accelerometer feels f = (acc, g). The body axes are x_b = (cos t, -sin t), z_b = (sin t, cos t).
    """
    return acc * math.cos(theta) - g * math.sin(theta), acc * math.sin(theta) + g * math.cos(theta)


@app.function
def accel_tilt_error(acc, g=9.81):
    """Error of the accelerometer tilt under a forward acceleration (rad): theta_hat - theta = -atan(acc / g), for any lean."""
    return -math.atan(acc / g)


@app.function
def ballbot_acc_per_lean(lean):
    """Ball acceleration (m/s^2) that a constant lean holds on the ROB 311 ball-bot of notebook 03.

    (m11 + m12(lean)) a / r_k = g gamma sin(lean), with the parameters of ROB 311 Lecture 3, p. 14 and Lecture 12, p. 18.
    Notebook 03 derives and tests this relation.
    """
    m_k, r_k, i_k, m_w, r_w, i_w, m_a, l, g = 0.62, 0.11925, 0.004, 0.29, 0.0478, 0.001, 1.71, 0.23, 9.81
    rt = r_k + r_w
    gamma = l * m_a + rt * m_w
    m11 = (m_k + m_w + m_a) * r_k**2 + i_k + (r_k / r_w) ** 2 * i_w
    m12 = -r_k * rt / r_w**2 * i_w + gamma * r_k * math.cos(lean)
    return r_k * g * gamma * math.sin(lean) / (m11 + m12)


@app.function
def gyro_runs(bias, noise_density, rate, t_end, runs, seed):
    """Seeded tilt errors of `runs` gyro integrations (deg) at the times t (s).

    Each sample adds the bias and white noise of standard deviation noise_density * sqrt(rate) (deg/s), then integrates
    with the step 1 / rate. Returns t and an array of shape (runs, samples + 1).
    """
    rng = np.random.default_rng(seed)
    n = int(round(t_end * rate))
    dt = 1.0 / rate
    rates = bias + noise_density * math.sqrt(rate) * rng.standard_normal((runs, n))
    err = np.concatenate([np.zeros((runs, 1)), np.cumsum(rates * dt, axis=1)], axis=1)
    return dt * np.arange(n + 1), err


@app.function
def calibrate_axis(true_bias, true_scale, noise, lsb, n, rng):
    """Two-position calibration of one accelerometer axis from n samples at +1 g and n samples at -1 g (units of g).

    Each reading is round((scale * f + bias + noise) * lsb) / lsb. Returns the estimated bias and scale:
    bias = (m+ + m-) / 2 and scale = (m+ - m-) / 2.
    """
    up = np.round((true_scale * 1.0 + true_bias + noise * rng.standard_normal(n)) * lsb) / lsb
    down = np.round((true_scale * -1.0 + true_bias + noise * rng.standard_normal(n)) * lsb) / lsb
    m_up, m_down = float(np.mean(up)), float(np.mean(down))
    return 0.5 * (m_up + m_down), 0.5 * (m_up - m_down)


@app.function
def calibration_spread(noise, n):
    """Standard deviation of the bias estimate of calibrate_axis without rounding (g): noise / sqrt(2 n)."""
    return noise / math.sqrt(2.0 * n)


@app.function
def teach_back_numbers():
    """Numbers of the teach-back question: an accelerometer bias of 20 mg left in the tilt of the ball-bot."""
    bias_g = 0.020
    tilt = math.degrees(math.atan(bias_g))
    acc = ballbot_acc_per_lean(math.radians(tilt))
    return {"tilt": tilt, "acc": acc, "speed_5s": 5.0 * acc, "dist_5s": 0.5 * acc * 25.0}


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("What does an accelerometer measure?",
         "The specific force: acceleration minus gravity, a - g. At rest it reads 1 g upward, so its direction gives the tilt."),
        ("How wrong is the accelerometer tilt while the robot accelerates at a?",
         "By -atan(a/g), whatever the lean. A forward push makes the body look less tilted than it is."),
        ("Why can the accelerometer not tell a pendulum on a cart its tilt in steady acceleration?",
         "At a = g tan(theta) the specific force points along the body axis. The reading says 'upright'."),
        ("How does a gyro tilt drift?",
         "A bias b adds b t. White noise of density N adds a random walk with standard deviation N sqrt(t)."),
        ("How do you remove the gyro bias?",
         "Average the gyro while the robot stands still and subtract the mean. The rest of the bias is about sigma / sqrt(n)."),
        ("How do you calibrate one accelerometer axis?",
         "Read it pointing up and pointing down. Bias = ($m_{\\mathrm{up}}$ + $m_{\\mathrm{down}}$)/2, scale = ($m_{\\mathrm{up}}$ - $m_{\\mathrm{down}}$)/2, both in g."),
        ("What does a tilt bias do to a balancing ball-bot?",
         "The controller balances the wrong upright. It holds a true lean and accelerates the whole time."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Newton: force is mass times acceleration",
         "The total force on a mass m equals m times its acceleration."),
        ("T2", "An angle integrates its rate",
         "An angle changes by the time integral of its turn rate."),
        ("T3", "Independent variances add",
         "The variance of a sum of two independent random variables is the sum of their variances."),
        ("T4", "Variance scales with c squared",
         r"Every random variable $X$ and number $c$ give $\operatorname{Var}(cX) = c^2 \operatorname{Var}(X)$."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("A", "Accelerometer tilt tips under acceleration", ["T1"]),
        ("R", "Gyro tilt drifts with time", ["T2", "T3", "T4"]),
        ("C", "Calibration averages out the bias", ["A", "T3", "T4"]),
        ("G", "Know and shrink each tilt error", ["A", "R", "C"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "You average n independent readings with the spread σ each. What is the spread of the mean?",
         "σ / √n", ["σ / n", "σ", "σ · √n"],
         r"The variance of the sum is $n\sigma^2$, and the mean divides it by $n^2$: $\sigma^2/n$. "
         r"The answer $\sigma/n$ treats the spread like the mean value and divides it by $n$. "
         "If this was new, read [Sampling and Monte Carlo](../foundations/06_sampling_monte_carlo.py), section 1."),
        ("footing", "An angle starts at 0° and turns at a constant 2°/s. Where is it after 5 s?",
         "At 10°", ["At 2°", "At 0.4°"],
         r"A constant rate adds rate times time: $2 \cdot 5 = 10^\circ$. "
         "The answer 2° takes the rate for the angle. "
         "If this was new, read [Differential drive](../robotics/01_differential_drive.py), section 3: the heading turns by ωt."),
        ("footing", "On the ball-bot, what does a constant lean of the body hold?",
         "A constant acceleration", ["A constant ball speed", "A ball at standstill"],
         r"Sum the two rows of the model: $(m_{11} + m_{12})\,a/r_k = g\gamma\sin\theta$. A fixed lean fixes $a$. "
         "The answer constant speed treats the lean like a throttle. "
         "If this was new, read [Planar dynamics](03_planar_dynamics.py), section 3."),
        (1, "The robot accelerates forward at 1 m/s². How does the accelerometer tilt error depend on the lean?",
         "It does not depend on it", ["It grows with the lean", "It shrinks with the lean"],
         r"The error is $-\arctan(a/g)$, and the lean drops out of it. "
         "The answer grows assumes that a larger lean shows more of the acceleration."),
        (1, "The robot accelerates forward at 1 m/s². What is the accelerometer tilt error?",
         "About -5.8°", ["About +5.8°", "About -0.1°"],
         r"$\arctan(1/9.81) = 0.10$ rad $= 5.8^\circ$. A forward push makes the body look less tilted: the sign is minus. "
         "The answer -0.1° reads the radians as degrees."),
        (2, "A gyro has a bias of 0.05°/s and no noise. What is its tilt error after 60 s?",
         "3°", ["0.05°", "0.39°"],
         r"The integral of a constant bias is $b\,t = 0.05 \cdot 60 = 3^\circ$ (T2). "
         r"The answer 0.39° applies the $\sqrt t$ rule of the noise to the bias."),
        (2, "A gyro has white noise and no bias. The run gets four times longer. What does the spread of the tilt error do?",
         "It doubles", ["It grows four times", "It stays the same"],
         r"The noise adds up as a random walk: $\sigma_w = N\sqrt t$ (T3). $\sqrt 4 = 2$. "
         "The answer four times treats the noise like a bias."),
        (3, "You average four times as many samples in each position. What does the spread of the bias estimate do?",
         "It halves", ["It falls to a quarter", "It stays the same"],
         r"$\sigma_{\hat b} = \sigma/\sqrt{2n}$ (T3, T4). Four times $n$ divides it by $\sqrt 4 = 2$. "
         r"The answer a quarter uses $1/n$ in place of $1/\sqrt n$."),
        (3, "An axis reads 1.05 g pointing up and -0.95 g pointing down. What is its bias?",
         "0.05 g", ["1.00 g", "0.10 g"],
         r"$\hat b = (m_+ + m_-)/2 = (1.05 - 0.95)/2 = 0.05$ g. "
         r"The answer 1.00 g is the scale $(m_+ - m_-)/2$. The answer 0.10 g forgets to halve the sum."),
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
def test_tilt_error_matches_a_rotation_matrix():
    # Independent route: build the world specific force (a, 0, g), rotate it into the body with a numpy rotation
    # matrix about the y axis, and take the tilt from its x and z parts.
    rng = np.random.default_rng(21)  # fixed seed: deterministic
    for _ in range(100):
        theta, acc = rng.uniform(-0.6, 0.6), rng.uniform(-5.0, 5.0)
        c, s = math.cos(theta), math.sin(theta)
        world_to_body = np.array([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]])
        f = world_to_body @ np.array([acc, 0.0, 9.81])
        assert np.allclose(specific_force(theta, acc), (f[0], f[2]), atol=1e-12)
        tilt = float(tilt_from_accel(f[0], f[2]))
        assert abs(tilt - (theta + accel_tilt_error(acc))) < 1e-12


@app.function
def test_cart_pendulum_in_steady_acceleration_reads_upright():
    # Independent route: a massless-rod pendulum on a cart holds a constant lean when a = g tan(theta).
    # Its accelerometer then reads zero tilt to rounding.
    for deg in (2.0, 10.0, 30.0):
        theta = math.radians(deg)
        fx, fz = specific_force(theta, 9.81 * math.tan(theta))
        assert abs(float(tilt_from_accel(fx, fz))) < 1e-12


@app.function
def test_gyro_drift_has_mean_bt_and_spread_n_sqrt_t():
    # Independent route: 4,000 seeded runs. The mean at t = 10 s must be b t; its standard error is
    # N sqrt(t) / sqrt(4000) = 0.0158 / 63.2 = 2.5e-4 deg. The tolerance 1.25e-3 deg is 5 standard errors (p < 1e-6).
    # The sample standard deviation of 4,000 runs has a relative spread of 1.1 %; the tolerance 5 % is 4.4 spreads (p < 1e-5).
    bias, nd, rate = 0.3, 0.005, 200.0
    t, err = gyro_runs(bias, nd, rate, 10.0, 4000, seed=5)
    assert abs(float(err[:, -1].mean()) - bias * t[-1]) < 1.25e-3
    assert abs(float(err[:, -1].std()) / (nd * math.sqrt(t[-1])) - 1.0) < 0.05


@app.function
def test_calibration_recovers_bias_and_scale():
    # Independent routes: noiseless readings without rounding must give the exact bias and scale.
    # With noise, 3,000 seeded calibrations must spread like noise / sqrt(2 n) (relative spread of the estimate 1.3 %, tolerance 6 %).
    rng = np.random.default_rng(8)  # fixed seed: deterministic
    b, k = calibrate_axis(0.031, 1.02, 0.0, 1e12, 50, rng)
    assert abs(b - 0.031) < 1e-9 and abs(k - 1.02) < 1e-9
    est = np.array([calibrate_axis(0.031, 1.02, 0.004, 16384.0, 400, rng)[0] for _ in range(3000)])
    assert abs(float(est.std()) / calibration_spread(0.004, 400) - 1.0) < 0.06
    assert abs(float(est.mean()) - 0.031) < 5.0 * calibration_spread(0.004, 400) / math.sqrt(3000)


@app.function
def test_rounding_sets_a_floor_without_noise():
    # Independent route: without noise, every reading rounds the same way, so averaging cannot beat the step.
    # The bias error is then exactly the rounding error, at most half a step.
    rng = np.random.default_rng(9)  # fixed seed: deterministic
    lsb = 256.0
    for true_bias in rng.uniform(-0.05, 0.05, 50):
        b, _ = calibrate_axis(float(true_bias), 1.0, 0.0, lsb, 100, rng)
        want = 0.5 * (round((1.0 + true_bias) * lsb) + round((-1.0 + true_bias) * lsb)) / lsb
        assert abs(b - want) < 1e-12 and abs(b - true_bias) <= 0.5 / lsb + 1e-12


@app.function
def test_quiz_answers():
    rng = np.random.default_rng(31)
    # Footing: the mean of n readings spreads by sigma / sqrt(n) (calibration_spread(s, n) is s / sqrt(2 n));
    # 2 deg/s for 5 s gives 10 deg (a noiseless gyro run); a constant lean holds a constant acceleration.
    assert abs(calibration_spread(1.0, 0.5 * 16) - 1.0 / math.sqrt(16)) < 1e-12
    t, err = gyro_runs(2.0, 0.0, 200.0, 5.0, 1, seed=0)
    assert abs(float(err[0, -1]) - 10.0) < 1e-9
    assert ballbot_acc_per_lean(math.radians(4.0)) > 0.0
    # Section 1: the error at 1 m/s^2 is -5.8 deg for every lean, not -0.1 deg.
    for deg in (-6.0, 0.0, 4.0, 9.0):
        fx, fz = specific_force(math.radians(deg), 1.0)
        assert abs(math.degrees(float(tilt_from_accel(fx, fz))) - deg - math.degrees(accel_tilt_error(1.0))) < 1e-9
    assert abs(math.degrees(accel_tilt_error(1.0)) + 5.8) < 0.05 and abs(accel_tilt_error(1.0) + 0.1) < 0.005
    # Section 2: a bias of 0.05 deg/s gives 3 deg after 60 s. Four times the time doubles the noise spread:
    # 4,000 seeded runs at 5 s and at 20 s. Each sample standard deviation has a relative spread of about 1.1 %,
    # their ratio about 1.6 %; the tolerance 8 % is 5 spreads, so a correct claim fails with p < 1e-6.
    t, err = gyro_runs(0.05, 0.0, 200.0, 60.0, 1, seed=0)
    assert abs(float(err[0, -1]) - 3.0) < 1e-9
    short = gyro_runs(0.0, 0.005, 200.0, 5.0, 4000, seed=12)[1][:, -1].std()
    long = gyro_runs(0.0, 0.005, 200.0, 20.0, 4000, seed=13)[1][:, -1].std()
    assert abs(float(long / short) / 2.0 - 1.0) < 0.08
    # Section 3: four times the samples halve the spread; readings 1.05 g up and -0.95 g down give the bias 0.05 g.
    assert abs(calibration_spread(4.0, 1600) / calibration_spread(4.0, 400) - 0.5) < 1e-12
    bias, scale = calibrate_axis(0.05, 1.0, 0.0, 1e12, 10, rng)
    assert abs(bias - 0.05) < 1e-9 and abs(scale - 1.0) < 1e-9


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
    DATA = {"light": "#147a68", "dark": "#5ed5bd"}
    return DATA, ObservablePlot, STATE, TangleLatex, UNCERTAINTY, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # IMU tilt: what the accelerometer and the gyro really measure

    A ball-bot balances on the tilt angle. It measures this angle with an inertial measurement unit (IMU).
    The IMU holds two sensors: an accelerometer and a gyroscope. Neither measures the tilt directly.
    This notebook shows what each one gets wrong, and how calibration removes part of the error.

    | Where this idea lives in the repository | File |
    |---|---|
    | IMU drift in position: double integration of bias and noise | [`../robotics/21_lidar_inertial_odometry.py`](../robotics/21_lidar_inertial_odometry.py) |
    | A Kalman filter that weighs a belief against a sensor reading | [`../robotics/06_kalman_1d.py`](../robotics/06_kalman_1d.py) |
    | The lean that holds an acceleration: notebook 03 | [`03_planar_dynamics.py`](03_planar_dynamics.py) |

    The sensor numbers are examples from the MPU-6050 product specification (InvenSense, rev. 3.4).
    ROB 311 explains the sensing principle and the drift in Lecture 15, pp. 24 to 25.
    Lecture 22, pp. 4 to 6 shows the calibration.
    The course material is GPL-3.0 ([github.com/michiganrobotics/rob311](https://github.com/michiganrobotics/rob311)). We copy none of it.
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
    ## 1. The accelerometer measures specific force, not gravity

    The controller needs the tilt, that is the angle between the body and the vertical. Gravity marks the vertical.
    Can a sensor in the body find the direction of gravity?
    Inside the accelerometer, a small proof mass hangs on springs. The springs push the mass along with the case (T1).
    So the sensor reads the force per mass that the case needs: $f = a - g_{\text{vec}}$, the specific force.
    At rest $f$ points straight up with 1 g, and its direction in the body frame gives the tilt: $\hat\theta = \operatorname{atan2}(-f_x, f_z)$.
    When the body accelerates forward at $a$, the reading tips back:

    $$\hat\theta - \theta = -\arctan(a/g).$$

    The error does not depend on the lean itself. It is the price of the robot's own motion.
    Sources: ROB 311 Lecture 15, p. 24 (proof mass on springs); the error formula is our derivation.
    """)
    return


@app.cell(hide_code=True)
def _(STATE, TangleLatex, UNCERTAINTY, mo):
    accel_formula = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\theta &= \note{lean}{\tangle{lean}}^\circ,\quad a = \note{acc}{\tangle{acc}}\ \text{m/s}^2 \\"
                r"\hat\theta &= \theta - \arctan(a/g) + e,\quad \sigma_e = \note{noise}{\tangle{noise}}\ \text{mg}\,/\,g"
                r"\end{aligned}"
            ),
            parameters={
                "lean": {"value": 4.0, "min_value": -10.0, "max_value": 10.0, "step": 0.5, "digits": 1, "color": STATE},
                "acc": {"value": 0.4, "min_value": -3.0, "max_value": 3.0, "step": 0.05, "digits": 2, "color": STATE},
                "noise": {"value": 4.0, "min_value": 0.5, "max_value": 40.0, "step": 0.5, "digits": 1, "color": UNCERTAINTY},
            },
            notes={
                "lean": "true lean of the body",
                "acc": "forward acceleration",
                "noise": "noise per sample",
            },
            theme="light",
        )
    )
    return (accel_formula,)


@app.cell(hide_code=True)
def _(ObservablePlot, accel_formula, mo):
    _v = accel_formula.values
    _imu = imu_example()
    _g = _imu["g"]
    _theta = math.radians(_v["lean"])
    _rng = np.random.default_rng(1)
    _n = 200
    _fx, _fz = specific_force(_theta, _v["acc"], _g)
    _noise = _v["noise"] * 1e-3 * _g
    _reads = np.degrees(tilt_from_accel(_fx + _noise * _rng.standard_normal(_n), _fz + _noise * _rng.standard_normal(_n)))
    _steady = ballbot_acc_per_lean(_theta)
    accel_live = {
        "err": math.degrees(accel_tilt_error(_v["acc"], _g)),
        "mean": float(_reads.mean()),
        "spread": float(_reads.std()),
        "steady": _steady,
        "steady_read": _v["lean"] + math.degrees(accel_tilt_error(_steady, _g)),
        "cart": math.degrees(math.atan(_v["acc"] / _g)),
    }
    _accs = np.linspace(-3.0, 3.0, 61)
    _line = [{"a": float(a), "read": _v["lean"] + math.degrees(accel_tilt_error(float(a), _g))} for a in _accs]
    _dots = [{"t": k / _imu["rate"], "read": float(r)} for k, r in enumerate(_reads)]
    _left = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 50, marginRight: 12,
            x: { label: "forward acceleration (m/s²)", grid: true },
            y: { label: "accelerometer tilt (deg)", grid: true },
            marks: [
                Plot.ruleY([lean], { stroke: "#222222", strokeDasharray: "4,3" }),
                Plot.line(line, { x: "a", y: "read", stroke: "#246bce", strokeWidth: 2 }),
                Plot.dot(now, { x: "a", y: "read", r: 6, fill: "#246bce" }),
                Plot.dot(steady, { x: "a", y: "read", r: 6, fill: "none", stroke: "#147a68", strokeWidth: 2 }),
            ],
        })
        """,
        variables={"line": _line, "lean": _v["lean"],
                   "now": [{"a": _v["acc"], "read": _v["lean"] + accel_live["err"]}],
                   "steady": [{"a": _steady, "read": accel_live["steady_read"]}]},
        width=330,
        height=290,
    )
    _right = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 50, marginRight: 12,
            x: { label: "time (s)", grid: true },
            y: { label: "single readings (deg)", grid: true },
            marks: [
                Plot.ruleY([lean], { stroke: "#222222", strokeDasharray: "4,3" }),
                Plot.dot(dots, { x: "t", y: "read", r: 2, fill: "#b45b1b" }),
                Plot.ruleY([mean], { stroke: "#b45b1b", strokeWidth: 2 }),
            ],
        })
        """,
        variables={"dots": _dots, "lean": _v["lean"], "mean": accel_live["mean"]},
        width=330,
        height=290,
    )
    mo.vstack(
        [
            accel_formula,
            mo.hstack([_left, _right], justify="start", gap=1),
            mo.md(
                r"""
                Left: the tilt that the accelerometer reports at each acceleration (blue); the dashed line is the true lean.
                The green ring marks the acceleration that this lean holds on the ball-bot of notebook 03.
                Right: 200 noisy single readings at 200 Hz (seeded), their mean (orange line) and the true lean (dashed).
                """
            ),
        ],
        gap=0.6,
    )
    return (accel_live,)


@app.cell(hide_code=True)
def _(accel_formula, accel_live, mo):
    _live, _v = accel_live, accel_formula.values
    mo.md(rf"""
    **Analogy.** In a train that brakes, a hanging strap swings forward. Measured from the strap, the floor seems to tilt.

    **Do.** Predict first, then drag to check:

    1. Set the acceleration to zero. Does the reading match the lean?
    2. Keep the acceleration and change the lean. Does the error change?
    3. Raise the noise to 20 mg. How many degrees does one reading scatter?

    **Observe.** The acceleration of {num(_v["acc"], 2)} m/s² shifts the reading by {num(_live["err"], 2)}°.
    The 200 readings average {num(_live["mean"], 2)}° and scatter by {num(_live["spread"], 2)}° each.
    On the ball-bot, the lean of {num(_v["lean"], 1)}° holds {num(_live["steady"], 3)} m/s².
    In that steady state the accelerometer reports only {num(_live["steady_read"], 2)}°.
    A pendulum on a cart would lean {num(_live["cart"], 2)}° at your acceleration, and its accelerometer would report 0°.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_accel = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_accel])
    return (check_accel,)


@app.cell(hide_code=True)
def _(check_accel, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_accel.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. The gyroscope measures the rate, and its integral drifts

    Section 1 showed that the robot's own motion fools the accelerometer. Is there a sensor that motion does not fool?
    The gyro reports the turn rate $\omega$; the tilt follows by integration (T2), step by step at the loop rate.
    Motion does not fool it. But the integral also collects every error of the rate.
    A constant bias $b$ grows into the tilt error $b\,t$.
    White noise of density $N$ adds independent errors, and their variances add (T3). So it grows into a random walk:

    $$e(t) = b\,t + w(t),\qquad \sigma_w(t) = N\sqrt{t}.$$

    So the gyro is good for short times and bad for long times; the accelerometer is the opposite.
    Notebook 06 joins the two. Notebook 21 of the robotics folder integrates twice and gets a faster drift.
    Sources: ROB 311 Lecture 15, p. 25 (drift of integrated sensors) and Lecture 22, pp. 4 to 6 (gyro bias while still).
    """)
    return


@app.cell(hide_code=True)
def _(DATA, TangleLatex, UNCERTAINTY, mo):
    gyro_formula = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"e(t) &= \note{bias}{\tangle{b}}\,{}^\circ/\text{s} \cdot t + w(t) \\"
                r"\sigma_w &= \note{nd}{\tangle{nd}}\ {}^\circ/\text{s}/\sqrt{\text{Hz}} \cdot \sqrt{t},\quad t \le \note{time}{\tangle{t}}\ \text{s}"
                r"\end{aligned}"
            ),
            parameters={
                "b": {"value": 0.05, "min_value": -1.0, "max_value": 1.0, "step": 0.01, "digits": 2, "color": UNCERTAINTY},
                "nd": {"value": 0.005, "min_value": 0.001, "max_value": 0.1, "step": 0.001, "digits": 3, "color": UNCERTAINTY},
                "t": {"value": 30.0, "min_value": 1.0, "max_value": 60.0, "step": 1.0, "digits": 0, "color": DATA},
            },
            notes={
                "bias": "rate bias",
                "nd": "noise density",
                "time": "length of the run",
            },
            theme="light",
        )
    )
    return (gyro_formula,)


@app.cell(hide_code=True)
def _(ObservablePlot, gyro_formula, mo):
    _v = gyro_formula.values
    _imu = imu_example()
    _t, _err = gyro_runs(_v["b"], _v["nd"], _imu["rate"], _v["t"], 20, seed=4)
    _every = max(1, len(_t) // 300)
    _rows = [{"t": float(_t[k]), "e": float(_err[r, k]), "run": r} for r in range(_err.shape[0]) for k in range(0, len(_t), _every)]
    _band = [{"t": float(s), "lo": _v["b"] * s - 2.0 * _v["nd"] * math.sqrt(s), "hi": _v["b"] * s + 2.0 * _v["nd"] * math.sqrt(s)}
             for s in _t[::_every]]
    gyro_live = {"drift": _v["b"] * _v["t"], "walk": _v["nd"] * math.sqrt(_v["t"]),
                 "spread": float(_err[:, -1].std()), "mean": float(_err[:, -1].mean()),
                 "cross": (_v["nd"] / _v["b"]) ** 2 if _v["b"] != 0 else math.inf}
    _plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 56, marginRight: 16,
            x: { label: "time (s)", grid: true },
            y: { label: "tilt error of the gyro (deg)", grid: true },
            marks: [
                Plot.areaY(band, { x: "t", y1: "lo", y2: "hi", fill: "#b45b1b", fillOpacity: 0.15 }),
                Plot.line(rows, { x: "t", y: "e", z: "run", stroke: "#b45b1b", strokeOpacity: 0.6, strokeWidth: 1 }),
                Plot.ruleY([0], { stroke: "#444444" }),
            ],
        })
        """,
        variables={"rows": _rows, "band": _band},
        width=600,
        height=280,
    )
    mo.vstack(
        [
            gyro_formula,
            _plot,
            mo.md(
                r"""
                Twenty seeded gyro runs at 200 Hz. The band is $b\,t \pm 2N\sqrt{t}$.
                The runs share the bias and differ only in their noise.
                """
            ),
        ],
        gap=0.6,
    )
    return (gyro_live,)


@app.cell(hide_code=True)
def _(gyro_formula, gyro_live, mo):
    _live, _v = gyro_live, gyro_formula.values
    _cross = ("never, because the bias is zero" if not math.isfinite(_live["cross"])
              else f"after {num(_live['cross'], 3)} s")
    mo.md(rf"""
    **Analogy.** A clock that runs 1 s fast per hour drifts steadily. A clock that ticks at random drifts too, but slower and in either direction.

    **Do.** Predict first, then drag to check:

    1. Set the bias to zero. How far apart are the runs after 60 s?
    2. Use the uncalibrated offset limit of the example sensor, 20°/s. (The slider stops at 1°/s: scale up in your head.)
    3. Find the bias at which the bias part and the noise part are equal after 30 s.

    **Observe.** After {num(_v["t"], 0)} s, the bias adds {num(_live["drift"], 3)}° and the noise adds {num(_live["walk"], 3)}° (one standard deviation).
    The 20 runs end at a mean of {num(_live["mean"], 3)}° with a spread of {num(_live["spread"], 3)}°.
    The bias part overtakes the noise part {_cross}. After that time, the bias decides the drift.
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
    ## 3. Calibration: point each axis up, then down

    Both sensors carry a bias, and section 2 showed how it builds up. Can we measure it before a run?
    A biased accelerometer tips the tilt by $\arctan(b_a/g)$: 20 mg is already 1.1°.
    ROB 311 calibrates the IMU and saves the result (Lecture 22, pp. 4 to 6).
    It reads the gyro at rest and the accelerometer in six orientations.
    Here the gyro bias is the mean of the gyro while the robot stands still.
    For the accelerometer, each axis points up and then down; the two means give bias and scale:

    $$\hat b = \frac{m_+ + m_-}{2},\qquad \hat k = \frac{m_+ - m_-}{2},\qquad \sigma_{\hat b} = \frac{\sigma}{\sqrt{2n}}.$$

    Each position averages $n$ samples, so the noise variances add and shrink with the mean (T3, T4).
    The converter also rounds each reading to one step.
    Noise larger than one step smooths the rounding out; without noise, the rounding sets a floor of half a step.
    The experiment runs 300 seeded calibrations of one axis.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, TangleLatex, UNCERTAINTY, mo):
    calib_formula = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\sigma_{\hat b} &= \note{noise}{\tangle{noise}}\ \text{mg}\,/\sqrt{2 \cdot \note{samples}{\tangle{n}}} \\"
                r"\text{step} &= 1/\note{lsb}{\tangle{lsb}}\ \text{g},\quad b_a = \note{bias}{\tangle{b}}\ \text{mg}"
                r"\end{aligned}"
            ),
            parameters={
                "noise": {"value": 4.0, "min_value": 0.0, "max_value": 20.0, "step": 0.5, "digits": 1, "color": UNCERTAINTY},
                "n": {"value": 400.0, "min_value": 1.0, "max_value": 2000.0, "step": 1.0, "digits": 0, "color": DATA},
                "lsb": {"value": 16384.0, "min_value": 64.0, "max_value": 16384.0, "step": 64.0, "digits": 0, "color": DATA},
                "b": {"value": 30.0, "min_value": -80.0, "max_value": 80.0, "step": 1.0, "digits": 0, "color": UNCERTAINTY},
            },
            notes={
                "noise": "noise per sample",
                "samples": "samples per position",
                "lsb": "counts per g",
                "bias": "true bias",
            },
            theme="light",
        )
    )
    return (calib_formula,)


@app.cell(hide_code=True)
def _(ObservablePlot, calib_formula, mo):
    _v = calib_formula.values
    _rng = np.random.default_rng(6)
    _n = int(_v["n"])
    _est = np.array([calibrate_axis(_v["b"] * 1e-3, 1.0, _v["noise"] * 1e-3, _v["lsb"], _n, _rng)[0] for _ in range(300)])
    _res = (_est - _v["b"] * 1e-3) * 1e3
    _tilt = np.degrees(np.arctan(np.abs(_res) * 1e-3))
    calib_live = {
        "spread": float(_res.std()),
        "formula": calibration_spread(_v["noise"], _n),
        "step": 1e3 / _v["lsb"],
        "tilt95": float(np.quantile(_tilt, 0.95)),
        "raw_tilt": math.degrees(math.atan(_v["b"] * 1e-3)),
        "acc": ballbot_acc_per_lean(math.radians(float(np.quantile(_tilt, 0.95)))),
    }
    _plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 50, marginRight: 16,
            x: { label: "bias left after calibration (mg)", grid: true },
            y: { label: "calibrations", grid: true },
            marks: [
                Plot.rectY(rows, Plot.binX({ y: "count" }, { x: "r", fill: "#b45b1b", fillOpacity: 0.8, thresholds: 30 })),
                Plot.ruleX([0], { stroke: "#222222" }),
            ],
        })
        """,
        variables={"rows": [{"r": float(r)} for r in _res]},
        width=600,
        height=260,
    )
    mo.vstack(
        [
            calib_formula,
            _plot,
            mo.md(
                r"""
                The bias that remains after each of 300 seeded calibrations of one axis. The black line is a perfect calibration.
                """
            ),
        ],
        gap=0.6,
    )
    return (calib_live,)


@app.cell(hide_code=True)
def _(calib_formula, calib_live, mo):
    _live, _v = calib_live, calib_formula.values
    mo.md(rf"""
    **Analogy.** To find the zero of a bathroom scale, weigh a bag once, then weigh it again hanging below the scale.

    **Do.** Predict first, then drag to check:

    1. Use 4 times as many samples. Does the remaining bias halve?
    2. Set the noise to zero and use 64 counts per g. Can more samples help now?
    3. Raise the noise to 1 mg with 64 counts per g. Why does the noise now help?

    **Observe.** Without calibration, the bias of {num(_v["b"], 0)} mg tips the tilt by {num(_live["raw_tilt"], 2)}°.
    After calibration, the bias left over scatters by {num(_live["spread"], 4)} mg; the formula without rounding gives {num(_live["formula"], 4)} mg.
    One converter step is {num(_live["step"], 4)} mg.
    In 95 % of the calibrations, the tilt error stays below {num(_live["tilt95"], 4)}°.
    On the ball-bot, that lean would hold {num(1e3 * _live["acc"], 2)} mm/s² of acceleration.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_calib = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_calib])
    return (check_calib,)


@app.cell(hide_code=True)
def _(check_calib, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_calib.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: the tilt error under acceleration": mo.md(r"""
            Why start in the world frame? There the specific force is simple (T1): the case needs $(a, g)$ per unit mass.
            In the world frame with $z$ up, the accelerometer at rest reads $f = (0, g)$, and under a forward acceleration $f = (a, g)$.
            A body that leans forward by $\theta$ has the axes $x_b = (\cos\theta, -\sin\theta)$ and $z_b = (\sin\theta, \cos\theta)$.
            So $f_x = a\cos\theta - g\sin\theta$ and $f_z = a\sin\theta + g\cos\theta$.
            Write $(g, a) = \rho(\cos\delta, \sin\delta)$ with $\delta = \arctan(a/g)$. Then $-f_x = \rho\sin(\theta - \delta)$ and $f_z = \rho\cos(\theta - \delta)$.
            Hence $\operatorname{atan2}(-f_x, f_z) = \theta - \arctan(a/g)$.
            The tests `test_tilt_error_matches_a_rotation_matrix` and `test_cart_pendulum_in_steady_acceleration_reads_upright` check this.
            """),
            "Derivation: drift of an integrated rate": mo.md(r"""
            Why a sum? The tilt is the integral of the rate (T2), and the loop adds one sample per step.
            The sampled gyro gives $\omega_k + b + n_k$ with independent $n_k$ of variance $N^2 f_s$ (the density times the bandwidth $f_s$).
            The tilt error after $K$ steps of $\Delta t = 1/f_s$ is $bK\Delta t + \Delta t\sum_k n_k$.
            Why does the noise grow only with $\sqrt t$? The $n_k$ are independent, so their variances add (T3, T4).
            Its variance is $K\Delta t^2 N^2 f_s = N^2\,K\Delta t = N^2 t$. So the noise part grows with $\sqrt t$, the bias part with $t$.
            The two parts are equal at $t = (N/b)^2$.
            The test `test_gyro_drift_has_mean_bt_and_spread_n_sqrt_t` checks this with 4,000 seeded runs.
            """),
            "Derivation: the two-position calibration": mo.md(r"""
            Why two positions? Gravity flips its sign between them, and the bias does not.
            A reading is $m = k f + b + \text{noise}$. Pointing up, $f = +1$ g; pointing down, $f = -1$ g.
            So $m_+ = k + b$ and $m_- = -k + b$ for the means, which gives $b$ and $k$ as in section 3.
            Each mean of $n$ samples has the variance $\sigma^2/n$; half their sum has $\sigma^2/(2n)$.
            Rounding adds an error that noise turns into a random part. Without noise, all readings round alike and the mean cannot beat the step.
            The tests `test_calibration_recovers_bias_and_scale` and `test_rounding_sets_a_floor_without_noise` check these steps.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _n = teach_back_numbers()
    mo.vstack(
        [
            mo.md(r"""
            ## 4. Teach back

            **Teach back.** A team skips the accelerometer calibration. Their x axis has a bias of 20 mg.
            The robot balances, but it keeps rolling away in one direction. Explain why. Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(rf"""
            The bias tips the measured tilt by {num(_n["tilt"], 2)}°. The controller drives the measured tilt to zero.
            So it holds the body at a true lean of {num(_n["tilt"], 2)}° the other way.
            On the ball-bot of notebook 03, a constant lean holds a constant acceleration: here {num(_n["acc"], 3)} m/s².
            After 5 s the robot moves at {num(_n["speed_5s"], 2)} m/s and has rolled {num(_n["dist_5s"], 2)} m.
            A balance loop alone cannot see this. It needs calibration, or an outer loop on the ball speed (notebook 08).
            """)}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread sections 1 and 3.
            Then read section 3 of [`03_planar_dynamics.py`](03_planar_dynamics.py) on the lean for a steady acceleration.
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
