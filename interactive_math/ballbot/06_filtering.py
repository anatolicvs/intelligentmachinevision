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
def moving_average(x, n):
    """Causal moving average of the last n samples. The first n - 1 outputs average fewer samples."""
    x = np.asarray(x, dtype=float)
    c = np.cumsum(np.concatenate([[0.0], x]))
    k = np.arange(1, len(x) + 1)
    lo = np.maximum(k - n, 0)
    return (c[k] - c[lo]) / (k - lo)


@app.function
def ma_response(f, n, fs):
    """Complex frequency response of the n-sample moving average at the frequencies f (Hz)."""
    w = 2.0 * math.pi * np.asarray(f, dtype=float) / fs
    k = np.arange(n)
    return np.exp(-1j * np.outer(w, k)).sum(axis=1) / n


@app.function
def lowpass_gain(tau, dt):
    """Gain a of the first-order low-pass y_k = y_{k-1} + a (x_k - y_{k-1}) with the time constant tau: a = dt / (tau + dt)."""
    return dt / (tau + dt)


@app.function
def lowpass(x, a, y0=None):
    """First-order low-pass (exponential smoothing) of the sequence x with the gain a."""
    x = np.asarray(x, dtype=float)
    y = np.empty_like(x)
    prev = x[0] if y0 is None else y0
    for k, v in enumerate(x):
        prev = prev + a * (v - prev)
        y[k] = prev
    return y


@app.function
def lp_response(f, a, fs):
    """Complex frequency response of the first-order low-pass: a / (1 - (1 - a) e^{-j w})."""
    w = 2.0 * math.pi * np.asarray(f, dtype=float) / fs
    return a / (1.0 - (1.0 - a) * np.exp(-1j * w))


@app.function
def butter2(fc, fs):
    """Second-order Butterworth low-pass by the bilinear transform with a prewarped cutoff: (b0, b1, b2), (a1, a2)."""
    k = math.tan(math.pi * fc / fs)
    norm = 1.0 / (1.0 + math.sqrt(2.0) * k + k * k)
    b0 = k * k * norm
    return (b0, 2.0 * b0, b0), (2.0 * (k * k - 1.0) * norm, (1.0 - math.sqrt(2.0) * k + k * k) * norm)


@app.function
def biquad(x, b, a):
    """Run the filter y_k = b0 x_k + b1 x_{k-1} + b2 x_{k-2} - a1 y_{k-1} - a2 y_{k-2} from rest."""
    y = np.zeros(len(x))
    x1 = x2 = y1 = y2 = 0.0
    for k, v in enumerate(np.asarray(x, dtype=float)):
        out = b[0] * v + b[1] * x1 + b[2] * x2 - a[0] * y1 - a[1] * y2
        x2, x1, y2, y1 = x1, v, y1, out
        y[k] = out
    return y


@app.function
def butter2_response(f, fc, fs):
    """Complex frequency response of butter2 at the frequencies f (Hz)."""
    b, a = butter2(fc, fs)
    z = np.exp(-1j * 2.0 * math.pi * np.asarray(f, dtype=float) / fs)
    return (b[0] + b[1] * z + b[2] * z * z) / (1.0 + a[0] * z + a[1] * z * z)


@app.function
def delay_of(response, f, fs):
    """Delay (s) of a filter at the frequencies f: the phase lag divided by 2 pi f. At f -> 0 this is the group delay."""
    h = np.asarray(response)
    return -np.unwrap(np.angle(h)) / (2.0 * math.pi * np.asarray(f, dtype=float))


@app.function
def noise_gain(impulse):
    """Factor by which a filter scales white noise: the root of the sum of its squared impulse response."""
    return float(np.sqrt(np.sum(np.asarray(impulse, dtype=float) ** 2)))


@app.function
def complementary(gyro, acc_tilt, taus, dt):
    """Complementary filter for several time constants at once (deg).

    theta_k = c (theta_{k-1} + gyro_k dt) + (1 - c) acc_k with c = tau / (tau + dt).
    The start value is the first accelerometer reading. Returns an array of shape (len(taus), samples).
    """
    taus = np.atleast_1d(np.asarray(taus, dtype=float))
    c = taus / (taus + dt)
    out = np.empty((len(taus), len(gyro)))
    th = np.full(len(taus), float(acc_tilt[0]))
    for k in range(len(gyro)):
        th = c * (th + gyro[k] * dt) + (1.0 - c) * acc_tilt[k]
        out[:, k] = th
    return out


@app.function
def tilt_scenario(bias, acc_noise_deg, seed, t_end=20.0, fs=200.0, gyro_nd=0.005):
    """Seeded sensor readings of a ball-bot body that sways (deg and deg/s).

    True tilt: 1.5 sin(2 pi 0.8 t) + 0.8 sin(2 pi 2.3 t + 1). The gyro adds the bias and white noise of density gyro_nd.
    The accelerometer adds its noise and the error -atan(a/g) of notebook 05. As a simple model, the ball accelerates
    as if each lean were held: a = k_lean * tilt with k_lean = 5.67 m/s^2 per rad (notebook 03, section 3).
    """
    rng = np.random.default_rng(seed)
    dt = 1.0 / fs
    t = dt * np.arange(int(round(t_end * fs)))
    w1, w2 = 2.0 * math.pi * 0.8, 2.0 * math.pi * 2.3
    true = 1.5 * np.sin(w1 * t) + 0.8 * np.sin(w2 * t + 1.0)
    rate = 1.5 * w1 * np.cos(w1 * t) + 0.8 * w2 * np.cos(w2 * t + 1.0)
    gyro = rate + bias + gyro_nd * math.sqrt(fs) * rng.standard_normal(len(t))
    acc = true - np.degrees(np.arctan(5.67 * np.radians(true) / 9.81)) + acc_noise_deg * rng.standard_normal(len(t))
    return {"t": t, "true": true, "gyro": gyro, "acc": acc, "dt": dt}


@app.function
def teach_back_numbers():
    """Numbers of the teach-back question: the 3 Hz second-order Butterworth of ROB 311 Lecture 23 at 200 Hz."""
    fs, fc = 200.0, 3.0
    f = np.array([0.01])
    lam = 7.36  # unstable pole of the course ball-bot (1/s), notebook 03
    return {
        "delay_b": float(delay_of(butter2_response(f, fc, fs), f, fs)[0]),
        "delay_lp": 1.0 / (2.0 * math.pi * fc),
        "double": math.log(2.0) / lam,
    }


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("What does an n-sample moving average do to white noise and to the timing of a signal?",
         "It divides the noise standard deviation by sqrt(n) and delays the signal by (n - 1)/2 samples."),
        ("Write the first-order low-pass and the gain for a time constant tau.",
         "$y_{k}$ = $y_{k-1}$ + a ($x_{k}$ - $y_{k-1}$) with a = dt / (tau + dt). Its cutoff is $f_{c}$ = 1 / (2 pi tau)."),
        ("By how much does a first-order low-pass reduce white noise?",
         "Its output variance is a / (2 - a) of the input variance."),
        ("A moving average and a low-pass give the same noise. Which has less delay at low frequency?",
         "Neither: both delay by (1 - a)/a samples. They differ at high frequency, where the moving average has zeros."),
        ("How large is the low-frequency delay of a second-order Butterworth filter?",
         "About sqrt(2) / (2 pi $f_{c}$): at 3 Hz that is 75 ms."),
        ("What does a complementary filter do with a gyro and an accelerometer?",
         "It high-passes the integrated gyro and low-passes the accelerometer tilt with the same tau, so the two parts sum to one."),
        ("What error does a gyro bias b leave in a complementary filter?",
         "A constant error b tau, instead of the growing error b t of the bare integral."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Independent variances add",
         "The variance of a sum of two independent random variables is the sum of their variances."),
        ("T2", "Variance scales with c squared",
         r"Every random variable $X$ and number $c$ give $\operatorname{Var}(cX) = c^2 \operatorname{Var}(X)$."),
        ("T3", "Delay is phase lag over 2πf",
         r"The delay of a filter at the frequency $f$ is its phase lag divided by $2\pi f$."),
        ("T4", "Linear: sums in, sums out",
         "Every linear filter answers the sum of two inputs with the sum of its two answers."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("M", "Moving average: noise over root n", ["T1", "T2", "T3"]),
        ("L", "Same noise costs same delay", ["M", "T3"]),
        ("C", "Complementary filter joins both sensors", ["L", "T4"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "Over a run of a minute, which IMU sensor gives the better tilt?",
         "The accelerometer", ["The gyro", "Both are equally good"],
         "The gyro integral drifts with the bias times the time. The accelerometer has no drift, only noise and the error of motion. "
         "The answer gyro holds for short times only. "
         "If this was new, read [IMU tilt](05_imu_tilt.py), section 2."),
        ("footing", "x and w are independent, with variances 4 and 1. What is the variance of x + w?",
         "5", ["3", "4", "2.5"],
         "Variances of independent terms add: 4 + 1 = 5. Standard deviations do not add, so 2 + 1 = 3 is the trap. "
         "If this was new, read [Gaussians](../foundations/05_gaussians.py), section 3."),
        ("footing", "A filter blends a prediction with a reading. Its gain K is close to 0. What does the update follow?",
         "The prediction", ["The reading", "Their plain mean"],
         r"The update moves the share $K$ of the way to the reading. With $K$ near 0 it stays at the prediction. "
         "The answer reading swaps the roles of K and 1 - K. "
         "If this was new, read [Kalman filter in 1D](../robotics/06_kalman_1d.py), section 1."),
        (1, "The moving-average window grows from 4 to 16 samples. What does the noise do?",
         "It halves", ["It falls to a quarter", "It stays the same"],
         r"The mean of $n$ independent samples has the spread $\sigma/\sqrt n$ (T1, T2). $\sqrt{16/4} = 2$. "
         r"The answer a quarter uses $1/n$ in place of $1/\sqrt n$."),
        (1, "A moving average of 9 samples runs at 200 Hz. How long does it delay a slow signal?",
         "20 ms", ["45 ms", "22.5 ms"],
         r"The weights centre on the age $(n-1)/2 = 4$ samples of 5 ms each, that is 20 ms. "
         "The answer 45 ms takes the whole window. The answer 22.5 ms takes n/2 instead of (n - 1)/2."),
        (2, "A moving average and a first-order low-pass leave the same noise. Which delays slow signals more?",
         "Both delay the same", ["The moving average delays more", "The low-pass delays more"],
         r"With $n = (2-a)/a$ both leave the same noise, and both delay slow signals by $(1-a)/a$ samples. "
         "The answer low-pass delays more assumes that its long tail must cost extra delay."),
        (2, "You halve the cutoff of a first-order low-pass. What does the delay of slow signals do?",
         "It doubles", ["It halves", "It stays the same"],
         r"The delay of slow signals is $(1-a)/a$ samples, that is $\tau = 1/(2\pi f_c)$ (T3). "
         "Half the cutoff doubles τ. The answer halves mixes up the cutoff with the speed of the filter."),
        (3, "The gyro has a bias b. Which tilt error does the complementary filter leave?",
         "A constant b τ", ["A growing b t", "No error at all"],
         r"Each step adds $c\,b\,\Delta t$ and the filter keeps the share $c$. The error settles at $b\tau$. "
         "The answer b t is the error of the bare gyro integral."),
        (3, "You shrink τ toward zero. Whose errors reach the filter output?",
         "The accelerometer errors", ["The gyro errors", "The errors of neither sensor"],
         r"For small $\tau$, $c$ goes to 0, and the output becomes the accelerometer tilt. "
         "Its noise and its error of motion pass. The answer gyro errors holds for a long τ."),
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
def sine_fit(y, f, fs):
    """Least-squares fit of y to A sin(w t) + B cos(w t). Returns A + jB.

    A sine input through a filter of gain g and lag p gives g sin(w t - p) = g cos(p) sin(w t) - g sin(p) cos(w t),
    so A + jB = g e^{-jp}: the complex response itself.
    """
    t = np.arange(len(y)) / fs
    w = 2.0 * math.pi * f
    m = np.column_stack([np.sin(w * t), np.cos(w * t)])
    a, b = np.linalg.lstsq(m, y, rcond=None)[0]
    return complex(a, b)


@app.function
def test_moving_average_response_matches_a_sine_run():
    # Independent route: filter a long sine and fit gain and phase in the steady state (after n samples).
    # For a sine input, A sin + B cos with A + jB = g e^{-jp} equals the complex response at f.
    fs = 200.0
    for n, f in [(4, 3.0), (10, 7.5), (25, 1.2)]:
        t = np.arange(4000) / fs
        y = moving_average(np.sin(2 * math.pi * f * t), n)[n:]
        fit = sine_fit(y, f, fs) * np.exp(-1j * 2 * math.pi * f * n / fs)  # the slice starts n samples late
        assert abs(fit - complex(ma_response([f], n, fs)[0])) < 1e-9
        d = float(delay_of(ma_response([0.01], n, fs), [0.01], fs)[0])
        assert abs(d * fs - (n - 1) / 2) < 1e-6


@app.function
def test_lowpass_noise_and_response():
    # Independent routes: 200,000 seeded noise samples for the variance a/(2-a) (relative spread of the
    # sample variance near 1 % after the correlation; tolerance 5 %), and a fitted sine for the response.
    rng = np.random.default_rng(31)  # fixed seed: deterministic
    fs = 200.0
    for a in (0.05, 0.3):
        y = lowpass(rng.standard_normal(200_000), a, y0=0.0)[1000:]
        assert abs(float(y.var()) / (a / (2 - a)) - 1.0) < 0.05
        t = np.arange(6000) / fs
        f = 4.0
        y = lowpass(np.sin(2 * math.pi * f * t), a, y0=0.0)[2000:]
        fit = sine_fit(y, f, fs) * np.exp(-1j * 2 * math.pi * f * 2000 / fs)  # the slice starts 2000 samples late
        assert abs(fit - complex(lp_response([f], a, fs)[0])) < 1e-8


@app.function
def test_equal_noise_filters_have_equal_low_frequency_delay():
    # Independent route: the centroid sum_k k h_k of each impulse response is the delay at zero frequency.
    # With n = (2 - a)/a, the moving average and the low-pass have the same noise gain and the same centroid.
    for n in (3, 9, 41):
        a = 2.0 / (n + 1.0)
        imp_lp = lowpass(np.r_[1.0, np.zeros(20_000)], a, y0=0.0)
        imp_ma = moving_average(np.r_[1.0, np.zeros(n + 5)], n)
        imp_ma[:n] = 1.0 / n  # the causal start divides by fewer samples; the impulse response proper is 1/n
        assert abs(noise_gain(imp_lp) - noise_gain(imp_ma)) < 1e-9
        k_lp = float(np.arange(len(imp_lp)) @ imp_lp)
        k_ma = float(np.arange(len(imp_ma)) @ imp_ma)
        assert abs(k_lp - k_ma) < 1e-9 and abs(k_lp - (1 - a) / a) < 1e-9


@app.function
def test_butterworth_gain_and_delay():
    # Independent routes: the prewarped bilinear transform puts -3 dB exactly at f_c; the impulse response
    # (run through biquad) sums to the DC gain 1, and its centroid is the delay at zero frequency.
    fs = 200.0
    for fc in (1.0, 3.0, 20.0):
        assert abs(abs(complex(butter2_response([fc], fc, fs)[0])) - 1.0 / math.sqrt(2.0)) < 1e-12
        imp = biquad(np.r_[1.0, np.zeros(40_000)], *butter2(fc, fs))
        assert abs(float(imp.sum()) - 1.0) < 1e-9
        centroid = float(np.arange(len(imp)) @ imp) / fs
        assert abs(centroid - float(delay_of(butter2_response([1e-4], fc, fs), [1e-4], fs)[0])) < 1e-6
        if fc <= 0.02 * fs:  # the analog value sqrt(2)/(2 pi f_c) holds while f_c << f_s (warping is 3 % at f_c = f_s/10)
            assert abs(centroid / (math.sqrt(2.0) / (2 * math.pi * fc)) - 1.0) < 0.02


@app.function
def test_complementary_filter_is_exact_with_perfect_sensors():
    # Independent route: with gyro = exact backward difference of the tilt and acc = the tilt,
    # each step gives c (theta_{k-1} + theta_k - theta_{k-1}) + (1 - c) theta_k = theta_k, for any tau.
    rng = np.random.default_rng(32)  # fixed seed: deterministic
    dt = 0.005
    theta = np.cumsum(rng.standard_normal(3000)) * 0.1
    gyro = np.r_[0.0, np.diff(theta)] / dt
    out = complementary(gyro, theta, [0.01, 0.5, 20.0], dt)
    assert np.allclose(out, theta[None, :], atol=1e-9)


@app.function
def test_complementary_filter_bias_and_noise():
    # Independent routes: a constant gyro bias on a still body settles at b * tau (c dt / (1 - c) = tau exactly);
    # accelerometer noise alone leaves the variance (1 - c)/(1 + c) (seeded, 100,000 samples, tolerance 5 %).
    dt = 0.005
    for tau in (0.2, 1.0):
        out = complementary(np.full(int(40 * tau / dt), 0.7), np.zeros(int(40 * tau / dt)), [tau], dt)[0]
        assert abs(out[-1] - 0.7 * tau) < 1e-9
    rng = np.random.default_rng(33)  # fixed seed: deterministic
    tau = 0.3
    c = tau / (tau + dt)
    out = complementary(np.zeros(100_000), rng.standard_normal(100_000), [tau], dt)[0][2000:]
    assert abs(float(out.var()) / ((1 - c) / (1 + c)) - 1.0) < 0.05


@app.function
def test_quiz_answers():
    # Footing: the variance of a sum of independent terms (4 + 1 = 5) from 400,000 seeded draws. The sample variance
    # has a relative standard error of about sqrt(2 / 400,000) = 0.22 %; a 2 % tolerance fails with p < 1e-12.
    rng = np.random.default_rng(41)
    total = rng.normal(0.0, 2.0, 400_000) + rng.normal(0.0, 1.0, 400_000)
    assert abs(float(np.var(total)) / 5.0 - 1.0) < 0.02
    # Footing: a gyro bias drifts without bound, the accelerometer tilt does not (tilt_scenario of a still body is close).
    sc = tilt_scenario(0.5, 0.25, seed=12)
    gyro_only = sc["acc"][0] + np.cumsum(sc["gyro"]) * sc["dt"]
    assert abs(float(gyro_only[-1] - sc["true"][-1])) > 5.0 * abs(float(np.mean(sc["acc"] - sc["true"])))
    # Footing: a gain of 0 keeps the prediction (lowpass with a = 0 never moves from its start).
    assert np.allclose(lowpass(np.ones(10), 0.0, y0=3.0), 3.0)
    # Section 1: 16 samples halve the noise of 4 samples. 200,000 seeded samples; the sample standard deviations of the
    # averaged noise have a relative spread near 0.6 %, so a 5 % tolerance fails a correct claim with p < 1e-12.
    noise = rng.standard_normal(200_000)
    ratio = float(np.std(moving_average(noise, 16)[100:]) / np.std(moving_average(noise, 4)[100:]))
    assert abs(ratio - 0.5) < 0.025
    # Section 1: 9 samples at 200 Hz delay slow signals by 4 samples = 20 ms.
    assert abs(float(delay_of(ma_response([0.01], 9, 200.0), [0.01], 200.0)[0]) - 0.020) < 1e-6
    # Section 2: n = 9 and a = 0.2 leave the same noise and the same delay; half the cutoff doubles the delay.
    a = 2.0 / (9 + 1.0)
    assert abs(math.sqrt(a / (2 - a)) - 1.0 / 3.0) < 1e-12 and abs((1 - a) / a - (9 - 1) / 2) < 1e-12
    fs = 200.0
    d5, d25 = ((1 - lowpass_gain(1 / (2 * math.pi * fc), 1 / fs)) / lowpass_gain(1 / (2 * math.pi * fc), 1 / fs) / fs
               for fc in (5.0, 2.5))
    assert abs(d25 / d5 - 2.0) < 1e-9
    # Section 3: a bias b settles at b tau; a very short tau passes the accelerometer tilt through.
    tau, dt = 0.4, 0.005
    out = complementary(np.full(int(40 * tau / dt), 0.7), np.zeros(int(40 * tau / dt)), [tau], dt)[0]
    assert abs(out[-1] - 0.7 * tau) < 1e-9
    short = complementary(sc["gyro"], sc["acc"], [1e-6], sc["dt"])[0]
    assert np.allclose(short, sc["acc"], atol=1e-2)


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
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    return DATA, MODEL, ObservablePlot, TangleLatex, UNCERTAINTY, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Filtering: moving average, low-pass and the complementary filter

    Every sensor of the ball-bot is noisy: the encoders round, the accelerometer shakes, the gyro drifts.
    A filter that averages past samples removes part of the noise, but it delays the signal.
    A balancing robot pays for every millisecond of delay. This notebook measures the trade for three filters.
    Then it joins the gyro and the accelerometer into one tilt estimate.

    | Where this idea lives in the repository | File |
    |---|---|
    | The optimal way to weigh a model and a sensor: the Kalman gain | [`../robotics/06_kalman_1d.py`](../robotics/06_kalman_1d.py) |
    | A Kalman filter in closed-loop code | [`fundamentals/closed_loop/kalman.py`](../../fundamentals/closed_loop/kalman.py) |
    | The sensor errors that the filters fight: notebook 05 | [`05_imu_tilt.py`](05_imu_tilt.py) |
    | The encoder window as a filter: notebook 04, section 3 | [`04_omniwheel_kinematics.py`](04_omniwheel_kinematics.py) |

    ROB 311 teaches filtering in Lecture 23 and Lab 13: the Fourier view, the moving average and the Butterworth filter.
    The course only names the complementary filter (Lecture 15, p. 26). Its robot takes the tilt from the motion processor inside the IMU.
    We follow Mahony, Hamel and Pflimlin, IEEE Transactions on Automatic Control, 2008.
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
    ## 1. The moving average: less noise, more delay

    Each sample carries its own noise, but a slow signal hardly changes from one sample to the next.
    So why not average a few samples?
    The moving average replaces each sample by the mean of the last $n$ samples.
    Independent noise adds up slower than the signal (T1, T2), so its standard deviation falls by $\sqrt n$.
    But the mean describes the middle of the window, so the output lags by $(n-1)/2$ samples (T3):

    $$y_k = \frac1n\sum_{i=0}^{n-1}x_{k-i},\qquad \sigma_y = \frac{\sigma_x}{\sqrt n},\qquad \text{delay} = \frac{n-1}{2}\,\Delta t.$$

    A fast signal also loses amplitude, because the window covers part of its period.
    Sources: ROB 311 Lecture 23, p. 27 (moving average with 2 to 5 samples) and Lab 13 (the lag of a moving average).
    The signal below is a sway of the tilt at 200 Hz with seeded noise.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, TangleLatex, UNCERTAINTY, mo):
    ma_formula = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\sigma_y &= \note{noise}{\tangle{s}}^\circ\,/\sqrt{\note{window}{\tangle{n}}} \\"
                r"x(t) &= 2^\circ \sin(2\pi \cdot \note{freq}{\tangle{f}}\ \text{Hz} \cdot t) + \text{noise}"
                r"\end{aligned}"
            ),
            parameters={
                "s": {"value": 0.25, "min_value": 0.0, "max_value": 2.0, "step": 0.05, "digits": 2, "color": UNCERTAINTY},
                "n": {"value": 5.0, "min_value": 1.0, "max_value": 60.0, "step": 1.0, "digits": 0, "color": MODEL},
                "f": {"value": 1.0, "min_value": 0.2, "max_value": 20.0, "step": 0.1, "digits": 1, "color": DATA},
            },
            notes={
                "noise": "noise per sample",
                "window": "samples in the window",
                "freq": "frequency of the sway",
            },
            theme="light",
        )
    )
    return (ma_formula,)


@app.cell(hide_code=True)
def _(ObservablePlot, ma_formula, mo):
    _v = ma_formula.values
    _fs, _n = 200.0, int(_v["n"])
    _t = np.arange(400) / _fs
    _clean = 2.0 * np.sin(2.0 * math.pi * _v["f"] * _t)
    _x = _clean + _v["s"] * np.random.default_rng(2).standard_normal(len(_t))
    _y = moving_average(_x, _n)
    _h = complex(ma_response([_v["f"]], _n, _fs)[0])
    ma_live = {"gain": abs(_h), "delay": 1e3 * (_n - 1) / (2 * _fs), "noise": _v["s"] / math.sqrt(_n),
               "sim": float(np.std(_y[_n:] - moving_average(_clean, _n)[_n:])),
               "null": _fs / _n}
    _every = 2
    _rows = [{"t": float(t), "v": float(x), "what": "raw"} for t, x in zip(_t[::_every], _x[::_every])]
    _rows += [{"t": float(t), "v": float(x), "what": "moving average"} for t, x in zip(_t[::_every], _y[::_every])]
    _rows += [{"t": float(t), "v": float(x), "what": "true sway"} for t, x in zip(_t[::_every], _clean[::_every])]
    _plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 50, marginRight: 16,
            x: { label: "time (s)", grid: true },
            y: { label: "tilt (deg)", grid: true },
            color: { domain: ["raw", "moving average", "true sway"], range: ["#c9c9c9", "#6f5cbd", "#222222"], legend: true },
            marks: [
                Plot.line(rows, { x: "t", y: "v", stroke: "what", strokeWidth: (d) => d.what === "raw" ? 1 : 2 }),
            ],
        })
        """,
        variables={"rows": _rows},
        width=600,
        height=280,
    )
    mo.vstack(
        [
            ma_formula,
            _plot,
            mo.md(
                r"""
                Two seconds of a tilt sway sampled at 200 Hz. Gray: the noisy samples. Purple: the moving average. Black: the true sway.
                """
            ),
        ],
        gap=0.6,
    )
    return (ma_live,)


@app.cell(hide_code=True)
def _(ma_formula, ma_live, mo):
    _live, _v = ma_live, ma_formula.values
    mo.md(rf"""
    **Analogy.** A rumour that passes through many people loses its odd details. It also arrives late.

    **Do.** Predict first, then drag to check:

    1. Make the window 4 times longer. Does the noise halve? How much more delay do you get?
    2. Raise the sway frequency until the purple curve almost vanishes. Where is that frequency?
    3. Set the noise to zero. Does the filter still harm the signal?

    **Observe.** The window of {num(_v["n"], 0)} samples delays the sway by {num(_live["delay"], 1)} ms.
    It keeps {num(100 * _live["gain"], 1)} % of the amplitude at {num(_v["f"], 1)} Hz.
    The noise falls from {num(_v["s"], 2)}° to {num(_live["noise"], 3)}° by the formula; this run gives {num(_live["sim"], 3)}°.
    A sway at {num(_live["null"], 1)} Hz, or a multiple of it, fills the window with one full period and vanishes.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_average = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_average])
    return (check_average,)


@app.cell(hide_code=True)
def _(check_average, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_average.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Low-pass filters: the same noise costs the same delay

    Section 1 bought less noise with more delay. Can another filter buy the same noise with less delay?
    The first-order low-pass moves its output a small step toward each new sample:
    $y_k = y_{k-1} + a\,(x_k - y_{k-1})$ with $a = \Delta t/(\tau + \Delta t)$. Its cutoff is $f_c = 1/(2\pi\tau)$.
    It adds up past samples with the weights $a(1-a)^k$, so it reduces the noise variance to $a/(2-a)$ (T1, T2).
    A moving average with $n = (2-a)/a$ samples gives the same noise. At low frequency it also gives the same delay: $(1-a)/a$ samples.
    The second-order Butterworth filter falls faster above the cutoff, but it delays the slow signals by about $\sqrt2/(2\pi f_c)$.
    Sources: ROB 311 Lecture 23, p. 24 (cutoff and phase) and p. 26 (Butterworth design); the MATLAB example of Lecture 23 uses order 2 at 3 Hz.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, TangleLatex, mo):
    lp_formula = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"f_c &= \note{cut}{\tangle{fc}}\ \text{Hz},\quad f_s = \note{rate}{\tangle{fs}}\ \text{Hz} \\"
                r"a &= \Delta t/(\tau + \Delta t),\quad \tau = 1/(2\pi f_c) \\"
                r"f_{\text{mark}} &= \note{mark}{\tangle{fm}}\ \text{Hz}"
                r"\end{aligned}"
            ),
            parameters={
                "fc": {"value": 5.0, "min_value": 0.5, "max_value": 40.0, "step": 0.5, "digits": 1, "color": MODEL},
                "fs": {"value": 200.0, "min_value": 50.0, "max_value": 1000.0, "step": 10.0, "digits": 0, "color": DATA},
                "fm": {"value": 1.0, "min_value": 0.1, "max_value": 20.0, "step": 0.1, "digits": 1, "color": DATA},
            },
            notes={
                "cut": "cutoff frequency",
                "rate": "sample rate",
                "mark": "a frequency to inspect",
            },
            theme="light",
        )
    )
    return (lp_formula,)


@app.cell(hide_code=True)
def _(ObservablePlot, lp_formula, mo):
    _v = lp_formula.values
    _fs, _fc = _v["fs"], min(_v["fc"], 0.45 * _v["fs"])
    _a = lowpass_gain(1.0 / (2.0 * math.pi * _fc), 1.0 / _fs)
    _n = max(1, int(round((2.0 - _a) / _a)))
    _f = np.logspace(-1, math.log10(0.5 * _fs * 0.98), 120)
    _resp = {"low-pass": lp_response(_f, _a, _fs), f"moving average n={_n}": ma_response(_f, _n, _fs),
             "Butterworth 2": butter2_response(_f, _fc, _fs)}
    _imp = np.r_[1.0, np.zeros(int(10 * _fs / _fc))]  # ten cutoff periods: the response has decayed to rounding
    _fm = np.array([min(_v["fm"], 0.49 * _fs)])
    lp_live = {
        "a": _a, "n": _n,
        "noise": {"low-pass": math.sqrt(_a / (2 - _a)), "moving average": 1 / math.sqrt(_n),
                  "Butterworth 2": noise_gain(biquad(_imp, *butter2(_fc, _fs)))},
        "delay0": {"low-pass": 1e3 * (1 - _a) / _a / _fs, "moving average": 1e3 * (_n - 1) / 2 / _fs,
                   "Butterworth 2": 1e3 * float(delay_of(butter2_response([1e-3], _fc, _fs), [1e-3], _fs)[0])},
        "gain_m": {"low-pass": abs(complex(lp_response(_fm, _a, _fs)[0])), "moving average": abs(complex(ma_response(_fm, _n, _fs)[0])),
                   "Butterworth 2": abs(complex(butter2_response(_fm, _fc, _fs)[0]))},
    }
    _rows = []
    for _name, _h in _resp.items():
        _d = delay_of(_h, _f, _fs)
        for _fi, _hi, _di in zip(_f, _h, _d):
            _rows.append({"f": float(_fi), "g": max(float(abs(_hi)), 1e-4), "d": 1e3 * float(_di), "what": _name})
    _names = list(_resp)
    _gain = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 50, marginRight: 12,
            x: { type: "log", label: "frequency (Hz)", grid: true },
            y: { type: "log", label: "gain", domain: [1e-3, 1.5], grid: true },
            color: { domain: names, range: ["#246bce", "#6f5cbd", "#147a68"], legend: true },
            marks: [
                Plot.ruleX([mark], { stroke: "#444444", strokeDasharray: "4,3" }),
                Plot.line(rows, { x: "f", y: "g", stroke: "what", strokeWidth: 2 }),
            ],
        })
        """,
        variables={"rows": _rows, "names": _names, "mark": float(_fm[0])},
        width=330,
        height=290,
    )
    _delay = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 50, marginRight: 12,
            x: { type: "log", label: "frequency (Hz)", grid: true },
            y: { label: "delay (ms)", grid: true },
            color: { domain: names, range: ["#246bce", "#6f5cbd", "#147a68"] },
            marks: [
                Plot.ruleX([mark], { stroke: "#444444", strokeDasharray: "4,3" }),
                Plot.line(rows.filter((d) => d.g > 0.01), { x: "f", y: "d", stroke: "what", strokeWidth: 2 }),
            ],
        })
        """,
        variables={"rows": _rows, "names": _names, "mark": float(_fm[0])},
        width=330,
        height=290,
    )
    mo.vstack(
        [
            lp_formula,
            mo.hstack([_gain, _delay], justify="start", gap=1),
            mo.md(
                r"""
                Left: the gain of each filter against frequency. Right: its delay, the phase lag divided by $2\pi f$, where the gain is above 1 %.
                The moving average has as many samples as gives the noise of the low-pass. The dashed line marks the chosen frequency.
                """
            ),
        ],
        gap=0.6,
    )
    return (lp_live,)


@app.cell(hide_code=True)
def _(lp_formula, lp_live, mo):
    _live, _v = lp_live, lp_formula.values
    _no, _de, _ga = _live["noise"], _live["delay0"], _live["gain_m"]
    mo.md(rf"""
    **Analogy.** A heavy flywheel smooths the jerks of an engine. The heavier it is, the slower it follows the throttle.

    **Do.** Predict first, then drag to check:

    1. Halve the cutoff. What happens to the delay of each filter?
    2. Move the inspected frequency far above the cutoff. Which filter blocks it best?
    3. Raise the sample rate at a fixed cutoff. Does the delay in milliseconds change?

    **Observe.** The low-pass gain is $a = {num(_live["a"], 4)}$; the matching moving average has {_live["n"]} samples.
    Noise gain: low-pass {num(_no["low-pass"], 3)}, moving average {num(_no["moving average"], 3)}, Butterworth {num(_no["Butterworth 2"], 3)}.
    Delay of slow signals: {num(_de["low-pass"], 1)} ms, {num(_de["moving average"], 1)} ms and {num(_de["Butterworth 2"], 1)} ms.
    At {num(_v["fm"], 1)} Hz the three filters keep {num(100 * _ga["low-pass"], 1)} %, {num(100 * _ga["moving average"], 1)} % and {num(100 * _ga["Butterworth 2"], 1)} %.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_lowpass = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_lowpass])
    return (check_lowpass,)


@app.cell(hide_code=True)
def _(check_lowpass, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_lowpass.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. The complementary filter: gyro for fast, accelerometer for slow

    Sections 1 and 2 showed that each of these filters costs delay. Two sensors with opposite errors can do better.
    The gyro is good for short times; the accelerometer is good for long times (notebook 05).
    The complementary filter uses each where it is good. It integrates the gyro, and it pulls the result slowly toward the accelerometer:

    $$\hat\theta_k = c\,\big(\hat\theta_{k-1} + \omega_k\,\Delta t\big) + (1-c)\,\theta_{\text{acc},k},\qquad c = \frac{\tau}{\tau + \Delta t}.$$

    The gyro part passes a high-pass filter and the accelerometer part a low-pass with the same $\tau$. The two add up to one.
    The filter is linear and treats each part on its own (T4). So a perfect pair of sensors gives the true tilt, for any $\tau$.
    A gyro bias $b$ now leaves the constant error $b\,\tau$ instead of $b\,t$.
    A short $\tau$ lets the accelerometer's noise and its acceleration error through. A long $\tau$ lets the bias error grow.
    Source: Mahony, Hamel and Pflimlin 2008 (the linear complementary filter).
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, UNCERTAINTY, mo):
    comp_formula = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"c &= \tau/(\tau + \Delta t),\quad \tau = \note{tau}{\tangle{tau}}\ \text{s} \\"
                r"\omega_{\text{gyro}} &= \omega + \note{bias}{\tangle{b}}\ {}^\circ/\text{s} + \text{noise} \\"
                r"\theta_{\text{acc}} &= \theta - \arctan(a/g) + \note{acc}{\tangle{s}}^\circ \cdot \text{noise}"
                r"\end{aligned}"
            ),
            parameters={
                "tau": {"value": 0.5, "min_value": 0.02, "max_value": 10.0, "step": 0.02, "digits": 2, "color": MODEL},
                "b": {"value": 0.5, "min_value": -3.0, "max_value": 3.0, "step": 0.05, "digits": 2, "color": UNCERTAINTY},
                "s": {"value": 0.25, "min_value": 0.0, "max_value": 2.0, "step": 0.05, "digits": 2, "color": UNCERTAINTY},
            },
            notes={
                "tau": "time constant of the filter",
                "bias": "gyro bias",
                "acc": "accelerometer noise",
            },
            theme="light",
        )
    )
    return (comp_formula,)


@app.cell(hide_code=True)
def _(ObservablePlot, comp_formula, mo):
    _v = comp_formula.values
    _sc = tilt_scenario(_v["b"], _v["s"], seed=12)
    _taus = np.logspace(-2, 1, 25)
    _all = complementary(_sc["gyro"], _sc["acc"], np.r_[_v["tau"], _taus], _sc["dt"])
    _half = len(_sc["t"]) // 2
    _rms = np.sqrt(np.mean((_all[:, _half:] - _sc["true"][_half:]) ** 2, axis=1))
    _gyro_only = _sc["acc"][0] + np.cumsum(_sc["gyro"]) * _sc["dt"]
    comp_live = {
        "rms": float(_rms[0]),
        "acc_rms": float(np.sqrt(np.mean((_sc["acc"][_half:] - _sc["true"][_half:]) ** 2))),
        "gyro_end": float(_gyro_only[-1] - _sc["true"][-1]),
        "best_tau": float(_taus[int(np.argmin(_rms[1:]))]),
        "best_rms": float(np.min(_rms[1:])),
        "bias_part": _v["b"] * _v["tau"],
    }
    _k0, _k1 = len(_sc["t"]) - 600, len(_sc["t"])
    _rows = []
    for _name, _sig in [("true tilt", _sc["true"]), ("accelerometer", _sc["acc"]), ("complementary", _all[0])]:
        _rows += [{"t": float(_sc["t"][k]), "v": float(_sig[k]), "what": _name} for k in range(_k0, _k1, 2)]
    _time = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 46, marginRight: 12,
            x: { label: "time (s)", grid: true },
            y: { label: "tilt (deg)", grid: true },
            color: { domain: ["accelerometer", "complementary", "true tilt"], range: ["#d9b8a0", "#246bce", "#222222"], legend: true },
            marks: [Plot.line(rows, { x: "t", y: "v", stroke: "what", strokeWidth: (d) => d.what === "accelerometer" ? 1 : 2 })],
        })
        """,
        variables={"rows": _rows},
        width=360,
        height=290,
    )
    _sweep = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 46, marginRight: 12,
            x: { type: "log", label: "time constant τ (s)", grid: true },
            y: { label: "RMS tilt error (deg)", grid: true },
            marks: [
                Plot.line(rows, { x: "tau", y: "rms", stroke: "#246bce", strokeWidth: 2 }),
                Plot.dot(now, { x: "tau", y: "rms", r: 6, fill: "#246bce" }),
            ],
        })
        """,
        variables={"rows": [{"tau": float(a), "rms": float(r)} for a, r in zip(_taus, _rms[1:])],
                   "now": [{"tau": _v["tau"], "rms": comp_live["rms"]}]},
        width=300,
        height=290,
    )
    mo.vstack(
        [
            comp_formula,
            mo.hstack([_time, _sweep], justify="start", gap=1),
            mo.md(
                r"""
                A seeded 20 s run at 200 Hz. Left: the last 3 s of the true tilt, the accelerometer tilt and the filter output.
                Right: the RMS error over the last 10 s for 25 time constants, from the same sensor data. The dot is the chosen $\tau$.
                """
            ),
        ],
        gap=0.6,
    )
    return (comp_live,)


@app.cell(hide_code=True)
def _(comp_formula, comp_live, mo):
    _live, _v = comp_live, comp_formula.values
    mo.md(rf"""
    **Analogy.** A ship's navigator steers by the compass from minute to minute. Each noon, a sun sighting removes the slow error.

    **Do.** Predict first, then drag to check:

    1. Set the gyro bias to zero. Where does the best $\tau$ move?
    2. Raise the accelerometer noise. Where does it move now?
    3. Use the shortest $\tau$. Which error of notebook 05 appears in the output?

    **Observe.** With $\tau = {num(_v["tau"], 2)}$ s the RMS error is {num(_live["rms"], 3)}°.
    The accelerometer alone has {num(_live["acc_rms"], 3)}°. The bare gyro integral ends {num(_live["gyro_end"], 2)}° off after 20 s.
    The bias part of the error is $b\,\tau = {num(_live["bias_part"], 3)}$°.
    In this run the best time constant is {num(_live["best_tau"], 2)} s, with {num(_live["best_rms"], 3)}°.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_complementary = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_complementary])
    return (check_complementary,)


@app.cell(hide_code=True)
def _(check_complementary, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_complementary.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: noise and delay of the two simple filters": mo.md(r"""
            Why the variance first? The noise of a sum is the sum of the variances (T1), and a factor enters squared (T2).
            The moving average is a sum of $n$ independent samples divided by $n$: variance $\sigma^2 n/n^2 = \sigma^2/n$.
            Its weights are symmetric about the age $(n-1)/2$. So its phase is linear, and it delays every frequency by $(n-1)/2$ samples.
            The low-pass has the impulse response $h_k = a(1-a)^k$. So $\sum h_k^2 = a^2/(1-(1-a)^2) = a/(2-a)$.
            Its centroid $\sum k h_k = (1-a)/a$ is the delay at low frequency. Put $n = (2-a)/a$ into $1/n$ and $(n-1)/2$: both match.
            The tests `test_moving_average_response_matches_a_sine_run`, `test_lowpass_noise_and_response`
            and `test_equal_noise_filters_have_equal_low_frequency_delay` check these steps.
            """),
            "Derivation: the second-order Butterworth filter": mo.md(r"""
            Why a second order? Its gain falls faster above the cutoff than the gain of the low-pass of section 2.
            The analog filter $\omega_c^2/(s^2 + \sqrt2\,\omega_c s + \omega_c^2)$ has a flat gain and $-3$ dB at $\omega_c$.
            Its phase near zero is $-\sqrt2\,\omega/\omega_c$, so slow signals lag by $\sqrt2/\omega_c = \sqrt2/(2\pi f_c)$.
            The bilinear transform $s \to 2 f_s (1 - z^{-1})/(1 + z^{-1})$ maps it to a digital filter.
            Prewarping with $K = \tan(\pi f_c/f_s)$ keeps the $-3$ dB point exactly at $f_c$.
            The test `test_butterworth_gain_and_delay` checks the gain at $f_c$, the DC gain and the delay.
            """),
            "Derivation: why the complementary filter needs no tuning of the sum": mo.md(r"""
            Why test perfect sensors first? Any error that the filter makes on its own would show there.
            Write the update with the shift $z^{-1}$: $\hat\theta = c z^{-1}\hat\theta + c\,\omega\Delta t + (1-c)\theta_{\text{acc}}$.
            If $\omega\Delta t = (1 - z^{-1})\theta$ and $\theta_{\text{acc}} = \theta$, then $(1 - c z^{-1})\hat\theta = (1 - c z^{-1})\theta$.
            So the output equals the tilt. A constant bias adds $c\,b\,\Delta t$ per step and decays by $c$: the error settles at $c\,b\,\Delta t/(1-c) = b\tau$.
            White accelerometer noise passes the low-pass $(1-c)/(1 - c z^{-1})$, with the variance factor $(1-c)/(1+c)$.
            The tests `test_complementary_filter_is_exact_with_perfect_sensors` and `test_complementary_filter_bias_and_noise` check these steps.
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

            **Teach back.** A team takes the 3 Hz, second-order Butterworth filter of the Lecture 23 example.
            They put it on the tilt that feeds the balance loop.
            The robot starts to wobble. Explain why. Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(rf"""
            At 200 Hz this filter delays slow signals by {num(1e3 * _n["delay_b"], 0)} ms.
            A first-order low-pass at the same cutoff would delay them by {num(1e3 * _n["delay_lp"], 0)} ms.
            The course ball-bot doubles a small tilt every {num(1e3 * _n["double"], 0)} ms (notebook 03).
            So the controller reacts to a tilt that is almost one doubling time old. The delayed loop overshoots and wobbles.
            Filter the tilt lightly, or use the complementary filter: its gyro path has no delay for fast motion.
            """)}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread section 2 and the derivation of the Butterworth filter.
            Then compare with the effect of delay on a PD loop in notebook 07.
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
