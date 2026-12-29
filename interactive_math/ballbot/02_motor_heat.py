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
def datasheet_motor():
    """Numbers of the maxon EC-4pole 30 (200 W, 24 V, part 305013) that ROB 311 Lecture 6, p. 16 shows.

    These are datasheet values. ROB 311 uses this motor as its worked thermal example.
    """
    return {
        "r": 0.102,  # ohm, terminal resistance (phase to phase) at 25 deg C
        "kt": 0.0136,  # N m/A, torque constant
        "r_wh": 0.21,  # K/W, thermal resistance winding to housing
        "r_ha": 7.4,  # K/W, thermal resistance housing to ambient
        "tau_w": 2.11,  # s, thermal time constant of the winding
        "tau_h": 1180.0,  # s, thermal time constant of the motor (housing)
        "t_max": 155.0,  # deg C, highest winding temperature
        "i_cont": 7.58,  # A, highest continuous current of the datasheet
    }


@app.function
def notebook_settings():
    """Fixed numbers of the notebook."""
    return {
        "t_amb": 25.0,  # deg C, ambient temperature
        "alpha_cu": 0.00393,  # 1/K, temperature coefficient of the resistance of copper near 20 deg C
    }


@app.function
def winding_rise(t, q, r_wh, r_ha, tau_w, tau_h):
    """Rise of the winding temperature above ambient after the constant heat q starts at t = 0 (K).

    The two-node model of ROB 311 Lecture 6, p. 17: two first-order lags in series, each R / (tau s + 1).
    dT_w(t) = q r_wh (1 - e^{-t/tau_w}) + q r_ha (1 - e^{-t/tau_h}). Works on arrays.
    """
    t = np.asarray(t, dtype=float)
    return q * r_wh * (1.0 - np.exp(-t / tau_w)) + q * r_ha * (1.0 - np.exp(-t / tau_h))


@app.function
def housing_rise(t, q, r_ha, tau_h):
    """Rise of the housing temperature above ambient: the slow stage alone (K)."""
    return q * r_ha * (1.0 - np.exp(-np.asarray(t, dtype=float) / tau_h))


@app.function
def time_to_limit(q, rise_max, r_wh, r_ha, tau_w, tau_h):
    """First time at which the winding rise reaches rise_max (s), by bisection. inf if it never does."""
    if q * (r_wh + r_ha) <= rise_max:
        return math.inf
    lo, hi = 0.0, 1.0
    while float(winding_rise(hi, q, r_wh, r_ha, tau_w, tau_h)) < rise_max:
        hi *= 2.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if float(winding_rise(mid, q, r_wh, r_ha, tau_w, tau_h)) < rise_max:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


@app.function
def continuous_current(rise_max, r, r_tot, alpha=0.0):
    """Largest steady current that keeps the winding rise at rise_max (A).

    Heat i^2 R(T) with R(T) = r (1 + alpha rise) and rise = heat * r_tot:
    i^2 r (1 + alpha rise_max) r_tot = rise_max. With alpha = 0 this is sqrt(rise_max / (r r_tot)).
    """
    return math.sqrt(rise_max / ((1.0 + alpha * rise_max) * r * r_tot))


@app.function
def steady_rise_hot(i, r, r_tot, alpha):
    """Steady winding rise when the resistance grows with temperature (K). inf when the loop runs away.

    rise = i^2 r (1 + alpha rise) r_tot, so rise = a / (1 - alpha a) with a = i^2 r r_tot.
    """
    a = i * i * r * r_tot
    return math.inf if alpha * a >= 1.0 else a / (1.0 - alpha * a)


@app.function
def runaway_current(r, r_tot, alpha):
    """Current above which the hot resistance makes the steady temperature grow without bound: 1 / sqrt(alpha r r_tot)."""
    return 1.0 / math.sqrt(alpha * r * r_tot)


@app.function
def burst_current(t_on, i_base, rise_max, r, r_wh, r_ha, tau_w, tau_h):
    """Largest current for a burst of length t_on that starts from the steady state of the current i_base (A).

    Each stage of the two-node model relaxes on its own: x_k(t) = q R_k + (x_k(0) - q R_k) e^{-t/tau_k}.
    The sum at t_on is linear in the burst heat q, so q follows in closed form. None if i_base is already too hot.
    """
    q_base = i_base * i_base * r
    e_w, e_h = math.exp(-t_on / tau_w), math.exp(-t_on / tau_h)
    start = q_base * r_wh * e_w + q_base * r_ha * e_h
    gain = r_wh * (1.0 - e_w) + r_ha * (1.0 - e_h)
    q = (rise_max - start) / gain
    return None if q < q_base else math.sqrt(q / r)


@app.function
def two_node_run(heat, dt, r_wh, r_ha, tau_w, tau_h, x0=(0.0, 0.0)):
    """Exact sampled run of the two stages for a heat sequence held over each step dt (zero-order hold).

    Returns the arrays x_w (winding minus housing) and x_h (housing minus ambient), one more sample than heat.
    """
    e_w, e_h = math.exp(-dt / tau_w), math.exp(-dt / tau_h)
    heat = np.asarray(heat, dtype=float)
    xw, xh = np.empty(len(heat) + 1), np.empty(len(heat) + 1)
    xw[0], xh[0] = x0
    for k, q in enumerate(heat):
        xw[k + 1] = q * r_wh + (xw[k] - q * r_wh) * e_w
        xh[k + 1] = q * r_ha + (xh[k] - q * r_ha) * e_h
    return xw, xh


@app.function
def periodic_extremes(q_on, duty, period, r_wh, r_ha, tau_w, tau_h):
    """Highest and lowest winding rise in the periodic steady state of an on-off heat (K), and the mean.

    For one lag R / (tau s + 1) under a square wave of height q and duty d, the periodic top is
    q R (1 - e^{-d P / tau}) / (1 - e^{-P / tau}). The two stages add, and both peak at the end of the on part.
    """
    def top(r_k, tau):
        return q_on * r_k * (1.0 - math.exp(-duty * period / tau)) / (1.0 - math.exp(-period / tau))

    def bottom(r_k, tau):
        return top(r_k, tau) * math.exp(-(1.0 - duty) * period / tau)

    return {
        "top": top(r_wh, tau_w) + top(r_ha, tau_h),
        "bottom": bottom(r_wh, tau_w) + bottom(r_ha, tau_h),
        "mean": duty * q_on * (r_wh + r_ha),
        "housing": 0.5 * (top(r_ha, tau_h) + bottom(r_ha, tau_h)),
    }


@app.function
def periodic_cycle(q_on, duty, period, r_wh, r_ha, tau_w, tau_h, n=120):
    """Winding rise over three periods of the periodic steady state, sampled n times per period (K)."""
    ext_w = {
        "top": q_on * r_wh * (1.0 - math.exp(-duty * period / tau_w)) / (1.0 - math.exp(-period / tau_w)),
    }
    ext_h = q_on * r_ha * (1.0 - math.exp(-duty * period / tau_h)) / (1.0 - math.exp(-period / tau_h))
    start_w = ext_w["top"] * math.exp(-(1.0 - duty) * period / tau_w)
    start_h = ext_h * math.exp(-(1.0 - duty) * period / tau_h)
    dt = period / n
    phase = (np.arange(3 * n) % n) * dt
    heat = np.where(phase < duty * period, q_on, 0.0)
    xw, xh = two_node_run(heat, dt, r_wh, r_ha, tau_w, tau_h, (start_w, start_h))
    return {"t": dt * np.arange(3 * n + 1), "rise": xw + xh}


@app.function
def teach_back_numbers():
    """Numbers of the teach-back question: the datasheet motor at 2.5 times its own continuous current."""
    m, s = datasheet_motor(), notebook_settings()
    r_tot = m["r_wh"] + m["r_ha"]
    rise_max = m["t_max"] - s["t_amb"]
    i = 2.5 * m["i_cont"]
    q = i * i * m["r"]
    return {
        "i": i,
        "q": q,
        "rise": q * r_tot,
        "t_limit": time_to_limit(q, rise_max, m["r_wh"], m["r_ha"], m["tau_w"], m["tau_h"]),
        "burst_10": burst_current(10.0, 0.0, rise_max, m["r"], m["r_wh"], m["r_ha"], m["tau_w"], m["tau_h"]),
        "i_cont": continuous_current(rise_max, m["r"], r_tot),
    }


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("Where does the heat of a motor come from, and how does it scale with torque?",
         "From the current in the winding resistance: q = $i^{2}$ R. Torque is $k_{t}$ i, so the heat grows with the square of the torque."),
        ("How large is the steady temperature rise of a winding?",
         "q ($R_{\\mathrm{wh}}$ + $R_{\\mathrm{ha}}$): the heat times the thermal resistances from winding to housing and from housing to ambient, in series."),
        ("Why does a motor have two thermal time constants?",
         "The winding is small and heats in seconds against the housing. The housing is large and heats in minutes against the air."),
        ("Give the largest continuous current from the thermal data.",
         "$i_{\\mathrm{cont}}$ = sqrt($dT_{\\mathrm{max}}$ / (R ($R_{\\mathrm{wh}}$ + $R_{\\mathrm{ha}}$))). A hot winding has a larger R, so the true value is lower."),
        ("Why can a motor carry more than its continuous current for a short time?",
         "The temperature lags the heat. For a burst of $t_{\\mathrm{on}}$, the allowed heat is $dT_{\\mathrm{max}}$ / ($R_{\\mathrm{wh}}$ (1 - $e^{-t/\\tau _w}$) + $R_{\\mathrm{ha}}$ (1 - $e^{-t/\\tau _h}$))."),
        ("A motor runs at the peak current $i_{p}$ for the share d of each period. What sets its mean temperature?",
         "The mean heat d $i_{p}^{2}$ R, that is the RMS current $i_{p}$ sqrt(d). Periods long against $\\tau_{w}$ add peaks above the mean."),
        ("What does the temperature coefficient of copper do to the heat balance?",
         "R grows by about 0.39 % per kelvin. More heat makes more resistance and more heat. Above 1/sqrt(alpha R $R_{\\mathrm{tot}}$) it runs away."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Joule heat: i squared R",
         r"A current $i$ through a resistance $R$ turns the power $i^2 R$ into heat."),
        ("T2", "Thermal resistance passes heat",
         r"A thermal resistance $R$ passes the heat flow $\Delta T / R$, with $\Delta T$ the temperature difference across it."),
        ("T3", "Thermal capacitance stores heat",
         r"A thermal capacitance $C$ stores heat: the heat flow that it keeps is $C$ times its rate of warming."),
        ("T4", "Heat in: stored or passed on",
         "The heat that flows into a part equals the heat it stores plus the heat it passes on."),
        ("T5", "Linear: sums in, sums out",
         "Every linear system answers the sum of two inputs with the sum of its two answers."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("S", "Each stage is a lag", ["T2", "T3", "T4"]),
        ("C", "Continuous current from steady rise", ["T1", "S"]),
        ("B", "Short bursts allow more current", ["S", "T5"]),
        ("D", "RMS current sets the mean", ["T1", "T5"]),
        ("G", "How long the motor can push", ["C", "B", "D"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "A motor gives the torque $k_{t}$ i. To double the torque, what must the current do?",
         "Double", ["Grow four times", "Grow by the root of 2", "Stay the same"],
         r"The torque is linear in the current: $T = k_t\,i$. Twice the torque needs twice the current. "
         "The answer four times mixes up the torque with the heat, which grows with the square. "
         "If this was new, read [Motor and gearbox](01_motor_gearbox.py), section 1."),
        ("footing", "After one time constant, how far has 1 - $e^{-t/\\tau}$ risen toward its end value 1?",
         "About 63 %", ["About 37 %", "About 50 %", "All the way"],
         r"At $t = \tau$ the term $e^{-1} \approx 0.37$ still remains, so the rise has covered $1 - 0.37 = 0.63$. "
         "The answer 37 % gives the part still left. "
         "If this was new, read [PID control](../robotics/14_pid_control.py), section 2: a term $e^{st}$ fades when $s < 0$."),
        (1, "The winding current doubles. How does the steady winding rise change?",
         "It grows four times", ["It grows two times", "It grows eight times"],
         r"The heat is $i^2 R$ (T1). The steady rise is $q\,(R_{wh} + R_{ha})$, so it grows with $i^2$. "
         "The answer two times forgets that the current enters squared."),
        (1, "You make the housing time constant ten times smaller. What happens to the steady winding rise?",
         "It stays the same", ["It falls ten times", "It grows ten times"],
         r"The steady rise $q\,(R_{wh} + R_{ha})$ holds no time constant. "
         r"$\tau_h$ only sets how fast the rise comes. The answer ten times smaller mixes up speed with height."),
        (2, "From a cold start, which burst may use the larger current: 1 s long or 100 s long?",
         "The 1 s burst", ["The 100 s burst", "Both the same"],
         "The temperature lags the heat (section 1). A short burst ends before the winding warms up. "
         "The answer both the same treats the limit as a fixed current, not a fixed temperature."),
        (2, "The motor runs at a base current before the burst. What does that do to the allowed burst current?",
         "It lowers it", ["It raises it", "It leaves it unchanged"],
         r"The base current has already warmed both stages: $x_k(0) = q_b R_k$. "
         "The burst starts with less room below the limit. The answer unchanged assumes a cold start."),
        (3, "The current is 20 A for a quarter of each period and zero otherwise. What is the RMS current?",
         "10 A", ["5 A", "20 A"],
         r"The mean heat is $d\,i_p^2 R$ (T1). The steady current with this heat is $i_p\sqrt{d} = 20 \cdot 0.5 = 10$ A. "
         "The answer 5 A averages the current, but the heat follows its square."),
        (3, "Same duty and peak current, but the period grows from 1 s to 60 s. What do the winding peaks do?",
         "They rise", ["They stay the same", "They fall"],
         r"The mean $d\,i_p^2 R\,R_{tot}$ does not change (T5). "
         r"A long period lets the winding, with $\tau_w$ near 2 s, follow each push. "
         "The answer the same forgets the fast stage."),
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
def test_step_response_matches_an_rk4_run_of_the_node_equations():
    # Independent route: RK4 on the two node equations of Lecture 6, p. 15, written with capacitances C = tau / R:
    # C_wh (x_w)' + x_w / R_wh = q and C_ha (x_h)' + x_h / R_ha = q, with x_w = T_w - T_h and x_h = T_h - T_a.
    # dt = 0.01 s against tau_w = 2.11 s gives RK4 errors near 1e-9 K; the tolerance is 1e-6 K.
    m = datasheet_motor()
    q, dt = 14.7, 0.01
    c_wh, c_ha = m["tau_w"] / m["r_wh"], m["tau_h"] / m["r_ha"]

    def rate(x):
        return np.array([(q - x[0] / m["r_wh"]) / c_wh, (q - x[1] / m["r_ha"]) / c_ha])

    x = np.zeros(2)
    for _ in range(3000):
        k1 = rate(x)
        k2 = rate(x + 0.5 * dt * k1)
        k3 = rate(x + 0.5 * dt * k2)
        k4 = rate(x + dt * k3)
        x = x + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0
    want = winding_rise(30.0, q, m["r_wh"], m["r_ha"], m["tau_w"], m["tau_h"])
    assert abs(float(x.sum()) - float(want)) < 1e-6
    assert abs(float(x[1]) - float(housing_rise(30.0, q, m["r_ha"], m["tau_h"]))) < 1e-6


@app.function
def test_sampled_run_matches_the_closed_form_step():
    # Independent route: the zero-order-hold run with a constant heat against the closed form, at 2,000 times.
    m = datasheet_motor()
    xw, xh = two_node_run(np.full(2000, 9.0), 0.5, m["r_wh"], m["r_ha"], m["tau_w"], m["tau_h"])
    t = 0.5 * np.arange(2001)
    assert np.allclose(xw + xh, winding_rise(t, 9.0, m["r_wh"], m["r_ha"], m["tau_w"], m["tau_h"]), atol=1e-10)


@app.function
def test_time_to_limit_and_continuous_current_agree():
    # Independent routes: a dense time grid for the first crossing, and the steady rise at the continuous current.
    # The continuous current for a 130 K rise is 12.9 A, so the three currents below all reach the limit.
    m = datasheet_motor()
    r_tot, rise_max = m["r_wh"] + m["r_ha"], 130.0
    for i in (14.0, 20.0, 40.0):
        q = i * i * m["r"]
        t_hit = time_to_limit(q, rise_max, m["r_wh"], m["r_ha"], m["tau_w"], m["tau_h"])
        grid = np.linspace(0.0, 2.0 * t_hit, 400_001)
        first = float(grid[np.argmax(winding_rise(grid, q, m["r_wh"], m["r_ha"], m["tau_w"], m["tau_h"]) >= rise_max)])
        assert abs(first - t_hit) <= 2.0 * (grid[1] - grid[0])
    i_c = continuous_current(rise_max, m["r"], r_tot)
    assert abs(i_c * i_c * m["r"] * r_tot - rise_max) < 1e-9
    assert time_to_limit(0.999 * i_c**2 * m["r"], rise_max, m["r_wh"], m["r_ha"], m["tau_w"], m["tau_h"]) == math.inf


@app.function
def test_hot_resistance_matches_a_fixed_point_iteration():
    # Independent route: iterate rise <- i^2 r (1 + alpha rise) r_tot from zero. Below runaway the map is a
    # contraction with factor alpha a < 1, so 2,000 steps converge to rounding. Above it the iteration diverges.
    m, s = datasheet_motor(), notebook_settings()
    r_tot, alpha = m["r_wh"] + m["r_ha"], s["alpha_cu"]
    for i in (5.0, 10.0, 15.0):
        rise = 0.0
        for _ in range(2000):
            rise = i * i * m["r"] * (1.0 + alpha * rise) * r_tot
        assert abs(rise - steady_rise_hot(i, m["r"], r_tot, alpha)) < 1e-8 * rise
    i_run = runaway_current(m["r"], r_tot, alpha)
    rise = 0.0
    for _ in range(5000):
        rise = (1.01 * i_run) ** 2 * m["r"] * (1.0 + alpha * rise) * r_tot
    assert rise > 1e6 and steady_rise_hot(1.01 * i_run, m["r"], r_tot, alpha) == math.inf
    i_c = continuous_current(130.0, m["r"], r_tot, alpha)
    assert abs(steady_rise_hot(i_c, m["r"], r_tot, alpha) - 130.0) < 1e-9


@app.function
def test_burst_current_reaches_the_limit_exactly_at_the_end():
    # Independent route: a zero-order-hold run that first settles at the base current, then applies the burst.
    # The rise at the end of the burst must equal the limit; 1 % more current must pass it.
    m = datasheet_motor()
    args = (m["r_wh"], m["r_ha"], m["tau_w"], m["tau_h"])
    for t_on, i_base in [(1.0, 0.0), (10.0, 3.0), (100.0, 6.0)]:
        i_p = burst_current(t_on, i_base, 130.0, m["r"], *args)
        q_b = i_base**2 * m["r"]
        start = (q_b * m["r_wh"], q_b * m["r_ha"])
        n = 1000
        xw, xh = two_node_run(np.full(n, i_p**2 * m["r"]), t_on / n, *args, x0=start)
        assert abs(float(xw[-1] + xh[-1]) - 130.0) < 1e-8
        xw, xh = two_node_run(np.full(n, (1.01 * i_p) ** 2 * m["r"]), t_on / n, *args, x0=start)
        assert float(xw[-1] + xh[-1]) > 130.0
    assert burst_current(1.0, 50.0, 130.0, m["r"], *args) is None


@app.function
def test_periodic_extremes_match_a_long_run():
    # Independent route: a zero-order-hold run from cold over 30 housing time constants (about 35,000 s),
    # then the top and bottom of the last period. After 30 tau_h the transient is e^-30 = 1e-13 of the rise.
    m = datasheet_motor()
    args = (m["r_wh"], m["r_ha"], m["tau_w"], m["tau_h"])
    for q_on, duty, period in [(20.0, 0.4, 4.0), (8.0, 0.25, 20.0)]:
        n = 40
        periods = int(30 * m["tau_h"] / period)
        phase = np.arange(periods * n) % n
        heat = np.where(phase < duty * n, q_on, 0.0)
        xw, xh = two_node_run(heat, period / n, *args)
        last = (xw + xh)[-n - 1:]
        ext = periodic_extremes(q_on, duty, period, *args)
        assert abs(float(last.max()) - ext["top"]) < 1e-8 * ext["top"]
        assert abs(float(last.min()) - ext["bottom"]) < 1e-8 * ext["top"]
        assert abs(float((xw + xh)[-periods * n // 2:].mean()) - ext["mean"]) < 2e-3 * ext["mean"]


@app.function
def test_quiz_answers():
    m = datasheet_motor()
    args = (m["r_wh"], m["r_ha"], m["tau_w"], m["tau_h"])
    # Footing: the step 1 - e^(-t/tau) of a single lag reaches 63 % at t = tau (two_node_run, housing stage only).
    _, xh = two_node_run(np.full(100, 1.0), m["tau_h"] / 100, 0.0, 1.0, m["tau_w"], m["tau_h"])
    assert abs(float(xh[-1]) - 0.63) < 0.005
    # Section 1: twice the current gives four times the steady rise; a smaller tau_h leaves the steady rise alone.
    late = 1e7
    assert abs(float(winding_rise(late, 4.0 * m["r"], *args)) / float(winding_rise(late, m["r"], *args)) - 4.0) < 1e-9
    fast_housing = (m["r_wh"], m["r_ha"], m["tau_w"], m["tau_h"] / 10.0)
    assert abs(float(winding_rise(late, 9.0, *fast_housing)) - float(winding_rise(late, 9.0, *args))) < 1e-9
    # Section 2: a 1 s burst may use more than a 100 s burst; a base current lowers the burst current.
    rise_max = m["t_max"] - notebook_settings()["t_amb"]
    assert burst_current(1.0, 0.0, rise_max, m["r"], *args) > burst_current(100.0, 0.0, rise_max, m["r"], *args)
    assert burst_current(10.0, 6.0, rise_max, m["r"], *args) < burst_current(10.0, 0.0, rise_max, m["r"], *args)
    # Section 3: 20 A for a quarter of the time has the mean heat of a steady 10 A; a longer period raises the peaks.
    ext = periodic_extremes(20.0**2 * m["r"], 0.25, 4.0, *args)
    assert abs(ext["mean"] - 10.0**2 * m["r"] * (m["r_wh"] + m["r_ha"])) < 1e-9
    short, long = (periodic_extremes(22.0**2 * m["r"], 0.25, p, *args) for p in (1.0, 60.0))
    assert long["top"] > short["top"] and abs(long["mean"] - short["mean"]) < 1e-9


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
    DATA = {"light": "#147a68", "dark": "#5ed5bd"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    return DATA, MODEL, ObservablePlot, STATE, TangleLatex, mo


@app.cell(hide_code=True)
def _(mo):
    _m, _s = datasheet_motor(), notebook_settings()
    mo.md(rf"""
    # Motor heat: two time constants, continuous and peak current

    A balancing robot never rests: its motors push back and forth all the time.
    Each push sends current through the winding, and the current heats it.
    Heat, not torque, sets how long a motor can push.
    This notebook follows that heat with the two-node model of ROB 311.

    | Where this idea lives in the repository | File |
    |---|---|
    | The torque-speed line and the gear ratio of the ball-bot motor: notebook 01 of this folder | [`01_motor_gearbox.py`](01_motor_gearbox.py) |
    | Effort limits of a humanoid joint, compared with its manual | [`integrations/asimov_1/README.md`](../../integrations/asimov_1/README.md) |

    The numbers belong to the maxon EC-4pole 30 motor (200 W, 24 V).
    ROB 311 Lecture 6, p. 16 shows its datasheet as the worked thermal example.
    The winding resistance is {_m["r"]} Ω. The winding may reach {_m["t_max"]:.0f} °C. The air is at {_s["t_amb"]:.0f} °C.
    The data sheet of the small ball-bot motors gives no thermal resistance and no thermal time constant.
    The course limits their current by the motor drivers: 1 to 2 A continuous (Lecture 2, p. 4).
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
    ## 1. Two stages: a fast winding and a slow housing

    The winding has a temperature limit. So we must know how hot it gets, and how fast.
    The current $i$ heats the winding with $q = i^2 R$ (T1).
    The heat flows from the winding to the housing through the thermal resistance $R_{wh}$ (T2).
    From the housing it flows to the air through $R_{ha}$.
    Each part also stores heat, like a capacitor stores charge (T3).
    What flows in is either stored or passed on (T4).
    So each stage is a first-order lag $R/(\tau s + 1)$, and the winding rise is their sum:

    $$\Delta T_w(t) = q R_{wh}\,(1 - e^{-t/\tau_w}) + q R_{ha}\,(1 - e^{-t/\tau_h}).$$

    At steady state the rise is $q\,(R_{wh} + R_{ha})$.
    Sources: ROB 311 Lecture 6, p. 12 (Joule heat), pp. 12 to 14 (resistance and capacitance), p. 15 (two nodes), p. 17 (lags) and p. 19 (steady state).
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, STATE, TangleLatex, mo):
    _m = datasheet_motor()
    heat_formula = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"q &= \note{amp}{\tangle{i}}^2 \cdot R \\"
                r"\Delta T_w &= q \cdot \note{rwh}{\tangle{rwh}}\,(1 - e^{-t/\tau_w}) \\"
                r"&\quad + q \cdot \note{rha}{\tangle{rha}}\,(1 - e^{-t/\note{tauh}{\tangle{tauh}}})"
                r"\end{aligned}"
            ),
            parameters={
                "i": {"value": 12.0, "min_value": 0.5, "max_value": 30.0, "step": 0.5, "digits": 1, "color": STATE},
                "rwh": {"value": _m["r_wh"], "min_value": 0.05, "max_value": 2.0, "step": 0.01, "digits": 2, "color": MODEL},
                "rha": {"value": _m["r_ha"], "min_value": 1.0, "max_value": 15.0, "step": 0.1, "digits": 1, "color": MODEL},
                "tauh": {"value": _m["tau_h"], "min_value": 100.0, "max_value": 3000.0, "step": 20.0, "digits": 0, "color": MODEL},
            },
            notes={
                "amp": "winding current in A",
                "rwh": "winding to housing, K/W",
                "rha": "housing to air, K/W",
                "tauh": "housing time constant in s",
            },
            theme="light",
        )
    )
    return (heat_formula,)


@app.cell(hide_code=True)
def _(ObservablePlot, heat_formula, mo):
    _m, _s = datasheet_motor(), notebook_settings()
    _v, _v0 = heat_formula.values, heat_formula.committed_values
    _rise_max = _m["t_max"] - _s["t_amb"]
    _q, _q0 = _v["i"] ** 2 * _m["r"], _v0["i"] ** 2 * _m["r"]
    _r_tot = _v["rwh"] + _v["rha"]
    _t = np.logspace(-1, 4.3, 160)
    _w = winding_rise(_t, _q, _v["rwh"], _v["rha"], _m["tau_w"], _v["tauh"])
    _w0 = winding_rise(_t, _q0, _v0["rwh"], _v0["rha"], _m["tau_w"], _v0["tauh"])
    _h = housing_rise(_t, _q, _v["rha"], _v["tauh"])
    heat_live = {
        "q": _q,
        "rise": _q * _r_tot,
        "fast_share": _v["rwh"] / _r_tot,
        "t_limit": time_to_limit(_q, _rise_max, _v["rwh"], _v["rha"], _m["tau_w"], _v["tauh"]),
        "i_cont": continuous_current(_rise_max, _m["r"], _r_tot),
        "i_cont_hot": continuous_current(_rise_max, _m["r"], _r_tot, _s["alpha_cu"]),
        "rise_hot": steady_rise_hot(_v["i"], _m["r"], _r_tot, _s["alpha_cu"]),
        "i_run": runaway_current(_m["r"], _r_tot, _s["alpha_cu"]),
    }
    _rows = ([{"t": float(t), "T": _s["t_amb"] + float(w), "what": "winding"} for t, w in zip(_t, _w)]
             + [{"t": float(t), "T": _s["t_amb"] + float(h), "what": "housing"} for t, h in zip(_t, _h)])
    _before = [{"t": float(t), "T": _s["t_amb"] + float(w)} for t, w in zip(_t, _w0)] if _v0 != _v else []
    _plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 52, marginRight: 16,
            x: { type: "log", label: "time after switch-on (s)", grid: true },
            y: { label: "temperature (°C)", grid: true },
            color: { domain: ["winding", "housing"], range: ["#246bce", "#444444"], legend: true },
            marks: [
                Plot.ruleY([limit], { stroke: "#b45b1b", strokeDasharray: "6,3" }),
                Plot.line(before, { x: "t", y: "T", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(rows, { x: "t", y: "T", stroke: "what", strokeWidth: 2 }),
            ],
        })
        """,
        variables={"rows": _rows, "before": _before, "limit": _m["t_max"]},
        width=600,
        height=300,
    )
    mo.vstack(
        [
            heat_formula,
            _plot,
            mo.md(
                r"""
                The time axis is logarithmic. So both stages show: the winding step near 2 s and the housing near 20 min.
                Blue: the winding. Gray: the housing. The orange dashed line is the highest winding temperature.
                While you drag, the dashed gray curve keeps the winding from before the drag.
                """
            ),
        ],
        gap=0.6,
    )
    return (heat_live,)


@app.cell(hide_code=True)
def _(heat_formula, heat_live, mo):
    _live, _m = heat_live, datasheet_motor()
    _when = ("never reaches the limit" if not math.isfinite(_live["t_limit"])
             else f"reaches the limit after {num(_live['t_limit'], 1)} s")
    _hot = ("runs away: no steady state exists" if not math.isfinite(_live["rise_hot"])
            else f"settles {num(_live['rise_hot'], 1)} K above the air")
    mo.md(rf"""
    **Analogy.** A small pot of water sits in a large tub, on a stove.
    The pot warms within seconds. The tub takes many minutes, and the pot can only be as cool as the tub.

    **Do.** Predict first, then drag to check:

    1. Double the current. How much faster does the winding reach the limit?
    2. Make the housing time constant small. Does the steady temperature change, or only the time to reach it?
    3. Halve $R_{{ha}}$, as a heat sink does. Which current is now safe forever?

    **Observe.** The current {num(heat_formula.values["i"], 1)} A makes {num(_live["q"], 1)} W of heat.
    The steady winding rise is {num(_live["rise"], 1)} K above the air.
    The fast stage holds only {num(100 * _live["fast_share"], 1)} % of it; the slow housing holds the rest.
    The winding {_when}.
    The highest safe current is $\sqrt{{\Delta T_{{\max}}/(R\,R_{{tot}})}} = {num(_live["i_cont"], 1)}$ A.
    Copper resistance grows by 0.39 % per kelvin. With this effect the safe current drops to {num(_live["i_cont_hot"], 1)} A.
    The winding then {_hot}. Above {num(_live["i_run"], 1)} A the heat would grow without bound.
    The datasheet gives {_m["i_cont"]} A as its continuous current.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_stages = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_stages])
    return (check_stages,)


@app.cell(hide_code=True)
def _(check_stages, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_stages.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Peak current: the lag buys time

    Section 1 gives a current that is safe forever. But a balancing robot needs strong, short pushes.
    May such a push use more current?
    The temperature lags the heat (section 1), so a short burst can use far more current than the continuous value.
    Each stage relaxes on its own toward $q R_k$.
    The stages are linear (T5): the rise at the end of a burst is linear in the burst heat $q$.
    Set it equal to the limit and solve for $q$, then $i = \sqrt{q/R}$.
    A motor that already runs warm, at a base current $i_b$, has less room for the burst.
    Source: ROB 311 Lecture 6, p. 19: a thermal model lets a design exceed the continuous rating for short times.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, STATE, TangleLatex, mo):
    burst_formula = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"t &= \note{ton}{\tangle{ton}}\ \text{s},\quad i_b = \note{base}{\tangle{ib}}\ \text{A} \\"
                r"q\,G(t) &= \Delta T_{\max} - \textstyle\sum_k x_k(0)\,e^{-t/\tau_k} \\"
                r"G(t) &= \textstyle\sum_k R_k\,(1 - e^{-t/\tau_k}) \\"
                r"T_{\max} &= \note{tmax}{\tangle{tmax}}\ {}^\circ\text{C}"
                r"\end{aligned}"
            ),
            parameters={
                "ton": {"value": 10.0, "min_value": 0.5, "max_value": 600.0, "step": 0.5, "digits": 1, "color": DATA},
                "ib": {"value": 0.0, "min_value": 0.0, "max_value": 12.0, "step": 0.5, "digits": 1, "color": STATE},
                "tmax": {"value": 155.0, "min_value": 60.0, "max_value": 180.0, "step": 5.0, "digits": 0, "color": DATA},
            },
            notes={
                "ton": "length of the burst",
                "base": "current before the burst",
                "tmax": "highest winding temperature",
            },
            theme="light",
        )
    )
    return (burst_formula,)


@app.cell(hide_code=True)
def _(ObservablePlot, burst_formula, mo):
    _m, _s = datasheet_motor(), notebook_settings()
    _b = burst_formula.values
    _rise_max = _b["tmax"] - _s["t_amb"]
    _args = (_m["r"], _m["r_wh"], _m["r_ha"], _m["tau_w"], _m["tau_h"])
    _cont = continuous_current(_rise_max, _m["r"], _m["r_wh"] + _m["r_ha"])
    _peak = burst_current(_b["ton"], _b["ib"], _rise_max, *_args)
    _cold = burst_current(_b["ton"], 0.0, _rise_max, *_args)
    burst_live = {"peak": _peak, "cold": _cold, "cont": _cont}
    _t = np.logspace(-0.5, 4.0, 120)
    _rows = []
    for _t_on in _t:
        _p = burst_current(float(_t_on), _b["ib"], _rise_max, *_args)
        if _p is not None:
            _rows.append({"t": float(_t_on), "i": _p})
    _plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 52, marginRight: 16,
            x: { type: "log", label: "length of the burst (s)", grid: true },
            y: { type: "log", label: "highest burst current (A)", domain: [0.8 * cont, 1.2 * top], grid: true },
            marks: [
                Plot.ruleY([cont], { stroke: "#444444", strokeDasharray: "6,3" }),
                Plot.line(rows, { x: "t", y: "i", stroke: "#246bce", strokeWidth: 2 }),
                Plot.dot(chosen, { x: "t", y: "i", r: 6, fill: "#147a68" }),
            ],
        })
        """,
        variables={"rows": _rows, "cont": _cont, "top": max([r["i"] for r in _rows], default=_cont),
                   "chosen": [] if _peak is None else [{"t": _b["ton"], "i": _peak}]},
        width=600,
        height=300,
    )
    mo.vstack(
        [
            burst_formula,
            _plot,
            mo.md(
                r"""
                Blue: the highest current for each burst length, after a steady run at the base current.
                The green dot is the chosen burst. The gray dashed line is the continuous current.
                Both axes are logarithmic.
                """
            ),
        ],
        gap=0.6,
    )
    return (burst_live,)


@app.cell(hide_code=True)
def _(burst_formula, burst_live, mo):
    _live, _b = burst_live, burst_formula.values
    _text = mo.md(r"""
    **Analogy.** A sprinter can run at top speed for ten seconds, but not for an hour.
    A tired runner has a shorter sprint left.

    **Do.** Predict first, then drag to check:

    1. Make the burst ten times longer. Does the allowed current fall ten times?
    2. Raise the base current. Which bursts suffer most: the short ones or the long ones?
    3. Lower the highest temperature to 80 °C, as for a plastic part near the motor. What happens to the continuous current?
    """)
    if _live["peak"] is None:
        _obs = mo.md(rf"""
        **Observe.** The base current of {num(_b["ib"], 1)} A already heats the winding past {_b["tmax"]:.0f} °C.
        No burst is possible. The continuous current for this limit is {num(_live["cont"], 1)} A.
        """)
    else:
        _obs = mo.md(rf"""
        **Observe.** A burst of {num(_b["ton"], 1)} s may use {num(_live["peak"], 1)} A after a run at {num(_b["ib"], 1)} A.
        From a cold start it may use {num(_live["cold"], 1)} A.
        That is {num(_live["peak"] / _live["cont"], 1)} times the continuous current of {num(_live["cont"], 1)} A.
        The heat grows with the square of the current, so the current ratio is the root of the heat ratio.
        """)
    mo.vstack([_text, _obs], gap=0.5)
    return


@app.cell(hide_code=True)
def _(mo):
    check_burst = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_burst])
    return (check_burst,)


@app.cell(hide_code=True)
def _(check_burst, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_burst.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. A duty cycle: the RMS current sets the mean, the period sets the peaks

    Section 2 looked at one burst. A balancing motor repeats them: it switches between strong pushes and rest.
    Which current then sets the temperature?
    Let the current be $i_p$ for the share $d$ of each period $P$, and zero otherwise.
    The mean heat is $d\,i_p^2 R$ (T1). The model is linear (T5), so the mean temperature follows the mean heat.
    That is the heat of the RMS current $i_p\sqrt{d}$.
    The housing is far too slow to follow single periods.
    The winding follows each period when $P$ is long against $\tau_w$: its peaks then rise above the mean.
    Sources: the lags of Lecture 6, p. 17 and their review in Lecture 7, pp. 5 to 9.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, STATE, TangleLatex, mo):
    duty_formula = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"i_{\text{rms}} &= \note{peak}{\tangle{ip}} \cdot \sqrt{\note{duty}{\tangle{d}}} \\"
                r"P &= \note{period}{\tangle{p}}\ \text{s}"
                r"\end{aligned}"
            ),
            parameters={
                "ip": {"value": 22.0, "min_value": 1.0, "max_value": 40.0, "step": 0.5, "digits": 1, "color": STATE},
                "d": {"value": 0.25, "min_value": 0.05, "max_value": 1.0, "step": 0.05, "digits": 2, "color": DATA},
                "p": {"value": 20.0, "min_value": 0.2, "max_value": 60.0, "step": 0.2, "digits": 1, "color": DATA},
            },
            notes={
                "peak": "current while on, in A",
                "duty": "share of each period on",
                "period": "length of one period",
            },
            theme="light",
        )
    )
    return (duty_formula,)


@app.cell(hide_code=True)
def _(ObservablePlot, duty_formula, mo):
    _m, _s = datasheet_motor(), notebook_settings()
    _d = duty_formula.values
    _args = (_m["r_wh"], _m["r_ha"], _m["tau_w"], _m["tau_h"])
    _q_on = _d["ip"] ** 2 * _m["r"]
    _ext = periodic_extremes(_q_on, _d["d"], _d["p"], *_args)
    _cycle = periodic_cycle(_q_on, _d["d"], _d["p"], *_args)
    duty_live = {"ext": _ext, "rms": _d["ip"] * math.sqrt(_d["d"])}
    _rows = [{"t": float(t), "T": _s["t_amb"] + float(x)} for t, x in zip(_cycle["t"], _cycle["rise"])]
    _plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 52, marginRight: 16,
            x: { label: "time in the periodic steady state (s)", grid: true },
            y: { label: "winding temperature (°C)", grid: true },
            marks: [
                Plot.ruleY([mean], { stroke: "#444444", strokeDasharray: "2,3" }),
                Plot.ruleY([limit], { stroke: "#b45b1b", strokeDasharray: "6,3" }),
                Plot.line(rows, { x: "t", y: "T", stroke: "#246bce", strokeWidth: 2 }),
            ],
        })
        """,
        variables={"rows": _rows, "mean": _s["t_amb"] + _ext["mean"], "limit": _m["t_max"]},
        width=600,
        height=280,
    )
    mo.vstack(
        [
            duty_formula,
            _plot,
            mo.md(
                r"""
                Blue: the winding over three periods, after the housing has settled (closed-form periodic steady state).
                The gray dotted line is the mean. The orange dashed line is the highest winding temperature.
                """
            ),
        ],
        gap=0.6,
    )
    return (duty_live,)


@app.cell(hide_code=True)
def _(duty_live, mo):
    _e, _s, _m = duty_live["ext"], notebook_settings(), datasheet_motor()
    _verdict = "stays below" if _s["t_amb"] + _e["top"] < _m["t_max"] else "passes"
    mo.md(rf"""
    **Analogy.** A kettle that boils for one minute in every ten warms the kitchen like a weak heater.
    But the kettle itself still gets hot each time it boils.

    **Do.** Predict first, then drag to check:

    1. Halve the duty and raise the peak current by $\sqrt{{2}}$. Does the mean change? Do the peaks?
    2. Stretch the period from 1 s to 60 s at the same duty. What happens to the peaks?
    3. Find the longest period at which the peaks stay within 2 K of the mean.

    **Observe.** The RMS current is {num(duty_live["rms"], 2)} A.
    The mean winding temperature is {num(_s["t_amb"] + _e["mean"], 1)} °C.
    In each period the winding swings between {num(_s["t_amb"] + _e["bottom"], 1)} and {num(_s["t_amb"] + _e["top"], 1)} °C.
    So the peak {_verdict} the limit of {_m["t_max"]:.0f} °C.
    The housing sits near {num(_s["t_amb"] + _e["housing"], 1)} °C and hardly moves within a period.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_duty = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_duty])
    return (check_duty,)


@app.cell(hide_code=True)
def _(check_duty, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_duty.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: two lags in series": mo.md(r"""
            Why two nodes? The winding and the housing each store heat (T3), and heat flows between them (T2).
            A thermal resistance passes the heat flow $(T_1 - T_2)/R_\sigma$. A thermal capacitance $C = m c_p$ stores heat: $q = C\,\dot T$.
            Lecture 6, p. 15 puts each capacitance in parallel with its resistance, and the two pairs in series.
            Then the same heat $q$ enters both stages:

            $$C_{wh}\,\dot x_w + x_w/R_{wh} = q,\qquad C_{ha}\,\dot x_h + x_h/R_{ha} = q,$$

            with $x_w = T_w - T_h$ and $x_h = T_h - T_a$. Each line is a lag with $\tau = R\,C$.
            Their sum is the winding rise of section 1.
            The test `test_step_response_matches_an_rk4_run_of_the_node_equations` integrates these two equations.
            The test `test_sampled_run_matches_the_closed_form_step` checks the exact sampled update.
            """),
            "Derivation: continuous current and the hot winding": mo.md(r"""
            Why the steady state? A current that runs forever ends there, so the steady rise must stay below the limit.
            At steady state $\Delta T = i^2 R\,R_{tot}$. Set $\Delta T = \Delta T_{\max}$: $i = \sqrt{\Delta T_{\max}/(R\,R_{tot})}$.
            Why does the hot winding need a second look? Its resistance, and with it the heat $i^2 R$ (T1), grows.
            Copper resistance grows with temperature: $R(T) = R_{25}\,(1 + \alpha\,\Delta T)$, with $\alpha \approx 0.0039$ per kelvin.
            Then $\Delta T = a\,(1 + \alpha\,\Delta T)$ with $a = i^2 R_{25} R_{tot}$, so $\Delta T = a/(1 - \alpha a)$.
            For $\alpha a \ge 1$ no steady state exists: $i \ge 1/\sqrt{\alpha R_{25} R_{tot}}$.
            The tests `test_time_to_limit_and_continuous_current_agree` and `test_hot_resistance_matches_a_fixed_point_iteration` check these steps.
            """),
            "Derivation: burst and periodic heat": mo.md(r"""
            Why treat each stage alone? Each stage is a lag of its own, and the winding rise is their sum (T5).
            During a burst of heat $q$, stage $k$ moves as $x_k(t) = q R_k + (x_k(0) - q R_k)\,e^{-t/\tau_k}$.
            Before the burst, a steady base current gives $x_k(0) = q_b R_k$.
            The sum at $t_{on}$ is linear in $q$, which gives the formula of section 2.
            For a square wave, one lag has the periodic top $x_{\text{top}} = q R\,(1 - e^{-dP/\tau})/(1 - e^{-P/\tau})$.
            It falls to $x_{\text{top}}\,e^{-(1-d)P/\tau}$ by the end of the off part. Both stages peak at the end of the on part.
            The tests `test_burst_current_reaches_the_limit_exactly_at_the_end` and `test_periodic_extremes_match_a_long_run` check these steps.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _n = teach_back_numbers()
    mo.vstack(
        [
            mo.md(rf"""
            ## 4. Teach back

            **Teach back.** A friend runs the datasheet motor at {num(_n["i"], 1)} A, 2.5 times the datasheet's continuous current.
            After one minute the housing still feels cool. The friend says the motor is fine.
            Explain what the housing hides, and what will happen. Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(rf"""
            The current makes {num(_n["q"], 1)} W of heat. The steady winding rise would be {num(_n["rise"], 0)} K.
            The housing has a time constant of about 20 minutes, so after one minute it has barely warmed.
            The winding has a time constant of about 2 s, and it sits on top of the housing.
            In this model the winding reaches the limit after {num(_n["t_limit"], 0)} s, long before the housing feels hot.
            A burst from cold may use {num(_n["burst_10"], 1)} A for 10 s. A steady run may use only {num(_n["i_cont"], 1)} A.
            """)}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread sections 1 and 2 and the derivation of the two lags.
            Notebook [`01_motor_gearbox.py`](01_motor_gearbox.py) shows how the torque follows from a current: $T = k_t\,i$.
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
