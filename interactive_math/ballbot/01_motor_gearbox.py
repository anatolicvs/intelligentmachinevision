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
def rpm(omega):
    """rad/s to revolutions per minute."""
    return omega * 60.0 / (2.0 * math.pi)


@app.function
def rad_s(n_rpm):
    """Revolutions per minute to rad/s."""
    return n_rpm * 2.0 * math.pi / 60.0


@app.function
def catalog_motor():
    """Four catalog numbers of the 12 V Pololu 37D motor without gearbox, as ROB 311 Lecture 11, p. 16 lists them."""
    return {"v": 12.0, "i_stall": 5.5, "i0": 0.2, "rpm0": 10_000.0}


@app.function
def example_motor():
    """The motor of this notebook, in SI units, before its gearbox.

    R and kt follow from the catalog numbers: R = v / i_stall, kt = (v - R i0) / w0.
    The inductance and the rotor inertia are example values of our own.
    """
    c = catalog_motor()
    r = c["v"] / c["i_stall"]
    return {
        "v": c["v"],  # V, supply voltage
        "r": round(r, 2),  # ohm, winding resistance: 2.18
        "kt": round((c["v"] - r * c["i0"]) / (c["rpm0"] * 2.0 * math.pi / 60.0), 4),  # N m/A: 0.0110
        "i0": c["i0"],  # A, no-load current: it pays for friction in the motor
        "l": 1.0e-3,  # H, winding inductance (example value; only the start-up test uses it)
        "jm": 1.0e-6,  # kg m^2, rotor inertia: 10 g cm^2 (example value)
    }


@app.function
def ballbot_load():
    """Load inertia at one wheel output if that wheel carries the whole ball-bot: m r_w^2 (kg m^2).

    Masses: body 1.71 kg, wheel 0.29 kg, ball 0.62 kg (ROB 311 Lecture 3, p. 14).
    Omni-wheel radius 47.8 mm (Lecture 19, p. 36). One wheel for the whole robot is the conservative
    planar picture of Lecture 3, p. 13.
    """
    mass = 1.71 + 0.29 + 0.62
    return {"mass": mass, "r_w": 0.0478, "j": mass * 0.0478**2}


@app.function
def motor_line(v, r, kt, i0):
    """Steady torque-speed line of a brushed DC motor with a constant friction torque kt * i0.

    Electrical loop at steady state: v = i r + kt w. Net shaft torque: T = kt (i - i0).
    So T(w) = stall (1 - w / no_load) with stall = kt (v/r - i0) and no_load = (v - r i0) / kt.
    """
    stall = kt * (v / r - i0)
    no_load = (v - r * i0) / kt
    return {"stall": stall, "no_load": no_load, "slope": kt * kt / r, "i_stall": v / r}


@app.function
def torque_at(omega, v, r, kt, i0):
    """Net shaft torque at the speed omega (rad/s). Works on arrays."""
    return kt * ((v - kt * np.asarray(omega, dtype=float)) / r - i0)


@app.function
def max_power(v, r, kt, i0):
    """Largest mechanical power T w on the line: at half the no-load speed, P = stall * no_load / 4."""
    m = motor_line(v, r, kt, i0)
    return {"omega": 0.5 * m["no_load"], "power": 0.25 * m["stall"] * m["no_load"]}


@app.function
def efficiency(omega, v, r, kt, i0):
    """Efficiency T w / (v i) at the speed omega. Zero at stall and at no load. Works on arrays."""
    omega = np.asarray(omega, dtype=float)
    current = (v - kt * omega) / r
    return np.where(current > 0.0, kt * (current - i0) * omega / (v * np.maximum(current, 1e-300)), 0.0)


@app.function
def max_efficiency(v, r, kt, i0):
    """Best efficiency of the line: at the current sqrt(i0 * i_stall), eta = (1 - sqrt(i0 / i_stall))^2."""
    i_stall = v / r
    current = math.sqrt(i0 * i_stall)
    return {
        "current": current,
        "omega": (v - r * current) / kt,
        "eta": (1.0 - math.sqrt(i0 / i_stall)) ** 2,
    }


@app.function
def output_torque(omega_out, n, eta, v, r, kt, i0):
    """Torque at the gearbox output: the motor turns n times faster, and the gearbox passes eta of its torque."""
    return eta * n * torque_at(n * np.asarray(omega_out, dtype=float), v, r, kt, i0)


@app.function
def gear_window(t_req, w_req, eta, v, r, kt, i0):
    """Gear ratios n with output_torque(w_req) >= t_req: the roots of a n^2 - b n + t_req = 0.

    a = eta * stall * w_req / no_load and b = eta * stall. Returns None when no ratio works,
    that is when the needed power t_req * w_req exceeds eta times the largest motor power.
    """
    m = motor_line(v, r, kt, i0)
    if m["stall"] <= 0.0 or w_req <= 0.0:
        return None
    a = eta * m["stall"] * w_req / m["no_load"]
    b = eta * m["stall"]
    disc = b * b - 4.0 * a * t_req
    if disc < 0.0:
        return None
    root = math.sqrt(disc)
    return {"low": (b - root) / (2.0 * a), "high": (b + root) / (2.0 * a), "best": b / (2.0 * a)}


@app.function
def start_acceleration(n, jl, jm, eta, stall):
    """Output acceleration from rest: eta n stall / (jl + n^2 jm). The rotor inertia appears n^2 times larger."""
    return eta * n * stall / (jl + n * n * jm)


@app.function
def inertia_match(jl, jm):
    """The ratio with the largest start acceleration: n* = sqrt(jl / jm)."""
    return math.sqrt(jl / jm)


@app.function
def time_to_speed(n, w_target, jl, jm, eta, v, r, kt, i0):
    """Time from rest to the output speed w_target on the torque-speed line (s). inf if the ratio cannot reach it.

    (jl + n^2 jm) w' = eta n stall (1 - n w / no_load) is a first-order lag toward no_load / n with the
    time constant tau = (jl + n^2 jm) no_load / (eta n^2 stall). So t = tau ln(1 / (1 - n w_target / no_load)).
    """
    m = motor_line(v, r, kt, i0)
    reach = n * w_target / m["no_load"]
    if m["stall"] <= 0.0 or reach >= 1.0:
        return math.inf
    tau = (jl + n * n * jm) * m["no_load"] / (eta * n * n * m["stall"])
    return tau * math.log(1.0 / (1.0 - reach))


@app.function
def fastest_ratio(w_target, jl, jm, eta, v, r, kt, i0):
    """The ratio with the shortest time_to_speed: golden-section search on (0, no_load / w_target).

    time_to_speed is +inf at both ends and has one minimum between them.
    """
    m = motor_line(v, r, kt, i0)
    lo, hi = 1e-6, m["no_load"] / w_target * (1.0 - 1e-9)
    g = (math.sqrt(5.0) - 1.0) / 2.0
    for _ in range(200):
        a, b = hi - g * (hi - lo), lo + g * (hi - lo)
        if time_to_speed(a, w_target, jl, jm, eta, v, r, kt, i0) < time_to_speed(b, w_target, jl, jm, eta, v, r, kt, i0):
            hi = b
        else:
            lo = a
    best = 0.5 * (lo + hi)
    return {"n": best, "time": time_to_speed(best, w_target, jl, jm, eta, v, r, kt, i0)}


@app.function
def simulate_start(v, r, kt, i0, l, jm, jl_motor, t_load, t_end, dt):
    """RK4 run of the full motor from rest: l i' = v - r i - kt w, (jm + jl_motor) w' = kt (i - i0) - t_load.

    jl_motor is a load inertia already reflected to the motor shaft. Returns arrays t, i, w.
    """
    n = int(round(t_end / dt))
    j = jm + jl_motor

    def rate(i, w):
        return (v - r * i - kt * w) / l, (kt * (i - i0) - t_load) / j

    t, cur, spd = np.empty(n + 1), np.empty(n + 1), np.empty(n + 1)
    i, w = 0.0, 0.0
    t[0], cur[0], spd[0] = 0.0, i, w
    for k in range(n):
        a1, b1 = rate(i, w)
        a2, b2 = rate(i + 0.5 * dt * a1, w + 0.5 * dt * b1)
        a3, b3 = rate(i + 0.5 * dt * a2, w + 0.5 * dt * b2)
        a4, b4 = rate(i + dt * a3, w + dt * b3)
        i += dt * (a1 + 2.0 * a2 + 2.0 * a3 + a4) / 6.0
        w += dt * (b1 + 2.0 * b2 + 2.0 * b3 + b4) / 6.0
        t[k + 1], cur[k + 1], spd[k + 1] = (k + 1) * dt, i, w
    return {"t": t, "i": cur, "w": spd}


@app.function
def teach_back_numbers():
    """Numbers of the teach-back question: the example motor, eta = 0.7, a need of 0.4 N m at 100 rpm."""
    m = example_motor()
    args = (m["v"], m["r"], m["kt"], m["i0"])
    t_req, w_req, eta = 0.4, rad_s(100.0), 0.7
    win = gear_window(t_req, w_req, eta, *args)
    big = 2.0 * win["high"]
    return {
        "t_req": t_req,
        "n_req": 100.0,
        "eta": eta,
        "low": win["low"],
        "high": win["high"],
        "best": win["best"],
        "big": big,
        "big_torque": float(output_torque(w_req, big, eta, *args)),
        "best_torque": float(output_torque(w_req, win["best"], eta, *args)),
        "motor_rpm": rpm(motor_line(*args)["no_load"]) / 2.0,
    }


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("Write the steady torque-speed line of a brushed DC motor.",
         "v = i R + $k_{t}$ w and T = $k_{t}$ (i - i0), so T(w) = $T_{\\mathrm{stall}}$ (1 - w / $w_{0}$). "
         "$T_{\\mathrm{stall}}$ = $k_{t}$ (v/R - i0) at zero speed; $w_{0}$ = (v - R i0) / $k_{t}$ at zero torque."),
        ("At which speed does a DC motor give its largest mechanical power?",
         "At half its no-load speed. There the torque is half the stall torque, so $P_{\\mathrm{max}}$ = $T_{\\mathrm{stall}}$ $w_{0}$ / 4."),
        ("Where does a DC motor run with its best efficiency?",
         "At the current sqrt(i0 $i_{\\mathrm{stall}}$), close to no load. The best efficiency is (1 - sqrt(i0 / $i_{\\mathrm{stall}}$))${}^{2}$."),
        ("A load needs $T_{\\mathrm{req}}$ at the speed $w_{\\mathrm{req}}$. When does some gear ratio work?",
         "When $T_{\\mathrm{req}}$ $w_{\\mathrm{req}}$ <= eta $P_{\\mathrm{max}}$. The ratios form a window between the two roots of "
         "eta N $T_{\\mathrm{stall}}$ (1 - N $w_{\\mathrm{req}}$ / $w_{0}$) = $T_{\\mathrm{req}}$."),
        ("Which ratio in the gear window gives the largest torque margin?",
         "N = $w_{0}$ / (2 $w_{\\mathrm{req}}$): the motor then runs at half its no-load speed, at its maximum power point."),
        ("How large does the rotor inertia $J_{m}$ look at the gearbox output?",
         "$N^{2}$ $J_{m}$. The rotor turns N times faster, so its kinetic energy grows by $N^{2}$."),
        ("Which gear ratio gives the largest start acceleration of a load $J_{L}$?",
         "N* = sqrt($J_{L}$ / $J_{m}$). Then the reflected rotor inertia $N^{2}$ $J_{m}$ equals the load inertia."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "One constant: torque and voltage",
         r"The motor constant $k_t$ is the torque per ampere and also the back voltage per rad/s."),
        ("T2", "Loop voltages add to zero",
         "Kirchhoff's voltage law: the voltages around a closed loop add up to zero."),
        ("T3", "Power is torque times speed",
         r"Mechanical power is torque times angular speed: $P = T\,\omega$."),
        ("T4", "Gearbox: ratio and efficiency",
         r"A gearbox with ratio $N$ turns its input $N$ times faster than its output. "
         r"Its efficiency $\eta$ is output power over input power."),
        ("T5", "Kinetic energy of a spin",
         r"A body with inertia $J$ that turns at the speed $\omega$ has the kinetic energy $\tfrac12 J\omega^2$."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("L", "Torque falls linearly with speed", ["T1", "T2"]),
        ("P", "Peak power at half speed", ["L", "T3"]),
        ("W", "Gear window from the power", ["P", "T4"]),
        ("R", "Rotor inertia grows with N squared", ["T4", "T5"]),
        ("G", "Pick the gear ratio", ["W", "R"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "A wheel turns twice as fast as before. What happens to its kinetic energy?",
         "It grows four times", ["It grows two times", "It stays the same", "It grows eight times"],
         r"The kinetic energy $\tfrac12 J\omega^2$ grows with the square of the speed: $2^2 = 4$. "
         "The answer two times treats the energy as linear in the speed. "
         "If this was new, read [Pendulum dynamics](../robotics/17_pendulum_dynamics.py), section 2."),
        ("footing", "The curve y = x (1 - x) is zero at x = 0 and at x = 1. Where is its top?",
         "At x = 0.5", ["At x = 1", "At x = 0.25"],
         r"The slope $1 - 2x$ is zero at $x = 0.5$. The height of the top is $0.25$. "
         "The answer 0.25 mixes up the place of the top with its height. "
         "If this was new, read [Derivatives and Jacobians](../foundations/03_derivatives_jacobians.py), section 1."),
        ("footing", "For a > 0, when does a N² - b N + c = 0 have real roots?",
         "When b² ≥ 4ac", ["When b ≥ 4ac", "When b² ≤ 4ac", "For all a, b and c"],
         r"The roots are $(b \pm \sqrt{b^2 - 4ac})/(2a)$. They are real when the term under the root is not negative. "
         r"The answer $b^2 \le 4ac$ flips the sign test. "
         "If this was new, read [Pendulum dynamics](../robotics/17_pendulum_dynamics.py), section 3."),
        (1, "Where on its torque-speed line does a DC motor give its largest power?",
         "At half its no-load speed",
         ["At its no-load speed", "At stall, with zero speed", "At its point of best efficiency"],
         r"$P = T\,\omega$ (T3) is zero at both ends of the line, so the top lies between them. "
         r"The torque falls linearly, so the top sits at $\omega_0/2$. "
         "The best efficiency lies close to no load: a different point."),
        (1, "A motor stalls at 0.05 N m and spins freely at 1,000 rad/s. What is its largest power?",
         "12.5 W", ["50.0 W", "25.0 W"],
         r"At half speed the torque is half the stall torque: $P_{\max} = T_{\text{stall}}\,\omega_0/4 = 12.5$ W. "
         "The answer 50.0 W multiplies the two ends of the line. They never occur together."),
        (2, "The need asks for more power than η $P_{\\mathrm{max}}$. Which gear ratio delivers it?",
         "No ratio delivers it",
         ["A huge ratio delivers it", "A tiny ratio delivers it", "The middle ratio delivers it"],
         r"A gearbox trades speed for torque, but it adds no power (T3, T4). "
         r"So the window exists only when $T_{\text{req}}\,\omega_{\text{req}} \le \eta\,P_{\max}$. "
         "A huge ratio gives much torque only at a low output speed."),
        (2, "You raise the needed output speed. Where does the ratio with the largest margin move?",
         "To a lower ratio", ["To a higher ratio", "It stays where it is"],
         r"The best ratio is $N = \omega_0/(2\,\omega_{\text{req}})$. "
         "A faster need leaves less room to gear the motor down. "
         "The answer higher carries the rule for torque over to speed."),
        (3, "The gear ratio is 10. How large does the rotor inertia $J_{m}$ look at the output?",
         "100 times Jₘ", ["10 times Jₘ", "1/100 of Jₘ", "Exactly Jₘ"],
         r"The rotor turns 10 times faster than the output (T4). Its kinetic energy counts $10^2 = 100$ times (T5). "
         "The answer 10 times forgets that the speed enters squared."),
        (3, "The load has $J_{L}$ = 25 kg cm² and the rotor $J_{m}$ = 10 g cm². Which ratio gives the fastest start?",
         "N = 50", ["N = 2500", "N = 1.6"],
         r"$N^* = \sqrt{J_L/J_m} = \sqrt{25 \cdot 10^{-4} / 10^{-6}} = 50$. There $N^2 J_m$ equals $J_L$. "
         "The answer 2500 forgets the square root. The answer 1.6 mixes kg cm² with g cm²."),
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
def test_line_matches_the_steady_state_of_a_full_motor_run():
    # Independent route: an RK4 run of the electrical and mechanical equations with inductance and inertia,
    # from rest to its steady state under a constant load torque. The slow time constant is
    # jm R / kt^2 = 18 ms; the run lasts 0.8 s, about 44 of them, so the transient is below 1e-15 of w0.
    # The tolerance 1e-6 rad/s covers the RK4 error at dt = 20 us.
    m = example_motor()
    for load in (0.0, 0.01, 0.03):
        run = simulate_start(m["v"], m["r"], m["kt"], m["i0"], m["l"], m["jm"], 0.0, load, 0.8, 2e-5)
        line = motor_line(m["v"], m["r"], m["kt"], m["i0"])
        want = line["no_load"] * (1.0 - load / line["stall"])
        assert abs(float(run["w"][-1]) - want) < 1e-6
        assert abs(float(torque_at(run["w"][-1], m["v"], m["r"], m["kt"], m["i0"])) - load) < 1e-9


@app.function
def test_power_and_efficiency_peaks_match_a_grid_search():
    # Independent route: the largest value on a grid of 200,001 speeds. Grid step w_0 / 2e5, so the
    # peak speeds agree to 1e-5 of w_0 and the peak values to about 1e-10 (quadratic tops).
    for v, r, kt, i0 in [(12.0, 2.0, 0.012, 0.25), (6.0, 0.5, 0.03, 1.0), (24.0, 8.0, 0.05, 0.05)]:
        line = motor_line(v, r, kt, i0)
        w = np.linspace(0.0, line["no_load"], 200_001)
        p = torque_at(w, v, r, kt, i0) * w
        assert abs(float(w[np.argmax(p)]) / max_power(v, r, kt, i0)["omega"] - 1.0) < 1e-4
        assert abs(float(p.max()) / max_power(v, r, kt, i0)["power"] - 1.0) < 1e-8
        e = efficiency(w, v, r, kt, i0)
        best = max_efficiency(v, r, kt, i0)
        assert abs(float(e.max()) - best["eta"]) < 1e-8
        assert abs(float(w[np.argmax(e)]) - best["omega"]) < 1e-4 * line["no_load"]


@app.function
def test_gear_window_matches_a_brute_force_scan():
    # Independent route: test each ratio on a fine grid against the need. The first and last ratio that
    # pass lie within one grid step (1e-3) of the closed-form roots. The middle is the best ratio.
    m = example_motor()
    args = (m["v"], m["r"], m["kt"], m["i0"])
    for t_req, n_req, eta in [(0.4, 100.0, 0.7), (0.2, 300.0, 0.9), (1.0, 40.0, 0.6)]:
        w_req = rad_s(n_req)
        win = gear_window(t_req, w_req, eta, *args)
        grid = np.arange(1.0, 400.0, 1e-3)
        ok = output_torque(w_req, grid, eta, *args) >= t_req
        assert abs(float(grid[ok][0]) - win["low"]) < 2e-3
        assert abs(float(grid[ok][-1]) - win["high"]) < 2e-3
        margin = output_torque(w_req, grid, eta, *args) - t_req
        assert abs(float(grid[np.argmax(margin)]) - win["best"]) < 2e-3
        # The best ratio runs the motor at half its no-load speed.
        assert abs(win["best"] * w_req / motor_line(*args)["no_load"] - 0.5) < 1e-12


@app.function
def test_a_window_exists_exactly_when_the_power_fits():
    # Independent route: 2,000 random needs (seed 3) against a scan of the output torque over ratios.
    # The scan misses a window narrower than its step only when the need lies within 1e-6 of the limit;
    # such cases are skipped, so the test is deterministic for this seed.
    rng = np.random.default_rng(3)
    m = example_motor()
    args = (m["v"], m["r"], m["kt"], m["i0"])
    limit = max_power(*args)["power"]
    grid = np.linspace(0.5, 2000.0, 40_001)
    for _ in range(2000):
        eta = rng.uniform(0.3, 1.0)
        w_req = rad_s(rng.uniform(10.0, 600.0))
        t_req = rng.uniform(0.05, 3.0) * eta * limit / w_req
        if abs(t_req * w_req / (eta * limit) - 1.0) < 1e-2:
            continue
        exists = bool(np.any(output_torque(w_req, grid, eta, *args) >= t_req))
        assert exists == (gear_window(t_req, w_req, eta, *args) is not None)
        assert exists == (t_req * w_req <= eta * limit)


@app.function
def test_reflected_inertia_keeps_the_kinetic_energy():
    # Independent route: the energy of rotor and load at one speed, counted on each side of the gearbox.
    # 1/2 jm w_in^2 + 1/2 jl (w_in/n)^2 = 1/2 (jm + jl/n^2) w_in^2 = 1/2 (n^2 jm + jl) w_out^2.
    for jl, jm, n, w_in in [(5e-3, 1e-6, 30.0, 800.0), (1e-2, 4e-6, 70.0, 300.0)]:
        energy = 0.5 * jm * w_in**2 + 0.5 * jl * (w_in / n) ** 2
        assert abs(energy - 0.5 * (jm + jl / n**2) * w_in**2) < 1e-12 * energy
        assert abs(energy - 0.5 * (n * n * jm + jl) * (w_in / n) ** 2) < 1e-12 * energy


@app.function
def test_inertia_match_maximizes_the_start_acceleration():
    # Independent route: a grid search of the start acceleration over ratios, and a finite difference at n*.
    for jl, jm in [(5e-3, 1e-6), (2e-4, 3e-6), (1e-2, 1e-5)]:
        grid = np.linspace(0.1, 400.0, 400_000)
        acc = start_acceleration(grid, jl, jm, 0.8, 0.05)
        assert abs(float(grid[np.argmax(acc)]) / inertia_match(jl, jm) - 1.0) < 1e-3
        n, h = inertia_match(jl, jm), 1e-4
        slope = (start_acceleration(n + h, jl, jm, 0.8, 0.05) - start_acceleration(n - h, jl, jm, 0.8, 0.05)) / (2 * h)
        assert abs(slope) < 1e-6 * start_acceleration(n, jl, jm, 0.8, 0.05)


@app.function
def test_time_to_speed_matches_an_euler_run_and_a_scan():
    # Independent routes: (1) an explicit Euler run of (jl + n^2 jm) w' = eta n T(n w) until w passes the target,
    # with dt = tau / 20,000 (first-order error about 1e-4 of t); (2) a scan of time_to_speed over 20,001 ratios.
    m = example_motor()
    args = (m["v"], m["r"], m["kt"], m["i0"])
    jl, jm, eta, w_target = 5e-3, m["jm"], 0.7, rad_s(100.0)  # all three ratios can reach 100 rpm
    for n in (10.0, 40.0, 70.0):
        line = motor_line(*args)
        tau = (jl + n * n * jm) * line["no_load"] / (eta * n * n * line["stall"])
        dt, w, t = tau / 20_000, 0.0, 0.0
        while w < w_target and t < 50.0 * tau:
            w += dt * float(output_torque(w, n, eta, *args)) / (jl + n * n * jm)
            t += dt
        assert abs(t / time_to_speed(n, w_target, jl, jm, eta, *args) - 1.0) < 1e-3
    best = fastest_ratio(w_target, jl, jm, eta, *args)
    grid = np.linspace(1.0, motor_line(*args)["no_load"] / w_target * 0.999, 20_001)
    times = np.array([time_to_speed(n, w_target, jl, jm, eta, *args) for n in grid])
    assert abs(float(grid[np.argmin(times)]) - best["n"]) < 2.0 * (grid[1] - grid[0])
    assert best["time"] <= float(times.min()) + 1e-12


@app.function
def test_quiz_answers():
    # Footing: energy ratio 4 at twice the speed; the top of x (1 - x) at 0.5 (max_power of a unit line);
    # real roots exactly when b^2 >= 4ac (numpy roots of two quadratics).
    j, w = 3e-3, 40.0
    assert abs(0.5 * j * (2.0 * w) ** 2 / (0.5 * j * w**2) - 4.0) < 1e-12
    unit = max_power(1.0, 1.0, 1.0, 0.0)
    assert abs(unit["omega"] - 0.5) < 1e-12 and abs(unit["power"] - 0.25) < 1e-12
    assert np.all(np.isreal(np.roots([1.0, -3.0, 2.0])))   # 9 >= 8
    assert not np.any(np.isreal(np.roots([1.0, -2.0, 2.0])))  # 4 < 8
    # Section 1: the largest power at half the no-load speed, best efficiency closer to no load;
    # stall 0.05 N m and no-load 1,000 rad/s give 12.5 W (not 50 W, not 25 W).
    m = example_motor()
    args = (m["v"], m["r"], m["kt"], m["i0"])
    assert abs(max_power(*args)["omega"] / motor_line(*args)["no_load"] - 0.5) < 1e-12
    assert max_efficiency(*args)["omega"] > max_power(*args)["omega"]
    line = motor_line(10.0, 2.0, 0.01, 0.0)
    assert abs(line["stall"] - 0.05) < 1e-12 and abs(line["no_load"] - 1000.0) < 1e-9
    assert abs(max_power(10.0, 2.0, 0.01, 0.0)["power"] - 12.5) < 1e-9
    # Section 2: a need 10 % above eta P_max has no window; a faster need moves the best ratio down.
    eta, w_req = 0.7, rad_s(100.0)
    assert gear_window(1.1 * eta * max_power(*args)["power"] / w_req, w_req, eta, *args) is None
    assert gear_window(0.1, rad_s(200.0), eta, *args)["best"] < gear_window(0.1, rad_s(100.0), eta, *args)["best"]
    # Section 3: ratio 10 makes the rotor count 100 times (kinetic energy on both sides of the gearbox);
    # 25 kg cm^2 and 10 g cm^2 match at N = 50; mixing the units gives sqrt(2.5) = 1.6.
    jm, w_out = 1e-6, 30.0
    assert abs(0.5 * jm * (10.0 * w_out) ** 2 / (0.5 * jm * w_out**2) - 100.0) < 1e-9
    assert abs(start_acceleration(10.0, 0.0, jm, 1.0, 1.0) - 10.0 / (100.0 * jm)) < 1e-6
    assert abs(inertia_match(25e-4, 1e-6) - 50.0) < 1e-9
    assert abs(inertia_match(25.0, 10.0) - 1.6) < 0.05 and abs(inertia_match(25e-4, 1e-6) ** 2 - 2500.0) < 1e-6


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
    WEIGHT = {"light": "#a23b78", "dark": "#f08bc2"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    return DATA, MODEL, ObservablePlot, STATE, TangleLatex, WEIGHT, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Motor and gearbox: the torque-speed line, power and the gear ratio

    A ball-bot balances on a ball with three motors.
    Each motor must push hard enough to catch a falling body, and turn fast enough to chase the ball.
    A gear ratio trades speed for torque, so one ratio must satisfy both needs.
    This notebook finds that ratio from the torque-speed line of a DC motor.

    | Where this idea lives in the repository | File |
    |---|---|
    | Torque-speed limit and reflected rotor inertia (armature) of a humanoid joint | [`integrations/asimov_1/actuators.py`](../../integrations/asimov_1/actuators.py) |
    | The torque limits and the armature compared with the manual of the robot | [`integrations/asimov_1/README.md`](../../integrations/asimov_1/README.md) |
    | The body that the motors must catch: notebook 03 of this folder | [`03_planar_dynamics.py`](03_planar_dynamics.py) |
    | The heat of a motor winding: notebook 02 of this folder | [`02_motor_heat.py`](02_motor_heat.py) |

    The course behind this folder is ROB 311 of Michigan Robotics, "How to build robots and make them move"
    ([github.com/michiganrobotics/rob311](https://github.com/michiganrobotics/rob311)).
    The course material is GPL-3.0. This notebook copies none of it: the text and the code are our own.
    Numbers from the course carry their lecture and page.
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
    ## 1. The torque-speed line

    How much torque does a motor give at a given speed? The ball-bot needs both, so we need the link.
    A DC motor turns current into torque, $T = k_t\,i$, and speed into a back voltage $k_t\,\omega$ (T1).
    Kirchhoff's law (T2) closes the loop through the winding.
    At steady state the supply voltage drives the current through the winding resistance against this back voltage:
    $v = i R + k_t\,\omega$.
    A faster motor has a larger back voltage, so less current flows and the torque falls.
    Part of the torque pays for friction inside the motor. Its size is $k_t\,i_0$, with the no-load current $i_0$.
    Together these give a straight line from the stall torque at $\omega = 0$ to the no-load speed at $T = 0$:

    $$T(\omega) = T_{\text{stall}}\,\Big(1 - \frac{\omega}{\omega_0}\Big),\quad T_{\text{stall}} = k_t\Big(\frac{v}{R} - i_0\Big),\quad \omega_0 = \frac{v - R\,i_0}{k_t}.$$

    The mechanical power $P = T\,\omega$ (T3) is zero at both ends of the line.
    Sources: ROB 311 Lecture 2, p. 12 (the two motor equations), p. 14 (stall torque, no-load speed) and p. 15 (power).
    The start values come from the catalog of the 12 V motor that the course uses (Lecture 11, p. 16).
    It lists 5.5 A at stall, 0.2 A without load, and 10,000 rpm before the gearbox.
    From these, $R = v/i_{\text{stall}}$ and $k_t = (v - R\,i_0)/\omega_0$.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, STATE, TangleLatex, mo):
    _m = example_motor()
    line_formula = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"i &= \big(\note{volt}{\tangle{v}} - \note{kt}{\tangle{kt}} \cdot \omega\big)\,/\,\note{res}{\tangle{r}} \\"
                r"T &= \tangle{kt} \cdot \big(i - \note{fric}{\tangle{i0}}\big)"
                r"\end{aligned}"
            ),
            parameters={
                "v": {"value": _m["v"], "min_value": 3.0, "max_value": 24.0, "step": 0.5, "digits": 1, "color": STATE},
                "kt": {"value": _m["kt"], "min_value": 0.004, "max_value": 0.05, "step": 0.0005, "digits": 4, "color": MODEL},
                "r": {"value": _m["r"], "min_value": 0.5, "max_value": 8.0, "step": 0.1, "digits": 1, "color": MODEL},
                "i0": {"value": _m["i0"], "min_value": 0.05, "max_value": 1.0, "step": 0.05, "digits": 2, "color": MODEL},
            },
            notes={
                "volt": "supply voltage in V",
                "kt": "torque constant in N m/A",
                "res": "winding resistance in Ω",
                "fric": "no-load current in A: friction",
            },
            theme="light",
        )
    )
    return (line_formula,)


@app.cell(hide_code=True)
def _(ObservablePlot, line_formula, mo):
    _v, _v0 = line_formula.values, line_formula.committed_values
    _args = (_v["v"], _v["r"], _v["kt"], _v["i0"])
    _args0 = (_v0["v"], _v0["r"], _v0["kt"], _v0["i0"])
    _line, _line0 = motor_line(*_args), motor_line(*_args0)
    _pmax, _emax = max_power(*_args), max_efficiency(*_args)
    line_live = {"line": _line, "pmax": _pmax, "emax": _emax, "args": _args}
    _w = np.linspace(0.0, max(_line["no_load"], 0.0), 121)
    _w0 = np.linspace(0.0, max(_line0["no_load"], 0.0), 121)
    _rows = [{"n": rpm(w), "t": 1e3 * float(torque_at(w, *_args))} for w in _w]
    _rows0 = [{"n": rpm(w), "t": 1e3 * float(torque_at(w, *_args0))} for w in _w0]
    _marks = [
        {"n": 0.0, "t": 1e3 * _line["stall"], "label": "stall", "left": True},
        {"n": rpm(_line["no_load"]), "t": 0.0, "label": "no load", "left": False},
        {"n": rpm(_pmax["omega"]), "t": 1e3 * float(torque_at(_pmax["omega"], *_args)), "label": "max power", "left": True},
        {"n": rpm(_emax["omega"]), "t": 1e3 * float(torque_at(_emax["omega"], *_args)), "label": "max efficiency", "left": False},
    ]
    _y_top = 1.2 * max(_line["stall"], _line0["stall"], 1e-6) * 1e3
    _line_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 56, marginRight: 16,
            x: { label: "motor speed (rpm)", grid: true },
            y: { label: "torque (mN m)", domain: [0, ytop], grid: true },
            marks: [
                Plot.line(before, { x: "n", y: "t", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(now, { x: "n", y: "t", stroke: "#246bce", strokeWidth: 2.5 }),
                Plot.dot(marks, { x: "n", y: "t", r: 5, fill: "#222222" }),
                Plot.text(marks.filter((d) => d.left), { x: "n", y: "t", text: "label", dx: 8, dy: -10, textAnchor: "start", fill: "#222222", fontSize: 12 }),
                Plot.text(marks.filter((d) => !d.left), { x: "n", y: "t", text: "label", dx: -8, dy: -10, textAnchor: "end", fill: "#222222", fontSize: 12 }),
            ],
        })
        """,
        variables={"now": _rows, "before": _rows0 if _v0 != _v else [], "marks": _marks, "ytop": _y_top},
        width=460,
        height=300,
    )
    _share = [
        {"n": rpm(w), "value": 100.0 * float(torque_at(w, *_args)) * w / _pmax["power"], "what": "power, % of max"}
        for w in _w
    ] + [
        {"n": rpm(w), "value": 100.0 * float(efficiency(w, *_args)), "what": "efficiency, %"}
        for w in _w
    ]
    _share_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 46, marginRight: 16,
            x: { label: "motor speed (rpm)", grid: true },
            y: { label: "percent", domain: [0, 105], grid: true },
            color: { domain: ["power, % of max", "efficiency, %"], range: ["#246bce", "#444444"], legend: true },
            marks: [
                Plot.line(rows, { x: "n", y: "value", stroke: "what", strokeWidth: 2 }),
            ],
        })
        """,
        variables={"rows": _share},
        width=340,
        height=300,
    )
    mo.vstack(
        [
            line_formula,
            mo.hstack([_line_plot, _share_plot], justify="start", gap=1),
            mo.md(
                r"""
                Left: the torque-speed line in blue, with its four marked points.
                While you drag, the dashed gray line keeps the motor from before the drag.
                Right: the mechanical power as a share of its maximum, and the efficiency $T\omega/(v\,i)$.
                """
            ),
        ],
        gap=0.6,
    )
    return (line_live,)


@app.cell(hide_code=True)
def _(line_formula, line_live, mo):
    _l, _p, _e = line_live["line"], line_live["pmax"], line_live["emax"]
    mo.md(rf"""
    **Analogy.** A motor is like a cyclist in one gear.
    Pushing a stuck pedal gives the most force and no speed.
    Spinning with no load gives the most speed and no force.
    The useful work comes in between.

    **Do.** Predict first, then drag to check:

    1. Double the voltage $v$. Which end of the line moves: the stall torque, the no-load speed, or both?
    2. Double $k_t$. Does the motor get stronger, faster, or both?
    3. Raise the friction current $i_0$. Where does the best efficiency move?

    **Observe.** This motor stalls at $T_{{\text{{stall}}}} = {num(1e3 * _l["stall"], 1)}$ mN m.
    It spins freely at $\omega_0 = {num(rpm(_l["no_load"]), 0)}$ rpm.
    The largest power is ${num(_p["power"], 2)}$ W at ${num(rpm(_p["omega"]), 0)}$ rpm, half the no-load speed.
    The best efficiency is ${num(100 * _e["eta"], 1)}$ % at ${num(rpm(_e["omega"]), 0)}$ rpm.
    It needs the current $\sqrt{{i_0\,i_{{\text{{stall}}}}}} = {num(_e["current"], 2)}$ A.
    At stall the winding draws $v/R = {num(_l["i_stall"], 2)}$ A from the {num(line_formula.values["v"], 1)} V supply.
    The motor then turns all this power into heat. Notebook 02 follows such heat in a second motor.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_line = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_line])
    return (check_line,)


@app.cell(hide_code=True)
def _(check_line, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_line.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. The gear window: which ratios deliver the need

    A load needs the torque $T_{\text{req}}$ at the speed $\omega_{\text{req}}$.
    Section 1 tells what the bare motor gives. Which gear ratio between the two delivers the need?
    A gearbox with ratio $N$ makes the output turn $N$ times slower than the motor (T4).
    It passes the share $\eta$ of the power (T4). Power is torque times speed (T3).
    The output turns $N$ times slower, so it gets the share $\eta$ of the motor torque, times $N$.
    The output line is $T_{\text{out}}(\omega_{\text{out}}) = \eta\,N\,T(N\,\omega_{\text{out}})$.
    The ratios that deliver the need solve a quadratic inequality in $N$.
    They form a window $N_{\text{low}} \le N \le N_{\text{high}}$.
    A low ratio gives too little torque; a high ratio runs the motor past its no-load speed.
    A gearbox adds no power, so the window exists only when $T_{\text{req}}\,\omega_{\text{req}} \le \eta\,P_{\max}$.
    The widget uses the motor of section 1.
    Sources: ROB 311 Lecture 2, pp. 5 to 7 (ratio and efficiency; typical $\eta$ is 0.8 to 0.95).
    Lecture 3, pp. 17 to 21, specs the ball-bot motor from a planned motion. Lecture 11, p. 16 shows the chosen 70:1 ratio.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, TangleLatex, WEIGHT, mo):
    gear_formula = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"T_{\text{req}} &= \note{treq}{\tangle{treq}}\ \text{N m at}\ \omega_{\text{req}} = \note{wreq}{\tangle{wreq}}\ \text{rpm} \\"
                r"T_{\text{out}} &= \note{eta}{\tangle{eta}} \cdot \note{ratio}{\tangle{n}} \cdot T(\tangle{n}\,\omega_{\text{out}})"
                r"\end{aligned}"
            ),
            parameters={
                "eta": {"value": 0.7, "min_value": 0.3, "max_value": 1.0, "step": 0.05, "digits": 2, "color": WEIGHT},
                "n": {"value": 30.0, "min_value": 1.0, "max_value": 150.0, "step": 1.0, "digits": 0, "color": MODEL},
                "treq": {"value": 0.4, "min_value": 0.05, "max_value": 2.0, "step": 0.05, "digits": 2, "color": DATA},
                "wreq": {"value": 100.0, "min_value": 10.0, "max_value": 500.0, "step": 10.0, "digits": 0, "color": DATA},
            },
            notes={
                "eta": "gearbox efficiency",
                "ratio": "gear ratio",
                "treq": "torque the load needs",
                "wreq": "output speed the load needs",
            },
            theme="light",
        )
    )
    return (gear_formula,)


@app.cell(hide_code=True)
def _(ObservablePlot, gear_formula, line_live, mo):
    _args = line_live["args"]
    _g = gear_formula.values
    _w_req = rad_s(_g["wreq"])
    _win = gear_window(_g["treq"], _w_req, _g["eta"], *_args)
    _no_load = line_live["line"]["no_load"]
    _have = float(output_torque(_w_req, _g["n"], _g["eta"], *_args))
    gear_live = {"win": _win, "have": _have, "w_req": _w_req}

    def _output_rows(n, label):
        top = _no_load / n
        return [{"n": rpm(w), "t": float(output_torque(w, n, _g["eta"], *_args)), "which": label}
                for w in np.linspace(0.0, top, 60)]

    _lines = _output_rows(_g["n"], "chosen N")
    if _win is not None:
        _lines += _output_rows(_win["low"], "window edge") + _output_rows(_win["high"], "window edge 2")
    _x_top = 1.6 * _g["wreq"]
    _line_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 50, marginRight: 16,
            x: { label: "output speed (rpm)", domain: [0, xtop], grid: true },
            y: { label: "output torque (N m)", domain: [0, ytop], grid: true },
            marks: [
                Plot.line(lines.filter((d) => d.which !== "chosen N"), { x: "n", y: "t", z: "which", stroke: "#888888", strokeDasharray: "4,4", clip: true }),
                Plot.line(lines.filter((d) => d.which === "chosen N"), { x: "n", y: "t", stroke: "#246bce", strokeWidth: 2.5, clip: true }),
                Plot.dot(need, { x: "n", y: "t", r: 6, fill: "#147a68" }),
                Plot.text(need, { x: "n", y: "t", text: () => "need", dx: 9, textAnchor: "start", fill: "#147a68" }),
            ],
        })
        """,
        variables={
            "lines": _lines,
            "need": [{"n": _g["wreq"], "t": _g["treq"]}],
            "xtop": _x_top,
            "ytop": 2.2 * _g["treq"],
        },
        width=420,
        height=300,
    )
    _top = 1.25 * _no_load / _w_req
    _ns = np.linspace(1.0, max(_top, 2.0), 160)
    _margin = [{"n": float(n), "m": float(output_torque(_w_req, n, _g["eta"], *_args)) - _g["treq"]} for n in _ns]
    _band = [] if _win is None else [{"x1": _win["low"], "x2": _win["high"]}]
    _margin_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 50, marginRight: 16,
            x: { label: "gear ratio N", grid: true },
            y: { label: "torque margin at the need (N m)", grid: true },
            marks: [
                Plot.rectX(band, { x1: "x1", x2: "x2", fill: "#147a68", fillOpacity: 0.12 }),
                Plot.ruleY([0], { stroke: "#444444" }),
                Plot.line(rows, { x: "n", y: "m", stroke: "#222222", strokeWidth: 2 }),
                Plot.ruleX([chosen], { stroke: "#246bce", strokeWidth: 2 }),
            ],
        })
        """,
        variables={"rows": _margin, "band": _band, "chosen": _g["n"]},
        width=360,
        height=300,
    )
    mo.vstack(
        [
            gear_formula,
            mo.hstack([_line_plot, _margin_plot], justify="start", gap=1),
            mo.md(
                r"""
                Left: the output line of the chosen ratio in blue; the gray dashed lines are the two window edges.
                The green dot is the need.
                Right: the output torque at the needed speed minus the needed torque, for each ratio.
                The green band is the window, and the blue rule is the chosen ratio.
                """
            ),
        ],
        gap=0.6,
    )
    return (gear_live,)


@app.cell(hide_code=True)
def _(gear_formula, gear_live, line_live, mo):
    _g, _win = gear_formula.values, gear_live["win"]
    _need_power = _g["treq"] * gear_live["w_req"]
    _limit = _g["eta"] * line_live["pmax"]["power"]
    _text = mo.md(rf"""
    **Analogy.** A bicycle gear works the same way.
    A low gear climbs a steep hill but cannot go fast.
    A high gear goes fast but stalls on the hill.
    A hill climbed at speed needs a gear in between, and enough legs.

    **Do.** Predict first, then drag to check:

    1. Raise the needed speed. Does the window move to lower or to higher ratios?
    2. Raise the needed torque until the window closes. Which product sets the limit?
    3. Lower the gearbox efficiency $\eta$. Does the window grow or shrink?

    **Observe.** The need asks for ${num(_need_power, 2)}$ W at the output.
    The motor can give at most $\eta\,P_{{\max}} = {num(_limit, 2)}$ W through this gearbox.
    """)
    if _win is None:
        _window = mo.md(r"""
        This is more than the motor can give, so no ratio works. Choose a stronger motor or lower the need.
        """)
    else:
        _ok = "lies inside" if _win["low"] <= _g["n"] <= _win["high"] else "lies outside"
        _window = mo.md(rf"""
        The window runs from $N = {num(_win["low"], 1)}$ to $N = {num(_win["high"], 1)}$.
        The middle ratio $N = {num(_win["best"], 1)}$ gives the largest margin.
        There the motor runs at half its no-load speed.
        The chosen ratio $N = {_g["n"]:.0f}$ {_ok} the window.
        It gives ${num(gear_live["have"], 2)}$ N m at the needed speed, against the needed ${num(_g["treq"], 2)}$ N m.
        """)
    mo.vstack([_text, _window], gap=0)
    return


@app.cell(hide_code=True)
def _(mo):
    check_window = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_window])
    return (check_window,)


@app.cell(hide_code=True)
def _(check_window, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_window.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    _b = ballbot_load()
    mo.md(rf"""
    ## 3. Reflected inertia: the rotor becomes part of the load

    Section 2 asked for a steady speed. But each motor must also start fast to catch a falling body.
    How fast does the output speed up from rest? The rotor must speed up too, through the gearbox.
    A gearbox thus changes how heavy the rotor feels.
    The rotor turns $N$ times faster than the output (T4), so its kinetic energy grows by $N^2$ (T5).
    Seen from the output, the rotor inertia $J_m$ looks like $N^2 J_m$.
    From rest, the output then accelerates at
    $\ddot\theta_{{\text{{out}}}} = \eta\,N\,T_{{\text{{stall}}}}\,/\,(J_L + N^2 J_m)$.
    This start acceleration is largest at $N^* = \sqrt{{J_L/J_m}}$, where the rotor and the load have equal inertia.
    The widget also finds the ratio that reaches the needed speed of section 2 in the shortest time.
    Source: ROB 311 Lecture 3, p. 5 (kinetic energy of a geared load).
    The start value of $J_L$ lets one wheel carry the whole robot: $m\,r_w^2$.
    Here $m$ = {_b["mass"]:.2f} kg and $r_w$ = {1e3 * _b["r_w"]:.1f} mm.
    The masses come from Lecture 3, p. 14, and the wheel radius from Lecture 19, p. 36. $J_m$ is an example value.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, mo):
    inertia_formula = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"J_L &= \note{load}{\tangle{jl}}\ \text{kg cm}^2,\quad J_m = \note{rotor}{\tangle{jm}}\ \text{g cm}^2 \\"
                r"J_{\text{out}} &= J_L + \note{ratio}{\tangle{n}}^2 \cdot J_m"
                r"\end{aligned}"
            ),
            parameters={
                "jl": {"value": round(1e4 * ballbot_load()["j"]), "min_value": 5.0, "max_value": 300.0, "step": 5.0, "digits": 0, "color": MODEL},
                "jm": {"value": 10.0, "min_value": 2.0, "max_value": 60.0, "step": 1.0, "digits": 0, "color": MODEL},
                "n": {"value": 30.0, "min_value": 1.0, "max_value": 150.0, "step": 1.0, "digits": 0, "color": MODEL},
            },
            notes={
                "load": "load inertia at the output",
                "rotor": "rotor inertia of the motor",
                "ratio": "gear ratio",
            },
            theme="light",
        )
    )
    return (inertia_formula,)


@app.cell(hide_code=True)
def _(ObservablePlot, gear_formula, gear_live, inertia_formula, line_live, mo):
    _q = inertia_formula.values
    _jl, _jm = 1e-4 * _q["jl"], 1e-7 * _q["jm"]  # kg cm^2 and g cm^2 to kg m^2
    _eta, _w = gear_formula.values["eta"], gear_live["w_req"]
    _args = line_live["args"]
    _stall, _no_load = line_live["line"]["stall"], line_live["line"]["no_load"]
    _match = inertia_match(_jl, _jm)
    _fast = fastest_ratio(_w, _jl, _jm, _eta, *_args)
    _time = time_to_speed(_q["n"], _w, _jl, _jm, _eta, *_args)
    inertia_live = {"match": _match, "fast": _fast, "time": _time,
                    "acc": start_acceleration(_q["n"], _jl, _jm, _eta, _stall),
                    "acc_best": start_acceleration(_match, _jl, _jm, _eta, _stall),
                    "share": _q["n"] ** 2 * _jm / (_jl + _q["n"] ** 2 * _jm)}
    _top = min(_no_load / _w, 3.0 * max(_match, _fast["n"], _q["n"]))
    _ns = np.linspace(1.0, _top * 0.995, 200)
    _acc_best = inertia_live["acc_best"]
    _rows = [{"n": float(n), "v": 100.0 * start_acceleration(n, _jl, _jm, _eta, _stall) / _acc_best, "what": "start acceleration, % of best"}
             for n in _ns]
    _times = [(float(n), time_to_speed(n, _w, _jl, _jm, _eta, *_args)) for n in _ns]
    _rows += [{"n": n, "v": 100.0 * _fast["time"] / t, "what": "speed of reaching the need, % of best"}
              for n, t in _times if math.isfinite(t)]
    _plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 46, marginRight: 16,
            x: { label: "gear ratio N", grid: true },
            y: { label: "percent of the best ratio", domain: [0, 105], grid: true },
            color: { domain: ["start acceleration, % of best", "speed of reaching the need, % of best"], range: ["#222222", "#6f5cbd"], legend: true },
            marks: [
                Plot.line(rows, { x: "n", y: "v", stroke: "what", strokeWidth: 2 }),
                Plot.ruleX([chosen], { stroke: "#246bce", strokeWidth: 2 }),
            ],
        })
        """,
        variables={"rows": _rows, "chosen": _q["n"]},
        width=560,
        height=300,
    )
    mo.vstack(
        [
            inertia_formula,
            _plot,
            mo.md(
                r"""
                Black: the start acceleration of the load, as a share of its value at $N^*$.
                Purple: how fast each ratio reaches the needed speed of section 2, as a share of the fastest ratio.
                The blue rule is the chosen ratio. The purple curve ends where the ratio cannot reach the needed speed.
                """
            ),
        ],
        gap=0.6,
    )
    return (inertia_live,)


@app.cell(hide_code=True)
def _(inertia_formula, inertia_live, mo):
    _live, _q = inertia_live, inertia_formula.values
    _time = "never" if not math.isfinite(_live["time"]) else f"after {num(1e3 * _live['time'], 0)} ms"
    mo.md(rf"""
    **Analogy.** A flywheel on the pedals of a bicycle makes every start slow.
    A high gear spins the flywheel fast, so it eats most of your push.

    **Do.** Predict first, then drag to check:

    1. Raise the ratio $N$ far above $N^*$. Who takes most of the torque: the load or the rotor?
    2. Make the rotor four times heavier. How does $N^*$ change?
    3. Is the fastest ratio to the needed speed below or above $N^*$? Why?

    **Observe.** The inertias match at $N^* = \sqrt{{J_L/J_m}} = {num(_live["match"], 1)}$.
    With $N = {_q["n"]:.0f}$ the rotor takes {num(100 * _live["share"], 0)} % of the inertia at the output.
    The start acceleration is {num(100 * _live["acc"] / _live["acc_best"], 0)} % of its best value.
    The load reaches the needed speed {_time}.
    The fastest ratio is $N = {num(_live["fast"]["n"], 1)}$, with {num(1e3 * _live["fast"]["time"], 0)} ms.
    It lies below $N^*$: near the needed speed, a high ratio runs into the no-load speed of the motor.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_inertia = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_inertia])
    return (check_inertia,)


@app.cell(hide_code=True)
def _(check_inertia, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_inertia.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: the torque-speed line and its two best points": mo.md(r"""
            Why start from the voltage loop? Kirchhoff's law (T2) ties the current to the speed.
            At steady state the inductance carries no voltage, so $v = i R + k_t\,\omega$ and $i = (v - k_t\omega)/R$.
            The shaft gives $T = k_t\,i - k_t\,i_0$ (T1). Insert $i$:

            $$T(\omega) = \frac{k_t}{R}\,(v - k_t\,\omega) - k_t\,i_0 = T_{\text{stall}}\Big(1 - \frac{\omega}{\omega_0}\Big).$$

            Why look for the top of the power? It limits every load that a gearbox can serve (section 2).
            The power $P = T_{\text{stall}}\,\omega\,(1 - \omega/\omega_0)$ (T3) is a parabola with its top at $\omega_0/2$.
            Its height is $T_{\text{stall}}\,\omega_0/4$.
            Why use the current for the efficiency? Both powers are simple in $i$: $v\,i$ in, $k_t (i - i_0)\,\omega$ out.
            Write everything with the current $i$ and $i_s = v/R$:
            $\eta = (i - i_0)(i_s - i)/(i_s\,i)$. Set $d\eta/di = 0$: $i^2 = i_0\,i_s$.
            So $\eta_{\max} = (1 - \sqrt{i_0/i_s})^2$.
            The tests `test_line_matches_the_steady_state_of_a_full_motor_run` and
            `test_power_and_efficiency_peaks_match_a_grid_search` check these steps.
            """),
            "Derivation: the gear window": mo.md(r"""
            Why a quadratic in $N$? The gearbox multiplies the torque by $\eta N$ (T4).
            The motor speed $N\omega_{\text{req}}$ lowers the torque along the line of section 1.
            The output torque at the needed speed is $\eta\,N\,T_{\text{stall}}\,(1 - N\omega_{\text{req}}/\omega_0)$.
            It must reach $T_{\text{req}}$:

            $$a\,N^2 - b\,N + T_{\text{req}} \le 0,\qquad a = \frac{\eta\,T_{\text{stall}}\,\omega_{\text{req}}}{\omega_0},\quad b = \eta\,T_{\text{stall}}.$$

            Real roots exist when $b^2 \ge 4 a T_{\text{req}}$.
            That reads $T_{\text{req}}\,\omega_{\text{req}} \le \eta\,T_{\text{stall}}\,\omega_0/4 = \eta\,P_{\max}$.
            The margin is largest at the middle $N = b/(2a) = \omega_0/(2\,\omega_{\text{req}})$.
            There the motor turns at $\omega_0/2$, its point of maximum power.
            The tests `test_gear_window_matches_a_brute_force_scan` and `test_a_window_exists_exactly_when_the_power_fits` check these steps.
            """),
            "Derivation: reflected inertia and the fastest ratio": mo.md(r"""
            Why count energy? Rotor and load turn at two speeds, but their kinetic energies (T5) add.
            The rotor turns at $N\,\omega_{\text{out}}$ (T4). The kinetic energy of rotor and load is
            $\tfrac12 J_m (N\omega_{\text{out}})^2 + \tfrac12 J_L\,\omega_{\text{out}}^2 = \tfrac12 (J_L + N^2 J_m)\,\omega_{\text{out}}^2$.
            So the output sees the inertia $J_L + N^2 J_m$.
            From rest, $\ddot\theta_{\text{out}} = \eta N T_{\text{stall}}/(J_L + N^2 J_m)$.
            Why does a best ratio exist? A larger $N$ adds torque, but the rotor inertia grows faster.
            The derivative in $N$ is zero at $N^2 J_m = J_L$.
            Why the whole line? Close to the needed speed, the motor torque falls (section 1).
            On the whole line, $(J_L + N^2 J_m)\,\dot\omega = \eta N T_{\text{stall}}(1 - N\omega/\omega_0)$ is a first-order lag.
            It approaches $\omega_0/N$ with the time constant $\tau = (J_L + N^2 J_m)\,\omega_0/(\eta N^2 T_{\text{stall}})$.
            So the time to the speed $\omega_{\text{req}}$ is $t = \tau \ln\big(1/(1 - N\omega_{\text{req}}/\omega_0)\big)$.
            The tests `test_reflected_inertia_keeps_the_kinetic_energy`, `test_inertia_match_maximizes_the_start_acceleration`
            and `test_time_to_speed_matches_an_euler_run_and_a_scan` check these steps.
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

            **Teach back.** The example motor must give ${num(_n["t_req"], 1)}$ N m at {_n["n_req"]:.0f} rpm through a gearbox with $\eta = {num(_n["eta"], 1)}$.
            A friend picks a huge ratio, "for the most torque".
            Explain why this fails, and which ratio you pick. Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(rf"""
            A large ratio gives much torque only at a low output speed.
            At {_n["n_req"]:.0f} rpm the motor must turn $N$ times faster, and its torque falls along the line.
            With $N = {num(_n["big"], 0)}$ the output gives only ${num(_n["big_torque"], 2)}$ N m at the needed speed.
            The window runs from $N = {num(_n["low"], 1)}$ to $N = {num(_n["high"], 1)}$.
            Pick the middle, $N = {num(_n["best"], 1)}$: it gives ${num(_n["best_torque"], 2)}$ N m.
            Then the motor turns at {num(_n["motor_rpm"], 0)} rpm, half its no-load speed, where it gives its largest power.
            """)}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread section 2 and the derivation of the gear window.
            Then read the torque-speed limit in [`integrations/asimov_1/actuators.py`](../../integrations/asimov_1/actuators.py).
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
