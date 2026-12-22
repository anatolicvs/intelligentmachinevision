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
def course_ballbot():
    """Planar ball-bot and drive of notebook 07 (SI units).

    Body, ball and wheel: ROB 311 Lecture 3, p. 14 and Lecture 12, p. 18.
    Drive: the 70:1 gear motor of Lecture 11, p. 16 (2.65 N m stall and 150 rpm at the wheel), contact angle 45 deg.
    """
    return {
        "m_k": 0.62, "r_k": 0.11925, "i_k": 0.004,
        "m_w": 0.29, "r_w": 0.0478, "i_w": 0.001,
        "m_a": 1.71, "l": 0.23, "i_a": 0.01, "g": 9.81,
        "t_s": 27.0 * 9.81 / 100.0, "w0": 150.0 * 2.0 * math.pi / 60.0, "alpha": math.radians(45.0),
    }


@app.function
def our_gains():
    """Gains of this notebook in planar duty units.

    K_p = 9 and the clips +-0.6 (balance) and +-0.4 (steering) follow the ROB 311 Lecture 24 demo.
    K_d = 0.4 and K_v = 0.35 are our choice: with them the slowest mode of notebook 07's loop decays at 1.3 1/s.
    """
    return {"kp": 9.0, "kd": 0.4, "kv": 0.35, "lim_bal": 0.6, "lim_steer": 0.4, "rate": 200.0, "delay": 1}


@app.function
def back_emf_gain(p):
    """k_e of the planar drive T = T_s (D - k_e (phi' - theta')), from notebook 07 (s/rad)."""
    return 1.5 * math.cos(p["alpha"]) ** 2 * p["r_k"] / p["r_w"] / p["w0"]


@app.function
def mass_terms(theta, p):
    """m11, m12(theta), m22 and gamma of the planar model (Fankhauser and Gwerder 2010, eq. 2.22)."""
    rk, rw = p["r_k"], p["r_w"]
    rt = rk + rw
    gamma = p["l"] * p["m_a"] + rt * p["m_w"]
    m11 = (p["m_k"] + p["m_w"] + p["m_a"]) * rk**2 + p["i_k"] + (rk / rw) ** 2 * p["i_w"]
    m12 = -rk * rt / rw**2 * p["i_w"] + gamma * rk * math.cos(theta)
    m22 = rt**2 / rw**2 * p["i_w"] + p["i_a"] + p["m_a"] * p["l"] ** 2 + p["m_w"] * rt**2
    return m11, m12, m22, gamma


@app.function
def linear_model(p, k_e):
    """A and B at the upright pose for x = (phi, theta, phi', theta') with the planar duty as input."""
    m11, m12, m22, gamma = mass_terms(0.0, p)
    minv = np.linalg.inv(np.array([[m11, m12], [m12, m22]]))
    e = np.array([1.0, -1.0])
    b = p["r_k"] / p["r_w"] * p["t_s"]
    a = np.zeros((4, 4))
    a[0, 2] = a[1, 3] = 1.0
    a[2:, :2] = minv @ np.array([[0.0, 0.0], [0.0, p["g"] * gamma]])
    a[2:, 2:] = -minv @ (b * k_e * np.outer(e, e))
    bb = np.zeros(4)
    bb[2:] = b * (minv @ e)
    return a, bb


@app.function
def discretize(a, b, dt):
    """Exact zero-order-hold sampling via the exponential of [[A, B], [0, 0]] dt (scaling and squaring, 16 Taylor terms)."""
    n = len(a)
    z = np.zeros((n + 1, n + 1))
    z[:n, :n], z[:n, n] = a, b
    z = z * dt
    s = max(0, int(math.ceil(math.log2(float(np.abs(z).sum(axis=1).max())))) + 1)
    y = z / 2.0**s
    e, term = np.eye(n + 1), np.eye(n + 1)
    for k in range(1, 17):
        term = term @ y / k
        e = e + term
    for _ in range(s):
        e = e @ e
    return e[:n, :n], e[:n, n]


@app.function
def steering_duty(theta, dtheta, dphi, dphi_ref, g, ff=1.0, deadband=0.0, cutoff=math.inf, k_e=0.0):
    """Planar duty of the parallel structure: balance part plus steering part, each clipped on its own.

    balance = clip(K_p theta + K_d theta', +-lim_bal).
    steering = clip(K_v (phi' - phi'_ref) + ff k_e phi'_ref, +-lim_steer), but zero when both the set point and the
    measured ball rate lie inside the deadband, and zero when |theta| > cutoff (ROB 311 Lecture 24, p. 23, and its demo code).
    """
    bal = max(-g["lim_bal"], min(g["lim_bal"], g["kp"] * theta + g["kd"] * dtheta))
    if abs(theta) > cutoff or (abs(dphi_ref) <= deadband and abs(dphi) <= deadband):
        return bal, 0.0
    steer = g["kv"] * (dphi - dphi_ref) + ff * k_e * dphi_ref
    return bal, max(-g["lim_steer"], min(g["lim_steer"], steer))


@app.function
def run_plane(refs, g, p, x0=(0.0, 0.0, 0.0, 0.0), ff=1.0, deadband=0.0, cutoff=math.inf, stop=True):
    """Sampled run of one plane on the linear model with the clips, the delay of g["delay"] samples and a ball-rate
    set point per sample (rad/s). Stops early when the speed passes 3 m/s or the lean passes 15 deg (outside the model).
    """
    k_e = back_emf_gain(p)
    a, b = linear_model(p, k_e)
    ad, bd = discretize(a, b, 1.0 / g["rate"])
    x = np.array(x0, dtype=float)
    queue = [0.0] * g["delay"]
    xs, parts = [x.copy()], []
    for ref in refs:
        bal, steer = steering_duty(x[1], x[3], x[2], ref, g, ff, deadband, cutoff, k_e)
        queue.append(bal + steer)
        x = ad @ x + bd * queue.pop(0)
        xs.append(x.copy())
        parts.append((bal, steer))
        if stop and (abs(p["r_k"] * x[2]) > 3.0 or abs(x[1]) > math.radians(15.0)):
            break
    xs = np.array(xs)
    return {"t": np.arange(len(xs)) / g["rate"], "pos": p["r_k"] * xs[:, 0], "theta": xs[:, 1],
            "speed": p["r_k"] * xs[:, 2], "parts": np.array(parts) if parts else np.zeros((0, 2))}


@app.function
def square_lap(side, k_pos, v_max, g, p, t_max=40.0, tol=0.05):
    """Drive around a square with a position loop around the speed loop of both planes.

    The set point is v = clip(k_pos (corner - position)) with |v| <= v_max; the corner advances within tol.
    Returns the path, the lap time (None if not done), the largest lean, the time of each corner and whether the lean
    passed 15 deg (the run then stops: the robot leaves the model).
    """
    k_e = back_emf_gain(p)
    a, b = linear_model(p, k_e)
    ad, bd = discretize(a, b, 1.0 / g["rate"])
    xs, ys = np.zeros(4), np.zeros(4)
    qx, qy = [0.0] * g["delay"], [0.0] * g["delay"]
    corners = [(side, 0.0), (side, side), (0.0, side), (0.0, 0.0)]
    target, path, lean, times = 0, [(0.0, 0.0)], 0.0, []
    for k in range(int(t_max * g["rate"])):
        px, py = p["r_k"] * xs[0], p["r_k"] * ys[0]
        if math.hypot(corners[target][0] - px, corners[target][1] - py) < tol:
            times.append(k / g["rate"])
            target += 1
            if target == 4:
                break
        vx, vy = k_pos * (corners[target][0] - px), k_pos * (corners[target][1] - py)
        speed = math.hypot(vx, vy)
        if speed > v_max:
            vx, vy = vx * v_max / speed, vy * v_max / speed
        qx.append(sum(steering_duty(xs[1], xs[3], xs[2], vx / p["r_k"], g, 1.0, 0.0, math.inf, k_e)))
        qy.append(sum(steering_duty(ys[1], ys[3], ys[2], vy / p["r_k"], g, 1.0, 0.0, math.inf, k_e)))
        xs = ad @ xs + bd * qx.pop(0)
        ys = ad @ ys + bd * qy.pop(0)
        path.append((p["r_k"] * xs[0], p["r_k"] * ys[0]))
        lean = max(lean, abs(xs[1]), abs(ys[1]))
        if lean > math.radians(15.0):
            break
    return {"path": np.array(path), "lap": times[-1] if len(times) == 4 else None, "lean": lean, "corners": times,
            "fell": lean > math.radians(15.0)}


@app.function
def accelerations(theta, dphi, dtheta, duty, p, k_e):
    """(phi'', theta'') of the nonlinear planar model driven by the planar duty (notebook 07)."""
    m11, m12, m22, gamma = mass_terms(theta, p)
    k = p["r_k"] / p["r_w"] * p["t_s"] * (duty - k_e * (dphi - dtheta))
    b1 = k + p["r_k"] * gamma * math.sin(theta) * dtheta**2
    b2 = -k + p["g"] * gamma * math.sin(theta)
    det = m11 * m22 - m12 * m12
    return (m22 * b1 - m12 * b2) / det, (m11 * b2 - m12 * b1) / det


@app.function
def teach_back_numbers():
    """Numbers of the teach-back question: the top speed under the steering clip, and a 1 m/s request."""
    p, g = course_ballbot(), our_gains()
    k_e = back_emf_gain(p)
    run = run_plane(np.full(3000, 1.0 / p["r_k"]), g, p)
    return {"top": g["lim_steer"] * p["r_k"] / k_e, "t_lost": float(run["t"][-1]),
            "lost": bool(run["t"][-1] < 14.99), "demo_cap": 0.85 * p["r_k"]}


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("Why does a ball-bot roll backward before it moves forward?",
         "It must lean forward to accelerate. Only the ball can tip the body, so the ball first rolls back under it: a non-minimum-phase start."),
        ("Why does the speed loop need a feedforward term?",
         "A steady ball speed needs the duty $k_{e}$ phi' against the back-EMF. Without it, the loop settles at ($K_{v}$ - f $k_{e}$)/($K_{v}$ - $k_{e}$) times the set point."),
        ("How does the ROB 311 demo combine balance and steering?",
         "In parallel: a clipped balance PD (+-0.6) plus a clipped ball-speed loop (+-0.4), summed into one planar duty per plane."),
        ("What does the 4 degree cut-off of the demo do?",
         "Above 4 deg of lean it switches the steering part off, so balance gets all the duty. It also limits how hard the robot can accelerate."),
        ("What is the price of a deadband on the speed loop?",
         "It stops the loop from chasing encoder noise. But inside the band nothing holds the ball, so the robot wanders."),
        ("What limits the top speed when the steering part is clipped?",
         "At steady speed the steering duty must equal $k_{e}$ phi'. So $v_{\\mathrm{top}}$ = lim_steer $r_{k}$ / $k_{e}$, about 0.40 m/s for the course drive."),
        ("How do you steer to a position with this structure?",
         "Put a position loop outside: $v_{\\mathrm{ref}}$ = clip($k_{\\mathrm{pos}}$ (target - position)). Keep it slower than the speed loop."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Back voltage grows with speed",
         "A turning DC motor makes a back voltage in proportion to its speed, against its supply."),
        ("T2", "Steady state: no change",
         "In a steady state, every rate of change of the state is zero."),
        ("T3", "Action equals reaction",
         "The motor torque on the ball comes with an equal and opposite torque on the body."),
        ("T4", "A clip holds its limit",
         "A clip passes its input unchanged inside its limits and gives the nearest limit outside them."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("B", "Roll back to lean forward", ["T3"]),
        ("F", "Feedforward cancels the back voltage", ["T1", "T2"]),
        ("V", "Clip sets the top speed", ["F", "T4"]),
        ("C", "Position loop drives the square", ["B", "V"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "A tilt-only PD holds the ball-bot upright, but the ball drifts. Which change stops the drift?",
         "A feedback on the ball rate", ["A larger damper on the tilt", "A larger spring on the tilt"],
         "The drift mode moves the ball, not the tilt, so only a ball-rate term reaches it. "
         "A larger damper leaves the drift mode growing. "
         "If this was new, read [Balance control](07_balance_control.py), section 2."),
        ("footing", "The ball-bot speeds up forward. Which way does its body lean?",
         "Forward", ["Backward", "Neither"],
         r"A steady acceleration needs a lean: $(m_{11} + m_{12})\,a/r_k = g\gamma\sin\theta$. "
         "The answer neither assumes that the motor pushes the body alone. "
         "If this was new, read [Planar dynamics](03_planar_dynamics.py), section 3."),
        ("footing", "A PD controller holds a mass against a constant load. Where does the mass come to rest?",
         "Short of the target", ["Exactly at the target", "Past the target"],
         r"At rest only the P term pushes, so an error $e_\infty = d/K_p$ must remain. "
         "The answer exactly at the target needs an I term. "
         "If this was new, read [PID control](../robotics/14_pid_control.py), section 2."),
        (1, "The speed set point jumps up. What does the ball do first?",
         "It rolls back a little", ["It rolls forward at once", "It waits, then rolls forward"],
         "The motor pushes only between ball and body (T3). To tip the body forward, it turns the ball backward first. "
         "The answer forward at once treats the ball-bot like a cart."),
        (1, "You set the feedforward share f to zero. Where does the ball speed settle?",
         "Past the set point", ["At the set point", "Short of the set point"],
         r"A steady speed needs $D_s = k_e\dot\varphi$ (T1, T2). Without feedforward the error term must supply it. "
         r"So $\dot\varphi/\dot\varphi_{\text{ref}} = K_v/(K_v - k_e) > 1$. "
         "The answer short carries over the offset of a P loop; here the sign of the steering law flips it."),
        (2, "You halve the steering clip. What does the top steady speed do?",
         "It halves", ["It stays the same", "It doubles"],
         r"At a steady speed the steering part must equal $k_e\dot\varphi$, and the clip caps it (T4): "
         r"$v_{\text{top}} = \text{clip}\cdot r_k/k_e$. The answer the same assumes that the clip only limits the starts."),
        (2, "You set the deadband to zero. What happens while the robot should hold its place?",
         "It wanders less", ["It wanders more", "Nothing changes"],
         "Inside the band nothing holds the ball, and it drifts as in notebook 07. Without a band the speed loop always acts. "
         "The answer more assumes that the loop only chases encoder noise."),
        (3, "You raise the position gain from 0.5 to 3 per second. What happens at the corners?",
         "The robot overshoots them", ["The lap gets faster at no cost", "The robot stops short of them"],
         "The outer loop then asks for speed changes faster than the speed loop can follow. "
         "The robot comes in too fast and overshoots. The answer no cost ignores the inner loop."),
        (3, "The robot is 0.4 m from the corner, with $k_{\\mathrm{pos}}$ = 0.5 per second and $v_{\\mathrm{max}}$ = 0.3 m/s. Which set point results?",
         "0.2 m/s", ["0.3 m/s", "0.8 m/s"],
         r"$k_{\text{pos}} \cdot 0.4 = 0.2$ m/s lies below $v_{\max}$, so the clip passes it (T4). "
         "The answer 0.3 m/s applies the clip when it does not bind. The answer 0.8 m/s divides by the gain."),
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
def test_steady_speed_ratio_matches_linear_algebra():
    # Independent route: the fixed point of the discrete closed loop without clips, (I - F) z = g ref, for the
    # reduced state (theta, phi', theta', queued duty). It must match (K_v - f k_e) / (K_v - k_e) for any feedforward share f.
    p, g = course_ballbot(), our_gains()
    k_e = back_emf_gain(p)
    a, b = linear_model(p, k_e)
    ad, bd = discretize(a, b, 1.0 / g["rate"])
    keep = [1, 2, 3]
    ad, bd = ad[np.ix_(keep, keep)], bd[keep]
    k = np.array([g["kp"], g["kv"], g["kd"]])
    for f in (0.0, 0.5, 1.0):
        big = np.zeros((4, 4))
        big[:3, :3], big[:3, 3], big[3, :3] = ad, bd, k
        drive = np.r_[0.0, 0.0, 0.0, f * k_e - g["kv"]]
        z = np.linalg.solve(np.eye(4) - big, drive)
        assert abs(z[1] - (g["kv"] - f * k_e) / (g["kv"] - k_e)) < 1e-9
    wide = dict(g, lim_bal=1e9, lim_steer=1e9)
    run = run_plane(np.full(6000, 2.0), wide, p, ff=0.5)
    assert abs(run["speed"][-1] / (p["r_k"] * 2.0) - (g["kv"] - 0.5 * k_e) / (g["kv"] - k_e)) < 1e-6


@app.function
def test_speed_step_has_a_positive_zero_and_rolls_back():
    # Independent route: the transmission zeros of the continuous loop from the set point to the ball rate, as the
    # roots of det [[sI - A_cl, -B_r], [C, 0]] (a polynomial, fitted exactly at 8 points). One root must be real and
    # positive. The sampled run must also roll back before it moves forward.
    p, g = course_ballbot(), our_gains()
    k_e = back_emf_gain(p)
    a, b = linear_model(p, k_e)
    a_cl = a + np.outer(b, [0.0, g["kp"], g["kv"], g["kd"]])
    b_r = b * (k_e - g["kv"])
    c = np.array([0.0, 0.0, 1.0, 0.0])
    ss = np.linspace(-3.0, 4.0, 8)
    dets = []
    for s in ss:
        m = np.zeros((5, 5))
        m[:4, :4], m[:4, 4], m[4, :4] = s * np.eye(4) - a_cl, -b_r, c
        dets.append(np.linalg.det(m))
    roots = np.roots(np.polyfit(ss, dets, 7))
    assert any(abs(r.imag) < 1e-6 and r.real > 0.1 for r in roots)
    run = run_plane(np.full(800, 0.3 / p["r_k"]), g, p)
    assert run["pos"].min() < -1e-3 and run["pos"][-1] > 0.1


@app.function
def test_linear_run_matches_the_nonlinear_model():
    # Independent route: RK4 on the nonlinear planar model with 8 substeps and the same controller and delay.
    # At leans near 3 deg the nonlinear terms are below 0.3 % of the motion; positions must agree within 3 mm over 3 s.
    p, g = course_ballbot(), our_gains()
    k_e = back_emf_gain(p)
    refs = np.full(600, 0.3 / p["r_k"])
    lin = run_plane(refs, g, p)
    x, queue, h = np.zeros(4), [0.0] * g["delay"], 1.0 / g["rate"] / 8

    def rate_of(s, u):
        a1, a2 = accelerations(s[1], s[2], s[3], u, p, k_e)
        return np.array([s[2], s[3], a1, a2])

    pos = [0.0]
    for ref in refs:
        queue.append(sum(steering_duty(x[1], x[3], x[2], ref, g, 1.0, 0.0, math.inf, k_e)))
        u = queue.pop(0)
        for _ in range(8):
            k1 = rate_of(x, u)
            k2 = rate_of(x + 0.5 * h * k1, u)
            k3 = rate_of(x + 0.5 * h * k2, u)
            k4 = rate_of(x + h * k3, u)
            x = x + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        pos.append(p["r_k"] * x[0])
    assert float(np.max(np.abs(np.array(pos) - lin["pos"]))) < 3e-3


@app.function
def test_rules_of_the_controller():
    # Independent route: hand-computed cases of the parallel law with its clips, deadband and cut-off.
    g = our_gains()
    assert steering_duty(0.01, 0.0, 0.0, 0.0, g, deadband=0.5) == (0.09, 0.0)
    assert steering_duty(0.2, 0.0, 0.0, 0.0, g) == (0.6, 0.0)
    bal, steer = steering_duty(0.0, 0.0, 0.6, 0.0, g, deadband=0.5)
    assert bal == 0.0 and abs(steer - 0.35 * 0.6) < 1e-12
    assert steering_duty(0.0, 0.0, 3.0, 0.0, g)[1] == 0.4
    assert steering_duty(math.radians(5.0), 0.0, 3.0, 0.0, g, cutoff=math.radians(4.0))[1] == 0.0
    assert abs(steering_duty(0.0, 0.0, 1.0, 1.0, g, ff=1.0, k_e=0.12)[1] - 0.12) < 1e-12


@app.function
def test_set_points_above_the_clip_speed_lose_control():
    # Independent route: long runs on both sides of v_top = lim_steer r_k / k_e (0.400 m/s).
    # Just below it the speed settles with the steering part at k_e phi' (inside the clip).
    # Just above it no steady state exists: the run leans past 15 deg and stops before 30 s.
    p, g = course_ballbot(), our_gains()
    k_e = back_emf_gain(p)
    top = g["lim_steer"] * p["r_k"] / k_e
    run = run_plane(np.full(6000, 0.97 * top / p["r_k"]), g, p)
    assert run["t"][-1] > 29.99 and abs(run["speed"][-1] / (0.97 * top) - 1.0) < 1e-4
    assert abs(run["parts"][-1, 1] - k_e * run["speed"][-1] / p["r_k"]) < 1e-4
    run = run_plane(np.full(6000, 1.05 * top / p["r_k"]), g, p)
    assert run["t"][-1] < 29.99


@app.function
def test_steering_clip_guards_balance():
    # Independent route: the same 0.2 m/s step twice. With the steering clip of 0.4 the run stays upright for 8 s and
    # settles at the set point. Without the clip the first steering push takes the duty that balance needs, and the
    # lean passes 15 deg within one second.
    p, g = course_ballbot(), our_gains()
    refs = np.r_[np.zeros(100), np.full(1500, 0.2 / p["r_k"])]
    clipped = run_plane(refs, g, p)
    assert clipped["t"][-1] > 7.99 and abs(clipped["speed"][-1] - 0.2) < 1e-3
    free = run_plane(refs, dict(g, lim_steer=1e9), p)
    assert free["t"][-1] < 1.5 and abs(free["theta"][-1]) > math.radians(15.0)


@app.function
def test_square_lap_is_completed():
    # Independent route: the lap must pass all four corners within 5 cm, end inside 40 s, and keep the lean below
    # the 4 deg cap of the course with the default settings.
    p, g = course_ballbot(), our_gains()
    lap = square_lap(1.22, 0.5, 0.3, g, p)
    assert lap["lap"] is not None and lap["lap"] < 40.0 and len(lap["corners"]) == 4
    assert math.degrees(lap["lean"]) < 4.0


@app.function
def test_quiz_answers():
    p, g = course_ballbot(), our_gains()
    k_e = back_emf_gain(p)
    # Footing: a P term alone against a constant load d rests short of the target by d / K_p (balance part of the law).
    load, kp = 0.3, g["kp"]
    rest = load / kp
    assert abs(steering_duty(rest, 0.0, 0.0, 0.0, g)[0] - load) < 1e-12 and rest > 0.0
    # Section 1: the step rolls back first; with f = 0 the speed settles at K_v / (K_v - k_e) = 1.52 of the set point.
    run = run_plane(np.full(800, 0.3 / p["r_k"]), g, p)
    assert run["pos"].min() < -1e-3 and run["pos"][-1] > 0.1
    ratio = g["kv"] / (g["kv"] - k_e)
    assert ratio > 1.0
    run = run_plane(np.full(6000, 0.2 / p["r_k"]), dict(g, lim_bal=1e9, lim_steer=1e9), p, ff=0.0)
    assert abs(run["speed"][-1] / 0.2 - ratio) < 1e-6
    # Section 2: half the clip halves the top speed; a zero deadband wanders less while holding.
    assert abs((0.2 * p["r_k"] / k_e) / (0.4 * p["r_k"] / k_e) - 0.5) < 1e-12
    refs = np.r_[np.zeros(1200), np.full(1600, 0.35 / p["r_k"]), np.zeros(1200)]
    wander = [float(np.abs(run_plane(refs, g, p, x0=(0.0, math.radians(1.0), 0.0, 0.0), deadband=db,
                                     cutoff=math.radians(4.0))["pos"][:1200]).max()) for db in (0.5, 0.0)]
    assert wander[1] < wander[0]
    # Section 3: a position gain of 3 overshoots the square more than 0.5; 0.5 * 0.4 m = 0.2 m/s passes the 0.3 m/s clip.
    over = []
    for k_pos in (0.5, 3.0):
        path = square_lap(1.22, k_pos, 0.3, g, p)["path"]
        over.append(max(path[:, 0].max() - 1.22, path[:, 1].max() - 1.22, -path[:, 0].min(), -path[:, 1].min()))
    assert over[1] > over[0] + 0.1
    assert abs(min(0.5 * 0.4, 0.3) - 0.2) < 1e-12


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
    return DATA, ObservablePlot, STATE, TangleLatex, WEIGHT, mo


@app.cell(hide_code=True)
def _(mo):
    _g = our_gains()
    mo.md(rf"""
    # Steering: speed loop, the course rules and a square path

    A balancing robot must also go somewhere. The final ROB 311 report asks for a plot of the robot driving around a 4-foot square.
    To move, the ball-bot must first lean, and to lean it must first roll the wrong way.
    This notebook adds a loop on the ball speed to the balance law of notebook 07. Then it applies the rules of the course demo.
    Last, it closes a position loop and drives the square.

    | Where this idea lives in the repository | File |
    |---|---|
    | The balance loop, its drift and the duty limit: notebook 07 | [`07_balance_control.py`](07_balance_control.py) |
    | The lean that holds an acceleration: notebook 03 | [`03_planar_dynamics.py`](03_planar_dynamics.py) |
    | Planning ahead instead of reacting: model predictive control | [`../robotics/16_mpc.py`](../robotics/16_mpc.py) |
    | The closed-loop fundamentals with PID, LQR and Kalman code | [`fundamentals/closed_loop/README.md`](../../fundamentals/closed_loop/README.md) |

    The structure follows ROB 311 Lecture 24 (steering control) and Lab 11 (balance and steering).
    The balance gain $K_p = {_g["kp"]}$ and the clips come from the Lecture 24 demo. $K_d = {_g["kd"]}$ and $K_v = {_g["kv"]}$ are our choice.
    All runs use the linear planar model of notebook 07 at {_g["rate"]:.0f} Hz with one sample of delay.
    One test checks it against the nonlinear model.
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
    ## 1. Moving off: roll back to lean forward

    Notebook 07 holds the body up and stops the drift. Now the robot must drive at a chosen speed. How does it start?
    The steering part compares the ball rate with a set point: $D_s = K_v\,(\dot\varphi - \dot\varphi_{\text{ref}}) + f\,k_e\,\dot\varphi_{\text{ref}}$.
    Its sign looks wrong: when the ball is too slow, it pushes the ball backward.
    The torque on the ball comes with an opposite torque on the body (T3). That push therefore tips the body forward.
    The balance loop catches the lean, and the lean then accelerates the ball (notebook 03).
    So the ball rolls back a little before it moves off. Control engineers call a system that first moves the wrong way non-minimum phase.
    The second term feeds forward the duty that the back-EMF eats at the target speed (T1, notebook 07).
    In a steady state nothing changes (T2). Without the feedforward, the loop then settles at $(K_v - f k_e)/(K_v - k_e)$ times the set point.
    Sources: ROB 311 Lecture 24, pp. 19 to 27 (the balance and ball-speed loops in parallel).
    """)
    return


@app.cell(hide_code=True)
def _(DATA, TangleLatex, WEIGHT, mo):
    _g = our_gains()
    step_formula = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"v_{\text{ref}} &= \note{vref}{\tangle{v}}\ \text{m/s} \\"
                r"D_s &= \note{kv}{\tangle{kv}} \cdot (\dot\varphi - \dot\varphi_{\text{ref}}) + \note{ff}{\tangle{ff}} \cdot k_e\,\dot\varphi_{\text{ref}}"
                r"\end{aligned}"
            ),
            parameters={
                "v": {"value": 0.2, "min_value": 0.05, "max_value": 0.6, "step": 0.05, "digits": 2, "color": DATA},
                "kv": {"value": _g["kv"], "min_value": 0.15, "max_value": 0.6, "step": 0.01, "digits": 2, "color": WEIGHT},
                "ff": {"value": 1.0, "min_value": 0.0, "max_value": 1.0, "step": 0.05, "digits": 2, "color": WEIGHT},
            },
            notes={
                "vref": "speed set point",
                "kv": "ball-rate gain",
                "ff": "feedforward share",
            },
            theme="light",
        )
    )
    return (step_formula,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, step_formula):
    _v, _v0 = step_formula.values, step_formula.committed_values
    _p, _g = course_ballbot(), our_gains()
    _ke = back_emf_gain(_p)
    _wide = dict(_g, kv=_v["kv"])
    _refs = np.r_[np.zeros(100), np.full(1500, _v["v"] / _p["r_k"])]
    _run = run_plane(_refs, _wide, _p, ff=_v["ff"])
    _run0 = _run if _v == _v0 else run_plane(_refs, dict(_g, kv=_v0["kv"]), _p, ff=_v0["ff"])
    _start = _run["pos"][100:]
    step_live = {
        "back": -1e3 * float(min(0.0, _start.min())) if len(_start) else 0.0,
        "end": float(_run["speed"][-1]), "lean": math.degrees(float(np.abs(_run["theta"]).max())),
        "ratio": (_v["kv"] - _v["ff"] * _ke) / (_v["kv"] - _ke), "ke": _ke,
        "left": bool(_run["t"][-1] < 7.99),
        "t90": next((float(t) - 0.5 for t, s in zip(_run["t"], _run["speed"]) if t > 0.5 and s >= 0.9 * _v["v"]), None),
    }
    _rows = [{"t": float(t), "v": 100.0 * s, "what": "ball speed (cm/s)"} for t, s in zip(_run["t"][::4], _run["speed"][::4])]
    _rows += [{"t": float(t), "v": 10.0 * math.degrees(th), "what": "lean × 10 (deg)"} for t, th in zip(_run["t"][::4], _run["theta"][::4])]
    _rows += [{"t": float(t), "v": 1000.0 * x, "what": "position (mm)"} for t, x in zip(_run["t"][::2], _run["pos"][::2]) if t < 1.0]
    _before = [{"t": float(t), "v": 100.0 * s} for t, s in zip(_run0["t"][::4], _run0["speed"][::4])] if _v != _v0 else []
    _plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 50, marginRight: 16,
            x: { label: "time (s)", grid: true },
            y: { label: "value", grid: true },
            color: { domain: ["ball speed (cm/s)", "lean × 10 (deg)", "position (mm)"], range: ["#147a68", "#246bce", "#444444"], legend: true },
            marks: [
                Plot.ruleY([0], { stroke: "#bbbbbb" }),
                Plot.ruleY([ref], { stroke: "#147a68", strokeDasharray: "6,3" }),
                Plot.line(before, { x: "t", y: "v", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(rows, { x: "t", y: "v", stroke: "what", strokeWidth: 2 }),
            ],
        })
        """,
        variables={"rows": _rows, "before": _before, "ref": 100.0 * _v["v"]},
        width=600,
        height=300,
    )
    mo.vstack(
        [
            step_formula,
            _plot,
            mo.md(
                r"""
                The set point jumps at 0.5 s. Green: the ball speed; the dashed green line is the set point. Blue: ten times the lean in degrees.
                Gray: the position in millimetres until 1 s, to show the roll back. Both clips of section 2 are on.
                """
            ),
        ],
        gap=0.6,
    )
    return (step_live,)


@app.cell(hide_code=True)
def _(mo, step_formula, step_live):
    _live, _v = step_live, step_formula.values
    _t90 = "does not reach 90 % of the set point" if _live["t90"] is None else f"reaches 90 % of the set point after {num(_live['t90'], 2)} s"
    _left = " The run leaves the model (lean above 15° or speed above 3 m/s) and stops early." if _live["left"] else ""
    mo.md(rf"""
    **Analogy.** To start running, you first lean forward. To lean forward on a ball, you push the ball back under your feet.

    **Do.** Predict first, then drag to check:

    1. Set the feedforward share to zero. Where does the speed settle?
    2. Raise the set point. Does the roll back grow?
    3. Keep the feedforward at zero and lower $K_v$ toward $k_e = {num(_live["ke"], 3)}$ s/rad. What happens to the ratio and to the run?

    **Observe.** The ball first rolls back {num(_live["back"], 1)} mm. The lean peaks at {num(_live["lean"], 2)}°.
    The ball {_t90}, and ends at {num(_live["end"], 3)} m/s.
    The formula gives a final ratio of {num(_live["ratio"], 3)}.{_left}
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_start = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_start])
    return (check_start,)


@app.cell(hide_code=True)
def _(check_start, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_start.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. The course rules: clips, deadband and the 4° cut-off

    Section 1 let each loop ask for any duty. But the motors stop at full duty, and the sensors are noisy.
    Lecture 24 and its demo code add three rules to the sum of the two loops:

    | Limit | Rule | Source |
    |:---|:---|:---|
    | Clips | The balance part stays within ±0.6 and the steering part within ±0.4. The sum stays below full duty. The smaller steering clip also guards balance. In this model, an unclipped step to 0.2 m/s tips the robot over. | Lecture 24, p. 23; the tip-over: `test_steering_clip_guards_balance` |
    | Deadband | The steering loop runs only when the set point or the measured ball rate exceeds 0.5 rad/s. | demo code |
    | Cut-off | Above 4° of lean in either plane, the demo switches the steering part off. Balance then gets all the duty. | demo code |

    The clip also sets a top speed. At steady speed the lean is zero (T2), and the steering part must equal $k_e\dot\varphi$ (T1).
    A clip gives its limit beyond it (T4). So $v_{\text{top}} = \text{clip}\cdot r_k/k_e$.
    Above it no steady state exists: the steering part saturates and the robot leans away.
    The scenario: the robot starts with 1° of tilt and should hold its place. At 6 s the set point jumps to the chosen speed; at 14 s it drops to zero.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, TangleLatex, WEIGHT, mo):
    rules_formula = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"|\dot\varphi| &> \note{db}{\tangle{db}}\ \text{rad/s},\quad |\theta| \le \note{cut}{\tangle{cut}}^\circ \\"
                r"|D_s| &\le \note{clip}{\tangle{clip}},\quad v_{\text{ref}} = \note{vref}{\tangle{v}}\ \text{m/s}"
                r"\end{aligned}"
            ),
            parameters={
                "db": {"value": 0.5, "min_value": 0.0, "max_value": 2.0, "step": 0.05, "digits": 2, "color": WEIGHT},
                "cut": {"value": 4.0, "min_value": 0.5, "max_value": 10.0, "step": 0.5, "digits": 1, "color": WEIGHT},
                "clip": {"value": 0.4, "min_value": 0.05, "max_value": 0.6, "step": 0.05, "digits": 2, "color": WEIGHT},
                "v": {"value": 0.35, "min_value": 0.05, "max_value": 0.8, "step": 0.05, "digits": 2, "color": DATA},
            },
            notes={
                "db": "deadband of the speed loop",
                "cut": "steering cut-off",
                "clip": "steering clip",
                "vref": "speed set point",
            },
            theme="light",
        )
    )
    return (rules_formula,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, rules_formula):
    _v = rules_formula.values
    _p, _g = course_ballbot(), our_gains()
    _ke = back_emf_gain(_p)
    _gc = dict(_g, lim_steer=_v["clip"])
    _ref = _v["v"] / _p["r_k"]
    _refs = np.r_[np.zeros(1200), np.full(1600, _ref), np.zeros(1200)]
    _run = run_plane(_refs, _gc, _p, x0=(0.0, math.radians(1.0), 0.0, 0.0), deadband=_v["db"], cutoff=math.radians(_v["cut"]))
    _n = len(_run["parts"])
    _cut = [abs(_run["theta"][k]) > math.radians(_v["cut"]) for k in range(_n)]
    _seg = _run["speed"][2000:2800] if len(_run["speed"]) > 2800 else _run["speed"][-200:]
    rules_live = {
        "wander": float(np.abs(_run["pos"][:1200]).max()), "top": _v["clip"] * _p["r_k"] / _ke,
        "reached": float(np.mean(_seg)), "cut_share": float(np.mean(_cut)) if _n else 0.0,
        "lean": math.degrees(float(np.abs(_run["theta"]).max())), "end": float(_run["pos"][-1]),
        "left": bool(_run["t"][-1] < 19.99),
    }
    _rows = [{"t": float(t), "v": 100.0 * s, "what": "ball speed (cm/s)"} for t, s in zip(_run["t"][::8], _run["speed"][::8])]
    _rows += [{"t": float(t), "v": 10.0 * math.degrees(th), "what": "lean × 10 (deg)"} for t, th in zip(_run["t"][::8], _run["theta"][::8])]
    _rows += [{"t": float(t), "v": 10.0 * x, "what": "position (dm)"} for t, x in zip(_run["t"][::8], _run["pos"][::8])]
    _plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 50, marginRight: 16,
            x: { label: "time (s)", grid: true },
            y: { label: "value", grid: true },
            color: { domain: ["ball speed (cm/s)", "lean × 10 (deg)", "position (dm)"], range: ["#147a68", "#246bce", "#444444"], legend: true },
            marks: [
                Plot.ruleY([0], { stroke: "#bbbbbb" }),
                Plot.ruleY([10 * cut, -10 * cut], { stroke: "#b45b1b", strokeDasharray: "6,3" }),
                Plot.line(rows, { x: "t", y: "v", stroke: "what", strokeWidth: 1.8 }),
            ],
        })
        """,
        variables={"rows": _rows, "cut": _v["cut"]},
        width=600,
        height=300,
    )
    mo.vstack(
        [
            rules_formula,
            _plot,
            mo.md(
                r"""
                Twenty seconds: hold from 1° of tilt, drive from 6 s to 14 s, then hold again.
                Green: ball speed. Blue: ten times the lean; the orange dashed lines mark ten times the cut-off. Gray: the position in decimetres.
                """
            ),
        ],
        gap=0.6,
    )
    return (rules_live,)


@app.cell(hide_code=True)
def _(mo, rules_formula, rules_live):
    _live, _v = rules_live, rules_formula.values
    _left = " The run leaves the model and stops early." if _live["left"] else ""
    mo.md(rf"""
    **Analogy.** A thermostat with a wide band saves the heater from clicking all day. But the room swings between warm and cool.

    **Do.** Predict first, then drag to check:

    1. Set the deadband to zero. How far does the robot wander while it should hold its place?
    2. Ask for 0.5 m/s. Why does the robot lose control, and which number decides where that starts?
    3. Lower the cut-off to 1°. What happens when the robot tries to speed up?

    **Observe.** While holding, the robot wanders up to {num(100 * _live["wander"], 1)} cm from its start.
    The clip allows at most {num(_live["top"], 3)} m/s. During the drive the ball averages {num(_live["reached"], 3)} m/s.
    The lean peaks at {num(_live["lean"], 2)}°, and the cut-off is active for {num(100 * _live["cut_share"], 1)} % of the time.
    The run ends {num(_live["end"], 2)} m from the start.{_left}
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_rules = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_rules])
    return (check_rules,)


@app.cell(hide_code=True)
def _(check_rules, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_rules.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. A square path: a position loop around the speed loop

    The final report asks for a drive around a square of 4 feet (1.22 m). The course leaves the path controller to the teams.
    Sections 1 and 2 control the speed. How does a speed loop follow a path?
    One answer is a cascade:
    a position loop computes the speed set point, $v_{\text{ref}} = \text{clip}\big(k_{\text{pos}}\,(p_{\text{corner}} - p)\big)$ with $|v_{\text{ref}}| \le v_{\max}$.
    The speed loops of both planes follow it. The two planes are independent in the linear model, so the same law runs twice.
    The outer loop must stay slower than the inner one. Otherwise it asks for speed changes that the inner loop cannot follow.
    The run passes a corner when it comes within 5 cm of it.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, TangleLatex, WEIGHT, mo):
    square_formula = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"v_{\text{ref}} &= \note{kpos}{\tangle{kpos}} \cdot (p_{\text{corner}} - p),\quad |v_{\text{ref}}| \le \note{vmax}{\tangle{vmax}}\ \text{m/s} \\"
                r"\text{side} &= \note{side}{\tangle{side}}\ \text{m}"
                r"\end{aligned}"
            ),
            parameters={
                "kpos": {"value": 0.5, "min_value": 0.1, "max_value": 3.0, "step": 0.1, "digits": 1, "color": WEIGHT},
                "vmax": {"value": 0.3, "min_value": 0.05, "max_value": 0.6, "step": 0.05, "digits": 2, "color": DATA},
                "side": {"value": 1.22, "min_value": 0.3, "max_value": 2.0, "step": 0.02, "digits": 2, "color": DATA},
            },
            notes={
                "kpos": "position gain in 1/s",
                "vmax": "speed limit",
                "side": "side of the square",
            },
            theme="light",
        )
    )
    return (square_formula,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, square_formula):
    _v = square_formula.values
    _p, _g = course_ballbot(), our_gains()
    _lap = square_lap(_v["side"], _v["kpos"], _v["vmax"], _g, _p)
    _path = _lap["path"]
    _s = _v["side"]
    square_live = {
        "lap": _lap["lap"], "lean": math.degrees(_lap["lean"]), "corners": _lap["corners"], "fell": _lap["fell"],
        "over": float(max(_path[:, 0].max() - _s, _path[:, 1].max() - _s, -_path[:, 0].min(), -_path[:, 1].min())),
    }
    _every = max(1, len(_path) // 600)
    _rows = [{"x": float(x), "y": float(y)} for x, y in _path[::_every]]
    _box = [{"x": 0.0, "y": 0.0}, {"x": _s, "y": 0.0}, {"x": _s, "y": _s}, {"x": 0.0, "y": _s}, {"x": 0.0, "y": 0.0}]
    _lim = [-0.15 * _s - 0.1, 1.15 * _s + 0.1]
    _plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 50, marginRight: 16,
            x: { label: "x (m)", domain: lim, grid: true },
            y: { label: "y (m)", domain: lim, grid: true },
            marks: [
                Plot.line(box, { x: "x", y: "y", stroke: "#888888", strokeDasharray: "6,3" }),
                Plot.line(rows, { x: "x", y: "y", stroke: "#246bce", strokeWidth: 2 }),
                Plot.dot(box.slice(0, 4), { x: "x", y: "y", r: 4, fill: "#147a68" }),
            ],
        })
        """,
        variables={"rows": _rows, "box": _box, "lim": _lim},
        width=420,
        height=420,
    )
    mo.vstack(
        [
            square_formula,
            _plot,
            mo.md(
                r"""
                Seen from above: the path of the ball (blue) and the square (dashed), starting at the origin and turning left.
                The run stops after one lap, after 40 s, or when the lean passes 15°.
                """
            ),
        ],
        gap=0.6,
    )
    return (square_live,)


@app.cell(hide_code=True)
def _(mo, square_formula, square_live):
    _live, _v = square_live, square_formula.values
    if _live["fell"]:
        _lap = "leans past 15° and leaves the model before the lap ends"
    elif _live["lap"] is None:
        _lap = "does not finish the lap within 40 s"
    else:
        _lap = f"finishes the lap in {num(_live['lap'], 1)} s"
    mo.md(rf"""
    **Analogy.** A driver who brakes hard at every corner arrives later. A driver who brakes too late overshoots the corner.

    **Do.** Predict first, then drag to check:

    1. Raise the position gain to 3. Does the lap get faster? What happens at the corners?
    2. Raise the speed limit to 0.5 m/s. Which limit of section 2 does the robot now meet?
    3. Shrink the square to 0.3 m. Does the robot still reach full speed on a side?

    **Observe.** The robot {_lap}. It passes {len(_live["corners"])} of 4 corners.
    It overshoots the square by up to {num(100 * _live["over"], 1)} cm. The lean peaks at {num(_live["lean"], 2)}°.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_square = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_square])
    return (check_square,)


@app.cell(hide_code=True)
def _(check_square, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_square.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: the steady speed and the feedforward": mo.md(r"""
            Why look at a steady speed? There every rate of change is zero (T2), and the loop equations become plain algebra.
            At a steady speed the ball does not accelerate. So the lean is zero (notebook 03, section 3), and the balance part is zero.
            The motor torque must then be zero too: $T_s\,(D - k_e\dot\varphi) = 0$, so $D = k_e\dot\varphi$.
            With $D = K_v(\dot\varphi - \dot\varphi_{\text{ref}}) + f k_e\dot\varphi_{\text{ref}}$ this gives $\dot\varphi\,(K_v - k_e) = \dot\varphi_{\text{ref}}(K_v - f k_e)$.
            With $f = 1$ the speed matches the set point, and the steering part settles at $k_e\dot\varphi_{\text{ref}}$.
            That value must fit inside the clip. Above $v_{\text{top}}$ no steady state exists, and the loop runs away.
            The tests `test_steady_speed_ratio_matches_linear_algebra` and `test_set_points_above_the_clip_speed_lose_control` check both.
            """),
            "Derivation: why the start goes the wrong way": mo.md(r"""
            The map from the speed set point to the ball rate has a zero in the right half plane.
            Its step response therefore starts in the wrong direction. The physical reason: the motor can only push between ball and body (T3).
            Any push that tips the body forward also turns the ball backward (the row structure of notebook 03).
            The test `test_speed_step_has_a_positive_zero_and_rolls_back` finds the zero as a root of the system determinant, and checks the run.
            The test `test_linear_run_matches_the_nonlinear_model` checks the linear model against the nonlinear one at these leans.
            """),
            "Derivation: the rules and the cascade": mo.md(r"""
            Why clip each part on its own? Then steering can never take the duty that balance needs (section 2).
            The parallel law is $D = \text{clip}_{0.6}(K_p\theta + K_d\dot\theta) + \text{clip}_{0.4}(D_s)$, with $D_s$ set to zero inside the deadband or above the cut-off.
            The deadband removes the ball-rate feedback near rest. Notebook 07 showed that without it the ball drifts, so the robot wanders inside the band.
            The cascade puts a position loop of bandwidth about $k_{\text{pos}}$ outside the speed loop. The speed loop's slowest mode decays at about 1.3 1/s.
            So position gains far above 1 1/s ask for more than the inner loop can give.
            The tests `test_rules_of_the_controller`, `test_steering_clip_guards_balance` and `test_square_lap_is_completed` check the rules, the clip and one lap.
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

            **Teach back.** Lecture 1, p. 6 takes 1 m/s as an example speed goal. A team keeps the demo's steering clip of 0.4 and asks for 1 m/s.
            The robot leans further and further and falls. Explain why, and what they could change. Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(rf"""
            At a steady speed the lean is zero, so only the steering part drives the ball. It must cancel the back-EMF: $D_s = k_e\dot\varphi$.
            With the clip of 0.4, no steady state exists above {num(_n["top"], 2)} m/s.
            At 1 m/s the steering part saturates, the speed loop stops working, and the lean grows. In this model the robot leaves the model after {num(_n["t_lost"], 2)} s.
            The team must keep the set point below the clip speed. The demo caps the set point at 0.85 rad/s of ball rate (about {num(_n["demo_cap"], 2)} m/s), far below that limit.
            To go faster, they can move duty from the balance clip to the steering clip. The sum must stay below full duty.
            Or they can pick a smaller gear ratio (notebook 01). Near 1 m/s the wheels also run close to their no-load speed (notebook 04).
            """)}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread section 2 and the derivation of the steady speed.
            Then compare with the top speed of the wheels in [`04_omniwheel_kinematics.py`](04_omniwheel_kinematics.py), section 1.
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
