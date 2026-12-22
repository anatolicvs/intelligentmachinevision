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
    """Planar ball-bot of notebook 03 plus its drive (SI units).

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
def course_gains():
    """Balance gains of the ROB 311 steering demo (Lecture 24): planar duty per rad and per rad/s, limit +-0.6, 200 Hz."""
    return {"kp": 9.0, "kd": 0.05, "limit": 0.6, "rate": 200.0}


@app.function
def back_emf_gain(p):
    """k_e of the planar drive T = T_s (D - k_e (phi' - theta')): k_e = (3/2) cos^2(alpha) (r_k / r_w) / w0 (s/rad)."""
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
def accelerations(theta, dphi, dtheta, duty, p, k_e):
    """(phi'', theta'') of the nonlinear planar model driven by the planar duty through the motor line.

    Motor torque T = T_s (duty - k_e (phi' - theta')); generalized force (r_k / r_w) T (1, -1).
    """
    m11, m12, m22, gamma = mass_terms(theta, p)
    torque = p["t_s"] * (duty - k_e * (dphi - dtheta))
    k = p["r_k"] / p["r_w"] * torque
    b1 = k + p["r_k"] * gamma * math.sin(theta) * dtheta**2
    b2 = -k + p["g"] * gamma * math.sin(theta)
    det = m11 * m22 - m12 * m12
    return (m22 * b1 - m12 * b2) / det, (m11 * b2 - m12 * b1) / det


@app.function
def linear_model(p, k_e):
    """A and B at the upright pose for x = (phi, theta, phi', theta') and the planar duty as input."""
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
def expm(x):
    """Matrix exponential by scaling and squaring with a 16-term Taylor series (accurate to rounding for small matrices)."""
    norm = float(np.abs(x).sum(axis=1).max())
    s = max(0, int(math.ceil(math.log2(norm))) + 1) if norm > 0 else 0
    y = x / 2.0**s
    out, term = np.eye(len(x)), np.eye(len(x))
    for k in range(1, 17):
        term = term @ y / k
        out = out + term
    for _ in range(s):
        out = out @ out
    return out


@app.function
def discretize(a, b, dt):
    """Exact zero-order-hold sampling: x_{k+1} = Ad x_k + Bd u_k for an input held over dt."""
    n = len(a)
    z = np.zeros((n + 1, n + 1))
    z[:n, :n], z[:n, n] = a, b
    e = expm(z * dt)
    return e[:n, :n], e[:n, n]


@app.function
def closed_loop(kp, kd, kv, delay, rate, p, k_e):
    """Discrete closed loop of the reduced state (theta, phi', theta') with duty = kp theta + kd theta' + kv phi'.

    The duty computed at sample k acts from sample k + delay on (a delay line of past duties).
    The ball angle phi drops out: nothing in the loop depends on it.
    """
    a, b = linear_model(p, k_e)
    ad, bd = discretize(a, b, 1.0 / rate)
    keep = [1, 2, 3]
    ad, bd = ad[np.ix_(keep, keep)], bd[keep]
    k = np.array([kp, kv, kd])
    n = 3 + delay
    f = np.zeros((n, n))
    if delay == 0:
        f[:3, :3] = ad + np.outer(bd, k)
    else:
        f[:3, :3] = ad
        f[:3, 2 + delay] = bd
        f[3, :3] = k
        for i in range(1, delay):
            f[3 + i, 2 + i] = 1.0
    return f


@app.function
def stability_map(kps, kds, kv, delay, rate, p, k_e):
    """Largest eigenvalue magnitude of the closed loop on a grid of gains (rows: kd, columns: kp)."""
    base = closed_loop(0.0, 0.0, kv, delay, rate, p, k_e)
    row = 3 if delay > 0 else None
    if row is None:
        a, b = linear_model(p, k_e)
        ad, bd = discretize(a, b, 1.0 / rate)
        bd = bd[[1, 2, 3]]
    stack = np.broadcast_to(base, (len(kds), len(kps)) + base.shape).copy()
    kp_grid, kd_grid = np.meshgrid(kps, kds)
    if row is None:
        stack[..., :3, 0] += bd * kp_grid[..., None]
        stack[..., :3, 2] += bd * kd_grid[..., None]
    else:
        stack[..., row, 0] = kp_grid
        stack[..., row, 2] = kd_grid
    return np.abs(np.linalg.eigvals(stack)).max(axis=-1)


@app.function
def simulate(kp, kd, kv, delay, rate, limit, theta0, dtheta0, t_end, p, k_e, substeps=2):
    """Nonlinear RK4 run of the sampled loop with the duty clipped to +-limit. Stops when |theta| passes 45 deg.

    The controller reads the true state at each sample. Returns t, phi, theta, dphi, dtheta and the applied duty.
    """
    dt = 1.0 / rate
    h = dt / substeps
    n = int(round(t_end * rate))
    x = np.array([0.0, theta0, 0.0, dtheta0])
    queue = [0.0] * delay
    rows, duties = [x.copy()], []

    def rate_of(s, u):
        a1, a2 = accelerations(s[1], s[2], s[3], u, p, k_e)
        return np.array([s[2], s[3], a1, a2])

    for _ in range(n):
        queue.append(kp * x[1] + kd * x[3] + kv * x[2])
        u = max(-limit, min(limit, queue.pop(0)))
        for _ in range(substeps):
            k1 = rate_of(x, u)
            k2 = rate_of(x + 0.5 * h * k1, u)
            k3 = rate_of(x + 0.5 * h * k2, u)
            k4 = rate_of(x + h * k3, u)
            x = x + h * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
        rows.append(x.copy())
        duties.append(u)
        if abs(x[1]) > math.radians(45.0):
            break
    out = np.array(rows)
    return {"t": dt * np.arange(len(out)), "phi": out[:, 0], "theta": out[:, 1], "dphi": out[:, 2],
            "dtheta": out[:, 3], "duty": np.array(duties + [duties[-1] if duties else 0.0])}


@app.function
def recoverable_tilt(limit, p, k_e, dtheta0=0.0):
    """Largest start tilt (rad) from which any bounded duty |u| <= limit can still stop the fall (linear model).

    The unstable mode z = w^T x of A (left eigenvector w, eigenvalue lam > 0) obeys z' = lam z + (w^T B) u.
    It can be pulled back only while |z| < |w^T B| limit / lam. The start state is (0, theta, 0, dtheta0).
    """
    a, b = linear_model(p, k_e)
    vals, vecs = np.linalg.eig(a.T)
    i = int(np.argmax(vals.real))
    lam, w = float(vals[i].real), np.real(vecs[:, i])
    z_max = abs(float(w @ b)) * limit / lam
    return (z_max - abs(w[3] * dtheta0)) / abs(w[1]) if abs(w[1]) > 0 else math.inf


@app.function
def modes(kp, kd, kv, delay, rate, p, k_e):
    """Continuous-time equivalents ln(z) * rate of the closed-loop eigenvalues, sorted by growth rate."""
    ev = np.linalg.eigvals(closed_loop(kp, kd, kv, delay, rate, p, k_e))
    ev = ev[np.abs(ev) > 1e-9]
    return sorted(np.log(ev.astype(complex)) * rate, key=lambda z: -z.real)


@app.function
def teach_back_numbers():
    """Numbers of the teach-back question: the course gains with and without the ball-rate term."""
    p, c = course_ballbot(), course_gains()
    k_e = back_emf_gain(p)
    drift = modes(c["kp"], c["kd"], 0.0, 1, c["rate"], p, k_e)[0].real
    fixed = modes(c["kp"], c["kd"], 0.15, 1, c["rate"], p, k_e)[0].real
    run = simulate(c["kp"], c["kd"], 0.0, 1, c["rate"], c["limit"], math.radians(1.0), 0.0, 6.0, p, k_e)
    return {"drift": drift, "fixed": fixed, "speed": p["r_k"] * float(run["dphi"][-1]), "t": float(run["t"][-1])}


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("Which control law balances the ball-bot body in each plane?",
         "A PD law on the tilt: duty = $K_{p}$ theta + $K_{d}$ theta'. The course demo runs it at 200 Hz with $K_{p}$ = 9 and $K_{d}$ = 0.05."),
        ("What is the smallest $K_{p}$ that can hold the body up, without motor damping?",
         "$K_{p}$ > m11 g gamma / (($r_{k}$/$r_{w}$) $T_{s}$ (m11 + m12)): the spring of the controller must beat gravity, seen through the rolling ball."),
        ("Why does a ball-bot with only a tilt PD drift away?",
         "Nothing measures the ball. The motor's back-EMF turns ball speed into a duty need, the PD answers with a lean, and the lean accelerates."),
        ("Which term removes the drift?",
         "A small feedback on the ball rate: duty = $K_{p}$ theta + $K_{d}$ theta' + $K_{v}$ phi'. It closes the loop around the ball."),
        ("What does a delay of d samples do to the loop?",
         "It adds d states to the discrete closed loop. The stable region in $K_{p}$ and $K_{d}$ shrinks; high $K_{d}$ suffers first."),
        ("What limits the tilt that a ball-bot can recover from?",
         "The duty limit. The unstable mode z obeys z' = lam z + ($w^{\\top}$ B) u, so only |z| < |$w^{\\top}$ B| $u_{\\mathrm{max}}$ / lam can return."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Back voltage grows with speed",
         "A turning DC motor makes a back voltage in proportion to its speed, against its supply."),
        ("T2", "Continuous eigenvalue gives a mode",
         r"For each eigenvalue $\lambda$ of $A$ with eigenvector $v$, $x(t) = e^{\lambda t} v$ solves $\dot x = A x$."),
        ("T3", "Sampled eigenvalue gives a mode",
         r"For each eigenvalue $\mu$ of $F$ with eigenvector $v$, $x_k = \mu^k v$ solves $x_{k+1} = F x_k$."),
        ("T4", "Left eigenvector picks one mode",
         r"A left eigenvector $w$ of $A$ with the eigenvalue $\lambda$ satisfies $w^\top A = \lambda\,w^\top$."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("P", "PD stands the body up", ["T2"]),
        ("D", "Back voltage makes the ball drift", ["P", "T1"]),
        ("S", "Delay shrinks the stable gains", ["D", "T3"]),
        ("R", "Duty limit bounds the tilt", ["T2", "T4"]),
        ("G", "Balance within delay and duty limits", ["S", "R"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "A P term pulls a mass toward its target like a spring. What does a D term add?",
         "A damper against the speed", ["A memory of past errors", "A second, stiffer spring"],
         r"The D term $K_d\,\dot e$ pushes against the speed, like a damper. "
         "The answer memory describes the I term. "
         "If this was new, read [PID control](../robotics/14_pid_control.py), section 1."),
        ("footing", "The upright ball-bot has an unstable pole λ > 0. What does a small tilt do without control?",
         "It grows like e^(λt)", ["It swings at a fixed size", "It fades away"],
         r"A positive eigenvalue gives a mode $e^{\lambda t}$ that grows. "
         "The answer swings holds for the hanging pendulum, not the upright one. "
         "If this was new, read [Planar dynamics](03_planar_dynamics.py), section 2."),
        ("footing", "A DC motor at a fixed duty spins faster. What does its torque do?",
         "It falls", ["It rises", "It stays the same"],
         r"The back voltage grows with the speed, so less current flows: the torque falls along the line. "
         "The answer the same treats the motor as a pure torque source. "
         "If this was new, read [Motor and gearbox](01_motor_gearbox.py), section 1."),
        (1, "The tilt PD holds the body upright. What does the ball do over time?",
         "It drifts away, ever faster", ["It stays where it is", "It rolls back to its start"],
         "Nothing in the law looks at the ball. The back voltage asks for duty at any ball speed (T1). "
         "The PD answers with a lean, and the lean accelerates the ball. The answer stays forgets the back voltage."),
        (1, "Without motor damping, you set $K_{p}$ a little below its threshold. What does the body do?",
         "It falls", ["It sways but stands", "It stands, but slower"],
         r"Below the threshold the bracket $m_{11}g\gamma - \tfrac{r_k}{r_w}T_s K_p(m_{11}+m_{12})$ is positive. "
         "Then one eigenvalue is real and positive (T2). The answer sways treats every spring as strong enough."),
        (2, "Which change removes the drift of section 1?",
         "A feedback on the ball rate", ["A larger tilt damper K_d", "A larger tilt spring Kₚ"],
         r"The drift mode moves the ball, not the tilt. Only $K_v\,\dot\varphi$ supplies the duty that the back voltage asks for. "
         "A larger $K_{d}$ leaves the drift mode growing."),
        (2, "The delay at 200 Hz grows from 0 to 20 ms. What does the stable region of $K_{p}$ and $K_{d}$ do?",
         "It shrinks", ["It grows", "It stays the same"],
         "Each sample of delay adds a state to the loop. Its eigenvalues leave the unit circle sooner (T3). "
         "The answer the same treats the delay as harmless because it is short."),
        (3, "You halve the duty limit. What does the largest recoverable start tilt do?",
         "It halves", ["It stays the same", "It falls to a quarter"],
         r"The bound is $|z| < |w^\top B|\,u_{\max}/\lambda$ (T4), linear in $u_{\max}$. "
         "The answer the same assumes that a good controller makes up for a weak motor."),
        (3, "The start tilt lies beyond the bound of section 3. Which controller can still save the robot?",
         "No controller can", ["A faster one can", "One with higher gains can"],
         r"Beyond the bound, $\lambda |z|$ exceeds $|w^\top B|\,u_{\max}$, so $|z|$ grows for every allowed duty (T4). "
         "The answer higher gains forgets that the clip caps the duty."),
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
def test_discretization_matches_an_rk4_step():
    # Independent route: RK4 with 2,000 substeps of the linear model over one sample, input held constant.
    p = course_ballbot()
    k_e = back_emf_gain(p)
    a, b = linear_model(p, k_e)
    dt = 0.005
    ad, bd = discretize(a, b, dt)
    rng = np.random.default_rng(41)  # fixed seed: deterministic
    for _ in range(5):
        x0, u = rng.standard_normal(4), rng.uniform(-1.0, 1.0)
        x, h = x0.copy(), dt / 2000
        for _ in range(2000):
            k1 = a @ x + b * u
            k2 = a @ (x + 0.5 * h * k1) + b * u
            k3 = a @ (x + 0.5 * h * k2) + b * u
            k4 = a @ (x + h * k3) + b * u
            x = x + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        assert np.allclose(ad @ x0 + bd * u, x, atol=1e-10)


@app.function
def test_planar_drive_matches_three_motors():
    # Independent route: three motors 120 deg apart, each with tau_i = T_s (d_i - psi'_i / w0).
    # Duties d_i = -2/(3 cos a) cos(b_i) D (notebook 04), wheel speeds psi'_i = (r_k/r_w)(-cos a cos b_i)(phi' - theta').
    # The planar torque T_x = sum_i tau_i (-cos a cos b_i) must equal T_s (D - k_e (phi' - theta')).
    p = course_ballbot()
    k_e = back_emf_gain(p)
    c = math.cos(p["alpha"])
    beta = np.radians([0.0, 120.0, 240.0])
    rng = np.random.default_rng(42)  # fixed seed: deterministic
    for _ in range(20):
        duty, rel = rng.uniform(-1.0, 1.0), rng.uniform(-5.0, 5.0)
        d_i = -2.0 / (3.0 * c) * np.cos(beta) * duty
        psi = p["r_k"] / p["r_w"] * (-c * np.cos(beta)) * rel
        tau = p["t_s"] * (d_i - psi / p["w0"])
        assert abs(float(tau @ (-c * np.cos(beta))) - p["t_s"] * (duty - k_e * rel)) < 1e-12


@app.function
def test_p_only_threshold_without_motor_damping():
    # Independent route: eigenvalues of the continuous closed loop A + B K with K = (0, kp, 0, 0) and no back-EMF.
    # Above the threshold the tilt oscillates (imaginary pair); below it one eigenvalue is real and positive.
    p = course_ballbot()
    a, b = linear_model(p, 0.0)
    m11, m12, _, gamma = mass_terms(0.0, p)
    kp_min = m11 * p["g"] * gamma / (p["r_k"] / p["r_w"] * p["t_s"] * (m11 + m12))
    for factor, unstable in [(0.98, True), (1.02, False), (3.0, False)]:
        ev = np.linalg.eigvals(a + np.outer(b, [0.0, factor * kp_min, 0.0, 0.0]))
        assert (float(ev.real.max()) > 1e-6) == unstable


@app.function
def test_closed_loop_matrix_matches_a_step_by_step_run():
    # Independent route: run the sampled linear loop with an explicit queue of duties and compare after 300 samples.
    p = course_ballbot()
    k_e = back_emf_gain(p)
    a, b = linear_model(p, k_e)
    rate, delay = 200.0, 3
    ad, bd = discretize(a, b, 1.0 / rate)
    kp, kd, kv = 9.0, 0.05, 0.15
    x = np.array([0.0, 0.02, 0.1, -0.05])
    queue = [0.0] * delay
    for _ in range(300):
        queue.append(kp * x[1] + kd * x[3] + kv * x[2])
        x = ad @ x + bd * queue.pop(0)
    z = np.r_[0.02, 0.1, -0.05, np.zeros(delay)]
    z = np.linalg.matrix_power(closed_loop(kp, kd, kv, delay, rate, p, k_e), 300) @ z
    assert np.allclose(z[:3], x[1:], atol=1e-12)


@app.function
def test_nonlinear_run_matches_the_linear_loop_at_small_tilt():
    # Independent route: the nonlinear RK4 run (8 substeps) from 1e-4 rad against the linear discrete closed loop.
    # Nonlinear terms are of the order theta^2 = 1e-8 of the motion; RK4 errors are near 1e-10.
    p = course_ballbot()
    k_e = back_emf_gain(p)
    run = simulate(9.0, 0.05, 0.15, 1, 200.0, 10.0, 1e-4, 0.0, 1.0, p, k_e, substeps=8)
    f = closed_loop(9.0, 0.05, 0.15, 1, 200.0, p, k_e)
    z = np.array([1e-4, 0.0, 0.0, 0.0])
    for k in range(1, len(run["t"])):
        z = f @ z
        assert abs(z[0] - run["theta"][k]) < 1e-8 and abs(z[2] - run["dtheta"][k]) < 1e-6


@app.function
def test_recoverable_tilt_splits_bang_bang_runs():
    # Independent route: linear RK4 runs with the strongest push back, u = -limit sign((w^T B) z).
    # Just inside the bound the unstable mode returns to zero; just outside it grows. At 2 % inside,
    # z needs ln(50) / lam = 0.88 s to reach zero, so the runs last 1.2 s.
    p = course_ballbot()
    k_e = back_emf_gain(p)
    a, b = linear_model(p, k_e)
    vals, vecs = np.linalg.eig(a.T)
    w = np.real(vecs[:, int(np.argmax(vals.real))])
    limit = 0.6
    bound = recoverable_tilt(limit, p, k_e)
    for factor, returns in [(0.98, True), (1.02, False)]:
        x, h = np.array([0.0, factor * bound, 0.0, 0.0]), 2e-4
        z0 = abs(float(w @ x))
        for _ in range(6000):
            u = -limit * math.copysign(1.0, float(w @ b) * float(w @ x))
            k1 = a @ x + b * u
            k2 = a @ (x + 0.5 * h * k1) + b * u
            k3 = a @ (x + 0.5 * h * k2) + b * u
            k4 = a @ (x + h * k3) + b * u
            x = x + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        assert (abs(float(w @ x)) < 0.5 * z0) == returns


@app.function
def test_quiz_answers():
    p, c = course_ballbot(), course_gains()
    k_e = back_emf_gain(p)
    # Footing: a positive open-loop pole grows; the drive torque falls with speed (T_s (D - k_e rel), rel > 0).
    a, b = linear_model(p, k_e)
    assert float(np.linalg.eigvals(a).real.max()) > 0.0
    assert p["t_s"] * (0.5 - k_e * 10.0) < p["t_s"] * (0.5 - k_e * 1.0)
    # Section 1: the course PD has a growing real drift mode; just below the P threshold the body falls.
    assert modes(c["kp"], c["kd"], 0.0, 1, c["rate"], p, k_e)[0].real > 0.0
    a0, b0 = linear_model(p, 0.0)
    m11, m12, _, gamma = mass_terms(0.0, p)
    kp_min = m11 * p["g"] * gamma / (p["r_k"] / p["r_w"] * p["t_s"] * (m11 + m12))
    assert float(np.linalg.eigvals(a0 + np.outer(b0, [0.0, 0.98 * kp_min, 0.0, 0.0])).real.max()) > 1e-6
    # Section 2: K_v = 0.15 removes the drift, K_d = 0.5 does not; 4 samples of delay shrink the stable region.
    assert modes(c["kp"], c["kd"], 0.15, 1, c["rate"], p, k_e)[0].real < 0.0
    assert modes(c["kp"], 0.5, 0.0, 1, c["rate"], p, k_e)[0].real > 0.0
    kps, kds = np.linspace(0.5, 30.0, 30), np.linspace(0.0, 0.6, 25)
    share = [float(np.mean(stability_map(kps, kds, 0.15, d, 200.0, p, k_e) < 1.0)) for d in (0, 4)]
    assert share[1] < share[0]
    # Section 3: half the duty limit halves the bound; beyond the bound the unstable mode grows for any duty.
    assert abs(recoverable_tilt(0.3, p, k_e) / recoverable_tilt(0.6, p, k_e) - 0.5) < 1e-12
    vals, vecs = np.linalg.eig(a.T)
    i = int(np.argmax(vals.real))
    lam, w = float(vals[i].real), np.real(vecs[:, i])
    x = np.array([0.0, 1.02 * recoverable_tilt(0.6, p, k_e), 0.0, 0.0])
    assert lam * abs(float(w @ x)) > abs(float(w @ b)) * 0.6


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
    _c = course_gains()
    mo.md(rf"""
    # Balance control: a PD loop on the tilt, its drift, delay and duty limit

    The ball-bot falls in about a tenth of a second (notebook 03). A feedback loop must catch it, 200 times per second.
    ROB 311 uses a PD law on the tilt in each vertical plane.
    This notebook runs that law on the planar model, with the motor line of notebook 01 inside.
    It shows what the law does well, what it leaves out, and where delay and the duty limit end it.

    | Where this idea lives in the repository | File |
    |---|---|
    | The P, I and D terms, step responses and sampled PID | [`../robotics/14_pid_control.py`](../robotics/14_pid_control.py) |
    | A gain that weighs all states at once: LQR | [`../robotics/15_lqr.py`](../robotics/15_lqr.py) |
    | PD control with a delay on a humanoid joint | [`integrations/asimov_1/actuators.py`](../../integrations/asimov_1/actuators.py) |
    | The PID code of the closed-loop fundamentals | [`fundamentals/closed_loop/pid.py`](../../fundamentals/closed_loop/pid.py) |
    | The planar model that the loop must hold: notebook 03 | [`03_planar_dynamics.py`](03_planar_dynamics.py) |

    The course demo balances with $K_p = {_c["kp"]}$ and $K_d = {_c["kd"]}$ at {_c["rate"]:.0f} Hz, and clips the balance duty at ±{_c["limit"]}.
    Its units are planar duty per radian. A duty of 1 means full voltage on the motors, shared as in notebook 04.
    Sources: ROB 311 Lecture 20 (PID terms), Lecture 21, pp. 15 to 24 (the 200 Hz loop and the balance law), Lab 10, and the Lecture 24 demo.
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
    ## 1. PD on the tilt: the body stands, the ball drifts

    A small tilt grows with the unstable pole of notebook 03. What is the simplest push that holds the body up?
    Push against the tilt, harder the further it leans, and against its rate.
    The law $D = K_p\,\theta + K_d\,\dot\theta$ acts like a spring and a damper on the tilt (Lecture 20, p. 9).
    Each eigenvalue of the closed loop gives a mode $e^{\lambda t}$ (T2), so the eigenvalues show whether the body stands.
    The motor turns the duty into torque, but its back-EMF takes some away (T1): $T = T_s\,(D - k_e\,(\dot\varphi - \dot\theta))$.
    That line comes from notebook 01; three motors at 45° share it as $k_e = \tfrac32\cos^2\alpha\,\tfrac{r_k}{r_w}/\omega_0$.
    Without motor damping, the spring must beat gravity: $K_p > m_{11}\,g\gamma\,/\,(\tfrac{r_k}{r_w}T_s\,(m_{11}+m_{12}))$.
    The tilt law never looks at the ball. To roll at a steady speed, the motors need duty against their back-EMF.
    The PD can only give that duty through a lean, and a lean accelerates the ball. So a slow drift mode grows.
    The run below starts at rest with a small tilt and a delay of one sample.
    """)
    return


@app.cell(hide_code=True)
def _(STATE, TangleLatex, WEIGHT, mo):
    _c = course_gains()
    pd_formula = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"D &= \note{kp}{\tangle{kp}} \cdot \theta + \note{kd}{\tangle{kd}} \cdot \dot\theta \\"
                r"\theta(0) &= \note{tilt}{\tangle{th0}}^\circ"
                r"\end{aligned}"
            ),
            parameters={
                "kp": {"value": _c["kp"], "min_value": 0.2, "max_value": 40.0, "step": 0.2, "digits": 1, "color": WEIGHT},
                "kd": {"value": _c["kd"], "min_value": 0.0, "max_value": 1.0, "step": 0.01, "digits": 2, "color": WEIGHT},
                "th0": {"value": 1.0, "min_value": 0.1, "max_value": 6.0, "step": 0.1, "digits": 1, "color": STATE},
            },
            notes={
                "kp": "spring: duty per rad",
                "kd": "damper: duty per rad/s",
                "tilt": "start tilt",
            },
            theme="light",
        )
    )
    return (pd_formula,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, pd_formula):
    _v, _v0 = pd_formula.values, pd_formula.committed_values
    _p, _c = course_ballbot(), course_gains()
    _ke = back_emf_gain(_p)
    _run = simulate(_v["kp"], _v["kd"], 0.0, 1, _c["rate"], 1.0, math.radians(_v["th0"]), 0.0, 4.0, _p, _ke)
    _run0 = _run if _v == _v0 else simulate(_v0["kp"], _v0["kd"], 0.0, 1, _c["rate"], 1.0, math.radians(_v0["th0"]), 0.0, 4.0, _p, _ke)
    _m = modes(_v["kp"], _v["kd"], 0.0, 1, _c["rate"], _p, _ke)
    _fast = max(_m, key=lambda z: abs(z.imag))
    _real = [z for z in _m if abs(z.imag) < 1e-9]
    _m11, _m12, _, _gam = mass_terms(0.0, _p)
    pd_live = {
        "modes": _m, "fast": _fast, "drift": max(z.real for z in _real) if _real else _m[0].real,
        "kp_min": _m11 * _p["g"] * _gam / (_p["r_k"] / _p["r_w"] * _p["t_s"] * (_m11 + _m12)),
        "fell": bool(abs(_run["theta"][-1]) > math.radians(44.0)), "t_end": float(_run["t"][-1]),
        "speed": _p["r_k"] * float(_run["dphi"][-1]), "duty": float(np.abs(_run["duty"]).max()),
    }
    _rows = [{"t": float(t), "v": math.degrees(th), "what": "tilt θ (deg)"} for t, th in zip(_run["t"][::4], _run["theta"][::4])]
    _rows += [{"t": float(t), "v": 10.0 * _p["r_k"] * w, "what": "ball speed (dm/s)"} for t, w in zip(_run["t"][::4], _run["dphi"][::4])]
    _before = [{"t": float(t), "v": math.degrees(th)} for t, th in zip(_run0["t"][::4], _run0["theta"][::4])] if _v != _v0 else []
    _plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 50, marginRight: 16,
            x: { label: "time (s)", grid: true },
            y: { label: "value", grid: true },
            color: { domain: ["tilt θ (deg)", "ball speed (dm/s)"], range: ["#246bce", "#444444"], legend: true },
            marks: [
                Plot.ruleY([0], { stroke: "#bbbbbb" }),
                Plot.line(before, { x: "t", y: "v", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(rows, { x: "t", y: "v", stroke: "what", strokeWidth: 2 }),
            ],
        })
        """,
        variables={"rows": _rows, "before": _before},
        width=600,
        height=290,
    )
    mo.vstack(
        [
            pd_formula,
            _plot,
            mo.md(
                r"""
                A nonlinear run of the planar model at 200 Hz, duty clipped at ±1, one sample of delay.
                Blue: the tilt in degrees. Gray: the ball speed in decimetres per second. The dashed curve keeps the tilt from before the drag.
                """
            ),
        ],
        gap=0.6,
    )
    return (pd_live,)


@app.cell(hide_code=True)
def _(mo, pd_formula, pd_live):
    _live, _v = pd_live, pd_formula.values
    _f = _live["fast"]
    _end = (f"The body falls after {num(_live['t_end'], 2)} s." if _live["fell"]
            else f"After {num(_live['t_end'], 1)} s the ball rolls at {num(_live['speed'], 3)} m/s.")
    mo.md(rf"""
    **Analogy.** A waiter balances a tall tray perfectly, but nobody tells him where to walk. He drifts across the room.

    **Do.** Predict first, then drag to check:

    1. Lower $K_p$ step by step. Where does the body fall?
    2. Set $K_d$ to zero. Does the body still stand? What damps it now?
    3. Raise $K_p$ to 30. Does the drift become slower or faster?

    **Observe.** The fastest mode is ${num(_f.real, 1)} \pm {num(abs(_f.imag), 1)}j$ 1/s: the tilt rings at {num(abs(_f.imag) / (2 * math.pi), 1)} Hz.
    The slowest mode grows at {num(_live["drift"], 3)} 1/s; it moves the ball, not the tilt.
    Without motor damping, the body would need $K_p > {num(_live["kp_min"], 2)}$.
    The largest duty in the run is {num(_live["duty"], 2)}. {_end}
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_pd = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_pd])
    return (check_pd,)


@app.cell(hide_code=True)
def _(check_pd, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_pd.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Sampling and delay: the stable region shrinks

    A small feedback on the ball rate, $K_v\,\dot\varphi$, removes the drift of section 1. Notebook 08 builds it into a steering loop.
    With it, the whole loop can be stable. But a computer runs the loop at fixed samples, with data of some age.
    Does the loop stay stable? That depends on how often the loop runs and how old its data are.
    The loop computes the duty from the state at sample $k$ and applies it $d$ samples later.
    In the discrete closed loop, each sample of delay adds one state.
    Each eigenvalue $\mu$ scales its mode by $\mu$ per sample (T3). So the loop is stable when all eigenvalues lie inside the unit circle.
    The map shows this for a grid of $K_p$ and $K_d$. A filter on the tilt adds its own delay (notebook 06).
    Sources: Lecture 21, p. 15 (the four steps of the 200 Hz loop) and p. 17 (the discrete PID).
    """)
    return


@app.cell(hide_code=True)
def _(DATA, TangleLatex, WEIGHT, mo):
    map_formula = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"D_{k+d} &= K_p\theta_k + K_d\dot\theta_k + \note{kv}{\tangle{kv}} \cdot \dot\varphi_k \\"
                r"f &= \note{rate}{\tangle{rate}}\ \text{Hz},\quad \text{delay} = \note{delay}{\tangle{ms}}\ \text{ms}"
                r"\end{aligned}"
            ),
            parameters={
                "kv": {"value": 0.15, "min_value": -0.2, "max_value": 0.5, "step": 0.01, "digits": 2, "color": WEIGHT},
                "rate": {"value": 200.0, "min_value": 50.0, "max_value": 500.0, "step": 10.0, "digits": 0, "color": DATA},
                "ms": {"value": 5.0, "min_value": 0.0, "max_value": 30.0, "step": 1.0, "digits": 0, "color": DATA},
            },
            notes={
                "kv": "ball-rate gain",
                "rate": "loop rate",
                "delay": "age of the data",
            },
            theme="light",
        )
    )
    return (map_formula,)


@app.cell(hide_code=True)
def _(ObservablePlot, map_formula, mo):
    _v = map_formula.values
    _p, _c = course_ballbot(), course_gains()
    _ke = back_emf_gain(_p)
    _d = int(round(_v["ms"] * 1e-3 * _v["rate"]))
    _kps = np.linspace(0.5, 30.0, 30)
    _kds = np.linspace(0.0, 0.6, 25)
    _rho = stability_map(_kps, _kds, _v["kv"], _d, _v["rate"], _p, _ke)
    _sigma = np.log(_rho) * _v["rate"]
    _course = float(np.max(np.abs(np.linalg.eigvals(closed_loop(_c["kp"], _c["kd"], _v["kv"], _d, _v["rate"], _p, _ke)))))
    _max_d = None
    for _dd in range(0, 61):
        if np.max(np.abs(np.linalg.eigvals(closed_loop(_c["kp"], _c["kd"], _v["kv"], _dd, _v["rate"], _p, _ke)))) >= 1.0:
            _max_d = _dd
            break
    map_live = {"d": _d, "share": float(np.mean(_rho < 1.0)), "course": _course,
                "course_sigma": math.log(_course) * _v["rate"], "max_d": _max_d}
    _dkp, _dkd = _kps[1] - _kps[0], _kds[1] - _kds[0]
    _rows = []
    for _i, _kd in enumerate(_kds):
        for _j, _kp in enumerate(_kps):
            _s = float(_sigma[_i, _j])
            _cls = "stable" if _s < 0 else ("drifts (under 1/s)" if _s < 1.0 else "falls")
            _rows.append({"x1": float(_kp - _dkp / 2), "x2": float(_kp + _dkp / 2), "y1": float(_kd - _dkd / 2),
                          "y2": float(_kd + _dkd / 2), "c": _cls})
    _plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 56, marginRight: 16,
            x: { label: "K_p (duty per rad)" },
            y: { label: "K_d (duty per rad/s)" },
            color: { domain: ["stable", "drifts (under 1/s)", "falls"], range: ["#147a68", "#e8c37a", "#b45b1b"], legend: true },
            marks: [
                Plot.rect(rows, { x1: "x1", x2: "x2", y1: "y1", y2: "y2", fill: "c" }),
                Plot.dot(course, { x: "kp", y: "kd", r: 6, fill: "#222222" }),
                Plot.text(course, { x: "kp", y: "kd", text: (d) => "course", dy: -12, fill: "#222222" }),
            ],
        })
        """,
        variables={"rows": _rows, "course": [{"kp": _c["kp"], "kd": _c["kd"]}]},
        width=600,
        height=320,
    )
    mo.vstack(
        [
            map_formula,
            _plot,
            mo.md(
                r"""
                Each cell is one pair of gains. Green: all modes decay. Yellow: a mode grows slower than 1/s, a drift that an operator can still catch.
                Orange: a mode grows faster; the robot falls. The black dot marks the course gains.
                """
            ),
        ],
        gap=0.6,
    )
    return (map_live,)


@app.cell(hide_code=True)
def _(map_formula, map_live, mo):
    _live, _v = map_live, map_formula.values
    _state = "stable" if _live["course"] < 1.0 else f"not stable: its slowest mode grows at {num(_live['course_sigma'], 3)} 1/s"
    _limit = ("more than 60 samples" if _live["max_d"] is None
              else f"{_live['max_d']} samples ({num(1e3 * _live['max_d'] / _v['rate'], 0)} ms)")
    mo.md(rf"""
    **Analogy.** Steer a car while you look at a video of the road that is half a second old. Gentle steering still works; quick steering makes you weave.

    **Do.** Predict first, then drag to check:

    1. Set $K_v$ to zero. What happens to the green region?
    2. Raise the delay to 20 ms at 200 Hz. Which corner of the map turns orange first?
    3. Keep 10 ms of delay and raise the loop rate. Does the faster loop win the region back?

    **Observe.** The delay is {_live["d"]} samples. {num(100 * _live["share"], 0)} % of the map is stable.
    The course gains with this $K_v$ are {_state}.
    With these gains, the loop first loses stability at a delay of {_limit}.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_delay = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_delay])
    return (check_delay,)


@app.cell(hide_code=True)
def _(check_delay, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_delay.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. The duty limit: how far can the robot lean and still return?

    Sections 1 and 2 let the motors give any duty. They cannot.
    The motors cannot give more than full voltage, and the course clips the balance duty at ±0.6 (Lecture 24, p. 23).
    How far may the robot lean before no allowed duty can save it?
    The open-loop model has one unstable mode. Its left eigenvector $w$ (T4) picks it out: $z = w^\top x$ with $\dot z = \lambda z + (w^\top B)\,u$.
    A bounded duty can pull it back only while $|z| < |w^\top B|\,u_{\max}/\lambda$.
    Beyond that line no controller can save the robot. Inside it, a good controller can, but the PD may waste part of the room.
    The run uses the course gains, $K_v = 0.15$, 200 Hz and one sample of delay, on the nonlinear model.
    Source: the bound is the standard null-controllable region of one unstable mode; ROB 311 states the clip.
    """)
    return


@app.cell(hide_code=True)
def _(STATE, TangleLatex, WEIGHT, mo):
    limit_formula = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"|D| &\le \note{limit}{\tangle{lim}} \\"
                r"\theta(0) &= \note{tilt}{\tangle{th0}}^\circ,\quad \dot\theta(0) = \note{rate}{\tangle{w0}}\ {}^\circ/\text{s}"
                r"\end{aligned}"
            ),
            parameters={
                "lim": {"value": 0.6, "min_value": 0.05, "max_value": 1.0, "step": 0.05, "digits": 2, "color": WEIGHT},
                "th0": {"value": 4.0, "min_value": 0.5, "max_value": 25.0, "step": 0.5, "digits": 1, "color": STATE},
                "w0": {"value": 0.0, "min_value": -60.0, "max_value": 60.0, "step": 2.0, "digits": 0, "color": STATE},
            },
            notes={
                "limit": "duty limit",
                "tilt": "start tilt",
                "rate": "start tilt rate",
            },
            theme="light",
        )
    )
    return (limit_formula,)


@app.cell(hide_code=True)
def _(ObservablePlot, limit_formula, mo):
    _v = limit_formula.values
    _p, _c = course_ballbot(), course_gains()
    _ke = back_emf_gain(_p)
    _run = simulate(_c["kp"], _c["kd"], 0.15, 1, _c["rate"], _v["lim"], math.radians(_v["th0"]), math.radians(_v["w0"]), 2.0, _p, _ke)
    _bound = math.degrees(recoverable_tilt(_v["lim"], _p, _ke, math.radians(_v["w0"])))
    limit_live = {"bound": _bound, "fell": bool(abs(_run["theta"][-1]) > math.radians(44.0)), "t_end": float(_run["t"][-1]),
                  "bound_full": math.degrees(recoverable_tilt(1.0, _p, _ke)),
                  "sat": float(np.mean(np.abs(_run["duty"]) >= _v["lim"] - 1e-12))}
    _rows = [{"t": float(t), "v": math.degrees(th), "what": "tilt θ (deg)"} for t, th in zip(_run["t"][::2], _run["theta"][::2])]
    _rows += [{"t": float(t), "v": 10.0 * u, "what": "duty × 10"} for t, u in zip(_run["t"][::2], _run["duty"][::2])]
    _plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 50, marginRight: 16,
            x: { label: "time (s)", grid: true },
            y: { label: "value", domain: [-15, 30], clamp: true, grid: true },
            color: { domain: ["tilt θ (deg)", "duty × 10"], range: ["#246bce", "#a23b78"], legend: true },
            marks: [
                Plot.ruleY([bound], { stroke: "#b45b1b", strokeDasharray: "6,3" }),
                Plot.ruleY([0], { stroke: "#bbbbbb" }),
                Plot.line(rows, { x: "t", y: "v", stroke: "what", strokeWidth: 2 }),
            ],
        })
        """,
        variables={"rows": _rows, "bound": _bound},
        width=600,
        height=290,
    )
    mo.vstack(
        [
            limit_formula,
            _plot,
            mo.md(
                r"""
                Blue: the tilt of a nonlinear run. Purple: ten times the applied duty, so the clip shows as a flat top.
                The orange dashed line is the largest start tilt that any controller with this limit can recover.
                It comes from the linear model at the chosen start rate.
                """
            ),
        ],
        gap=0.6,
    )
    return (limit_live,)


@app.cell(hide_code=True)
def _(limit_formula, limit_live, mo):
    _live, _v = limit_live, limit_formula.values
    _end = (f"The PD loses the body after {num(_live['t_end'], 2)} s." if _live["fell"]
            else "The PD brings the body back.")
    mo.md(rf"""
    **Analogy.** A cyclist on a tightrope can catch a small wobble with the handlebar. A large one needs more force than the arms have.

    **Do.** Predict first, then drag to check:

    1. Raise the start tilt in steps of 1°. Where does the PD fail? Is that before or at the orange line?
    2. Give the body a start rate toward the fall. How far does the line move?
    3. Halve the duty limit. Does the line halve too?

    **Observe.** With the limit {num(_v["lim"], 2)} and this start rate, no controller recovers from more than {num(_live["bound"], 2)}°.
    {_end} The duty sits at its clip for {num(100 * _live["sat"], 0)} % of the run.
    With the full duty of 1, the line would lie at {num(_live["bound_full"], 2)}°.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_limit = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_limit])
    return (check_limit,)


@app.cell(hide_code=True)
def _(check_limit, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_limit.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: one planar motor from three real ones": mo.md(r"""
            Why one planar motor? The model of notebook 03 has one torque per plane, but the robot has three motors.
            Notebook 04 shares a planar duty $D$ as $d_i = -\tfrac{2}{3\cos\alpha}\cos\beta_i\,D$. The course demo uses the same split.
            Each motor gives $\tau_i = T_s\,(d_i - \dot\psi_i/\omega_0)$ (notebook 01), with $\dot\psi_i = \tfrac{r_k}{r_w}(-\cos\alpha\cos\beta_i)(\dot\varphi - \dot\theta)$.
            The planar torque is $T = \sum_i \tau_i\,(-\cos\alpha\cos\beta_i)$. With $\sum_i\cos^2\beta_i = 3/2$:

            $$T = T_s\Big(D - \tfrac32\cos^2\alpha\,\tfrac{r_k}{r_w}\,\frac{\dot\varphi - \dot\theta}{\omega_0}\Big).$$

            The test `test_planar_drive_matches_three_motors` checks this against three separate motors.
            """),
            "Derivation: the P threshold and the drift mode": mo.md(r"""
            Why look at the sign of the bracket? A positive sign gives a real positive eigenvalue, a mode that grows (T2).
            Without damping and with $D = K_p\theta$, the model gives $\ddot\theta = \tfrac{1}{\det M}\big(m_{11}g\gamma - \tfrac{r_k}{r_w}T_s K_p (m_{11} + m_{12})\big)\theta$.
            The bracket must be negative, which gives the threshold of section 1. The test `test_p_only_threshold_without_motor_damping` checks it.
            Why does the ball drift? The back-EMF (T1) asks for duty whenever the ball rolls.
            With back-EMF, a steady ball rate $\dot\varphi$ needs $D = k_e\dot\varphi$ for zero torque. The PD makes that duty only through $\theta = k_e\dot\varphi/K_p$.
            That lean accelerates the ball (notebook 03, section 3), so the ball rate feeds itself. The mode is slow because $k_e/K_p$ is small.
            A term $K_v\dot\varphi$ provides the duty directly and breaks the loop.
            """),
            "Derivation: the sampled loop and the recoverable region": mo.md(r"""
            Why hold the duty? The computer sets one duty per sample and keeps it until the next sample.
            Hold the duty over each sample: $x_{k+1} = A_d x_k + B_d u_k$ with $[A_d\ B_d]$ from the exponential of $\begin{bmatrix}A & B\\ 0 & 0\end{bmatrix}\Delta t$.
            A delay of $d$ samples stores the last $d$ duties as extra states. The tests `test_discretization_matches_an_rk4_step`,
            `test_closed_loop_matrix_matches_a_step_by_step_run` and `test_nonlinear_run_matches_the_linear_loop_at_small_tilt` check the loop.
            Why a left eigenvector? It turns the four states into the one number $z$ that grows (T4).
            For the bound, take the left eigenvector $w$ of $A$ for its unstable eigenvalue $\lambda$. Then $\dot z = \lambda z + (w^\top B)u$ for $z = w^\top x$.
            With $|u| \le u_{\max}$, $z$ can shrink only while $\lambda|z| < |w^\top B|u_{\max}$.
            The test `test_recoverable_tilt_splits_bang_bang_runs` pushes back with full duty from 2 % inside and 2 % outside the bound.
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

            **Teach back.** A team runs the course gains on the tilt alone. The robot balances, but within seconds it rolls away and speeds up.
            They want to raise $K_d$. Explain what happens and what they should add. Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(rf"""
            The tilt loop works: the body stands. But no term looks at the ball.
            The motors' back-EMF asks for duty whenever the ball rolls. The PD supplies it only through a lean, and the lean accelerates the ball.
            In this model the drift mode grows at {num(_n["drift"], 3)} 1/s.
            From a 1° start the ball reaches {num(_n["speed"], 2)} m/s after {num(_n["t"], 0)} s.
            A larger $K_d$ does not touch this mode. A small ball-rate term does: with $K_v = 0.15$ the slowest mode decays at {num(_n["fixed"], 3)} 1/s.
            The course adds exactly such a loop on the ball speed, in parallel to the balance law (notebook 08).
            """)}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread section 1 and the derivation of the drift mode.
            Then compare with the full-state gain of [`../robotics/15_lqr.py`](../robotics/15_lqr.py), which weighs every state at once.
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
