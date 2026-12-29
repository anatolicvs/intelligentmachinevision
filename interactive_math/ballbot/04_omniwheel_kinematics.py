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
def course_geometry(alpha_deg=45.0):
    """Ball and wheel geometry of the ROB 311 ball-bot (SI units).

    Ball radius, wheel radius and the contact angle 45 deg: ROB 311 Lecture 12, p. 18.
    The wheel azimuths 0, 120 and 240 deg are the convention of this notebook.
    """
    return {
        "r_k": 0.11925,
        "r_w": 0.0478,
        "alpha": math.radians(alpha_deg),
        "beta": np.radians([0.0, 120.0, 240.0]),
    }


@app.function
def course_drive():
    """Motor numbers at the wheel: the 70:1 gear motor that ROB 311 Lecture 11, p. 16 picks from the catalog.

    150 rpm without load and 27 kg cm (2.65 N m) at stall, both at the gearbox output.
    The encoder gives 64 counts per motor turn, so 64 * 70 = 4480 counts per wheel turn (Lecture 16, p. 13).
    """
    return {"w_max": 150.0 * 2.0 * math.pi / 60.0, "t_stall": 27.0 * 9.81 / 100.0, "cpr": 64, "gear": 70}


@app.function
def drive_dirs(beta):
    """Horizontal drive direction d_i = (-sin beta_i, cos beta_i) of each wheel, as rows."""
    beta = np.asarray(beta, dtype=float)
    return np.column_stack([-np.sin(beta), np.cos(beta)])


@app.function
def unit_rows(alpha, beta):
    """Rows u_i = (-cos a cos b_i, -cos a sin b_i, sin a): the direction p_i x d_i of each contact, divided by r_k."""
    beta = np.asarray(beta, dtype=float)
    c, s = math.cos(alpha), math.sin(alpha)
    return np.column_stack([-c * np.cos(beta), -c * np.sin(beta), np.full(beta.shape, s)])


@app.function
def wheel_jacobian(g):
    """J with psi' = J w: wheel speeds from the ball's angular velocity relative to the body. J = (r_k / r_w) U."""
    return g["r_k"] / g["r_w"] * unit_rows(g["alpha"], g["beta"])


@app.function
def wheel_speeds(vx, vy, yaw_rate, g):
    """Wheel speeds (rad/s) for the ball velocity (vx, vy) in m/s and the body yaw rate in rad/s.

    r_w psi'_i = cos(alpha) d_i . v - r_k sin(alpha) yaw_rate. The body stays upright; the ball does not spin about the vertical.
    """
    d = drive_dirs(g["beta"])
    c, s = math.cos(g["alpha"]), math.sin(g["alpha"])
    return (c * (d @ np.array([vx, vy])) - g["r_k"] * s * yaw_rate) / g["r_w"]


@app.function
def body_motion(psi_dot, g):
    """Inverse of wheel_speeds: (vx, vy, yaw_rate) from three wheel speeds.

    Sum_i d_i d_i^T = 3/2 I and Sum_i d_i = 0 for three wheels 120 deg apart, so the inverse splits in two parts.
    """
    d = drive_dirs(g["beta"])
    c, s = math.cos(g["alpha"]), math.sin(g["alpha"])
    psi_dot = np.asarray(psi_dot, dtype=float)
    v = 2.0 * g["r_w"] / (3.0 * c) * (d.T @ psi_dot)
    yaw = -g["r_w"] / (3.0 * g["r_k"] * s) * float(np.sum(psi_dot))
    return float(v[0]), float(v[1]), yaw


@app.function
def wheel_torques(tx, ty, tz, alpha, beta):
    """Wheel torques (N m) that give the planar torques tx, ty and the yaw torque tz: Sum_i tau_i u_i = (tx, ty, tz).

    tau_i = -2/(3 cos a) (cos b_i tx + sin b_i ty) + tz / (3 sin a). The ball feels (r_k / r_w) times this torque,
    as the virtual wheel of notebook 03 does.
    """
    beta = np.asarray(beta, dtype=float)
    c, s = math.cos(alpha), math.sin(alpha)
    return -2.0 / (3.0 * c) * (np.cos(beta) * tx + np.sin(beta) * ty) + tz / (3.0 * s)


@app.function
def det_factor(alpha):
    """|det U| = (3 sqrt(3) / 2) cos^2(a) sin(a) for three wheels 120 deg apart. Zero means a lost direction."""
    return 1.5 * math.sqrt(3.0) * math.cos(alpha) ** 2 * math.sin(alpha)


@app.function
def max_speed(heading, yaw_rate, w_max, g):
    """Largest ball speed (m/s) along the heading (rad) at the yaw rate, with |psi'_i| <= w_max on every wheel.

    Wheel i needs |cos(a) v c_i - y| <= r_w w_max with c_i = d_i . (cos h, sin h) and y = r_k sin(a) yaw_rate.
    Returns 0 when the yaw rate alone uses up a wheel.
    """
    c, s = math.cos(g["alpha"]), math.sin(g["alpha"])
    y = g["r_k"] * s * yaw_rate
    cap = g["r_w"] * w_max
    if abs(y) > cap:
        return 0.0
    best = math.inf
    for ci in drive_dirs(g["beta"]) @ np.array([math.cos(heading), math.sin(heading)]):
        if ci * c > 1e-12:
            best = min(best, (cap + y) / (c * ci))
        elif ci * c < -1e-12:
            best = min(best, (cap - y) / (-c * ci))
    return best


@app.function
def encoder_run(cpr, gear, rate, window, heading, g, seed=0, t_end=2.0):
    """Seeded simulation of three wheel encoders while the ball moves along the heading with a changing speed.

    Ball speed: 0.4 + 0.3 sin(2 pi 0.7 t) m/s. Each encoder counts floor(psi * counts_per_rad + offset) with a random
    offset in [0, 1). The speed estimate takes the count difference over `window` samples and maps it back with body_motion.
    Returns the times, the true mean speed over each window, the estimate and the counts per radian.
    """
    rng = np.random.default_rng(seed)
    per_rad = cpr * gear / (2.0 * math.pi)
    dt = 1.0 / rate
    t = dt * np.arange(int(round(t_end * rate)) + 1)
    w = 2.0 * math.pi * 0.7
    dist = 0.4 * t + 0.3 * (1.0 - np.cos(w * t)) / w
    hx, hy = math.cos(heading), math.sin(heading)
    c = math.cos(g["alpha"])
    psi = np.outer(dist, c * (drive_dirs(g["beta"]) @ np.array([hx, hy])) / g["r_w"])
    counts = np.floor(psi * per_rad + rng.uniform(0.0, 1.0, 3))
    rates = (counts[window:] - counts[:-window]) / (window * dt * per_rad)
    d = drive_dirs(g["beta"])
    v_est = 2.0 * g["r_w"] / (3.0 * c) * (rates @ d) @ np.array([hx, hy])
    v_true = (dist[window:] - dist[:-window]) / (window * dt)
    return {"t": t[window:] - 0.5 * window * dt, "true": v_true, "est": v_est, "per_rad": per_rad}


@app.function
def speed_noise(cpr, gear, rate, window, g):
    """Standard deviation of the speed estimate from count quantization alone (m/s).

    Each count difference holds two independent uniform rounding errors: variance 2/12 counts^2.
    The wheel speed error is sqrt(1/6) / (counts_per_rad * window * dt); the map back to the ball multiplies by
    sqrt(2/3) r_w / cos(alpha) on each axis.
    """
    per_rad = cpr * gear / (2.0 * math.pi)
    sigma_w = math.sqrt(1.0 / 6.0) * rate / (per_rad * window)
    return math.sqrt(2.0 / 3.0) * g["r_w"] * sigma_w / math.cos(g["alpha"])


@app.function
def teach_back_numbers():
    """Numbers of the teach-back question: the course ball-bot at 1 m/s, without and with a yaw rate of 90 deg/s."""
    g, m = course_geometry(), course_drive()
    worst = min(max_speed(h, 0.0, m["w_max"], g) for h in np.radians(np.arange(0.0, 360.0, 1.0)))
    turning = min(max_speed(h, math.radians(90.0), m["w_max"], g) for h in np.radians(np.arange(0.0, 360.0, 1.0)))
    fastest = max(abs(wheel_speeds(1.0 * math.cos(h), 1.0 * math.sin(h), 0.0, g)).max()
                  for h in np.radians(np.arange(0.0, 360.0, 1.0)))
    return {"worst": worst, "turning": turning, "fastest_rpm": fastest * 60.0 / (2.0 * math.pi)}


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("How fast does omni wheel i turn when the ball moves with velocity v and the body yaws at Omega?",
         "$r_{w}$ $\\psi'_{i}$ = cos(alpha) $d_{i}$ . v - $r_{k}$ sin(alpha) Omega, with $d_{i}$ the wheel's horizontal drive direction."),
        ("Why does an omni wheel not block the ball's motion along the wheel axis?",
         "Its rollers turn freely about axes along the rim. Only the speed along the drive direction couples to the wheel."),
        ("How do you get the wheel torques from the torques you want on the ball?",
         "By power balance: ball torque = $J^{\\top}$ tau. Invert: $\\tau_{i}$ = -2/(3 cos a)(cos $b_{i}$ $T_{x}$ + sin $b_{i}$ $T_{y}$) + $T_{z}$/(3 sin a)."),
        ("What does the contact angle alpha trade?",
         "Horizontal torque per wheel torque grows with cos(alpha); ball speed per wheel speed grows with 1/cos(alpha). "
         "Yaw torque grows with sin(alpha). It acts like a gear ratio."),
        ("When do three omni wheels lose a direction of motion?",
         "When det J = 0: |det| is proportional to cos^2(a) sin(a), so at alpha = 0 (no yaw) and alpha = 90 deg (no tilt torque)."),
        ("How large is the speed error of an encoder difference?",
         "sqrt(1/6) counts over the window time: $q_{\\mathrm{rad}}$ / (n dt sqrt(6)). A wider window divides the error by n, not by sqrt(n), "
         "but adds a delay of n/2 samples."),
        ("How many counts per wheel turn does the ROB 311 drive give?",
         "64 per motor turn times the 70:1 gearbox: 4480, that is 713 counts per radian."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Rigid turn: ω cross p",
         r"Every point $p$ of a body that turns about the origin at the angular velocity $\omega$ moves at $\omega \times p$."),
        ("T2", "Omni wheel: drive direction only",
         "An ideal omni wheel turns only with the surface speed along its drive direction. Its free rollers pass the rest."),
        ("T3", "Power of a torque",
         r"A torque $\tau$ on a body that turns at $\omega$ delivers the power $\tau \cdot \omega$."),
        ("T4", "Uniform error: variance 1/12",
         "An error spread evenly over an interval of width 1 has the variance 1/12."),
        ("T5", "Independent variances add",
         "The variance of a sum of two independent random variables is the sum of their variances."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("W", "Wheel speeds from ball motion", ["T1", "T2"]),
        ("J", "Wheel torques: the transpose", ["W", "T3"]),
        ("E", "Encoder speed noise over a window", ["W", "T4", "T5"]),
        ("G", "Drive and sense with three wheels", ["J", "E"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "A map takes x to y. Its Jacobian at x is J. Which change of y does a small change dx give?",
         "J dx", ["dx", "J⁻¹ dx", "J² dx"],
         r"The Jacobian is the tangent of the map: $y(x + dx) \approx y(x) + J\,dx$. "
         r"The answer $J^{-1} dx$ runs the map backward. "
         "If this was new, read [Derivatives and Jacobians](../foundations/03_derivatives_jacobians.py), section 2."),
        ("footing", "Both wheels of a differential drive turn at the same speed. What does the robot do?",
         "It drives straight", ["It turns on the spot", "It turns about one wheel"],
         r"The turn rate is $\omega = (v_r - v_l)/l = 0$, so the robot only drives. "
         "The answer on the spot needs two opposite wheel speeds. "
         "If this was new, read [Differential drive](../robotics/01_differential_drive.py), section 1."),
        ("footing", "A ball of radius 0.1 m rolls without slip at 5 rad/s. How fast does its centre move?",
         "0.5 m/s", ["5.0 m/s", "50 m/s"],
         r"Rolling without slip moves the centre by $r\varphi$, so its speed is $r\dot\varphi = 0.1 \cdot 5 = 0.5$ m/s. "
         "The answer 5.0 m/s forgets the radius. "
         "If this was new, read [Planar dynamics](03_planar_dynamics.py), section 1."),
        (1, "The ball moves along the drive direction of wheel 1, with no yaw. How do the other two wheels turn?",
         "Half as fast, the other way", ["Not at all", "As fast, the same way", "As fast, the other way"],
         r"Each wheel takes $\cos\alpha\,d_i \cdot v$ (T2). The other two drive directions lie 120° away: "
         r"$\cos 120^\circ = -\tfrac12$. The answer not at all assumes that each wheel serves one direction only."),
        (1, "The body yaws in place while the ball does not roll. How do the three wheels turn?",
         "All at the same speed", ["Only one wheel turns", "None of them turns"],
         r"With $v = 0$ each wheel gets $r_w\dot\psi_i = -r_k\sin\alpha\,\Omega_z$. The term holds no $\beta_i$. "
         "The answer none ignores the yaw term of the formula."),
        (2, "Which ball torque do the wheel torques τ give, if J maps ball spin to wheel speeds?",
         "J transposed times τ", ["J times τ", "J inverse times τ"],
         r"The motor power is $\tau^\top J\omega = (J^\top\tau)\cdot\omega$ (T3), so the ball feels $J^\top\tau$. "
         "The answer J times τ uses the speed map in the wrong direction."),
        (2, "The controller asks for a yaw torque only, no planar torque. How do the three wheel torques compare?",
         "All three are equal", ["One wheel takes it all", "They add up to zero"],
         r"Then $\tau_i = T_z/(3\sin\alpha)$ for every wheel. "
         r"The answer add up to zero holds for the planar part: the sums of $\cos\beta_i$ and $\sin\beta_i$ vanish."),
        (3, "The window grows from 1 to 4 samples. What happens to the speed noise from the counts?",
         "It falls to a quarter", ["It falls to a half", "It stays the same"],
         r"The count error stays $1/\sqrt6$ counts, but the time base grows 4 times: $\sigma \propto 1/n$. "
         r"The answer a half uses the $1/\sqrt n$ rule for many independent errors."),
        (3, "What does a wider window of n samples cost?",
         "A delay of n/2 samples", ["More noise in the speed", "Nothing at all"],
         "The difference gives the mean speed over the window. That mean belongs to its middle, n/2 samples ago. "
         "The answer more noise has it backward: the window divides the noise by n."),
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
def rotate(vec, axis_angle):
    """Rodrigues rotation of vec by the rotation vector axis_angle (rad)."""
    theta = float(np.linalg.norm(axis_angle))
    if theta == 0.0:
        return np.asarray(vec, dtype=float)
    k = np.asarray(axis_angle, dtype=float) / theta
    vec = np.asarray(vec, dtype=float)
    return vec * math.cos(theta) + np.cross(k, vec) * math.sin(theta) + k * float(k @ vec) * (1.0 - math.cos(theta))


@app.function
def test_wheel_speeds_match_a_rigid_body_rotation():
    # Independent route: turn the ball by w dt with Rodrigues' formula and move each contact point.
    # Its displacement along the drive direction, divided by r_w dt, is the wheel speed. dt = 1e-7 s leaves errors near 1e-6.
    rng = np.random.default_rng(11)  # fixed seed: deterministic
    for _ in range(20):
        g = course_geometry(rng.uniform(10.0, 80.0))
        g["beta"] = g["beta"] + rng.uniform(0.0, 2.0 * math.pi)
        w = rng.uniform(-10.0, 10.0, 3)
        dt = 1e-7
        want = []
        for b, d in zip(g["beta"], drive_dirs(g["beta"])):
            p = g["r_k"] * np.array([math.sin(g["alpha"]) * math.cos(b), math.sin(g["alpha"]) * math.sin(b), math.cos(g["alpha"])])
            move = rotate(p, w * dt) - p
            want.append(float(move[:2] @ d) / (g["r_w"] * dt))
        assert np.allclose(wheel_jacobian(g) @ w, want, atol=1e-5)


@app.function
def test_rolling_formula_and_its_inverse():
    # Independent route: build the ball's angular velocity from the no-slip condition at the floor,
    # v + w x (0, 0, -r_k) = 0, by least squares; subtract the body yaw; apply J. Then invert with body_motion.
    rng = np.random.default_rng(12)  # fixed seed: deterministic
    g = course_geometry()
    for _ in range(50):
        vx, vy, yaw = rng.uniform(-2.0, 2.0), rng.uniform(-2.0, 2.0), rng.uniform(-3.0, 3.0)
        r = np.array([0.0, 0.0, -g["r_k"]])
        skew_r = np.array([[0.0, -r[2], r[1]], [r[2], 0.0, -r[0]], [-r[1], r[0], 0.0]])
        a = np.vstack([-skew_r, [0.0, 0.0, 1.0]])  # w x r = -r x w; last row: no spin about the vertical
        w_ball = np.linalg.lstsq(a, np.array([-vx, -vy, 0.0, 0.0]), rcond=None)[0]
        rel = w_ball - np.array([0.0, 0.0, yaw])
        assert np.allclose(wheel_jacobian(g) @ rel, wheel_speeds(vx, vy, yaw, g), atol=1e-9)
        assert np.allclose(body_motion(wheel_speeds(vx, vy, yaw, g), g), (vx, vy, yaw), atol=1e-9)


@app.function
def test_torque_map_conserves_power_and_solves_the_system():
    # Independent routes: power sum_i tau_i psi'_i = ball torque . w with ball torque = J^T tau,
    # and np.linalg.solve on U^T tau = T for the closed-form wheel torques.
    rng = np.random.default_rng(13)  # fixed seed: deterministic
    for _ in range(30):
        g = course_geometry(rng.uniform(10.0, 80.0))
        tau, w = rng.uniform(-1.0, 1.0, 3), rng.uniform(-5.0, 5.0, 3)
        jac = wheel_jacobian(g)
        assert abs(float(tau @ (jac @ w)) - float((jac.T @ tau) @ w)) < 1e-12
        t = rng.uniform(-1.0, 1.0, 3)
        u = unit_rows(g["alpha"], g["beta"])
        assert np.allclose(wheel_torques(*t, g["alpha"], g["beta"]), np.linalg.solve(u.T, t), atol=1e-12)
        assert np.allclose(jac.T @ wheel_torques(*t, g["alpha"], g["beta"]), g["r_k"] / g["r_w"] * t, atol=1e-12)


@app.function
def test_determinant_and_the_best_contact_angle():
    # Independent route: numpy's determinant on a grid of angles, and a grid search for its peak.
    grid = np.radians(np.linspace(0.5, 89.5, 8901))
    dets = [abs(np.linalg.det(unit_rows(a, np.radians([0.0, 120.0, 240.0])))) for a in grid]
    assert np.allclose(dets, [det_factor(a) for a in grid], atol=1e-12)
    best = float(grid[int(np.argmax(dets))])
    assert abs(best - math.atan(1.0 / math.sqrt(2.0))) < math.radians(0.02)


@app.function
def test_max_speed_matches_a_scan_of_the_wheel_limits():
    # Independent route: raise the speed in steps of 1e-4 m/s until a wheel passes its limit.
    # The wheel speeds come from the Jacobian and the rolling ball, not from the closed form of section 1.
    rng = np.random.default_rng(14)  # fixed seed: deterministic
    w_max = course_drive()["w_max"]
    for _ in range(30):
        g = course_geometry(rng.uniform(20.0, 70.0))
        h, yaw = rng.uniform(0.0, 2.0 * math.pi), rng.uniform(-1.5, 1.5)
        speeds = np.arange(0.0, 3.0, 1e-4)
        rel = np.vstack([-speeds * math.sin(h) / g["r_k"], speeds * math.cos(h) / g["r_k"], np.full(speeds.shape, -yaw)])
        ok = np.all(np.abs(wheel_jacobian(g) @ rel) <= w_max, axis=0)
        scan = float(speeds[np.argmin(ok)] - 1e-4) if not ok.all() else 3.0
        assert abs(min(max_speed(h, yaw, w_max, g), 3.0) - scan) < 2e-4


@app.function
def test_encoder_noise_matches_the_quantization_formula():
    # Independent route: the seeded encoder simulation against the closed-form standard deviation.
    # With 20,000 samples the sample standard deviation has a relative spread near 0.5 %; the tolerance is 8 %.
    # The heading 20 deg keeps every wheel turning, so the rounding errors do not lock in step.
    g, m = course_geometry(), course_drive()
    assert abs(m["cpr"] * m["gear"] / (2.0 * math.pi) - 713.0141) < 1e-4
    for rate, window in [(200, 1), (200, 4), (1000, 10)]:
        run = encoder_run(m["cpr"], m["gear"], rate, window, math.radians(20.0), g, seed=7, t_end=20_000 / rate)
        sim = float(np.std(run["est"] - run["true"]))
        assert abs(sim / speed_noise(m["cpr"], m["gear"], rate, window, g) - 1.0) < 0.08


@app.function
def test_quiz_answers():
    g = course_geometry()
    # Footing: the wheel-speed map is linear, so a change dw of the spin changes the wheel speeds by J dw;
    # equal wheel speeds of a differential drive give the turn rate 0; rolling at 5 rad/s with r = 0.1 m gives 0.5 m/s.
    jac = wheel_jacobian(g)
    w, dw = np.array([0.3, -1.2, 0.5]), np.array([1e-3, 2e-3, -1e-3])
    assert np.allclose(jac @ (w + dw) - jac @ w, jac @ dw, atol=1e-15)
    assert (0.8 - 0.8) / 0.3 == 0.0
    assert abs(0.1 * 5.0 - 0.5) < 1e-15
    # Section 1: along the drive direction of wheel 1 the others turn at -1/2; a pure yaw turns all three alike.
    speeds = wheel_speeds(0.0, 1.0, 0.0, g)
    assert np.allclose(speeds[1:] / speeds[0], [-0.5, -0.5], atol=1e-12)
    yaw = wheel_speeds(0.0, 0.0, 1.0, g)
    assert np.allclose(yaw, yaw[0], atol=1e-12) and abs(yaw[0]) > 0.0
    # Section 2: the ball torque is J^T tau (power balance); a pure yaw torque splits evenly, a planar one sums to zero.
    tau = np.array([0.4, -0.1, 0.2])
    assert abs(float(tau @ (jac @ w)) - float((jac.T @ tau) @ w)) < 1e-12
    assert abs(float(tau @ (jac @ w)) - float((jac @ tau) @ w)) > 1e-3
    even = wheel_torques(0.0, 0.0, 0.3, g["alpha"], g["beta"])
    assert np.allclose(even, 0.3 / (3.0 * math.sin(g["alpha"])), atol=1e-12)
    assert abs(float(np.sum(wheel_torques(0.5, 0.2, 0.0, g["alpha"], g["beta"])))) < 1e-12
    # Section 3: a window of 4 samples gives a quarter of the noise, and the estimate sits 2 samples back.
    m = course_drive()
    one, four = (speed_noise(m["cpr"], m["gear"], 200.0, n, g) for n in (1, 4))
    assert abs(four / one - 0.25) < 1e-12
    run = encoder_run(m["cpr"], m["gear"], 200.0, 4, math.radians(20.0), g, seed=3, t_end=0.1)
    assert abs(float(run["t"][0]) - (4 - 2) / 200.0) < 1e-12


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
    _g = course_geometry()
    mo.md(rf"""
    # Omni-wheel kinematics: three wheels, one ball

    Notebook 03 drives the ball with one virtual wheel in each vertical plane.
    The real robot has three omni wheels that touch the ball on a circle above its centre.
    This notebook maps the wheel speeds to the motion of the ball and the body.
    It also maps the planar torques to the wheel torques. Then it asks how well the encoders measure the speed.

    | Where this idea lives in the repository | File |
    |---|---|
    | Jacobians: how a map turns small changes of the input into changes of the output | [`../foundations/03_derivatives_jacobians.py`](../foundations/03_derivatives_jacobians.py) |
    | Wheel speeds and body motion of a robot with two fixed wheels | [`../robotics/01_differential_drive.py`](../robotics/01_differential_drive.py) |
    | The planar model that uses the virtual wheel torque: notebook 03 | [`03_planar_dynamics.py`](03_planar_dynamics.py) |
    | The motor behind each wheel: notebook 01 | [`01_motor_gearbox.py`](01_motor_gearbox.py) |

    The ball radius is {_g["r_k"]} m and the wheel radius is {_g["r_w"]} m.
    The wheels touch the ball at $\alpha = 45^\circ$ from the top (ROB 311 Lecture 12, p. 18).
    The motor numbers come from the 70:1 gear motor of Lecture 11, p. 16.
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
    ## 1. Wheel speeds from the motion of the ball

    The controller plans the motion of the ball, but it can only set three wheel speeds. How do the two relate?
    Wheel $i$ touches the ball at the point $p_i$, at the angle $\alpha$ from the top and the azimuth $\beta_i$.
    The ball surface there moves at $\omega\times p_i$ (T1).
    The wheel drives along the horizontal direction $d_i = (-\sin\beta_i, \cos\beta_i)$; its rollers let the ball slide along the wheel axis.
    So only the ball's surface speed along $d_i$ turns the wheel (T2): $r_w\dot\psi_i = d_i\cdot(\omega\times p_i)$.
    Here $\omega$ is the ball's angular velocity relative to the body.
    The ball rolls on the floor, so its velocity is $v = r_k\,(\omega_y, -\omega_x)$. Put both together:

    $$r_w\,\dot\psi_i = \cos\alpha\;d_i\cdot v \;-\; r_k\sin\alpha\;\Omega_z.$$

    The yaw rate $\Omega_z$ of the body turns all three wheels alike. Each wheel sees only the part of $v$ along its own drive direction.
    Sources: ROB 311 Lecture 13, pp. 19 to 21 (kinematics), Lecture 17, p. 16 (omni wheels at 0, 120 and 240°) and Lab 9 (kinematics).
    The upper limit is the no-load speed of the motor: 150 rpm at the wheel (Lecture 11, p. 16).
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, STATE, TangleLatex, mo):
    speed_formula = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"|v| &= \note{speed}{\tangle{v}}\ \text{m/s at}\ \note{head}{\tangle{h}}^\circ,\quad \Omega_z = \note{yaw}{\tangle{yaw}}\ {}^\circ/\text{s} \\"
                r"r_w\dot\psi_i &= \cos\alpha\;d_i\cdot v - r_k\sin\alpha\;\Omega_z \\"
                r"\alpha &= \note{alpha}{\tangle{alpha}}^\circ"
                r"\end{aligned}"
            ),
            parameters={
                "v": {"value": 1.0, "min_value": 0.0, "max_value": 2.0, "step": 0.05, "digits": 2, "color": STATE},
                "h": {"value": 0.0, "min_value": 0.0, "max_value": 359.0, "step": 1.0, "digits": 0, "color": STATE},
                "yaw": {"value": 0.0, "min_value": -360.0, "max_value": 360.0, "step": 5.0, "digits": 0, "color": STATE},
                "alpha": {"value": 45.0, "min_value": 10.0, "max_value": 80.0, "step": 1.0, "digits": 0, "color": MODEL},
            },
            notes={
                "speed": "ball speed",
                "head": "direction of travel",
                "yaw": "yaw rate of the body",
                "alpha": "contact angle from the top",
            },
            theme="light",
        )
    )
    return (speed_formula,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, speed_formula):
    _v = speed_formula.values
    _g, _m = course_geometry(_v["alpha"]), course_drive()
    _h, _yaw = math.radians(_v["h"]), math.radians(_v["yaw"])
    _w = wheel_speeds(_v["v"] * math.cos(_h), _v["v"] * math.sin(_h), _yaw, _g)
    _rpm = _w * 60.0 / (2.0 * math.pi)
    _limit_rpm = _m["w_max"] * 60.0 / (2.0 * math.pi)
    _heads = np.radians(np.arange(0.0, 361.0, 2.0))
    _reach = [max_speed(float(a), _yaw, _m["w_max"], _g) for a in _heads]
    speed_live = {"rpm": _rpm, "reach": max_speed(_h, _yaw, _m["w_max"], _g), "worst": min(_reach), "best": max(_reach),
                  "limit": _limit_rpm}
    _bars = [{"wheel": f"wheel {i + 1}", "rpm": float(r)} for i, r in enumerate(_rpm)]
    _left = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 50, marginRight: 12,
            x: { label: null, domain: ["wheel 1", "wheel 2", "wheel 3"] },
            y: { label: "wheel speed (rpm)", domain: [-1.4 * limit, 1.4 * limit], grid: true },
            marks: [
                Plot.ruleY([limit, -limit], { stroke: "#b45b1b", strokeDasharray: "6,3" }),
                Plot.ruleY([0], { stroke: "#444444" }),
                Plot.barY(bars, { x: "wheel", y: "rpm", fill: (d) => Math.abs(d.rpm) > limit ? "#b45b1b" : "#246bce" }),
            ],
        })
        """,
        variables={"bars": _bars, "limit": _limit_rpm},
        width=300,
        height=300,
    )
    _ring = [{"x": r * math.cos(a), "y": r * math.sin(a)} for r, a in zip(_reach, _heads)]
    _wheels = [{"x": 1.5 * math.cos(b), "y": 1.5 * math.sin(b), "label": f"wheel {i + 1}"} for i, b in enumerate(_g["beta"])]
    _right = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 40, marginRight: 12,
            x: { label: "ball velocity x (m/s)", domain: [-1.8, 1.8], grid: true },
            y: { label: "ball velocity y (m/s)", domain: [-1.8, 1.8], grid: true },
            marks: [
                Plot.line(ring, { x: "x", y: "y", stroke: "#246bce", strokeWidth: 2 }),
                Plot.text(wheels, { x: "x", y: "y", text: "label", fill: "#444444", fontSize: 11 }),
                Plot.arrow(now, { x1: 0, y1: 0, x2: "x", y2: "y", stroke: "#147a68", strokeWidth: 2.5 }),
            ],
        })
        """,
        variables={"ring": _ring, "wheels": _wheels,
                   "now": [{"x": _v["v"] * math.cos(_h), "y": _v["v"] * math.sin(_h)}]},
        width=330,
        height=330,
    )
    mo.vstack(
        [
            speed_formula,
            mo.hstack([_left, _right], justify="start", gap=1),
            mo.md(
                r"""
                Left: the three wheel speeds; a bar turns orange when it passes the no-load speed (dashed lines).
                Right: the largest ball velocity in each direction at the chosen yaw rate (blue), and the chosen velocity (green arrow).
                The labels mark where each wheel touches the ball, seen from above.
                """
            ),
        ],
        gap=0.6,
    )
    return (speed_live,)


@app.cell(hide_code=True)
def _(mo, speed_live):
    _live = speed_live
    _r = ", ".join(num(x, 0) for x in _live["rpm"])
    _over = [i + 1 for i, x in enumerate(_live["rpm"]) if abs(x) > _live["limit"]]
    _state = (f"Wheel {', '.join(str(i) for i in _over)} would have to pass the no-load speed." if _over
              else "All wheels stay below the no-load speed.")
    mo.md(rf"""
    **Analogy.** Three people push a large ball from three sides with flat hands.
    Each hand can only push sideways along its own line; the ball slides past the hand in the other direction.

    **Do.** Predict first, then drag to check:

    1. Turn the heading from 0° to 90°. Which wheels speed up, and which slow down?
    2. Add a yaw rate. In which directions does the reachable region shrink, and where does it grow?
    3. Make $\alpha$ larger. Does the robot get faster or slower for the same motors?

    **Observe.** The wheels turn at {_r} rpm. {_state}
    Along this heading the ball can reach {num(_live["reach"], 2)} m/s.
    Over all headings, the top speed lies between {num(_live["worst"], 2)} and {num(_live["best"], 2)} m/s.
    Near the no-load speed the motor has no torque left (notebook 01). So the real top speed is lower.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_speeds = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_speeds])
    return (check_speeds,)


@app.cell(hide_code=True)
def _(check_speeds, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_speeds.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Wheel torques from planar torques: the transpose

    The controller of notebook 03 asks for a virtual wheel torque in each vertical plane: $T_x$ and $T_y$.
    It may also ask for a yaw torque $T_z$. The three wheels must produce all three together.
    Which three wheel torques give a requested torque on the ball? The speed map of section 1 answers it.
    Power gives the map (T3): the motors put in $\sum_i \tau_i\dot\psi_i = \tau^\top J\,\omega$, and the ball takes $(J^\top\tau)\cdot\omega$.
    So the ball feels the torque $J^\top\tau$, the transpose of the speed map.
    With three wheels 120° apart, $\sum_i\cos^2\beta_i = 3/2$, and the inverse has a closed form:

    $$\tau_i = -\frac{2}{3\cos\alpha}\big(\cos\beta_i\,T_x + \sin\beta_i\,T_y\big) + \frac{T_z}{3\sin\alpha}.$$

    The contact angle acts like a gear ratio. A small $\cos\alpha$ gives more ball speed, but less tilting torque per wheel.
    Sources: ROB 311 Lecture 12, pp. 21 to 27 (planar decomposition and torque transfer) and Lecture 13, p. 16 (general $\alpha$ and $\beta$).
    The course takes this conversion from Fankhauser and Gwerder (ETH Zurich, 2010).
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, TangleLatex, mo):
    torque_formula = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"|T_{xy}| &= \note{tilt}{\tangle{th}}\ \text{N m at}\ \note{dir}{\tangle{dir}}^\circ \\"
                r"\tau_i &= -\tfrac{2}{3\cos\alpha}\,(\cos\beta_i T_x + \sin\beta_i T_y) + \tfrac{T_z}{3\sin\alpha} \\"
                r"T_z &= \note{yawt}{\tangle{tz}}\ \text{N m},\quad \alpha = \note{alpha}{\tangle{alpha}}^\circ"
                r"\end{aligned}"
            ),
            parameters={
                "th": {"value": 0.5, "min_value": 0.0, "max_value": 3.0, "step": 0.05, "digits": 2, "color": DATA},
                "dir": {"value": 0.0, "min_value": 0.0, "max_value": 359.0, "step": 1.0, "digits": 0, "color": DATA},
                "tz": {"value": 0.1, "min_value": -1.0, "max_value": 1.0, "step": 0.02, "digits": 2, "color": DATA},
                "alpha": {"value": 45.0, "min_value": 10.0, "max_value": 80.0, "step": 1.0, "digits": 0, "color": MODEL},
            },
            notes={
                "tilt": "planar torque to tilt",
                "dir": "its direction",
                "yawt": "yaw torque",
                "alpha": "contact angle",
            },
            theme="light",
        )
    )
    return (torque_formula,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, torque_formula):
    _v = torque_formula.values
    _m = course_drive()
    _d = math.radians(_v["dir"])
    _tx, _ty = _v["th"] * math.cos(_d), _v["th"] * math.sin(_d)
    _beta = course_geometry()["beta"]
    _tau = wheel_torques(_tx, _ty, _v["tz"], math.radians(_v["alpha"]), _beta)
    _alphas = np.arange(5.0, 85.5, 1.0)
    _need = [float(np.max(np.abs(wheel_torques(_tx, _ty, _v["tz"], math.radians(a), _beta)))) for a in _alphas]
    torque_live = {"tau": _tau, "peak": float(np.max(np.abs(_tau))), "stall": _m["t_stall"],
                   "best": float(_alphas[int(np.argmin(_need))]), "det": det_factor(math.radians(_v["alpha"]))}
    _bars = [{"wheel": f"wheel {i + 1}", "tau": float(t)} for i, t in enumerate(_tau)]
    _left = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 50, marginRight: 12,
            x: { label: null, domain: ["wheel 1", "wheel 2", "wheel 3"] },
            y: { label: "wheel torque (N m)", domain: [-3.5, 3.5], grid: true },
            marks: [
                Plot.ruleY([stall, -stall], { stroke: "#b45b1b", strokeDasharray: "6,3" }),
                Plot.ruleY([0], { stroke: "#444444" }),
                Plot.barY(bars, { x: "wheel", y: "tau", fill: (d) => Math.abs(d.tau) > stall ? "#b45b1b" : "#6f5cbd" }),
            ],
        })
        """,
        variables={"bars": _bars, "stall": _m["t_stall"]},
        width=300,
        height=300,
    )
    _rows = [{"a": float(a), "need": n} for a, n in zip(_alphas, _need)]
    _right = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 50, marginRight: 12,
            x: { label: "contact angle α (deg)", grid: true },
            y: { type: "log", label: "largest wheel torque (N m)", grid: true },
            marks: [
                Plot.ruleY([stall], { stroke: "#b45b1b", strokeDasharray: "6,3" }),
                Plot.line(rows, { x: "a", y: "need", stroke: "#6f5cbd", strokeWidth: 2 }),
                Plot.dot(now, { x: "a", y: "need", r: 6, fill: "#6f5cbd" }),
            ],
        })
        """,
        variables={"rows": [r for r in _rows if r["need"] > 0], "stall": _m["t_stall"],
                   "now": [{"a": _v["alpha"], "need": max(torque_live["peak"], 1e-6)}]},
        width=330,
        height=300,
    )
    mo.vstack(
        [
            torque_formula,
            mo.hstack([_left, _right], justify="start", gap=1),
            mo.md(
                r"""
                Left: the three wheel torques for the request. The dashed lines are the stall torque at the wheel, 2.65 N m.
                Right: the largest of the three wheel torques for the same request at every contact angle. The dot is the chosen angle.
                """
            ),
        ],
        gap=0.6,
    )
    return (torque_live,)


@app.cell(hide_code=True)
def _(mo, torque_live):
    _live = torque_live
    _t = ", ".join(num(x, 3) for x in _live["tau"])
    mo.md(rf"""
    **Analogy.** A bicycle gear trades pedal force for wheel speed. The contact angle makes the same trade between wheels and ball.

    **Do.** Predict first, then drag to check:

    1. Turn the direction of the planar torque. Which direction loads one wheel most?
    2. Set the yaw torque to zero and raise $\alpha$. Why does the needed wheel torque grow?
    3. Set the planar torque to zero. Which contact angle makes yaw cheap?

    **Observe.** The wheels must give {_t} N m.
    The largest is {num(_live["peak"], 3)} N m, against the stall torque of {num(_live["stall"], 2)} N m.
    For this request the cheapest contact angle is {num(_live["best"], 0)}°.
    The factor $|\det U| = \tfrac{{3\sqrt3}}{{2}}\cos^2\alpha\,\sin\alpha$ is {num(_live["det"], 3)}; it peaks at 35.3°, where it is 1.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_torques = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_torques])
    return (check_torques,)


@app.cell(hide_code=True)
def _(check_torques, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_torques.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Encoders: how well the counts measure the speed

    The balance loop also needs the speed of the ball, but it only gets whole encoder counts.
    How exact is a speed from counts? Each motor carries a quadrature encoder.
    The course motor gives 64 counts per motor turn. Behind the 70:1 gearbox, that makes 4480 counts per wheel turn (Lecture 16, p. 13).
    The loop reads the counts at a fixed rate and takes the difference over $n$ samples.
    The counter drops the part of a count that has not passed yet. So each difference holds two rounding errors of up to one count.
    Each one spreads evenly over one count (T4), and the two independent errors add their variances (T5).
    The speed error is

    $$\sigma_{\dot\psi} = \frac{1}{\sqrt6}\,\frac{1}{c_{\text{rad}}\;n\,\Delta t},\qquad c_{\text{rad}} = \frac{\text{counts per wheel turn}}{2\pi}.$$

    A wider window divides the error by $n$, but the estimate then describes the speed $n/2$ samples ago.
    The experiment below runs three seeded encoders while the ball speeds up and slows down along one heading.
    Sources: Lecture 16, p. 13 (quadrature encoders), Lecture 15 and Lecture 21, p. 15 (the 200 Hz loop).
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, TangleLatex, mo):
    encoder_formula = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"c_{\text{rad}} &= \note{cpr}{\tangle{cpr}} \cdot \note{gear}{\tangle{gear}}\,/\,2\pi \\"
                r"\sigma_{\dot\psi} &= 1/\big(\sqrt6\,c_{\text{rad}}\,n\,\Delta t\big) \\"
                r"1/\Delta t &= \note{rate}{\tangle{rate}}\ \text{Hz},\quad n = \note{win}{\tangle{n}}"
                r"\end{aligned}"
            ),
            parameters={
                "cpr": {"value": 64.0, "min_value": 4.0, "max_value": 1024.0, "step": 4.0, "digits": 0, "color": MODEL},
                "gear": {"value": 70.0, "min_value": 5.0, "max_value": 150.0, "step": 1.0, "digits": 0, "color": MODEL},
                "rate": {"value": 200.0, "min_value": 50.0, "max_value": 1000.0, "step": 10.0, "digits": 0, "color": DATA},
                "n": {"value": 1.0, "min_value": 1.0, "max_value": 20.0, "step": 1.0, "digits": 0, "color": DATA},
            },
            notes={
                "cpr": "counts per motor turn",
                "gear": "gear ratio",
                "rate": "loop rate",
                "win": "window in samples",
            },
            theme="light",
        )
    )
    return (encoder_formula,)


@app.cell(hide_code=True)
def _(ObservablePlot, encoder_formula, mo):
    _v = encoder_formula.values
    _g = course_geometry()
    _n = int(_v["n"])
    _run = encoder_run(_v["cpr"], _v["gear"], _v["rate"], _n, math.radians(20.0), _g, seed=3, t_end=2.0)
    _err = _run["est"] - _run["true"]
    encoder_live = {
        "sim": float(np.std(_err)),
        "formula": speed_noise(_v["cpr"], _v["gear"], _v["rate"], _n, _g),
        "step": _g["r_w"] * _v["rate"] / (_run["per_rad"] * math.cos(_g["alpha"])),
        "delay": 1e3 * 0.5 * _n / _v["rate"],
        "per_turn": _v["cpr"] * _v["gear"],
    }
    _every = max(1, len(_run["t"]) // 400)
    _rows = [{"t": float(t), "v": float(x), "what": "estimate"} for t, x in zip(_run["t"][::_every], _run["est"][::_every])]
    _rows += [{"t": float(t), "v": float(x), "what": "true speed"} for t, x in zip(_run["t"][::_every], _run["true"][::_every])]
    _plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 50, marginRight: 16,
            x: { label: "time (s)", grid: true },
            y: { label: "ball speed (m/s)", grid: true },
            color: { domain: ["estimate", "true speed"], range: ["#147a68", "#222222"], legend: true },
            marks: [
                Plot.line(rows, { x: "t", y: "v", stroke: "what", strokeWidth: 1.5 }),
            ],
        })
        """,
        variables={"rows": _rows},
        width=600,
        height=280,
    )
    mo.vstack(
        [
            encoder_formula,
            _plot,
            mo.md(
                r"""
                Green: the speed from the three encoders. Black: the true mean speed over the same window.
                The ball moves at 20° and its speed swings between 0.1 and 0.7 m/s. A fixed seed makes the run repeat.
                """
            ),
        ],
        gap=0.6,
    )
    return (encoder_live,)


@app.cell(hide_code=True)
def _(encoder_live, mo):
    _live = encoder_live
    mo.md(rf"""
    **Analogy.** Count the cars that pass a window in one second, and the rate jumps between whole numbers.
    Count for ten seconds, and it gets smooth, but it tells you about the traffic five seconds ago.

    **Do.** Predict first, then drag to check:

    1. Raise the loop rate from 200 Hz to 1000 Hz with $n = 1$. Does the estimate get better or worse?
    2. Now raise $n$ so that $n\,\Delta t$ stays 5 ms. Compare the noise with the 200 Hz case.
    3. Halve the counts per motor turn. Which other number can win the precision back?

    **Observe.** One wheel turn gives {num(_live["per_turn"], 0)} counts.
    One count per sample is a ball speed step of about {num(1e3 * _live["step"], 1)} mm/s.
    The simulated speed error has a standard deviation of {num(1e3 * _live["sim"], 2)} mm/s; the formula gives {num(1e3 * _live["formula"], 2)} mm/s.
    The window adds a delay of {num(_live["delay"], 1)} ms. Notebook 06 compares this trade with other filters.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_encoder = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_encoder])
    return (check_encoder,)


@app.cell(hide_code=True)
def _(check_encoder, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_encoder.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: the wheel speed of one contact": mo.md(r"""
            Why a cross product? The ball is a rigid body, so its surface moves at $\omega\times p_i$ (T1).
            The contact point is $p_i = r_k(\sin\alpha\cos\beta_i,\ \sin\alpha\sin\beta_i,\ \cos\alpha)$ in the body frame.
            The ball surface there moves with $\omega\times p_i$. The wheel takes only the part along $d_i$:

            $$r_w\dot\psi_i = d_i\cdot(\omega\times p_i) = \omega\cdot(p_i\times d_i) = r_k\,\omega\cdot(-\cos\alpha\cos\beta_i,\ -\cos\alpha\sin\beta_i,\ \sin\alpha).$$

            Rolling on the floor without spin about the vertical gives $\omega_{\text{ball}} = (-v_y, v_x, 0)/r_k$.
            Relative to a body that yaws at $\Omega_z$, $\omega = \omega_{\text{ball}} - (0, 0, \Omega_z)$. Insert and simplify to the formula of section 1.
            The tests `test_wheel_speeds_match_a_rigid_body_rotation` and `test_rolling_formula_and_its_inverse` check these steps.
            """),
            "Derivation: the torque map and the best contact angle": mo.md(r"""
            Why power? A torque counts by the power it delivers (T3), and the wheels pass the motor power on to the ball.
            The wheel speeds are $\dot\psi = J\omega$. The motor power is $\tau^\top\dot\psi = (J^\top\tau)^\top\omega$, so the ball torque is $J^\top\tau$.
            With $J = \tfrac{r_k}{r_w}U$, the planar torque of notebook 03 is $T = U^\top\tau$, because the ball feels $\tfrac{r_k}{r_w}T$.
            For three wheels 120° apart, $\sum_i\cos\beta_i = \sum_i\sin\beta_i = \sum_i\cos\beta_i\sin\beta_i = 0$ and $\sum_i\cos^2\beta_i = 3/2$.
            So the closed form of section 2 solves $U^\top\tau = T$ exactly.
            Why the determinant? At $\det U = 0$ the wheels lose a direction of the ball.
            The determinant is $|\det U| = \tfrac{3\sqrt3}{2}\cos^2\alpha\sin\alpha$. Its derivative vanishes at $\tan\alpha = 1/\sqrt2$, that is 35.3°.
            The tests `test_torque_map_conserves_power_and_solves_the_system` and `test_determinant_and_the_best_contact_angle` check these steps.
            """),
            "Derivation: top speed and encoder noise": mo.md(r"""
            Why one bound per wheel? Each motor has its own no-load speed (notebook 01), and the slowest wheel sets the limit.
            Wheel $i$ must keep $|\cos\alpha\,v\,c_i - r_k\sin\alpha\,\Omega_z| \le r_w\dot\psi_{\max}$, with $c_i = d_i\cdot\hat h$ along the heading $\hat h$.
            Each wheel with $c_i \ne 0$ gives an upper bound on $v$; the smallest bound wins.
            For the encoder, the count is $\lfloor c_{\text{rad}}\psi + o\rfloor$. Its rounding error is close to uniform on $[0, 1)$ when the wheel turns.
            Why $1/6$? Each error has the variance $1/12$ (T4), and independent variances add (T5).
            The difference of two such errors has the variance $2/12 = 1/6$ counts². Divide by $c_{\text{rad}}\,n\,\Delta t$ for the speed.
            The map back to the ball, $v = \tfrac{2r_w}{3\cos\alpha}\sum_i d_i\dot\psi_i$, multiplies the standard deviation by $\sqrt{2/3}\,r_w/\cos\alpha$.
            The tests `test_max_speed_matches_a_scan_of_the_wheel_limits` and `test_encoder_noise_matches_the_quantization_formula` check these steps.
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

            **Teach back.** Lecture 1, p. 6 takes 1 m/s as an example top-speed goal.
            A friend says: "The wheels reach 150 rpm. So 1 m/s is easy in every direction, even while the robot turns."
            Check the claim with the formula of section 1. Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(rf"""
            At 1 m/s the fastest wheel turns at {num(_n["fastest_rpm"], 0)} rpm, close to the no-load speed of 150 rpm.
            With no yaw, the worst heading still allows {num(_n["worst"], 2)} m/s. So 1 m/s fits, with little margin.
            At 90°/s of yaw, every wheel spends part of its speed on the turn. The worst heading then drops to {num(_n["turning"], 2)} m/s.
            Also, near the no-load speed the motor has almost no torque left to balance (notebook 01, section 1).
            So 1 m/s is a speed at the edge of the drive, not an easy one.
            """)}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread section 1 and the derivation of the top speed.
            Then compare the speed and torque needs with the gear window of [`01_motor_gearbox.py`](01_motor_gearbox.py).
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
