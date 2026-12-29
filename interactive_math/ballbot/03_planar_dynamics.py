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
    """Parameters of the ROB 311 ball-bot for one vertical plane. SI units.

    Masses, inertias and the height of the body's centre of mass: ROB 311 Lecture 3, p. 14.
    Ball and wheel radius: the drawing of Lecture 12, p. 18 (Lecture 3, p. 14 lists 0.1 m, the size of the wheel diameter).
    """
    return {
        "m_k": 0.62, "r_k": 0.11925, "i_k": 0.004,  # ball: mass (kg), radius (m), inertia (kg m^2)
        "m_w": 0.29, "r_w": 0.0478, "i_w": 0.001,  # virtual wheel
        "m_a": 1.71, "l": 0.23, "i_a": 0.01,  # body: mass, height of its centre of mass above the ball centre, inertia
        "g": 9.81,
    }


@app.function
def with_values(p, **changes):
    """A copy of the parameter dict p with some entries changed."""
    q = dict(p)
    q.update(changes)
    return q


@app.function
def gamma(p):
    """gamma = l m_a + (r_k + r_w) m_w: the mass moment that gravity tips (kg m)."""
    return p["l"] * p["m_a"] + (p["r_k"] + p["r_w"]) * p["m_w"]


@app.function
def mass_matrix(theta, p):
    """Entries m11, m12, m22 of the mass matrix M(theta) for q = (phi, theta). Fankhauser and Gwerder 2010, eq. 2.22."""
    rk, rw = p["r_k"], p["r_w"]
    rt = rk + rw
    m_tot = p["m_k"] + p["m_w"] + p["m_a"]
    m11 = m_tot * rk**2 + p["i_k"] + (rk / rw) ** 2 * p["i_w"]
    m12 = -rk * rt / rw**2 * p["i_w"] + gamma(p) * rk * math.cos(theta)
    m22 = rt**2 / rw**2 * p["i_w"] + p["i_a"] + p["m_a"] * p["l"] ** 2 + p["m_w"] * rt**2
    return m11, m12, m22


@app.function
def accelerations(theta, dphi, dtheta, torque, p):
    """(phi'', theta'') from M q'' + C + G = f with f = (r_k / r_w) T (1, -1).

    C = (-r_k gamma sin(theta) theta'^2, 0) and G = (0, -g gamma sin(theta)). The motor torque T acts between body and wheel.
    """
    m11, m12, m22 = mass_matrix(theta, p)
    k = p["r_k"] / p["r_w"] * torque
    b1 = k + p["r_k"] * gamma(p) * math.sin(theta) * dtheta**2
    b2 = -k + p["g"] * gamma(p) * math.sin(theta)
    det = m11 * m22 - m12 * m12
    return (m22 * b1 - m12 * b2) / det, (m11 * b2 - m12 * b1) / det


@app.function
def simulate(theta0, p, t_end, dt, torque=0.0, stop_deg=45.0):
    """Classic RK4 run of the planar ball-bot from rest at the tilt theta0 (rad) with a constant motor torque.

    The run stops when |theta| passes stop_deg: the model ends where the body would hit the floor.
    Returns arrays t, phi, theta, dphi, dtheta.
    """
    n = int(round(t_end / dt))
    out = np.zeros((n + 1, 4))
    x = np.array([0.0, theta0, 0.0, 0.0])
    out[0] = x

    def rate(s):
        a1, a2 = accelerations(s[1], s[2], s[3], torque, p)
        return np.array([s[2], s[3], a1, a2])

    last = n
    for k in range(n):
        k1 = rate(x)
        k2 = rate(x + 0.5 * dt * k1)
        k3 = rate(x + 0.5 * dt * k2)
        k4 = rate(x + dt * k3)
        x = x + dt * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
        out[k + 1] = x
        if abs(x[1]) > math.radians(stop_deg):
            last = k + 1
            break
    out = out[: last + 1]
    return {"t": dt * np.arange(last + 1), "phi": out[:, 0], "theta": out[:, 1], "dphi": out[:, 2], "dtheta": out[:, 3]}


@app.function
def energy(phi, theta, dphi, dtheta, p):
    """Kinetic plus potential energy of ball, wheel and body (J): 1/2 q'^T M(theta) q' + g gamma cos(theta)."""
    m11, m12, m22 = mass_matrix(theta, p)
    return 0.5 * (m11 * dphi**2 + 2.0 * m12 * dphi * dtheta + m22 * dtheta**2) + p["g"] * gamma(p) * math.cos(theta)


@app.function
def lagrangian(q, dq, p):
    """L = T - V, written from the positions and speeds of each body (not from M): an independent check of M, C and G."""
    phi, theta = q
    dphi, dtheta = dq
    rk, rw, l = p["r_k"], p["r_w"], p["l"]
    rt = rk + rw
    ball = 0.5 * p["m_k"] * (rk * dphi) ** 2 + 0.5 * p["i_k"] * dphi**2
    wvx, wvz = rk * dphi + rt * math.cos(theta) * dtheta, -rt * math.sin(theta) * dtheta
    wheel_spin = rk / rw * (dphi - dtheta) - dtheta
    wheel = 0.5 * p["m_w"] * (wvx**2 + wvz**2) + 0.5 * p["i_w"] * wheel_spin**2
    avx, avz = rk * dphi + l * math.cos(theta) * dtheta, -l * math.sin(theta) * dtheta
    body = 0.5 * p["m_a"] * (avx**2 + avz**2) + 0.5 * p["i_a"] * dtheta**2
    height = p["m_w"] * p["g"] * rt * math.cos(theta) + p["m_a"] * p["g"] * l * math.cos(theta)
    return ball + wheel + body - height


@app.function
def linear_model(p):
    """A and B of x' = A x + B T at the upright pose, with x = (phi, theta, phi', theta')."""
    m11, m12, m22 = mass_matrix(0.0, p)
    minv = np.linalg.inv(np.array([[m11, m12], [m12, m22]]))
    stiff = minv @ np.array([[0.0, 0.0], [0.0, p["g"] * gamma(p)]])
    push = minv @ np.array([1.0, -1.0]) * p["r_k"] / p["r_w"]
    a = np.zeros((4, 4))
    a[0, 2] = a[1, 3] = 1.0
    a[2:, :2] = stiff
    b = np.zeros(4)
    b[2:] = push
    return a, b


@app.function
def unstable_pole(p):
    """The positive eigenvalue of the upright ball-bot: lambda^2 = g gamma m11 / det M (1/s). The others are 0, 0, -lambda."""
    m11, m12, m22 = mass_matrix(0.0, p)
    return math.sqrt(p["g"] * gamma(p) * m11 / (m11 * m22 - m12 * m12))


@app.function
def pinned_pole(p):
    """The same body and wheel on a ball that cannot roll: lambda^2 = g gamma / m22 (1/s)."""
    return math.sqrt(p["g"] * gamma(p) / mass_matrix(0.0, p)[2])


@app.function
def steady_lean(lean, p):
    """Ball acceleration (m/s^2) and motor torque (N m) that hold the body at the constant lean (rad).

    With theta' = theta'' = 0, the sum of both rows has no motor torque: (m11 + m12(lean)) phi'' = g gamma sin(lean).
    Then the first row gives T = (r_w / r_k) m11 phi''.
    """
    m11, m12, _ = mass_matrix(lean, p)
    ddphi = p["g"] * gamma(p) * math.sin(lean) / (m11 + m12)
    return {"acc": p["r_k"] * ddphi, "torque": p["r_w"] / p["r_k"] * m11 * ddphi}


@app.function
def picture(run, p, every):
    """Line segments of the ball outline and the body stick at every `every`-th sample, for the side view."""
    rows = []
    ring = np.linspace(0.0, 2.0 * math.pi, 37)
    for k in range(0, len(run["t"]), every):
        x = p["r_k"] * run["phi"][k]
        th = run["theta"][k]
        key = f"{run['t'][k]:.2f}"
        rows += [{"x": x + p["r_k"] * math.cos(a), "y": p["r_k"] + p["r_k"] * math.sin(a), "z": "b" + key, "part": "ball", "t": float(run["t"][k])}
                 for a in ring]
        rows += [{"x": x, "y": p["r_k"], "z": "a" + key, "part": "body", "t": float(run["t"][k])},
                 {"x": x + 1.3 * p["l"] * math.sin(th), "y": p["r_k"] + 1.3 * p["l"] * math.cos(th), "z": "a" + key, "part": "body",
                  "t": float(run["t"][k])}]
    return rows


@app.function
def teach_back_numbers():
    """Numbers of the teach-back question: the course ball-bot, its fixed-pivot twin and a 200 Hz loop."""
    p = course_ballbot()
    lam, pin = unstable_pole(p), pinned_pole(p)
    return {
        "lam": lam,
        "pin": pin,
        "double": math.log(2.0) / lam,
        "steps": math.log(2.0) / lam * 200.0,
        "m12": mass_matrix(0.0, p)[1],
    }


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("Which coordinates describe one vertical plane of a ball-bot, and why does the wheel angle drop out?",
         "The ball angle phi and the body tilt theta. No slip at the wheel gives psi' = ($r_{k}$/$r_{w}$)(phi' - theta') - theta', "
         "so the wheel angle follows from the other two."),
        ("Write the equation of motion of the planar ball-bot.",
         "M(theta) q'' + C(theta, theta') + G(theta) = ($r_{k}$/$r_{w}$) T (1, -1), with q = (phi, theta), "
         "G = (0, -g gamma sin theta) and gamma = l $m_{a}$ + ($r_{k}$ + $r_{w}$) $m_{w}$."),
        ("Why does the motor torque appear with opposite signs in the two rows?",
         "The motor pushes between body and wheel. Its power is T ($r_{k}$/$r_{w}$)(phi' - theta'), so it drives phi and pushes theta back."),
        ("What happens to the ball when the body starts to fall forward with the motors off?",
         "The ball rolls backward: m12 > 0 couples the rows, so phi'' = -m12 theta'' / m11 at the start."),
        ("Give the unstable eigenvalue of the upright ball-bot.",
         "$\\lambda^{2}$ = g gamma m11 / det M. It is larger than g gamma / m22 of the same body on a fixed pivot: "
         "a ball that can roll makes the fall faster."),
        ("How must a ball-bot lean to accelerate at a?",
         "Forward, at a constant tilt with (m11 + m12) a / $r_{k}$ = g gamma sin(lean). The torques cancel in the sum of the rows."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Lagrange: energies give motion",
         r"For any coordinates $q$, the motion obeys "
         r"$\tfrac{d}{dt}\tfrac{\partial T}{\partial \dot q} - \tfrac{\partial T}{\partial q} + \tfrac{\partial V}{\partial q} = f$, "
         r"with the generalized force $f$."),
        ("T2", "Rolling without slip",
         "Two surfaces that roll on each other without slip pass equal arc lengths at the contact."),
        ("T3", "Energy of a rigid body",
         r"The kinetic energy of a rigid body is $\tfrac12 m v^2$ of its mass centre plus $\tfrac12 \Theta \omega^2$ of its spin. "
         r"Gravity adds the potential energy $m g h$."),
        ("T4", "Each eigenvalue gives a mode",
         r"For each eigenvalue $\lambda$ of $A$ with eigenvector $v$, $x(t) = e^{\lambda t} v$ solves $\dot x = A x$."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("E", "Energies from two angles", ["T2", "T3"]),
        ("M", "Equation of motion of the plane", ["E", "T1"]),
        ("U", "Upright pose: one unstable pole", ["M", "T4"]),
        ("L", "Lean to accelerate", ["M"]),
        ("G", "Fall rate and lean to drive", ["U", "L"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "Near θ = 0, which simple term is sin θ close to?",
         "θ itself", ["1", "0", "θ squared"],
         r"The tangent of $\sin$ at 0 has the slope $\cos 0 = 1$, so $\sin\theta \approx \theta$. "
         r"The answer 1 mixes up $\sin$ with $\cos$. "
         "If this was new, read [Derivatives and Jacobians](../foundations/03_derivatives_jacobians.py), section 1."),
        ("footing", "An undamped pendulum stands upright on a fixed pivot. Its rod gets four times longer. What does its unstable pole do?",
         "It halves", ["It doubles", "It falls four times", "It stays the same"],
         r"Upright, a point mass has $\lambda = \sqrt{g/l}$. Four times $l$ gives $1/\sqrt 4 = 1/2$ of $\lambda$. "
         "The answer four times forgets the square root. "
         "If this was new, read [Pendulum dynamics](../robotics/17_pendulum_dynamics.py), section 3."),
        ("footing", "A mode of x' = A x has the eigenvalue -2 per second. What does this mode do over time?",
         "It fades away", ["It grows without bound", "It keeps its size"],
         r"The mode is $e^{-2t}$ times its start. A negative real part makes it shrink. "
         "The answer grows reads the size of the eigenvalue and drops its sign. "
         "If this was new, read [Pendulum dynamics](../robotics/17_pendulum_dynamics.py), section 3."),
        (1, "The body starts to fall forward with the motors off. What does the ball do at first?",
         "It rolls backward", ["It rolls forward", "It stays in place"],
         r"The entry $m_{12} > 0$ couples the rows: at the start $\ddot\varphi = -(m_{12}/m_{11})\,\ddot\theta$. "
         "The answer stays in place treats the ball as a fixed pivot."),
        (1, "The motor pushes between the body and the wheel. Where does its torque enter the model?",
         "With +1 in the ball row and -1 in the body row",
         ["With +1 in the ball row and +1 in the body row", "Only in the ball row, with +1"],
         r"The motor power is $T_m\,\tfrac{r_k}{r_w}(\dot\varphi - \dot\theta)$. "
         r"Lagrange's equation (T1) reads the force per coordinate from it: $\tfrac{r_k}{r_w}T_m\,(1, -1)$. "
         "The answer with two plus signs forgets that the body feels the reaction."),
        (2, "The same body sits on a fixed pivot instead of a rolling ball. How does its unstable pole compare?",
         "It is smaller", ["It is larger", "It is the same"],
         r"On the ball, $\lambda^2 = g\gamma\,m_{11}/\det M$ with $\det M < m_{11} m_{22}$. "
         r"So $\lambda^2 > g\gamma/m_{22}$, the pinned value. The answer the same ignores that the ball rolls away."),
        (2, "The unstable pole is λ = 10 per second. How long does a small tilt take to double?",
         "About 69 ms", ["About 100 ms", "About 200 ms"],
         r"The tilt grows like $e^{\lambda t}$ (T4). It doubles when $\lambda t = \ln 2 \approx 0.69$. "
         r"The answer 100 ms is $1/\lambda$: in that time the tilt grows by $e \approx 2.7$."),
        (3, "The robot must speed up forward. Which way does the body lean while it does?",
         "Forward, into the motion", ["Backward, against the motion", "Neither, it stays upright"],
         r"Add the two rows: the motor torque cancels, and $(m_{11} + m_{12})\,a/r_k = g\gamma\sin\theta$. "
         "A forward acceleration needs a forward lean. The answer upright assumes the motor pushes the body alone."),
        (3, "At the same lean, how does the ball acceleration compare with g tan(lean)?",
         "It is smaller", ["It is larger", "It is equal"],
         r"$g\tan\theta$ holds for a point mass on a free pivot. "
         r"Here the motor also pushes the body back, with the torque $m_{11}\,a/r_k$. So less acceleration remains."),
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
def test_equations_match_the_euler_lagrange_of_the_lagrangian():
    # Independent route: central differences of the Lagrangian, written from body positions and speeds,
    # give M (second derivatives in q') and C + G (the other terms of d/dt dL/dq' - dL/dq). They must
    # match the closed-form accelerations. Step h = 3e-4 balances truncation and rounding: measured 2e-7 relative.
    p = course_ballbot()
    h = 3e-4
    steps = np.eye(2) * h
    rng = np.random.default_rng(5)  # fixed seed: deterministic
    for _ in range(20):
        q = np.array([rng.uniform(-3, 3), rng.uniform(-0.8, 0.8)])
        dq = rng.uniform(-3.0, 3.0, 2)
        torque = rng.uniform(-0.5, 0.5)

        def dl_ddq(qq, vv):
            return np.array([(lagrangian(qq, vv + e, p) - lagrangian(qq, vv - e, p)) / (2 * h) for e in steps])

        mass = np.column_stack([(dl_ddq(q, dq + e) - dl_ddq(q, dq - e)) / (2 * h) for e in steps])
        mixed = np.column_stack([(dl_ddq(q + e, dq) - dl_ddq(q - e, dq)) / (2 * h) for e in steps])
        dl_dq = np.array([(lagrangian(q + e, dq, p) - lagrangian(q - e, dq, p)) / (2 * h) for e in steps])
        force = p["r_k"] / p["r_w"] * torque * np.array([1.0, -1.0])
        want = np.linalg.solve(mass, force + dl_dq - mixed @ dq)
        got = np.array(accelerations(q[1], dq[0], dq[1], torque, p))
        assert np.all(np.abs(got - want) < 1e-5 * (1.0 + np.abs(want)))
        m11, m12, m22 = mass_matrix(q[1], p)
        assert np.allclose(mass, [[m11, m12], [m12, m22]], rtol=1e-5, atol=1e-7)


@app.function
def test_energy_is_conserved_without_torque_and_follows_the_motor_power():
    # Independent route: the energy along RK4 runs. With T = 0 it stays constant to RK4 accuracy (measured 1e-11 J).
    # With a constant torque, E(t) - E(0) equals the integral of T (r_k/r_w)(phi' - theta') dt (trapezoid, error 1e-7 J).
    p = course_ballbot()
    run = simulate(0.3, p, 0.6, 1e-3, torque=0.0, stop_deg=80.0)
    e = [energy(*s, p) for s in zip(run["phi"], run["theta"], run["dphi"], run["dtheta"])]
    assert max(abs(x - e[0]) for x in e) < 1e-9
    torque = 0.05
    run = simulate(0.1, p, 0.4, 1e-3, torque=torque, stop_deg=80.0)
    e = np.array([energy(*s, p) for s in zip(run["phi"], run["theta"], run["dphi"], run["dtheta"])])
    power = torque * p["r_k"] / p["r_w"] * (run["dphi"] - run["dtheta"])
    work = float(np.trapezoid(power, run["t"]))
    assert abs((e[-1] - e[0]) - work) < 1e-6


@app.function
def test_linear_model_matches_a_finite_difference_jacobian():
    # Independent route: central differences of the nonlinear accelerations at the upright pose (h = 1e-6).
    p = course_ballbot()
    a, b = linear_model(p)
    h = 1e-6
    base = np.zeros(4)
    for j in range(4):
        e = np.zeros(4)
        e[j] = h
        up = accelerations((base + e)[1], (base + e)[2], (base + e)[3], 0.0, p)
        dn = accelerations((base - e)[1], (base - e)[2], (base - e)[3], 0.0, p)
        assert np.allclose((np.array(up) - np.array(dn)) / (2 * h), a[2:, j], atol=1e-6)
    db = (np.array(accelerations(0.0, 0.0, 0.0, h, p)) - np.array(accelerations(0.0, 0.0, 0.0, -h, p))) / (2 * h)
    assert np.allclose(db, b[2:], atol=1e-6)
    eig = np.sort(np.linalg.eigvals(a).real)
    lam = unstable_pole(p)
    assert np.allclose(eig, [-lam, 0.0, 0.0, lam], atol=1e-6)


@app.function
def test_small_fall_grows_with_the_unstable_pole():
    # Independent route: an RK4 run of the full nonlinear model from 1e-6 rad at rest.
    # The linear model predicts theta(t) = theta0 cosh(lambda t): the modes +lambda and -lambda start with equal weight,
    # and the two zero modes move only the ball. At 1e-6 rad the nonlinear terms are 1e-12 of the tilt (measured 1e-7).
    p = course_ballbot()
    run = simulate(1e-6, p, 1.0, 1e-3)
    want = 1e-6 * np.cosh(unstable_pole(p) * run["t"])
    assert float(np.max(np.abs(run["theta"] / want - 1.0))) < 1e-6


@app.function
def test_a_ball_that_cannot_roll_gives_the_pinned_pole():
    # Independent route: make the ball enormous in inertia; m11 grows without bound and lambda tends to the pinned value.
    p = course_ballbot()
    heavy = with_values(p, i_k=1e9)
    assert abs(unstable_pole(heavy) / pinned_pole(p) - 1.0) < 1e-6
    for l in (0.1, 0.23, 0.5):
        q = with_values(p, l=l)
        assert unstable_pole(q) > pinned_pole(q)


@app.function
def test_steady_lean_holds_the_tilt_still():
    # Independent route: insert the lean, theta' = 0 and the torque of steady_lean into the full model.
    # The model must return theta'' = 0 and phi'' = acc / r_k. An RK4 run must then keep the lean for 0.5 s.
    p = course_ballbot()
    for deg in (1.0, 4.0, 10.0):
        lean = math.radians(deg)
        s = steady_lean(lean, p)
        ddphi, ddtheta = accelerations(lean, 0.0, 0.0, s["torque"], p)
        assert abs(ddtheta) < 1e-12 and abs(ddphi * p["r_k"] - s["acc"]) < 1e-12
    lean = math.radians(4.0)
    run = simulate(lean, p, 0.5, 1e-3, torque=steady_lean(lean, p)["torque"])
    assert float(np.max(np.abs(run["theta"] - lean))) < 1e-9


@app.function
def test_the_ball_rolls_backward_when_the_body_falls_forward():
    # Independent route: an RK4 run with the motors off. The body tilts forward (+), the ball turns backward (-).
    # Its start ratio phi'' / theta'' is -m12 / m11, from the first row of M q'' = G.
    p = course_ballbot()
    run = simulate(math.radians(5.0), p, 0.3, 1e-3)
    assert run["theta"][-1] > run["theta"][0] and run["phi"][-1] < 0.0
    a1, a2 = accelerations(math.radians(5.0), 0.0, 0.0, 0.0, p)
    m11, m12, _ = mass_matrix(math.radians(5.0), p)
    assert abs(a1 / a2 + m12 / m11) < 1e-12


@app.function
def test_quiz_answers():
    p = course_ballbot()
    # Footing: sin(theta) is close to theta near 0; a point mass upright on a pivot has lambda = sqrt(g/l), so four
    # times the length halves it (pinned_pole without wheel and body inertia); a mode e^(-2t) fades.
    assert abs(math.sin(0.01) - 0.01) < 1e-6 and abs(math.sin(0.01) - 1.0) > 0.9
    point = with_values(p, m_w=0.0, i_w=0.0, i_a=0.0)
    assert abs(pinned_pole(with_values(point, l=0.2)) - math.sqrt(p["g"] / 0.2)) < 1e-12
    assert abs(pinned_pole(with_values(point, l=0.8)) / pinned_pole(with_values(point, l=0.2)) - 0.5) < 1e-12
    assert math.exp(-2.0 * 5.0) < math.exp(-2.0 * 1.0) < 1.0
    # Section 1: the ball rolls backward (m12 > 0); the torque enters with (+1, -1) times r_k / r_w.
    m11, m12, m22 = mass_matrix(0.0, p)
    assert m12 > 0.0
    a1, a2 = accelerations(math.radians(2.0), 0.0, 0.0, 0.0, p)
    assert a2 > 0.0 and a1 < 0.0
    _, b = linear_model(p)
    force = np.array([[m11, m12], [m12, m22]]) @ b[2:] * p["r_w"] / p["r_k"]  # M B = (r_k / r_w) (1, -1)
    assert np.allclose(force, [1.0, -1.0], atol=1e-12)
    # Section 2: the rolling ball falls faster than the fixed pivot; lambda = 10 doubles the tilt in ln 2 / 10 = 69 ms.
    assert unstable_pole(p) > pinned_pole(p)
    assert abs(1e3 * math.log(2.0) / 10.0 - 69.0) < 0.5 and abs(1e3 / 10.0 - 100.0) < 1e-12
    # Section 3: a forward lean holds a forward acceleration, below g tan(lean).
    lean = math.radians(4.0)
    acc = steady_lean(lean, p)["acc"]
    assert 0.0 < acc < p["g"] * math.tan(lean)
    assert steady_lean(-lean, p)["acc"] < 0.0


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
    _p = course_ballbot()
    mo.md(rf"""
    # The planar ball-bot: Lagrange equations, linearization and the unstable pole

    A ball-bot stands on one point, so it falls in every direction.
    Its three omni wheels look complex, but each vertical plane behaves like a pendulum on a rolling ball.
    This notebook builds that planar model with Lagrange's method.
    Then it asks how fast the body falls, and how far it must lean to accelerate.

    | Where this idea lives in the repository | File |
    |---|---|
    | The pendulum on a fixed pivot: energy, equilibria, eigenvalues | [`../robotics/17_pendulum_dynamics.py`](../robotics/17_pendulum_dynamics.py) |
    | A cost-optimal gain for a linear model like the one of section 2 | [`../robotics/15_lqr.py`](../robotics/15_lqr.py) |
    | The motors that must catch the body: notebook 01 of this folder | [`01_motor_gearbox.py`](01_motor_gearbox.py) |
    | From the virtual planar wheel to three real wheels: notebook 04 | [`04_omniwheel_kinematics.py`](04_omniwheel_kinematics.py) |

    The planar model is that of Fankhauser and Gwerder (*Modeling and Control of a Ballbot*, ETH Zurich, 2010).
    ROB 311 ships this thesis, and Lecture 13, p. 16 credits its torque conversion.
    We derive the model again and test it against an independent Lagrangian.
    The numbers are those of the course ball-bot. The body has {_p["m_a"]} kg, and its mass centre sits {_p["l"]} m above the ball centre.
    The ball has {_p["m_k"]} kg and the radius {_p["r_k"]} m. The wheels have the radius {_p["r_w"]} m.
    Sources: Lecture 3, p. 14 (masses, inertias, height) and Lecture 12, p. 18 (radii).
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
    ## 1. Lagrange's method: energies in, equations of motion out

    How does the body move when the motors push, or when they rest? We need its equations of motion.
    Newton's law would need every contact force between ball, wheel and body.
    Lagrange's method (T1) needs only the energies, and they follow from the positions.
    One plane holds three rigid bodies: the ball, one virtual wheel and the body.
    Two angles fix them all: the ball angle $\varphi$ and the body tilt $\theta$.
    The ball rolls without slip (T2), so its centre moves by $r_k\varphi$.
    The wheel rolls on the ball, so its spin follows as $\dot\psi = \tfrac{r_k}{r_w}(\dot\varphi - \dot\theta) - \dot\theta$.
    Write the kinetic energy $T$ and the potential energy $V = g\,\gamma\cos\theta$ of all three bodies (T3).
    Then Lagrange's equation $\tfrac{d}{dt}\tfrac{\partial T}{\partial \dot q} - \tfrac{\partial T}{\partial q} + \tfrac{\partial V}{\partial q} = f$ gives

    $$M(\theta)\,\ddot q + C(\theta, \dot\theta) + G(\theta) = \frac{r_k}{r_w}\,T_m \begin{bmatrix} 1 \\ -1 \end{bmatrix},\qquad q = \begin{bmatrix} \varphi \\ \theta \end{bmatrix}.$$

    Here $\gamma = l\,m_a + (r_k + r_w)\,m_w$, and the motor torque $T_m$ acts between body and wheel.
    With the motors off, the body falls. The widget runs the full nonlinear model with RK4 from a start tilt.
    Sources: Fankhauser and Gwerder 2010, eqs. 2.8 to 2.24; ROB 311 Lecture 3, p. 16 and Lecture 13, pp. 19 to 21 (no-slip constraints).
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, STATE, TangleLatex, mo):
    _p = course_ballbot()
    fall_formula = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\gamma &= \note{len}{\tangle{l}} \cdot \note{body}{\tangle{ma}} + (r_k + r_w)\,m_w \\"
                r"\theta(0) &= \note{tilt}{\tangle{th0}}^\circ,\quad m_k = \note{ball}{\tangle{mk}}\ \text{kg}"
                r"\end{aligned}"
            ),
            parameters={
                "l": {"value": _p["l"], "min_value": 0.05, "max_value": 0.6, "step": 0.01, "digits": 2, "color": MODEL},
                "ma": {"value": _p["m_a"], "min_value": 0.3, "max_value": 5.0, "step": 0.05, "digits": 2, "color": MODEL},
                "th0": {"value": 2.0, "min_value": 0.5, "max_value": 20.0, "step": 0.5, "digits": 1, "color": STATE},
                "mk": {"value": _p["m_k"], "min_value": 0.2, "max_value": 5.0, "step": 0.05, "digits": 2, "color": MODEL},
            },
            notes={
                "len": "height of body mass centre, m",
                "body": "body mass in kg",
                "tilt": "start tilt of the body",
                "ball": "ball mass",
            },
            theme="light",
        )
    )
    return (fall_formula,)


@app.cell(hide_code=True)
def _(ObservablePlot, fall_formula, mo):
    _v, _v0 = fall_formula.values, fall_formula.committed_values
    _base = course_ballbot()
    _k = _base["i_k"] / _base["m_k"]  # the ball inertia scales with its mass, from the course value

    def _params(v):
        return with_values(_base, l=v["l"], m_a=v["ma"], m_k=v["mk"], i_k=_k * v["mk"])

    _p, _p0 = _params(_v), _params(_v0)
    _run = simulate(math.radians(_v["th0"]), _p, 1.5, 2e-3)
    _run0 = _run if _v == _v0 else simulate(math.radians(_v0["th0"]), _p0, 1.5, 2e-3)
    fall_live = {
        "t_end": float(_run["t"][-1]),
        "ball": 100.0 * _p["r_k"] * float(_run["phi"][-1]),
        "body": 100.0 * (_p["r_k"] * float(_run["phi"][-1]) + _p["l"] * math.sin(float(_run["theta"][-1]))),
        "m12": mass_matrix(0.0, _p)[1],
        "m11": mass_matrix(0.0, _p)[0],
    }
    _every = max(1, len(_run["t"]) // 6)
    _side = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 46, marginRight: 12, marginBottom: 36,
            x: { label: "position (m)", domain: [-0.45, 0.45] },
            y: { label: "height (m)", domain: [0, 0.6] },
            color: { type: "linear", range: ["#c8d8f0", "#246bce"] },
            marks: [
                Plot.ruleY([0], { stroke: "#444444" }),
                Plot.line(rows.filter((d) => d.part === "ball"), { x: "x", y: "y", z: "z", stroke: "t", strokeWidth: 1.2 }),
                Plot.line(rows.filter((d) => d.part === "body"), { x: "x", y: "y", z: "z", stroke: "t", strokeWidth: 3 }),
            ],
        })
        """,
        variables={"rows": picture(_run, _p, _every)},
        width=330,
        height=300,
    )
    _rows = [{"t": float(t), "v": math.degrees(th), "what": "body tilt θ (deg)"} for t, th in zip(_run["t"][::5], _run["theta"][::5])]
    _rows += [{"t": float(t), "v": 100.0 * _p["r_k"] * ph, "what": "ball position (cm)"} for t, ph in zip(_run["t"][::5], _run["phi"][::5])]
    _before = [{"t": float(t), "v": math.degrees(th)} for t, th in zip(_run0["t"][::5], _run0["theta"][::5])] if _v != _v0 else []
    _time = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 46, marginRight: 12,
            x: { label: "time (s)", grid: true },
            y: { label: "value", grid: true },
            color: { domain: ["body tilt θ (deg)", "ball position (cm)"], range: ["#246bce", "#444444"], legend: true },
            marks: [
                Plot.ruleY([0], { stroke: "#bbbbbb" }),
                Plot.line(before, { x: "t", y: "v", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(rows, { x: "t", y: "v", stroke: "what", strokeWidth: 2 }),
            ],
        })
        """,
        variables={"rows": _rows, "before": _before},
        width=420,
        height=300,
    )
    mo.vstack(
        [
            fall_formula,
            mo.hstack([_side, _time], justify="start", gap=1),
            mo.md(
                r"""
                Left: the ball and the body at six times; darker is later. The body line is 1.3 times the height of its mass centre.
                Right: the tilt in degrees and the ball position in centimetres. The run stops at 45°.
                The ball inertia scales with the ball mass. The dashed gray curve keeps the tilt from before the drag.
                """
            ),
        ],
        gap=0.6,
    )
    return (fall_live,)


@app.cell(hide_code=True)
def _(fall_formula, fall_live, mo):
    _live = fall_live
    mo.md(rf"""
    **Analogy.** Tip a broom that stands on a skateboard. The broom falls forward, and the board shoots backward.

    **Do.** Predict first, then drag to check:

    1. Raise the body's mass centre $l$. Does the robot fall faster or slower?
    2. Make the ball heavy. Does the ball still roll back as far?
    3. Double the body mass. Does the fall time change? Compare with notebook 17, where the mass cancels.

    **Observe.** From ${num(fall_formula.values["th0"], 1)}^\circ$ the body reaches 45° after {num(_live["t_end"], 2)} s.
    Meanwhile the ball rolls {num(_live["ball"], 1)} cm; a negative value is against the lean.
    The body's mass centre moves {num(_live["body"], 1)} cm.
    The coupling entry $m_{{12}} = {num(_live["m12"], 4)}$ kg m² links the rows: at the start $\ddot\varphi = -(m_{{12}}/m_{{11}})\,\ddot\theta$.
    The ratio $m_{{12}}/m_{{11}}$ is {num(_live["m12"] / _live["m11"], 2)}.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_lagrange = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_lagrange])
    return (check_lagrange,)


@app.cell(hide_code=True)
def _(check_lagrange, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_lagrange.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Linearization: the unstable pole

    The run of section 1 shows the fall, but it gives no single number for its speed.
    How fast does a small tilt grow? A controller must act faster than that.
    Near the upright pose, $\sin\theta \approx \theta$ and $\cos\theta \approx 1$, and the term with $\dot\theta^2$ vanishes.
    With the state $x = (\varphi, \theta, \dot\varphi, \dot\theta)$ the model becomes $\dot x = A\,x + B\,T_m$.
    Each eigenvalue of $A$ gives a mode $e^{\lambda t}$ (T4), so the eigenvalues answer the question.
    The eigenvalues of $A$ are $0, 0, -\lambda, +\lambda$, with

    $$\lambda^2 = \frac{g\,\gamma\,m_{11}}{m_{11}\,m_{22} - m_{12}^2}.$$

    The positive $\lambda$ sets how fast a small tilt grows: it doubles every $\ln 2/\lambda$ seconds.
    The same body on a fixed pivot has $\lambda_{\text{pin}}^2 = g\gamma/m_{22}$, which is smaller.
    A rolling ball takes away the support that a pivot would give.
    The virtual wheel inertia $\Theta_w$ also enters: it carries the rotors that the gearbox reflects (notebook 01, section 3).
    Sources: Fankhauser and Gwerder 2010, section 2.4.1; ROB 311 Lecture 21, p. 15 (the 200 Hz control loop).
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, mo):
    _p = course_ballbot()
    pole_formula = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"l &= \note{len}{\tangle{l}}\ \text{m},\quad \Theta_w = \note{wheel}{\tangle{iw}}\ \text{kg m}^2 \\"
                r"\lambda^2 &= g\,\gamma\,m_{11}\,/\,(m_{11} m_{22} - m_{12}^2) \\"
                r"r_k &= \note{radius}{\tangle{rk}}\ \text{m}"
                r"\end{aligned}"
            ),
            parameters={
                "l": {"value": _p["l"], "min_value": 0.05, "max_value": 0.6, "step": 0.01, "digits": 2, "color": MODEL},
                "iw": {"value": _p["i_w"], "min_value": 0.0001, "max_value": 0.02, "step": 0.0001, "digits": 4, "color": MODEL},
                "rk": {"value": _p["r_k"], "min_value": 0.05, "max_value": 0.3, "step": 0.005, "digits": 3, "color": MODEL},
            },
            notes={
                "len": "height of body mass centre",
                "wheel": "virtual wheel inertia",
                "radius": "ball radius",
            },
            theme="light",
        )
    )
    return (pole_formula,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, pole_formula):
    _v = pole_formula.values
    _base = course_ballbot()
    _k = _base["i_k"] / _base["r_k"] ** 2  # the ball inertia scales with its radius squared, from the course value
    _p = with_values(_base, l=_v["l"], i_w=_v["iw"], r_k=_v["rk"], i_k=_k * _v["rk"] ** 2)
    _lam, _pin = unstable_pole(_p), pinned_pole(_p)
    _a, _ = linear_model(_p)
    pole_live = {"lam": _lam, "pin": _pin, "point": math.sqrt(_p["g"] / _p["l"]), "eig": np.sort(np.linalg.eigvals(_a).real)}
    _ls = np.linspace(0.05, 0.6, 56)
    _rows = []
    for _l in _ls:
        _q = with_values(_p, l=float(_l))
        _rows += [{"l": float(_l), "lam": unstable_pole(_q), "what": "ball-bot"},
                  {"l": float(_l), "lam": pinned_pole(_q), "what": "fixed pivot"},
                  {"l": float(_l), "lam": math.sqrt(_p["g"] / _l), "what": "point mass on a pivot"}]
    _plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 50, marginRight: 16,
            x: { label: "height of the body's mass centre l (m)", grid: true },
            y: { label: "unstable pole λ (1/s)", grid: true },
            color: { domain: ["ball-bot", "fixed pivot", "point mass on a pivot"], range: ["#246bce", "#444444", "#aaaaaa"], legend: true },
            marks: [
                Plot.line(rows, { x: "l", y: "lam", stroke: "what", strokeWidth: 2 }),
                Plot.dot(chosen, { x: "l", y: "lam", r: 6, fill: "#246bce" }),
            ],
        })
        """,
        variables={"rows": _rows, "chosen": [{"l": _v["l"], "lam": _lam}]},
        width=600,
        height=300,
    )
    mo.vstack(
        [
            pole_formula,
            _plot,
            mo.md(
                r"""
                The unstable pole against the height of the body's mass centre, for the ball-bot (blue) and two pivot models.
                The dot is the chosen height. The ball inertia scales with the square of its radius.
                """
            ),
        ],
        gap=0.6,
    )
    return (pole_live,)


@app.cell(hide_code=True)
def _(mo, pole_live):
    _live = pole_live
    _e = ", ".join(num(z, 2) for z in _live["eig"])
    mo.md(rf"""
    **Analogy.** A stick balances more easily on a finger that stays put than on a finger that slides on ice.

    **Do.** Predict first, then drag to check:

    1. Raise the mass centre. Does the pole grow or shrink? Why is a tall robot easier to balance?
    2. Raise the wheel inertia. The reflected rotors of a high gear ratio do this. Does the robot fall faster?
    3. Shrink the ball. Does the pole move toward the fixed-pivot value or away from it?

    **Observe.** The eigenvalues of $A$ are {_e} (1/s).
    The unstable pole is $\lambda = {num(_live["lam"], 2)}$ 1/s, so a small tilt doubles every {num(1e3 * math.log(2) / _live["lam"], 0)} ms.
    A loop at 200 Hz gets {num(200 * math.log(2) / _live["lam"], 0)} samples per doubling.
    On a fixed pivot the same body has $\lambda_{{\text{{pin}}}} = {num(_live["pin"], 2)}$ 1/s.
    A point mass at height $l$ has $\sqrt{{g/l}} = {num(_live["point"], 2)}$ 1/s.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_pole = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_pole])
    return (check_pole,)


@app.cell(hide_code=True)
def _(check_pole, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_pole.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Lean to accelerate

    Section 2 says how fast the robot falls. But the robot must also drive. How does it speed up?
    A ball-bot cannot push the ground sideways with its body. To accelerate, it must lean.
    The model of section 1 shows how far.
    Hold the body at a constant lean: $\dot\theta = \ddot\theta = 0$. Add the two rows of the model.
    The motor torque cancels, because it enters with $+1$ and $-1$. What remains links the lean to the ball acceleration:

    $$\big(m_{11} + m_{12}(\theta)\big)\,\frac{a}{r_k} = g\,\gamma\,\sin\theta.$$

    The first row then gives the motor torque $T_m = \tfrac{r_w}{r_k}\,m_{11}\,a/r_k$ that keeps this lean.
    ROB 311 takes about 4° as an acceptable lean: a large lean lets the wheels lose contact (Lecture 3, p. 18).
    The steering of Lecture 24, p. 25 switches off above 4°. Lecture 1, p. 6 takes 1 m/s as an example top-speed goal.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, STATE, TangleLatex, mo):
    lean_formula = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"(m_{11} + m_{12})\,a/r_k &= g\,\gamma\,\sin(\note{lean}{\tangle{lean}}^\circ) \\"
                r"l &= \note{len}{\tangle{l}}\ \text{m},\quad v_{\text{goal}} = \note{goal}{\tangle{v}}\ \text{m/s}"
                r"\end{aligned}"
            ),
            parameters={
                "lean": {"value": 4.0, "min_value": 0.5, "max_value": 15.0, "step": 0.5, "digits": 1, "color": STATE},
                "l": {"value": course_ballbot()["l"], "min_value": 0.05, "max_value": 0.6, "step": 0.01, "digits": 2, "color": MODEL},
                "v": {"value": 1.0, "min_value": 0.1, "max_value": 3.0, "step": 0.1, "digits": 1, "color": DATA},
            },
            notes={
                "lean": "constant lean of the body",
                "len": "height of body mass centre",
                "goal": "speed to reach",
            },
            theme="light",
        )
    )
    return (lean_formula,)


@app.cell(hide_code=True)
def _(ObservablePlot, lean_formula, mo):
    _v = lean_formula.values
    _p = with_values(course_ballbot(), l=_v["l"])
    _s = steady_lean(math.radians(_v["lean"]), _p)
    lean_live = {"acc": _s["acc"], "torque": _s["torque"], "time": _v["v"] / _s["acc"],
                 "tan": _p["g"] * math.tan(math.radians(_v["lean"]))}
    _rows = []
    for _deg in np.linspace(0.5, 15.0, 59):
        _rows.append({"deg": float(_deg), "a": steady_lean(math.radians(_deg), _p)["acc"], "what": "ball-bot"})
        _rows.append({"deg": float(_deg), "a": _p["g"] * math.tan(math.radians(_deg)), "what": "g tan(lean)"})
    _plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 50, marginRight: 16,
            x: { label: "lean of the body (deg)", grid: true },
            y: { label: "ball acceleration (m/s²)", grid: true },
            color: { domain: ["ball-bot", "g tan(lean)"], range: ["#246bce", "#aaaaaa"], legend: true },
            marks: [
                Plot.ruleX([4], { stroke: "#b45b1b", strokeDasharray: "6,3" }),
                Plot.line(rows, { x: "deg", y: "a", stroke: "what", strokeWidth: 2 }),
                Plot.dot(chosen, { x: "deg", y: "a", r: 6, fill: "#246bce" }),
            ],
        })
        """,
        variables={"rows": _rows, "chosen": [{"deg": _v["lean"], "a": _s["acc"]}]},
        width=600,
        height=280,
    )
    mo.vstack(
        [
            lean_formula,
            _plot,
            mo.md(
                r"""
                Blue: the ball acceleration that a constant lean holds. Light gray: $g\tan\theta$, the value for a point mass on a free pivot.
                The orange dashed line is the 4° cap of the course.
                """
            ),
        ],
        gap=0.6,
    )
    return (lean_live,)


@app.cell(hide_code=True)
def _(lean_formula, lean_live, mo):
    _live, _v = lean_live, lean_formula.values
    mo.md(rf"""
    **Analogy.** A waiter who runs with a tall tray tips the tray forward before the first step.

    **Do.** Predict first, then drag to check:

    1. How long does the course ball-bot need to reach 1 m/s at the 4° cap?
    2. Lower the mass centre. Does the same lean give more or less acceleration?
    3. Why is the blue curve below $g\tan\theta$? Which torque pushes the body back?

    **Observe.** A lean of {num(_v["lean"], 1)}° holds the acceleration {num(_live["acc"], 3)} m/s².
    So {num(_v["v"], 1)} m/s takes at least {num(_live["time"], 2)} s, plus the time to tip the body in and out.
    The virtual wheel needs {num(_live["torque"], 4)} N m for this. $g\tan\theta$ would give {num(_live["tan"], 3)} m/s².
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_lean = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_lean])
    return (check_lean,)


@app.cell(hide_code=True)
def _(check_lean, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_lean.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: the energies and the mass matrix": mo.md(r"""
            Why positions first? The energy of each body (T3) needs the speed of its mass centre, and speeds come from positions.
            The ball centre moves by $x_k = r_k\varphi$. The wheel centre sits at $(x_k + r_t\sin\theta,\ r_t\cos\theta)$ with $r_t = r_k + r_w$.
            The body's mass centre sits at $(x_k + l\sin\theta,\ l\cos\theta)$. Square the speeds:

            $$T = \tfrac12 (m_k r_k^2 + \Theta_k)\dot\varphi^2 + \tfrac12 m_w(r_k^2\dot\varphi^2 + 2 r_k r_t\cos\theta\,\dot\varphi\dot\theta + r_t^2\dot\theta^2) + \tfrac12\Theta_w\dot\psi^2 + \dots$$

            The body adds the same terms with $l$ in place of $r_t$, and $\tfrac12\Theta_a\dot\theta^2$.
            Collect the terms as $\tfrac12\dot q^\top M\dot q$. Then

            $$m_{11} = m_{\text{tot}} r_k^2 + \Theta_k + \tfrac{r_k^2}{r_w^2}\Theta_w,\quad m_{12} = \gamma r_k\cos\theta - \tfrac{r_k r_t}{r_w^2}\Theta_w,\quad m_{22} = \tfrac{r_t^2}{r_w^2}\Theta_w + \Theta_a + m_a l^2 + m_w r_t^2.$$

            The derivative of $m_{12}$ in time gives $C = (-r_k\gamma\sin\theta\,\dot\theta^2,\ 0)$. The height gives $G = (0, -g\gamma\sin\theta)$.
            Why the motor power? Lagrange's equation (T1) takes a force as the power it delivers per coordinate speed.
            The motor power is $T_m\,\tfrac{r_k}{r_w}(\dot\varphi - \dot\theta)$, so its generalized force is $\tfrac{r_k}{r_w}T_m\,(1, -1)$.
            The test `test_equations_match_the_euler_lagrange_of_the_lagrangian` rebuilds $M$, $C$ and $G$ from the Lagrangian by finite differences.
            The tests `test_energy_is_conserved_without_torque_and_follows_the_motor_power` and
            `test_the_ball_rolls_backward_when_the_body_falls_forward` check runs of the model.
            """),
            "Derivation: the eigenvalues of the upright pose": mo.md(r"""
            Why the eigenvalues? Each one gives a mode $e^{\lambda t}$ (T4), and a positive one grows.
            At $\theta = 0$ the model reads $M_0\ddot q = (0,\ g\gamma\theta) + \tfrac{r_k}{r_w}T_m(1, -1)$.
            Without torque, $\ddot\theta = (M_0^{-1})_{22}\,g\gamma\,\theta = \tfrac{m_{11}}{\det M_0}\,g\gamma\,\theta$.
            So $\lambda^2 = g\gamma\,m_{11}/\det M_0$. The ball angle adds two zero eigenvalues: nothing pulls the ball back to a place.
            Since $\det M_0 = m_{11}m_{22} - m_{12}^2 < m_{11}m_{22}$, $\lambda^2 > g\gamma/m_{22}$, the pole on a fixed pivot.
            When $m_{11}$ grows without bound, the ball can no longer roll, and $\lambda$ tends to the pinned value.
            The tests `test_linear_model_matches_a_finite_difference_jacobian`, `test_small_fall_grows_with_the_unstable_pole`
            and `test_a_ball_that_cannot_roll_gives_the_pinned_pole` check these steps.
            """),
            "Derivation: the lean for a steady acceleration": mo.md(r"""
            Why add the rows? The motor torque enters them with opposite signs, so their sum is free of it.
            Add the two rows of the model. The torque terms $+\tfrac{r_k}{r_w}T_m$ and $-\tfrac{r_k}{r_w}T_m$ cancel:
            $(m_{11} + m_{12})\ddot\varphi + (m_{12} + m_{22})\ddot\theta + C_1 - g\gamma\sin\theta = 0$.
            With $\dot\theta = \ddot\theta = 0$ this gives the formula of section 3.
            The torque follows from the first row: $m_{11}\ddot\varphi = \tfrac{r_k}{r_w}T_m$.
            The test `test_steady_lean_holds_the_tilt_still` puts this torque into the full model and checks that the lean stays.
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

            **Teach back.** A friend says: "A ball-bot is nothing but an inverted pendulum. Any controller for a pendulum on a pivot will do."
            Explain what the rolling ball changes, and how fast the course ball-bot falls. Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(rf"""
            The ball is a second degree of freedom, coupled to the body through $m_{{12}} = {num(_n["m12"], 4)}$ kg m².
            When the body tips forward, the ball rolls back. The pivot itself moves away from under the body.
            So the course ball-bot falls with $\lambda = {num(_n["lam"], 2)}$ 1/s, faster than $\lambda_{{\text{{pin}}}} = {num(_n["pin"], 2)}$ 1/s on a fixed pivot.
            A small tilt doubles every {num(1e3 * _n["double"], 0)} ms, about {num(_n["steps"], 0)} steps of a 200 Hz loop.
            Also, the motor cannot push the body alone: every torque also turns the ball. To move, the robot must first lean.
            """)}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread sections 1 and 2 and the derivation of the eigenvalues.
            Then compare with the pendulum on a fixed pivot in [`../robotics/17_pendulum_dynamics.py`](../robotics/17_pendulum_dynamics.py), section 3.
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
