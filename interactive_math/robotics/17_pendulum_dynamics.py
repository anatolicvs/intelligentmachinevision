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
def repository_settings():
    """Numbers of the SO-100 torque model of the homework in robot_control_mdps/."""
    mujoco_dt = 0.002  # s: <option timestep="0.002"/> in robot_control_mdps/so101_gym/assets/so100_torque_ctrl.xml
    return {"mujoco_dt": mujoco_dt}


@app.function
def notebook_settings():
    """Fixed numbers of the notebook. SI units: m, s, kg, rad."""
    return {
        "g": 9.81,  # m/s^2, gravity at the surface of the Earth, rounded
        "dt": repository_settings()["mujoco_dt"],  # s, RK4 step: the MuJoCo step of the homework model
        "t_end": 10.0,  # s, length of each run
        "bob_every": 0.1,  # s, time between two bob positions in the picture of section 1
        "example_mass": 1.0,  # kg, bob mass of the joint-spring example in section 3
    }


@app.function
def angular_acceleration(theta, omega, l, b, u, g):
    """The equation of motion: theta'' = -(g/l) sin(theta) - b theta' + u. Angles in rad."""
    return -(g / l) * math.sin(theta) - b * omega + u


@app.function
def simulate(theta0, omega0, l, b, u, g, dt, t_end):
    """Classic RK4 integration of the equation of motion from (theta0, omega0).

    Returns the arrays t (s), theta (rad, not wrapped) and omega (rad/s).
    """
    n = int(round(t_end / dt))
    theta, omega = np.empty(n + 1), np.empty(n + 1)
    x, v = float(theta0), float(omega0)
    theta[0], omega[0] = x, v
    h = 0.5 * dt
    for i in range(n):
        a1 = angular_acceleration(x, v, l, b, u, g)
        v2 = v + h * a1
        a2 = angular_acceleration(x + h * v, v2, l, b, u, g)
        v3 = v + h * a2
        a3 = angular_acceleration(x + h * v2, v3, l, b, u, g)
        v4 = v + dt * a3
        a4 = angular_acceleration(x + dt * v3, v4, l, b, u, g)
        x += dt * (v + 2.0 * v2 + 2.0 * v3 + v4) / 6.0
        v += dt * (a1 + 2.0 * a2 + 2.0 * a3 + a4) / 6.0
        theta[i + 1], omega[i + 1] = x, v
    return {"t": dt * np.arange(n + 1), "theta": theta, "omega": omega}


@app.function
def wrap_deg(angle):
    """An angle in rad as degrees in (-180, 180]."""
    d = math.degrees(angle) % 360.0
    return d - 360.0 if d > 180.0 else d


@app.function
def equilibria(l, u, g):
    """Angles in (-pi, pi] where the pendulum can rest: theta' = 0 and theta'' = 0, so sin(theta*) = u l / g.

    The first angle is the lower one (cos > 0), the second the upper one (cos < 0). No angle when |u l / g| > 1.
    """
    s = u * l / g
    if abs(s) > 1.0:
        return []
    low = math.asin(s)
    high = math.pi - low if s >= 0.0 else -math.pi - low
    return [low, high]


@app.function
def small_angle_period(l, g):
    """T0 = 2 pi sqrt(l/g): the period of the linear model at the bottom without damping."""
    return 2.0 * math.pi * math.sqrt(l / g)


@app.function
def complete_elliptic_k(k):
    """K(k) = integral from 0 to pi/2 of dphi / sqrt(1 - k^2 sin^2 phi), for 0 <= k < 1.

    Computed with the arithmetic-geometric mean: K(k) = pi / (2 AGM(1, sqrt(1 - k^2))).
    """
    a, c = 1.0, math.sqrt(1.0 - k * k)
    for _ in range(60):
        if abs(a - c) <= 1e-15 * a:
            break
        a, c = 0.5 * (a + c), math.sqrt(a * c)
    return math.pi / (2.0 * a)


@app.function
def swing_period(amplitude, l, g):
    """Exact period of an undamped swing whose largest angle is `amplitude` (rad, below pi).

    T = 4 sqrt(l/g) K(sin(amplitude / 2)). Landau and Lifshitz, Mechanics, section 11, problem 1.
    """
    return 4.0 * math.sqrt(l / g) * complete_elliptic_k(math.sin(0.5 * abs(amplitude)))


@app.function
def energy(theta, omega, m, l, g):
    """E = 1/2 m l^2 theta'^2 + m g l (1 - cos theta), in J. Zero at rest at the bottom. Works on arrays."""
    return 0.5 * m * l * l * np.square(omega) + m * g * l * (1.0 - np.cos(theta))


@app.function
def energy_rate(omega, m, l, b, u):
    """dE/dt = m l^2 theta' (u - b theta'), in W: the motor adds power, damping removes m l^2 b theta'^2."""
    return m * l * l * omega * (u - b * omega)


@app.function
def top_energy(m, l, g):
    """Energy at rest upright: m g l (1 - cos pi) = 2 m g l."""
    return 2.0 * m * g * l


@app.function
def kick_to_reach_the_top(l, g):
    """Smallest start speed at the bottom that reaches the top without damping.

    1/2 m l^2 w^2 = 2 m g l gives w = 2 sqrt(g/l). A kick must be above this value to pass the top.
    """
    return 2.0 * math.sqrt(g / l)


@app.function
def damped_kick_to_reach_the_top(l, b, g, n=400):
    """Smallest kick at the bottom that carries the bob over the top, with damping b and no motor (rad/s).

    This kick starts a motion that creeps toward the top and reaches it only as t -> infinity. Follow it backward in time.
    With phi = pi - theta and z = theta' > 0, the equation of motion gives dz/dphi = (g/l) sin(phi) / z + b.
    Near the top z = lam phi, with lam = (b + sqrt(b^2 + 4 g/l)) / 2: the size of the negative top eigenvalue.
    Classic RK4 in phi from 0 to pi with n steps; z(pi) is the kick. For b = 0 the result is 2 sqrt(g/l).
    """
    lam = 0.5 * (b + math.sqrt(b * b + 4.0 * g / l))

    def slope(phi, z):
        return lam if phi == 0.0 else (g / l) * math.sin(phi) / z + b

    h = math.pi / n
    z = 0.0
    for i in range(n):
        phi = i * h
        k1 = slope(phi, z)
        k2 = slope(phi + 0.5 * h, z + 0.5 * h * k1)
        k3 = slope(phi + 0.5 * h, z + 0.5 * h * k2)
        k4 = slope(phi + h, z + h * k3)
        z += h * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
    return z


@app.function
def speed_at_energy(theta, e, m, l, g):
    """The speed |theta'| of a pendulum with energy E at the angle theta: the energy formula solved for theta'.

    With E = m g l (1 - cos theta_m) this is theta'^2 = (2 g / l) (cos theta - cos theta_m).
    The speed is 0 where the bob cannot go.
    """
    kinetic = np.asarray(e - m * g * l * (1.0 - np.cos(theta)), dtype=float)
    return np.sqrt(np.maximum(kinetic, 0.0) * 2.0 / (m * l * l))


@app.function
def passes_over_the_top(theta):
    """How often a run crosses the top, theta = pi + 2 pi k, in either direction."""
    turn = np.floor((np.asarray(theta) + math.pi) / (2.0 * math.pi))
    return int(np.count_nonzero(np.diff(turn)))


@app.function
def simpson(y, dx):
    """Composite Simpson rule on equally spaced samples y. An odd number of intervals ends with one trapezoid."""
    y = np.asarray(y, dtype=float)
    n = len(y) - 1
    if n < 2:
        return float(0.5 * dx * (y[0] + y[-1])) if n == 1 else 0.0
    even = n - n % 2
    total = dx / 3.0 * (y[0] + y[even] + 4.0 * y[1:even:2].sum() + 2.0 * y[2 : even - 1 : 2].sum())
    if n % 2:
        total += 0.5 * dx * (y[even] + y[n])
    return float(total)


@app.function
def damping_work(omega, m, l, b, dt):
    """Energy that damping removes along a run: the integral of m l^2 b theta'^2 dt (Simpson rule)."""
    return simpson(m * l * l * b * np.square(omega), dt)


@app.function
def jacobian(theta_star, l, b, g):
    """Linear model at an equilibrium without motor input: d/dt (delta, delta') = A (delta, delta').

    A = [[0, 1], [-(g/l) cos theta*, -b]].
    """
    return np.array([[0.0, 1.0], [-(g / l) * math.cos(theta_star), -b]])


@app.function
def eigenvalues(l, b, g, top):
    """lambda_{1,2} = (-b +- sqrt(b^2 -+ 4 g/l)) / 2: minus under the root at the bottom, plus at the top.

    Returns the two eigenvalues as complex numbers, the one with + before the root first.
    """
    disc = b * b + (4.0 if top else -4.0) * g / l
    root = complex(math.sqrt(disc), 0.0) if disc >= 0.0 else complex(0.0, math.sqrt(-disc))
    return (-b + root) / 2.0, (-b - root) / 2.0


@app.function
def holding_stiffness(m, l, g):
    """Joint stiffness k (N m/rad) above which a spring holds the upright pendulum: the gravity term m g l.

    Near the top, gravity tips the bob with the torque m g l delta, and a joint spring pushes back with k delta.
    """
    return m * g * l


@app.function
def top_eigenvalues_with_spring(l, b, g, kappa):
    """Eigenvalues at the top with a joint spring u = -kappa delta, where kappa = k / (m l^2) in 1/s^2.

    delta'' = (g/l - kappa) delta - b delta', so lambda^2 + b lambda + (kappa - g/l) = 0.
    Both real parts are negative only for kappa > g/l and b > 0. The one with + before the root comes first.
    """
    disc = b * b - 4.0 * (kappa - g / l)
    root = complex(math.sqrt(disc), 0.0) if disc >= 0.0 else complex(0.0, math.sqrt(-disc))
    return (-b + root) / 2.0, (-b - root) / 2.0


@app.function
def critical_damping(l, g):
    """The damping rate where the two bottom eigenvalues meet on the real axis: b^2 = 4 g/l, so b = 2 sqrt(g/l)."""
    return 2.0 * math.sqrt(g / l)


@app.function
def doubling_time(l, b, g):
    """Time in which a small offset from upright doubles once the term e^{lambda t} dominates: ln 2 / lambda.

    lambda is the positive top eigenvalue. A nudge released at rest takes longer for its first doubling.
    """
    return math.log(2.0) / eigenvalues(l, b, g, top=True)[0].real


@app.function
def first_doubling_time(l, b, g):
    """Time until an offset from upright, released at rest, first doubles in the linear model (s).

    With the top eigenvalues grow > 0 > decay, delta(t) / delta(0) = (grow e^{decay t} - decay e^{grow t}) / (grow - decay).
    Without damping this is cosh(grow t), so the first doubling takes acosh(2) / grow, not ln 2 / grow.
    Bisection on t between ln 2 / grow and ln(2 (grow - decay) / -decay) / grow.
    """
    grow, decay = (z.real for z in eigenvalues(l, b, g, top=True))

    def growth(t):
        return (grow * math.exp(decay * t) - decay * math.exp(grow * t)) / (grow - decay)

    lo, hi = math.log(2.0) / grow, math.log(2.0 * (grow - decay) / -decay) / grow
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if growth(mid) < 2.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


@app.function
def linear_response(d0, l, b, g, t):
    """Offset delta(t) of the linear model at the bottom from delta(0) = d0, delta'(0) = 0 (t can be an array).

    The eigenvalues are -b/2 +- i w with w^2 = g/l - b^2/4, and delta = d0 e^{-bt/2} (cos wt + (b/2w) sin wt).
    For w^2 < 0, cos and sin become cosh and sinh. At w = 0 (critical damping), delta = d0 e^{-bt/2} (1 + bt/2).
    """
    t = np.asarray(t, dtype=float)
    s = 0.5 * b
    w2 = g / l - s * s
    if w2 > 0.0:
        w = math.sqrt(w2)
        c, sn = np.cos(w * t), np.sin(w * t) / w
    elif w2 < 0.0:
        w = math.sqrt(-w2)
        c, sn = np.cosh(w * t), np.sinh(w * t) / w
    else:
        c, sn = np.ones_like(t), t
    return d0 * np.exp(-s * t) * (c + s * sn)


@app.function
def teach_back_numbers():
    """Numbers of the teach-back question: an upright pendulum of length 1 m without damping."""
    l, b, g = 1.0, 0.0, notebook_settings()["g"]
    return {
        "l": l,
        "lam": eigenvalues(l, b, g, top=True)[0].real,
        "doubling": doubling_time(l, b, g),
        "first": first_doubling_time(l, b, g),
    }


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("Write the equation of motion of a damped pendulum with a motor input.",
         "theta'' = -(g/l) sin(theta) - b theta' + u. It is m $l^{2}$ theta'' = -m g l sin(theta) - c theta' + tau, "
         "divided by the inertia m $l^{2}$."),
        ("Why does the mass m not appear in the motion of the pendulum?",
         "The gravity torque m g l sin(theta) and the inertia m $l^{2}$ both grow with m. Their ratio g/l has no m. "
         "Friction and motor enter per inertia: b = c/(m $l^{2}$), u = tau/(m $l^{2}$)."),
        ("How does the energy E change along a run? What does damping do to it?",
         "dE/dt = m $l^{2}$ theta' (u - b theta'). Without the motor, damping removes m $l^{2}$ b $\\theta'^{2}$ per second, "
         "so E only falls."),
        ("Which kick at the bottom carries an undamped pendulum over the top?",
         "1/2 m $l^{2}$ $\\theta'^{2}$ > 2 m g l, so theta'(0) > 2 sqrt(g/l). The mass cancels again."),
        ("Give the eigenvalues at the bottom and at the top. Which equilibrium is stable?",
         "Bottom: (-b +- sqrt($b^{2}$ - 4g/l))/2, real parts below 0 for b > 0: stable. "
         "Top: (-b +- sqrt($b^{2}$ + 4g/l))/2, one eigenvalue above 0 for every b: unstable."),
        ("Does a wide swing take longer than a narrow one?",
         "Yes. T = 4 sqrt(l/g) K(sin($\\theta_{\\mathrm{max}}$/2)) grows with the largest angle. "
         "It starts at 2 pi sqrt(l/g) and grows without bound near 180 degrees."),
        ("A joint spring of stiffness k holds a pendulum upright. How stiff must it be?",
         "k > m g l. Near the top, gravity tips the bob with m g l delta, and the spring pushes back with k delta. "
         "Below m g l one eigenvalue stays positive for every damping: the pendulum falls."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Newton: torques set the acceleration",
         "About a fixed pivot, inertia times angular acceleration equals the sum of the torques. "
         "A torque is a force times its lever arm."),
        ("T2", "Energy: kinetic plus potential",
         r"The energy of a point mass is $\tfrac12 m v^2 + m g h$, with its speed $v$ and its height $h$ "
         "above a fixed level."),
        ("T3", "Slope of sin is cos",
         r"The derivative of $\sin\theta$ is $\cos\theta$, and the derivative of $\cos\theta$ is $-\sin\theta$."),
        ("T4", "Real part sets growth or decay",
         r"As $t$ grows, $e^{\lambda t}$ shrinks to 0 when the real part of $\lambda$ is negative. "
         "It grows without bound when that real part is positive."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("M", "Equation of motion, mass cancels", ["T1"]),
        ("R", "Rest angles where sin is ul/g", ["M"]),
        ("E", "Damping only removes energy", ["M", "T2", "T3"]),
        ("L", "Linear model near a rest", ["R", "T3"]),
        ("S", "Eigenvalue signs at the rests", ["L", "T4"]),
        ("G", "Bottom returns, upright falls", ["S", "E"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "Near θ = 180°, write θ = 180° + δ with a small δ in radians. Which line is closest to sin θ?",
         "sin θ ≈ −δ", ["sin θ ≈ +δ", "sin θ ≈ 0"],
         r"At $180^\circ$ the sine is $0$, and its slope is $\cos 180^\circ = -1$. So $\sin(180^\circ + \delta) \approx -\delta$. "
         r"The answer $+\delta$ copies the line near $0^\circ$, where the slope is $+1$. "
         "The answer 0 keeps the value and drops the slope. "
         "If this was new, read [Derivatives, Jacobians and linearization](../foundations/03_derivatives_jacobians.py), "
         "section 1."),
        ("footing", "A 2x2 matrix has the trace −1 and the determinant −6. What are its eigenvalues?",
         "2 and −3", ["−2 and 3", "−1 and −6"],
         r"The eigenvalues add up to the trace and multiply to the determinant: $2 + (-3) = -1$ and $2 \cdot (-3) = -6$. "
         r"The answer $-2$ and $3$ flips the sign of the sum. "
         r"The answer $-1$ and $-6$ takes the trace and the determinant themselves. "
         "If this was new, read [Matrices as maps](../foundations/01_linear_maps.py), section 2."),
        ("footing", "A system has the poles s = −0.5 ± 3i. What does its error do over time?",
         "It swings and fades to 0", ["It swings with a constant size", "It grows without bound",
                                      "It fades without a swing"],
         r"Each pole adds a term $e^{st}$. The real part $-0.5$ is negative, so the size $e^{-0.5\,t}$ fades. "
         "The imaginary part 3 makes the swing. "
         "The answer with a constant size reads only the imaginary part. "
         "If this was new, read [PID control](14_pid_control.py), section 2."),
        (1, "A heavy and a light bob hang on equal rods, with the same b and u. Which one swings faster?",
         "They swing alike", ["The heavy bob swings faster", "The light bob swings faster"],
         r"Gravity tips the bob with $m g l \sin\theta$, and its inertia is $m l^2$ (T1). "
         r"Both grow with $m$, so $m$ cancels from $\ddot\theta$. "
         "A heavy bob gets a larger pull, but it also resists the turn more. "
         "The answer with the heavy bob counts the pull and forgets the inertia."),
        (1, "The motor input gives u l / g = 0.5. At which angles can the pendulum rest?",
         "30° and 150°", ["30° only", "0° and 180°"],
         r"At rest $\dot\theta = 0$ and $\ddot\theta = 0$, so $\sin\theta^* = u\,l/g = 0.5$. "
         r"Two angles have this sine: $30^\circ$ and $150^\circ$. "
         r"The answer $30^\circ$ only forgets the upper rest angle near the top. "
         r"The angles $0^\circ$ and $180^\circ$ are the rest angles without a motor input."),
        (2, "No damping, a 1 m rod. Which kicks at the bottom carry the bob over the top?",
         "Above 6.26 rad/s", ["Above 4.43 rad/s", "Above 3.13 rad/s"],
         r"The top lies $2l$ above the bottom, so the bob needs $E_{\text{top}} = 2 m g l$ (T2). "
         r"From $\tfrac12 m l^2 \dot\theta^2 > 2 m g l$ follows $\dot\theta(0) > 2\sqrt{g/l} = 6.26$ rad/s. "
         "The answer 4.43 rad/s lifts the bob only to the height of the pivot. "
         r"The answer 3.13 rad/s is $\sqrt{g/l}$, the angular frequency of small swings."),
        (2, "Damping b = 0.2 1/s acts, and the motor is off. What does the energy E(t) do along the run?",
         "It falls and never rises", ["It falls and rises with each swing", "It falls at a steady rate",
                                      "It stays constant"],
         r"Section 2 gives $\dot E = -m l^2 b\,\dot\theta^2 \le 0$ for $u = 0$. So $E$ never rises. "
         r"The loss rate goes with $\dot\theta^2$: largest near the bottom, zero at each turning point. "
         "The answer with each swing mixes up the total energy with one of its two parts. "
         "The kinetic and the potential part trade back and forth, but their sum only falls."),
        (3, "Can a large damping rate b make the upright pendulum stable?",
         "No, one eigenvalue stays positive", ["Yes, any b above 0 is enough", "Yes, once b passes 2√(g/l)"],
         r"At the top the product of the two eigenvalues is $\det A = -g/l < 0$. "
         r"So one eigenvalue is positive for every $b$, and its term grows (T4). "
         r"At $l = 1$ m and $b = 15\ \text{s}^{-1}$, $\lambda_1 = 0.63\ \text{s}^{-1}$ is still positive. "
         r"The value $2\sqrt{g/l}$ is the critical damping of the bottom, where its swing stops. It does not help the top."),
        (3, "A 1 kg bob stands upright on a 0.5 m rod, with damping b > 0. Which joint stiffness k holds it there?",
         "Above 4.91 N m/rad", ["Above 9.81 N m/rad", "Above 19.62 N m/rad"],
         r"Gravity tips the bob with $m g l\,\delta$, and the spring pushes back with $k\,\delta$. "
         r"The spring wins for $k > m g l = 1 \cdot 9.81 \cdot 0.5 = 4.905$ N m/rad. "
         r"The answer 9.81 forgets the lever arm $l$. "
         r"The answer 19.62 is $\kappa = g/l$ in $\text{s}^{-2}$: the stiffness over the inertia, not $k$ itself."),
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
def test_rk4_period_matches_the_elliptic_integral():
    # Independent route: the time between upward zero crossings of an undamped RK4 run.
    # RK4 at dt = 2 ms gives periods within about 2e-9 of the closed form; 1e-6 still fails a 0.01 % error.
    s = notebook_settings()
    g, dt = s["g"], s["dt"]
    for amplitude_deg, l in [(20.0, 1.0), (90.0, 0.5), (150.0, 2.0)]:
        a = math.radians(amplitude_deg)
        period = swing_period(a, l, g)
        run = simulate(a, 0.0, l, 0.0, 0.0, g, dt, 3.0 * period)
        th, t = run["theta"], run["t"]
        i = np.nonzero((th[:-1] < 0.0) & (th[1:] >= 0.0))[0]
        crossings = t[i] - th[i] * dt / (th[i + 1] - th[i])
        assert len(crossings) >= 2
        assert abs(float(np.mean(np.diff(crossings))) / period - 1.0) < 1e-6


@app.function
def test_elliptic_integral_matches_a_grid_integral_and_a_textbook_value():
    # Independent routes: a trapezoid rule on 200,001 points. The integrand is smooth and even about 0 and pi/2,
    # so the rule is accurate to rounding (about 1e-15); 1e-11 leaves a margin for other platforms.
    # The lemniscate value K(1/sqrt 2) = Gamma(1/4)^2 / (4 sqrt(pi)): NIST DLMF, equations 19.25.1 and 19.20.2.
    # With it, a 90 degree swing has T / T0 = 2 K(1/sqrt 2) / pi = 1.18034.
    phi = np.linspace(0.0, 0.5 * math.pi, 200_001)
    for k in (0.0, 0.3, 0.7, 0.95):
        grid = float(np.trapezoid(1.0 / np.sqrt(1.0 - (k * np.sin(phi)) ** 2), phi))
        assert abs(complete_elliptic_k(k) - grid) < 1e-11
    lemniscate = math.gamma(0.25) ** 2 / (4.0 * math.sqrt(math.pi))
    assert abs(complete_elliptic_k(math.sqrt(0.5)) - lemniscate) < 1e-13
    g = notebook_settings()["g"]
    assert abs(swing_period(0.5 * math.pi, 1.0, g) / small_angle_period(1.0, g) - 2.0 * lemniscate / math.pi) < 1e-13
    assert abs(swing_period(1e-4, 1.0, g) / small_angle_period(1.0, g) - 1.0) < 1e-8


@app.function
def test_energy_loss_equals_the_damping_work():
    # Independent routes: E at both ends of a damped run against two integrals of the damping power
    # m l^2 b theta'^2 along the run (Simpson and numpy's trapezoid rule); a constant E without damping.
    # Measured errors, as a share of E(0): Simpson 6e-11, trapezoid 2e-7 (its error is O(dt^2)), drift 1.4e-11.
    # Each tolerance is about 50 to 200 times the measured error.
    s = notebook_settings()
    m, l, b, g, dt = 1.3, 0.8, 0.4, s["g"], s["dt"]
    run = simulate(2.0, 1.0, l, b, 0.0, g, dt, 8.0)
    e = energy(run["theta"], run["omega"], m, l, g)
    loss = float(e[0] - e[-1])
    assert abs(loss - damping_work(run["omega"], m, l, b, dt)) < 1e-8 * float(e[0])
    trapezoid = float(np.trapezoid(m * l * l * b * run["omega"] ** 2, run["t"]))
    assert abs(loss - trapezoid) < 1e-5 * float(e[0])
    run = simulate(2.0, 1.0, l, 0.0, 0.0, g, dt, 8.0)
    e = energy(run["theta"], run["omega"], m, l, g)
    assert float(np.max(np.abs(e - e[0]))) < 1e-9 * float(e[0])


@app.function
def test_energy_rate_matches_a_finite_difference():
    # Independent route: a central difference of E along a run with damping and a motor input.
    # The difference has an O(dt^2) error: measured 6e-6 of the largest rate, against the tolerance 1e-4.
    s = notebook_settings()
    m, l, b, u, g, dt = 0.7, 1.2, 0.5, 3.0, s["g"], s["dt"]
    run = simulate(1.0, -2.0, l, b, u, g, dt, 3.0)
    e = energy(run["theta"], run["omega"], m, l, g)
    central = (e[2:] - e[:-2]) / (2.0 * dt)
    rate = energy_rate(run["omega"][1:-1], m, l, b, u)
    assert float(np.max(np.abs(central - rate))) < 1e-4 * float(np.max(np.abs(rate)))


@app.function
def test_kick_reaches_the_top_only_above_the_threshold():
    # Independent route: undamped RK4 runs with a kick 1 % above and 1 % below 2 sqrt(g/l).
    s = notebook_settings()
    g, dt = s["g"], s["dt"]
    grid = np.linspace(-math.pi, math.pi, 361)
    for l in (0.3, 1.0, 2.0):
        kick = kick_to_reach_the_top(l, g)
        assert passes_over_the_top(simulate(0.0, 1.01 * kick, l, 0.0, 0.0, g, dt, 10.0)["theta"]) >= 1
        assert passes_over_the_top(simulate(0.0, 0.99 * kick, l, 0.0, 0.0, g, dt, 10.0)["theta"]) == 0
        assert abs(top_energy(1.0, l, g) - float(energy(math.pi, 0.0, 1.0, l, g))) < 1e-12
        # At E = E_top the speed formula gives the separatrix 2 sqrt(g/l) |cos(theta/2)|.
        separatrix = speed_at_energy(grid, top_energy(1.0, l, g), 1.0, l, g)
        assert np.allclose(separatrix, kick * np.abs(np.cos(0.5 * grid)), atol=1e-6)


@app.function
def test_eigenvalues_match_a_finite_difference_jacobian():
    # Independent route: numpy eigenvalues of a central-difference Jacobian of the nonlinear equation.
    # With h = 1e-6 the differences carry about 1e-9 of rounding and O(h^2) error; 1e-6 and 1e-5 leave a margin.
    g, h = notebook_settings()["g"], 1e-6
    for l, b in [(1.0, 0.3), (0.4, 0.0), (2.0, 5.0), (0.5, 12.0)]:
        for theta_star, top in [(0.0, False), (math.pi, True)]:
            d_theta = (angular_acceleration(theta_star + h, 0.0, l, b, 0.0, g)
                       - angular_acceleration(theta_star - h, 0.0, l, b, 0.0, g)) / (2.0 * h)
            d_omega = (angular_acceleration(theta_star, h, l, b, 0.0, g)
                       - angular_acceleration(theta_star, -h, l, b, 0.0, g)) / (2.0 * h)
            numeric = np.array([[0.0, 1.0], [d_theta, d_omega]])
            assert np.allclose(numeric, jacobian(theta_star, l, b, g), atol=1e-6)
            want = sorted(np.linalg.eigvals(numeric), key=lambda z: (z.real, z.imag))
            got = sorted(eigenvalues(l, b, g, top), key=lambda z: (z.real, z.imag))
            assert all(abs(w - x) < 1e-5 for w, x in zip(want, got))
    # Brute force over a grid of damping rates: numpy finds one positive eigenvalue of the top matrix for every b.
    assert all(max(np.linalg.eigvals(jacobian(math.pi, 1.0, float(b), g)).real) > 0.0 for b in np.linspace(0.0, 50.0, 501))


@app.function
def test_linear_response_matches_the_matrix_exponential():
    # Independent routes: x(t) = V exp(Lambda t) V^-1 x(0) with numpy's eigen-decomposition of A;
    # at critical damping, an RK4 run of the full pendulum from a tiny angle.
    s = notebook_settings()
    g, dt = s["g"], s["dt"]
    t = np.linspace(0.0, 5.0, 501)
    x0 = np.array([0.2, 0.0])
    for l, b in [(1.0, 0.3), (0.5, 0.0), (2.0, 6.0)]:
        lam, vec = np.linalg.eig(jacobian(0.0, l, b, g))
        coef = np.linalg.solve(vec, x0.astype(complex))
        x = (vec @ (coef[:, None] * np.exp(np.outer(lam, t)))).real[0]
        assert float(np.max(np.abs(x - linear_response(0.2, l, b, g, t)))) < 1e-9
    l = g / 4.0  # g/l = 4 exactly, so b = 4 is critical damping (w = 0)
    run = simulate(1e-4, 0.0, l, 4.0, 0.0, g, dt, 5.0)
    assert float(np.max(np.abs(run["theta"] - linear_response(1e-4, l, 4.0, g, run["t"])))) < 1e-10


@app.function
def test_rest_angle_matches_a_long_simulation():
    # Independent route: run the damped pendulum with a constant motor input until it settles.
    # After 40 s with b = 2 the residual angle and speed are below 1e-13, far inside the tolerance 1e-6.
    s = notebook_settings()
    g, dt = s["g"], s["dt"]
    for l, u in [(1.0, 4.0), (0.5, -12.0), (2.0, 1.0)]:
        run = simulate(0.0, 0.0, l, 2.0, u, g, dt, 40.0)
        low = equilibria(l, u, g)[0]
        assert abs(math.remainder(float(run["theta"][-1]) - low, 2.0 * math.pi)) < 1e-6
        assert abs(float(run["omega"][-1])) < 1e-6
    assert equilibria(1.0, 10.0, g) == []
    assert all(abs(math.sin(a) - 0.5) < 1e-12 for a in equilibria(1.0, 0.5 * g, g))


@app.function
def test_equation_of_motion_matches_newton_in_x_and_y():
    # Independent model: Newton's law F = m a for the bob in x and y. The rod force keeps |r| = l, from
    # r . a + |v|^2 = 0. For b = u = 0 these are the Cartesian equations of PoRA chapter 1. The joint torque
    # m l^2 (u - b theta') acts on the bob as the force m l (u - b theta') across the rod, and m cancels.
    # Both models use RK4 at dt = 2 ms. They agree to 2e-6 rad over 3 s (the spinning case is the worst).
    # A wrong inertia (2 m l^2) or lever arm (l cos theta) in the angle model misses by more than 2 rad.
    s = notebook_settings()
    g, dt = s["g"], s["dt"]
    for theta0, omega0, l, b, u in [(2.0, 1.0, 0.8, 0.4, 3.0), (3.0, 0.0, 1.5, 0.0, 0.0), (0.0, 12.0, 0.3, 0.5, 2.0)]:

        def rate(q):
            x, y, vx, vy = q
            r2 = x * x + y * y
            across = u - b * (x * vy - y * vx) / r2  # tangential acceleration over l
            along = (g * y - vx * vx - vy * vy) / r2  # rod force over m l
            return np.array([vx, vy, -across * y + along * x, across * x - g + along * y])

        q = np.array([l * math.sin(theta0), -l * math.cos(theta0), l * omega0 * math.cos(theta0), l * omega0 * math.sin(theta0)])
        angles = [math.atan2(q[0], -q[1])]
        for _ in range(int(round(3.0 / dt))):
            k1 = rate(q)
            k2 = rate(q + 0.5 * dt * k1)
            k3 = rate(q + 0.5 * dt * k2)
            k4 = rate(q + dt * k3)
            q = q + dt * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
            angles.append(math.atan2(q[0], -q[1]))
        run = simulate(theta0, omega0, l, b, u, g, dt, 3.0)
        assert float(np.max(np.abs(np.unwrap(angles) - run["theta"]))) < 1e-5


@app.function
def test_damped_kick_matches_runs_in_time():
    # Independent route: RK4 runs in time from the bottom (simulate). The helper integrates over the angle
    # instead, backward from the top. Its error is about 1e-11, so a kick 0.01 % above it passes the top
    # within 20 s, and a kick 0.01 % below it never does. Without damping it must give 2 sqrt(g/l).
    s = notebook_settings()
    g, dt = s["g"], s["dt"]
    for l, b in [(1.0, 0.2), (2.0, 2.0), (0.2, 2.0), (0.5, 1.0)]:
        kick = damped_kick_to_reach_the_top(l, b, g)
        assert kick > kick_to_reach_the_top(l, g)
        assert passes_over_the_top(simulate(0.0, 1.0001 * kick, l, b, 0.0, g, dt, 20.0)["theta"]) >= 1
        assert passes_over_the_top(simulate(0.0, 0.9999 * kick, l, b, 0.0, g, dt, 20.0)["theta"]) == 0
    for l in (0.2, 1.0, 2.0):
        assert abs(damped_kick_to_reach_the_top(l, 0.0, g) / kick_to_reach_the_top(l, g) - 1.0) < 1e-9


@app.function
def test_the_pendulum_spins_without_an_equilibrium():
    # Independent route: a comparison bound. For u > g/l, theta'' + b theta' = u - (g/l) sin(theta) >= c = u - g/l,
    # so a start at rest gives theta(t) - theta(0) >= c t / b - c (1 - e^{-bt}) / b^2 (mirror case for u < -g/l).
    # The cases are the slowest settings of the section 1 sliders: u l / g = 1.009 and 1.019 with strong damping.
    # They do not reach the top in 10 s, but they pass it at least twice in 60 s.
    s = notebook_settings()
    g, dt = s["g"], s["dt"]
    for u, l, b, theta0 in [(5.5, 1.8, 3.0, 60.0), (-5.5, 1.8, 3.0, -60.0), (5.0, 2.0, 2.0, 60.0)]:
        assert equilibria(l, u, g) == []
        run = simulate(math.radians(theta0), 0.0, l, b, u, g, dt, 60.0)
        c, t = abs(u) - g / l, run["t"]
        bound = c * t / b - c * (1.0 - np.exp(-b * t)) / b**2
        assert np.all(math.copysign(1.0, u) * (run["theta"] - run["theta"][0]) >= bound - 1e-9)
        assert passes_over_the_top(run["theta"][: int(round(10.0 / dt)) + 1]) == 0
        assert passes_over_the_top(run["theta"]) >= 2


@app.function
def test_doubling_times_match_a_run_near_the_top():
    # Independent route: an RK4 run of the full pendulum from 1e-7 rad below the top, released at rest.
    # Crossing times come from log-linear interpolation between two samples. The first crossing of 2 delta0
    # matches first_doubling_time to about 1e-6. From 256 to 512 delta0 the decaying term adds only about 4e-6,
    # so that interval matches doubling_time to 1e-4. Swapping the two times fails both checks.
    s = notebook_settings()
    g, dt, d0 = s["g"], s["dt"], 1e-7
    for l, b in [(1.0, 0.0), (1.0, 0.5), (0.2, 15.0), (2.0, 15.0)]:
        run = simulate(math.pi - d0, 0.0, l, b, 0.0, g, dt, 25.0)
        offset, t = math.pi - run["theta"], run["t"]

        def crossing(k):
            j = int(np.argmax(offset >= k * d0))
            a, c = math.log(offset[j - 1]), math.log(offset[j])
            return float(t[j - 1] + dt * (math.log(k * d0) - a) / (c - a))

        assert abs(crossing(2) / first_doubling_time(l, b, g) - 1.0) < 1e-5
        assert abs((crossing(512) - crossing(256)) / doubling_time(l, b, g) - 1.0) < 1e-4
    assert abs(first_doubling_time(1.0, 0.0, g) * eigenvalues(1.0, 0.0, g, True)[0].real - math.acosh(2.0)) < 1e-12


@app.function
def test_critical_damping_matches_numpy_eigenvalues():
    # Independent route: bisection on b for the point where numpy's eigenvalues of the bottom matrix
    # lose their imaginary part. Measured agreement: to the last digit.
    g = notebook_settings()["g"]
    for l in (0.2, 0.37, 1.0, 2.0):
        lo, hi = 0.0, 100.0
        for _ in range(100):
            mid = 0.5 * (lo + hi)
            if np.any(np.linalg.eigvals(jacobian(0.0, l, mid, g)).imag != 0.0):
                lo = mid
            else:
                hi = mid
        assert abs(hi / critical_damping(l, g) - 1.0) < 1e-8


@app.function
def test_joint_spring_holds_the_top_only_above_m_g_l():
    # Independent routes: numpy eigenvalues of a finite-difference Jacobian of the equation of motion with the spring,
    # and RK4 runs from a small offset. Deterministic: no random numbers.
    g, h = 9.81, 1e-6
    for l, b, ratio in [(1.0, 0.5, 0.5), (0.4, 0.0, 2.0), (1.7, 3.0, 1.2)]:
        kappa = ratio * g / l
        assert abs(holding_stiffness(2.0, l, g) / (2.0 * l * l) - g / l) < 1e-12
        assert top_eigenvalues_with_spring(l, b, g, 0.0) == eigenvalues(l, b, g, top=True)

        def accel(theta, omega, l=l, b=b, kappa=kappa):
            return angular_acceleration(theta, omega, l, b, -kappa * (theta - math.pi), g)

        jac = np.array([[0.0, 1.0], [(accel(math.pi + h, 0.0) - accel(math.pi - h, 0.0)) / (2.0 * h),
                                     (accel(math.pi, h) - accel(math.pi, -h)) / (2.0 * h)]])
        want = sorted(np.linalg.eigvals(jac), key=lambda z: (z.real, z.imag))
        got = sorted(top_eigenvalues_with_spring(l, b, g, kappa), key=lambda z: (z.real, z.imag))
        assert max(abs(a - c) for a, c in zip(got, want)) < 1e-6
    # RK4 runs with b = 0.5 from 0.01 rad off upright: 5 % above g/l the offset dies out, 5 % below it grows.
    l, b, dt = 1.0, 0.5, 0.002
    for ratio, grows in [(1.05, False), (0.95, True)]:
        kappa = ratio * g / l

        def f(xx, vv, kappa=kappa):
            return angular_acceleration(xx, vv, l, b, -kappa * (xx - math.pi), g)

        x, v = math.pi + 0.01, 0.0
        for _ in range(int(20.0 / dt)):   # classic RK4, written out as in simulate()
            a1 = f(x, v)
            a2 = f(x + 0.5 * dt * v, v + 0.5 * dt * a1)
            a3 = f(x + 0.5 * dt * (v + 0.5 * dt * a1), v + 0.5 * dt * a2)
            a4 = f(x + dt * (v + 0.5 * dt * a2), v + dt * a3)
            x, v = (x + dt * (v + dt * (a1 + a2 + a3) / 6.0), v + dt * (a1 + 2.0 * a2 + 2.0 * a3 + a4) / 6.0)
            if abs(x - math.pi) > 0.5:
                break
        assert (abs(x - math.pi) > 0.1) == grows and (grows or abs(x - math.pi) < 1e-4)


@app.function
def test_wrap_deg_matches_atan2():
    # Independent route: atan2(sin a, cos a) gives the same angle up to whole turns (measured gap 3e-13 degrees).
    # Fixed seed 17, so the test is deterministic. The edges: odd multiples of pi give 180, and a tiny
    # negative angle stays negative.
    rng = np.random.default_rng(17)
    for a in rng.uniform(-50.0, 50.0, 1000):
        got = wrap_deg(float(a))
        assert -180.0 < got <= 180.0
        assert abs(math.remainder(got - math.degrees(math.atan2(math.sin(a), math.cos(a))), 360.0)) < 1e-9
    for k in (-3, -1, 1, 3, 5):
        assert abs(wrap_deg(k * math.pi) - 180.0) < 1e-9
    assert -1e-9 < wrap_deg(-1e-12) < 0.0


@app.function
def test_quiz_answers():
    s = notebook_settings()
    g, dt = s["g"], s["dt"]
    # Footing: sin has the value 0 and the slope -1 at 180 degrees (central difference). The top matrix with
    # g/l = 6 and b = 1 has the trace -1, the determinant -6 and the eigenvalues 2 and -3. The bottom with
    # g/l = 9.25 and b = 1 has the poles -0.5 +- 3i: its response swings and fades. Deterministic.
    h = 1e-6
    assert abs((math.sin(math.pi + h) - math.sin(math.pi - h)) / (2.0 * h) + 1.0) < 1e-8 and abs(math.sin(math.pi)) < 1e-15
    A = jacobian(math.pi, g / 6.0, 1.0, g)
    assert abs(float(np.trace(A)) + 1.0) < 1e-12 and abs(float(np.linalg.det(A)) + 6.0) < 1e-12
    assert np.allclose(sorted(np.linalg.eigvals(A).real), [-3.0, 2.0])
    assert np.allclose([z.real for z in eigenvalues(g / 6.0, 1.0, g, top=True)], [2.0, -3.0])
    assert abs(eigenvalues(g / 9.25, 1.0, g, top=False)[0] - complex(-0.5, 3.0)) < 1e-12
    t = np.linspace(0.0, 20.0, 2001)
    d = linear_response(1.0, g / 9.25, 1.0, g, t)
    assert np.count_nonzero(np.diff(np.sign(d))) > 10 and float(np.max(np.abs(d[t > 15.0]))) < 1e-3
    # Section 1: the torque balance divided by the inertia gives the same acceleration for two masses, with
    # c = b m l^2 and tau = u m l^2. u l / g = 0.5 gives the rest angles 30 and 150 degrees; u = 0 gives 0 and 180.
    l, b, u = 0.8, 0.4, 2.0
    for theta, omega in [(0.7, -1.2), (2.5, 3.0)]:
        for m in (0.5, 3.0):
            torque = -m * g * l * math.sin(theta) - b * m * l * l * omega + u * m * l * l
            assert abs(torque / (m * l * l) - angular_acceleration(theta, omega, l, b, u, g)) < 1e-12
    for l in (1.0, 2.0):
        rest = equilibria(l, 0.5 * g / l, g)
        assert np.allclose([math.degrees(a) for a in rest], [30.0, 150.0])
        assert all(abs(angular_acceleration(a, 0.0, l, 0.3, 0.5 * g / l, g)) < 1e-12 for a in rest)
    assert np.allclose(equilibria(1.0, 0.0, g), [0.0, math.pi])
    # Section 2: at l = 1 m the kick 2 sqrt(g/l) is 6.26 rad/s. The kick sqrt(2 g/l) = 4.43 rad/s carries the
    # energy m g l: just enough to reach the height of the pivot. sqrt(g/l) = 3.13 rad/s.
    assert f"{kick_to_reach_the_top(1.0, g):.2f}" == "6.26"
    assert f"{math.sqrt(2.0 * g):.2f}" == "4.43" and f"{math.sqrt(g):.2f}" == "3.13"
    assert abs(float(energy(0.0, math.sqrt(2.0 * g), 1.0, 1.0, g)) - float(energy(0.5 * math.pi, 0.0, 1.0, 1.0, g))) < 1e-12
    # With b = 0.2 and no motor, E of a run never rises, and its loss rate is far from steady.
    run = simulate(0.0, 8.0, 1.0, 0.2, 0.0, g, dt, s["t_end"])
    assert float(np.max(np.diff(energy(run["theta"], run["omega"], 1.0, 1.0, g)))) <= 1e-12
    rate = energy_rate(run["omega"], 1.0, 1.0, 0.2, 0.0)
    assert float(np.max(rate)) <= 0.0 and float(np.max(rate)) > 0.01 * float(np.min(rate))
    # Section 3: at l = 1 m the top keeps a positive eigenvalue on a grid of b up to 15 (0.63 at b = 15).
    # The critical damping of the bottom is 2 sqrt(g/l). A 1 kg bob on 0.5 m needs k > m g l = 4.905 N m/rad;
    # m g = 9.81 and g/l = 19.62 are the traps. With b = 0.5 the top is stable 5 % above the bound, not 5 % below.
    assert all(eigenvalues(1.0, float(bb), g, top=True)[0].real > 0.0 for bb in np.linspace(0.0, 15.0, 151))
    assert f"{eigenvalues(1.0, 15.0, g, top=True)[0].real:.2f}" == "0.63"
    assert abs(critical_damping(1.0, g) - 2.0 * math.sqrt(g)) < 1e-12
    assert f"{holding_stiffness(1.0, 0.5, g):.3f}" == "4.905" and f"{holding_stiffness(1.0, 0.5, g):.2f}" == "4.91"
    assert f"{1.0 * g:.2f}" == "9.81" and f"{g / 0.5:.2f}" == "19.62"
    for ratio, stable in [(1.05, True), (0.95, False)]:
        pair = top_eigenvalues_with_spring(0.5, 0.5, g, ratio * holding_stiffness(1.0, 0.5, g) / (1.0 * 0.5**2))
        assert (max(z.real for z in pair) < 0.0) == stable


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
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    return MODEL, ObservablePlot, STATE, TangleLatex, mo


@app.cell(hide_code=True)
def _(mo):
    _s = notebook_settings()
    mo.md(rf"""
    # Pendulum dynamics: energy, equilibria and linearization

    A robot joint that lifts a link works against gravity, like a pendulum.
    The pendulum is the standard first example of nonlinear robot dynamics.
    Its equation shows where it can rest, where its energy goes, and why the upright pose falls.

    | Where this idea lives in the repository | File |
    |---|---|
    | Homework 2: PID control and a PPO policy for the SO-100 arm | [`robot_control_mdps/`](../../robot_control_mdps/README.md) |
    | Exercise: write `pid_control` yourself | [`robot_control_mdps/exercises/ex2.py`](../../robot_control_mdps/exercises/ex2.py) |
    | The loop that sends the PID torques to MuJoCo | [`robot_control_mdps/scripts/pid_control.py`](../../robot_control_mdps/scripts/pid_control.py) |
    | The arm model with torque motors and a {_s["dt"]} s step | [`robot_control_mdps/so101_gym/assets/so100_torque_ctrl.xml`](../../robot_control_mdps/so101_gym/assets/so100_torque_ctrl.xml) |
    | The damped pendulum of section 1 with SciPy `odeint`. PoRA writes $\gamma$ for $b$. | [`pora_solutions/ch01/exercises/simulation.ipynb`](../../pora_solutions/ch01/exercises/simulation.ipynb) |
    | Notes on that notebook, block by block | [`pora_solutions/_notes/ch01-simulation.md`](../../pora_solutions/_notes/ch01-simulation.md) |
    | The JAX Jacobian of the upright pendulum, as in section 3 | [`pora_solutions/ch03/jax_linearization.ipynb`](../../pora_solutions/ch03/jax_linearization.ipynb) |
    | PD control that makes the upright pendulum stable | [`pora_solutions/_notes/ch03-pid.md`](../../pora_solutions/_notes/ch03-pid.md) |
    | A humanoid on its ankles: the ankle springs against the gravity term $m g h$ (`passive_balance`) | [`integrations/rp1/audit_models.py`](../../integrations/rp1/audit_models.py) |

    Notation: $\theta$ is the angle of the rod from the downward vertical.
    So $\theta = 0$ hangs straight down, and $\theta = 180^\circ$ stands upright.
    $\dot\theta$ is the angular speed, and $\ddot\theta$ is the angular acceleration.
    Gravity is $g = {_s["g"]}\ \text{{m/s}}^2$. The formulas show angles in degrees. The helpers compute in radians.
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
    _s = notebook_settings()
    mo.md(rf"""
    ## 1. The equation of motion: gravity pulls with $\sin\theta$

    A joint motor lifts a link against gravity. How does the link move under gravity, friction and the motor?
    Newton's law for rotation (T1) answers this. So collect the inertia and the torques.
    A bob of mass $m$ hangs on a massless rod of length $l$. Its inertia about the pivot is $m l^2$.
    Gravity pulls the bob down, but only the part across the rod turns it.
    That part gives the torque $-m g l \sin\theta$.
    The joint adds a friction torque $-c\,\dot\theta$ and a motor torque $\tau$.
    Inertia times angular acceleration equals the sum of the torques (T1):

    $$m l^2\,\ddot\theta = -m g l \sin\theta - c\,\dot\theta + \tau.$$

    Which numbers decide the motion? Divide by $m l^2$ to find out.
    Call $b = c/(m l^2)$ the damping rate and $u = \tau/(m l^2)$ the motor input:

    $$\ddot\theta = -\frac{{g}}{{l}}\sin\theta - b\,\dot\theta + u.$$

    The mass cancels from the gravity term.
    Where can the pendulum rest? Rest needs $\dot\theta = 0$ and $\ddot\theta = 0$, so $\sin\theta^* = u\,l/g$.
    These angles $\theta^*$ are the equilibria.
    Sources: Tedrake, *Underactuated Robotics*, chapter 2; Strogatz, *Nonlinear Dynamics and Chaos*, section 6.7.

    The homework in `robot_control_mdps/` sends such torques $\tau$ to the joints of the SO-100 arm.
    This notebook integrates the equation with RK4 at the step $dt = {_s["dt"]}$ s of the homework's MuJoCo model.
    Drag the colored numbers sideways. Click a number to type a value.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, STATE, TangleLatex, mo):
    motion = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\ddot\theta &= -\big(g/\note{len}{\tangle{l}}\big)\,\sin\theta"
                r" - \note{damp}{\tangle{b}}\,\dot\theta + \note{push}{\tangle{u}} \\"
                r"\theta(0) &= \note{start}{\tangle{th0}}^\circ,\qquad \dot\theta(0) = 0"
                r"\end{aligned}"
            ),
            parameters={
                "l": {"value": 1.0, "min_value": 0.2, "max_value": 2.0, "step": 0.05, "digits": 2, "color": MODEL},
                "b": {"value": 0.3, "min_value": 0.0, "max_value": 3.0, "step": 0.05, "digits": 2, "color": MODEL},
                "u": {"value": 0.0, "min_value": -15.0, "max_value": 15.0, "step": 0.5, "digits": 1, "color": STATE},
                "th0": {"value": 60, "min_value": -179, "max_value": 179, "step": 1, "digits": 0, "color": STATE,
                        "pixels_per_step": 2},
            },
            notes={
                "len": "rod length in m",
                "damp": "damping rate in 1/s",
                "push": "motor input: torque over inertia",
                "start": "start angle; 0° hangs down",
            },
            theme="light",
        )
    )
    return (motion,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, motion):
    _s = notebook_settings()
    _g, _dt, _t_end = _s["g"], _s["dt"], _s["t_end"]
    _v, _v0 = motion.values, motion.committed_values
    _l, _th0 = _v["l"], math.radians(_v["th0"])
    _run = simulate(_th0, 0.0, _l, _v["b"], _v["u"], _g, _dt, _t_end)
    _run0 = _run if _v0 == _v else simulate(
        math.radians(_v0["th0"]), 0.0, _v0["l"], _v0["b"], _v0["u"], _g, _dt, _t_end
    )
    _rest = equilibria(_l, _v["u"], _g)
    _end = float(_run["theta"][-1])
    motion_live = {
        "t0": small_angle_period(_l, _g),
        "t_swing": swing_period(_th0, _l, _g),
        "ratio": _v["u"] * _l / _g,
        "rest": [math.degrees(a) for a in _rest],
        "end": wrap_deg(_end),
        "turns": passes_over_the_top(_run["theta"]),
    }
    _every = int(round(_s["bob_every"] / _dt))
    _picture = ObservablePlot(
        """
        Plot.plot({
            width, height,
            marginLeft: 40, marginRight: 12, marginTop: 16, marginBottom: 36, inset: 10,
            x: { domain: [-lim, lim], label: "x (m)" },
            y: { domain: [-lim, lim], grid: true, label: "y (m)" },
            marks: [
                Plot.dot(bob, { x: "x", y: "y", r: 2, fill: "#246bce", fillOpacity: 0.35 }),
                Plot.dot(rings, { x: "x", y: "y", r: 7, stroke: "#444444", strokeWidth: 1.5 }),
                Plot.line(rod, { x: "x", y: "y", stroke: "#246bce", strokeWidth: 3 }),
                Plot.dot(rod.slice(1), { x: "x", y: "y", r: 7, fill: "#246bce" }),
                Plot.dot(rod.slice(0, 1), { x: "x", y: "y", r: 5, fill: "#222222", symbol: "square" }),
            ],
        })
        """,
        variables={
            "bob": [{"x": _l * math.sin(a), "y": -_l * math.cos(a)} for a in _run["theta"][::_every]],
            "rod": [{"x": 0.0, "y": 0.0}, {"x": _l * math.sin(_th0), "y": -_l * math.cos(_th0)}],
            "rings": [{"x": _l * math.sin(a), "y": -_l * math.cos(a)} for a in _rest],
            "lim": 1.25 * _l,
        },
        width=300,
        height=300,
    )
    # The lower equilibrium, shifted by whole turns to lie nearest to the end of the run.
    _rest_line = []
    if _rest:
        _turn = round((_end - _rest[0]) / (2.0 * math.pi))
        _rest_line = [{"deg": math.degrees(_rest[0] + 2.0 * math.pi * _turn)}]
    _angle_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 50,
            x: { label: "time t (s)" },
            y: { grid: true, label: "angle θ (degrees)" },
            marks: [
                Plot.ruleY(rest, { y: "deg", stroke: "#444444", strokeDasharray: "2,3" }),
                Plot.line(before, { x: "t", y: "deg", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(now, { x: "t", y: "deg", stroke: "#246bce", strokeWidth: 2 }),
            ],
        })
        """,
        variables={
            "now": [{"t": float(t), "deg": math.degrees(a)} for t, a in zip(_run["t"][::10], _run["theta"][::10])],
            "before": [{"t": float(t), "deg": math.degrees(a)} for t, a in zip(_run0["t"][::10], _run0["theta"][::10])],
            "rest": _rest_line,
        },
        width=460,
        height=300,
    )
    mo.vstack(
        [
            motion,
            mo.hstack([_picture, _angle_plot], justify="start", align="center", gap=1),
            mo.md(
                rf"""
                Left: the rod at $t = 0$ and the bob every {_s["bob_every"]} s, in blue. The axes grow with $l$.
                The gray rings mark the equilibria.
                Right: the angle $\theta(t)$ in blue. The dotted line is the lower equilibrium nearest to the end of the run.
                While you drag, a dashed gray curve keeps the run from before the drag.
                """
            ),
        ],
        gap=0.6,
    )
    return (motion_live,)


@app.cell(hide_code=True)
def _(mo, motion, motion_live):
    _live = motion_live
    _t_end = notebook_settings()["t_end"]
    _text = mo.md(rf"""
    **Analogy.** A weight on a rope wound around the axle twists it with the same torque at every angle, like $u$.
    Gravity twists back hardest when the rod is level.
    So a light weight holds the bob at a tilt, and a heavy weight spins it round and round.

    **Do.** Predict first, then drag to check:

    1. Does a wide swing take as long as a narrow one? Drag $\theta(0)$ from 10° to 170°.
    2. Set $b$ to 0. Does the swing ever die out?
    3. Raise $u$ step by step. Where does the pendulum come to rest? What happens once $u\,l/g$ passes 1?

    **Observe.** Without damping and without motor input ($b = 0$, $u = 0$), a swing from ${motion.values["th0"]:.0f}^\circ$ takes $T = {_live["t_swing"]:.3f}$ s.
    The small-angle formula $T_0 = 2\pi\sqrt{{l/g}}$ gives ${_live["t0"]:.3f}$ s.
    So this swing takes {100.0 * (_live["t_swing"] / _live["t0"] - 1.0):.1f} % longer.
    The mass $m$ is not in the equation. With the same $b$ and $u$, a heavy and a light bob swing alike.
    """)
    if _live["rest"]:
        _rest_text = mo.md(rf"""
        The motor input gives $u\,l/g = {_live["ratio"]:.2f}$.
        So the pendulum can rest at $\theta^* = {_live["rest"][0]:.1f}^\circ$ and at ${_live["rest"][1]:.1f}^\circ$.
        The run ends at $\theta = {_live["end"]:.1f}^\circ$. On the way, the bob passes the top {_live["turns"]} times.
        """)
    elif _live["turns"]:
        _rest_text = mo.md(rf"""
        The motor input gives $u\,l/g = {_live["ratio"]:.2f}$, more than 1 in size.
        No angle balances this push, so the pendulum spins.
        It passes the top {_live["turns"]} times in {_t_end:.0f} s.
        """)
    else:
        _rest_text = mo.md(rf"""
        The motor input gives $u\,l/g = {_live["ratio"]:.2f}$, more than 1 in size.
        No angle balances this push, so the pendulum spins.
        Gravity resists the push most when the rod is level, so the bob creeps there.
        The run ends at $\theta = {_live["end"]:.1f}^\circ$, before its first pass over the top.
        A longer run passes the top again and again.
        """)
    mo.vstack([_text, _rest_text], gap=0)
    return


@app.cell(hide_code=True)
def _(mo):
    check_motion = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_motion])
    return (check_motion,)


@app.cell(hide_code=True)
def _(check_motion, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_motion.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Energy: what damping takes away

    The equation of section 1 gives the motion one small step at a time.
    Does a given kick carry the bob over the top? A whole run shows it, step by step.
    Without damping, one number of the start state answers it: the energy (T2).
    It has two parts. The kinetic part $\tfrac12 m l^2 \dot\theta^2$ comes from the speed $l\,\dot\theta$ of the bob.
    The potential part $m g l\,(1 - \cos\theta)$ comes from its height $l\,(1 - \cos\theta)$ above the lowest point:

    $$E = \tfrac12 m l^2 \dot\theta^2 + m g l\,(1 - \cos\theta).$$

    How does $E$ change along a run? The slopes of $\sin$ and $\cos$ (T3) and the equation of motion give $\dot E = m l^2\,\dot\theta\,(u - b\,\dot\theta)$.
    Without the motor, damping only removes energy. Without damping too, $E$ stays constant.
    To stand upright at rest, the bob needs the top energy $E_{\text{top}} = 2 m g l$.
    Below $E_{\text{top}}$ the bob cannot pass the top, so it swings.
    Without damping, more energy makes it spin over the top.
    With damping, it also needs energy for the loss on the way up.
    Source: Strogatz, sections 6.5 and 6.7.
    The widget starts each run at the bottom with a kick $\dot\theta(0)$ and no motor input.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, STATE, TangleLatex, mo):
    energy_formula = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"E &= \tfrac12 \cdot \note{mass}{\tangle{m}} \cdot \tangle{l}^2\,\dot\theta^2"
                r" + \tangle{m} \cdot g \cdot \note{len}{\tangle{l}}\,(1 - \cos\theta) \\"
                r"\dot\theta(0) &= \note{kick}{\tangle{w0}}\ \text{rad/s},\quad \theta(0) = 0,"
                r"\quad b = \note{damp}{\tangle{b}}"
                r"\end{aligned}"
            ),
            parameters={
                "m": {"value": 1.0, "min_value": 0.1, "max_value": 5.0, "step": 0.1, "digits": 1, "color": MODEL},
                "l": {"value": 1.0, "min_value": 0.2, "max_value": 2.0, "step": 0.05, "digits": 2, "color": MODEL},
                "w0": {"value": 8.0, "min_value": 0.0, "max_value": 15.0, "step": 0.1, "digits": 1, "color": STATE},
                "b": {"value": 0.2, "min_value": 0.0, "max_value": 2.0, "step": 0.05, "digits": 2, "color": MODEL},
            },
            notes={
                "mass": "bob mass in kg",
                "len": "rod length in m",
                "kick": "start speed at the bottom",
                "damp": "damping rate in 1/s",
            },
            theme="light",
        )
    )
    return (energy_formula,)


@app.cell(hide_code=True)
def _(ObservablePlot, energy_formula, mo):
    _s = notebook_settings()
    _g, _dt, _t_end = _s["g"], _s["dt"], _s["t_end"]
    _v, _v0 = energy_formula.values, energy_formula.committed_values
    _m, _l, _b = _v["m"], _v["l"], _v["b"]
    _run = simulate(0.0, _v["w0"], _l, _b, 0.0, _g, _dt, _t_end)
    _run0 = _run if _v0 == _v else simulate(0.0, _v0["w0"], _v0["l"], _v0["b"], 0.0, _g, _dt, _t_end)
    _e = energy(_run["theta"], _run["omega"], _m, _l, _g)
    _e0 = energy(_run0["theta"], _run0["omega"], _v0["m"], _v0["l"], _g)
    _top = top_energy(_m, _l, _g)
    energy_live = {
        "e_start": float(_e[0]),
        "e_end": float(_e[-1]),
        "top": _top,
        "work": damping_work(_run["omega"], _m, _l, _b, _dt),
        "kick": kick_to_reach_the_top(_l, _g),
        "kick_damped": damped_kick_to_reach_the_top(_l, _b, _g),
        "b": _b,
        "passes": passes_over_the_top(_run["theta"]),
    }
    _energy_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 50,
            x: { label: "time t (s)" },
            y: { domain: [0, ymax], grid: true, label: "energy E (J)" },
            marks: [
                Plot.ruleY([top], { stroke: "#6f5cbd", strokeWidth: 1.5, strokeDasharray: "6,4" }),
                Plot.line(before, { x: "t", y: "E", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(now, { x: "t", y: "E", stroke: "#222222", strokeWidth: 2 }),
            ],
        })
        """,
        variables={
            "now": [{"t": float(t), "E": float(e)} for t, e in zip(_run["t"][::10], _e[::10])],
            "before": [{"t": float(t), "E": float(e)} for t, e in zip(_run0["t"][::10], _e0[::10])],
            "top": _top,
            "ymax": 1.1 * max(float(_e.max()), float(_e0.max()), _top),
        },
        width=460,
        height=300,
    )
    _turn = np.floor((_run["theta"] + math.pi) / (2.0 * math.pi))
    _wrapped = _run["theta"] - 2.0 * math.pi * _turn
    _grid = np.linspace(-math.pi, math.pi, 181)
    _edge = speed_at_energy(_grid, _top, _m, _l, _g)
    _phase_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            marginLeft: 46, marginRight: 12, marginTop: 16, marginBottom: 36,
            x: { domain: [-180, 180], ticks: [-180, -90, 0, 90, 180], label: "angle θ (degrees)" },
            y: { domain: [-ymax, ymax], grid: true, label: "angular speed (rad/s)" },
            marks: [
                Plot.line(edge, { x: "th", y: "om", z: "branch", stroke: "#6f5cbd", strokeWidth: 1.5, strokeDasharray: "6,4" }),
                Plot.line(path, { x: "th", y: "om", z: "seg", stroke: "#246bce", strokeWidth: 1.5 }),
                Plot.dot([start], { x: "th", y: "om", r: 5, fill: "#246bce" }),
            ],
        })
        """,
        variables={
            "edge": [{"th": math.degrees(a), "om": sign * float(w), "branch": sign} for sign in (1, -1) for a, w in zip(_grid, _edge)],
            "path": [{"th": math.degrees(a), "om": float(w), "seg": int(k)}
                     for a, w, k in zip(_wrapped[::5], _run["omega"][::5], _turn[::5])],
            "start": {"th": 0.0, "om": _v["w0"]},
            "ymax": 1.15 * max(energy_live["kick"], float(np.max(np.abs(_run["omega"])))),
        },
        width=300,
        height=300,
    )
    mo.vstack(
        [
            energy_formula,
            mo.hstack([_energy_plot, _phase_plot], justify="start", align="center", gap=1),
            mo.md(
                r"""
                Left: the energy $E(t)$ in black. The purple line is the top energy $E_{\text{top}}$.
                Right: the run in the plane of angle and speed, in blue. The purple curves carry exactly $E_{\text{top}}$.
                Inside them the pendulum swings. Outside them $E$ is above $E_{\text{top}}$.
                Without damping, the bob then passes the top. With damping, it can lose the extra energy first.
                While you drag, a dashed gray curve keeps $E(t)$ from before the drag.
                """
            ),
        ],
        gap=0.6,
    )
    return (energy_live,)


@app.cell(hide_code=True)
def _(energy_live, mo):
    _live = energy_live
    _t_end = notebook_settings()["t_end"]
    _text = mo.md(rf"""
    **Analogy.** A bead slides on an upright wire hoop that can push and pull it, like the rod.
    Speed at the bottom turns into height, and back into speed.
    Friction takes a little energy on each pass, so the bead needs extra speed to pass the top.

    **Do.** Predict first, then drag to check:

    1. Set $b$ to 0. What shape does $E(t)$ take?
    2. Which kick $\dot\theta(0)$ just carries the bob over the top? Does damping change it?
    3. Double $m$. Does the blue path change? Does $E$ change?

    **Observe.** The kick gives $E(0) = {_live["e_start"]:.2f}$ J, and the top needs $E_{{\text{{top}}}} = {_live["top"]:.2f}$ J.
    The bob passes the top {_live["passes"]} times.
    Damping removes $E(0) - E({_t_end:.0f}\ \text{{s}}) = {round(_live["e_start"] - _live["e_end"], 3) + 0.0:.3f}$ J.
    The integral of the damping power, $\int m l^2 b\,\dot\theta^2\,dt$, gives ${_live["work"]:.3f}$ J: the same energy.
    Without damping, the bob passes the top only for a kick above $2\sqrt{{g/l}} = {_live["kick"]:.2f}$ rad/s.
    """)
    if _live["b"] > 0.0:
        _damped_text = mo.md(rf"""
        With $b = {_live["b"]:.2f}\ \text{{s}}^{{-1}}$, damping takes energy on the way up.
        So the kick must be above {_live["kick_damped"]:.2f} rad/s.
        """)
    else:
        _damped_text = mo.md(r"""
        Here $b = 0$, so this threshold holds for the run in the plots.
        """)
    mo.vstack([_text, _damped_text], gap=0)
    return


@app.cell(hide_code=True)
def _(mo):
    check_energy = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_energy])
    return (check_energy,)


@app.cell(hide_code=True)
def _(check_energy, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_energy.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Linearization: eigenvalues decide stable or unstable

    Section 1 found the rest angles. Does the pendulum stay at one of them after a small nudge?
    The term $\sin\theta$ makes the equation nonlinear. Near a rest angle, a line can replace it.
    Write $\theta = \theta^* + \delta$ with a small offset $\delta$ from an equilibrium $\theta^*$.
    The slope of $\sin$ at $\theta^*$ is $\cos\theta^*$ (T3).
    So $\sin\theta \approx \sin\theta^* + \cos\theta^*\,\delta$, and the offset obeys a linear equation:

    $$\ddot\delta = -\frac{g}{l}\cos\theta^*\,\delta - b\,\dot\delta.$$

    Why try $\delta = e^{\lambda t}$? Each derivative of it only multiplies it by $\lambda$.
    So the equation becomes $\lambda^2 + b\,\lambda + \frac{g}{l}\cos\theta^* = 0$, and the quadratic formula gives

    $$\lambda_{1,2} = \tfrac12\Big(-b \pm \sqrt{b^2 - 4\,\tfrac{g}{l}\cos\theta^*}\,\Big).$$

    The $\pm$ gives the two eigenvalues.
    Without motor input, the equilibria are the bottom, $\theta^* = 0$, and the top, $\theta^* = 180^\circ$.
    Insert $\cos\theta^* = 1$ for the bottom and $\cos\theta^* = -1$ for the top, as in the two lines of the widget.
    A negative real part makes the offset shrink. A positive real part makes it grow (T4).
    The energy tells the same story. The bottom is the lowest point of the potential energy.
    A nudge there lifts the bob, so gravity pulls it back. The top is the highest point of the potential energy.
    A nudge there lowers the bob, and gravity pulls it further away.
    Source: Strogatz, sections 5.2 and 6.3.

    So the top falls. How can a standing robot stay up?
    A standing robot is an upright pendulum about its ankles. Its joint motors act like springs of stiffness $k$ in N m/rad.
    Near the top, gravity tips the bob with $m g l\,\delta$, and the spring pushes back with $k\,\delta$.
    Divide by $m l^2$: $\ddot\delta = (g/l - \kappa)\,\delta - b\,\dot\delta$ with $\kappa = k/(m l^2)$.
    The top is stable only for $k > m g l$. Damping cannot replace this stiffness.
    Below $m g l$ the product of the two eigenvalues is negative, so one of them stays positive.
    Then the springs alone let the robot fall. A balance controller, such as a walking policy, must move the set points.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, STATE, TangleLatex, mo):
    eigen_formula = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\text{bottom: }\ \lambda_{1,2} &= \tfrac12\Big(-\note{damp}{\tangle{b}}"
                r" \pm \sqrt{\tangle{b}^2 - 4g/\note{len}{\tangle{l}}}\,\Big) \\"
                r"\text{top: }\ \lambda_{1,2} &= \tfrac12\Big(-\tangle{b} \pm \sqrt{\tangle{b}^2 + 4g/\tangle{l}}\,\Big) \\"
                r"\text{start: }\ \theta(0) &= \note{dev}{\tangle{d0}}^\circ,\quad \dot\theta(0) = 0"
                r"\end{aligned}"
            ),
            parameters={
                "b": {"value": 0.5, "min_value": 0.0, "max_value": 15.0, "step": 0.1, "digits": 1, "color": MODEL,
                      "pixels_per_step": 2},
                "l": {"value": 1.0, "min_value": 0.2, "max_value": 2.0, "step": 0.05, "digits": 2, "color": MODEL},
                "d0": {"value": 60, "min_value": 1, "max_value": 179, "step": 1, "digits": 0, "color": STATE,
                       "pixels_per_step": 2},
            },
            notes={
                "damp": "damping rate in 1/s",
                "len": "rod length in m",
                "dev": "start angle of the comparison run",
            },
            theme="light",
        )
    )
    return (eigen_formula,)


@app.cell(hide_code=True)
def _(ObservablePlot, eigen_formula, mo):
    _s = notebook_settings()
    _g, _dt, _t_end = _s["g"], _s["dt"], _s["t_end"]
    _v, _v0 = eigen_formula.values, eigen_formula.committed_values
    _l, _b = _v["l"], _v["b"]
    _bottom, _top = eigenvalues(_l, _b, _g, top=False), eigenvalues(_l, _b, _g, top=True)
    _bottom0, _top0 = eigenvalues(_v0["l"], _v0["b"], _g, top=False), eigenvalues(_v0["l"], _v0["b"], _g, top=True)
    _d0 = math.radians(_v["d0"])
    _run = simulate(_d0, 0.0, _l, _b, 0.0, _g, _dt, _t_end)
    _lin = linear_response(_d0, _l, _b, _g, _run["t"])
    eigen_live = {
        "bottom": _bottom,
        "top": _top,
        "b_crit": critical_damping(_l, _g),
        "doubling": doubling_time(_l, _b, _g),
        "first": first_doubling_time(_l, _b, _g),
        "gap": math.degrees(float(np.max(np.abs(_run["theta"] - _lin)))),
        "mass": _s["example_mass"],
        "k_hold": holding_stiffness(_s["example_mass"], _l, _g),
        "kappa_hold": holding_stiffness(_s["example_mass"], _l, _g) / (_s["example_mass"] * _l * _l),
    }

    def _rows(bottom, top):
        # "first" marks one eigenvalue of each pair: only that one gets a text label, so labels never overlap.
        return [
            {"re": z.real, "im": z.imag, "where": where, "first": i == 0}
            for where, pair in (("bottom", bottom), ("top", top))
            for i, z in enumerate(pair)
        ]

    def _pair(pair):
        # Braces keep the minus sign of a number unary in KaTeX; adding 0.0 turns -0.00 into 0.00.
        re1, re2 = (round(z.real, 2) + 0.0 for z in pair)
        if pair[0].imag != 0.0:
            return rf"{{{re1:.2f}}} \pm {abs(pair[0].imag):.2f}\,i"
        return rf"{{{re1:.2f}}}\ \text{{and}}\ {{{re2:.2f}}}"

    _r = 1.15 * max(abs(z) for z in (*_bottom, *_top, *_bottom0, *_top0))
    _eigen_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            marginLeft: 46, marginRight: 12, marginTop: 16, marginBottom: 36,
            x: { domain: [-r, r], label: "real part (1/s)" },
            y: { domain: [-r, r], grid: true, label: "imaginary part (1/s)" },
            marks: [
                Plot.rect([{ x1: 0, x2: r, y1: -r, y2: r }], { x1: "x1", x2: "x2", y1: "y1", y2: "y2", fill: "#888888", fillOpacity: 0.12 }),
                Plot.ruleX([0], { stroke: "#444444" }),
                Plot.ruleY([0], { stroke: "#bbbbbb" }),
                Plot.dot(before, { x: "re", y: "im", r: 8, stroke: "#888888" }),
                Plot.dot(now.filter((d) => d.where === "bottom"), { x: "re", y: "im", r: 5, fill: "#222222" }),
                Plot.dot(now.filter((d) => d.where === "top"), { x: "re", y: "im", r: 6, fill: "#222222", symbol: "triangle" }),
                Plot.text(now.filter((d) => d.first), { x: "re", y: "im", text: "where", dy: -13, fill: "#222222", fontSize: 12 }),
                Plot.text([{ x: r, y: r, label: "unstable" }], { x: "x", y: "y", text: "label", textAnchor: "end", dx: -6, dy: 10, fill: "#444444" }),
            ],
        })
        """,
        # The rings exist only while a drag runs: outside a drag committed_values equals values.
        variables={"now": _rows(_bottom, _top), "before": _rows(_bottom0, _top0) if _v0 != _v else [], "r": _r},
        width=300,
        height=300,
    )
    _compare_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 50,
            x: { label: "time t (s)" },
            y: { grid: true, label: "angle θ (degrees)" },
            marks: [
                Plot.ruleY([0], { stroke: "#bbbbbb" }),
                Plot.line(rows, { x: "t", y: "full", stroke: "#246bce", strokeWidth: 2 }),
                Plot.line(rows, { x: "t", y: "lin", stroke: "#222222", strokeWidth: 1.5, strokeDasharray: "6,3" }),
            ],
        })
        """,
        variables={
            "rows": [{"t": float(t), "full": math.degrees(a), "lin": math.degrees(d)}
                     for t, a, d in zip(_run["t"][::10], _run["theta"][::10], _lin[::10])],
        },
        width=460,
        height=300,
    )
    mo.vstack(
        [
            eigen_formula,
            mo.hstack([_eigen_plot, _compare_plot], justify="start", align="center", gap=1),
            mo.md(
                rf"""
                Bottom: $\lambda_{{1,2}} = {_pair(_bottom)}$. Top: $\lambda_{{1,2}} = {_pair(_top)}$.
                Left: these eigenvalues, circles for the bottom and triangles for the top.
                In the gray half the real part is positive, so offsets grow there.
                While you drag, gray rings keep the eigenvalues from before the drag.
                Right: the full pendulum from $\theta(0) = {_v["d0"]:.0f}^\circ$ in blue, and its linear model in black dashes.
                """
            ),
        ],
        gap=0.6,
    )
    return (eigen_live,)


@app.cell(hide_code=True)
def _(eigen_formula, eigen_live, mo):
    _live = eigen_live
    mo.md(rf"""
    **Analogy.** Nudge a marble in a bowl, and it rolls back. Nudge a marble on top of a ball, and it rolls away, faster and faster.
    The eigenvalues measure both rates: the return and the escape.

    **Do.** Predict first, then drag to check:

    1. At which damping rate does the bottom stop swinging back and forth? Drag $b$ until the two circles meet.
    2. Can any $b$ move both triangles into the left half? Drag $b$ to its largest value.
    3. Up to which start angle does the linear model stay close? Drag the start angle from small to large.
    4. Halve $l$. Does a joint spring need more or less stiffness $k$ to hold the top? And more or less $\kappa$?

    **Observe.** At the bottom the largest real part is ${round(max(z.real for z in _live["bottom"]), 3) + 0.0:.3f}\ \text{{s}}^{{-1}}$.
    A negative value makes every offset shrink.
    Above $b = 2\sqrt{{g/l}} = {_live["b_crit"]:.2f}\ \text{{s}}^{{-1}}$, the bottom eigenvalues are real: the swinging stops.
    At the top, one eigenvalue is $\lambda_1 = {_live["top"][0].real:.3f}\ \text{{s}}^{{-1}}$, and it stays positive for every $b$.
    Its term $e^{{\lambda_1 t}}$ soon dominates the offset.
    From then on, a small offset from upright doubles every $\ln 2/\lambda_1 = {_live["doubling"]:.3f}$ s.
    An offset released at rest first doubles after ${_live["first"]:.3f}$ s.
    From ${eigen_formula.values["d0"]:.0f}^\circ$, the linear model misses the full pendulum by at most ${_live["gap"]:.2f}^\circ$.
    A joint spring holds the top only above $\kappa = g/l = {_live["kappa_hold"]:.2f}\ \text{{s}}^{{-2}}$, that is $k > m g l$.
    For a {_live["mass"]:g} kg bob on this rod, the spring needs more than {_live["k_hold"]:.2f} N m/rad.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_eigen = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_eigen])
    return (check_eigen,)


@app.cell(hide_code=True)
def _(check_eigen, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_eigen.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: the equation of motion": mo.md(r"""
            Why collect torques? Newton's law for rotation (T1) turns their sum into the angular acceleration.
            The bob is a point mass $m$ at the distance $l$ from the pivot, so its inertia is $I = m l^2$.
            Gravity $m g$ points down. Its lever arm about the pivot is $l \sin\theta$, so its torque is $-m g l \sin\theta$.
            The minus sign turns the bob back toward $\theta = 0$.
            The joint adds a friction torque $-c\,\dot\theta$ and a motor torque $\tau$.
            Newton's law for rotation, $I\,\ddot\theta = \sum \tau$, gives

            $$m l^2\,\ddot\theta = -m g l \sin\theta - c\,\dot\theta + \tau.$$

            Why divide by $m l^2$? The result shows which ratios decide the motion.
            Divide by $m l^2$, and set $b = c/(m l^2)$ and $u = \tau/(m l^2)$. The result is the equation of section 1.
            At an equilibrium $\dot\theta = 0$ and $\ddot\theta = 0$, so $\sin\theta^* = u\,l/g$.
            What happens when no rest angle exists? For $u\,l/g > 1$ no equilibrium exists, and the equation gives

            $$\ddot\theta + b\,\dot\theta = u - \frac{g}{l}\sin\theta \ \ge\ u - \frac{g}{l} > 0.$$

            So a start at rest gives $\dot\theta \ge (u - g/l)\,(1 - e^{-bt})/b$, or $(u - g/l)\,t$ for $b = 0$.
            Thus $\theta$ grows without bound: the pendulum spins. A negative $u$ gives the mirror case.
            Source: Strogatz, section 8.5.
            The test `test_equation_of_motion_matches_newton_in_x_and_y` integrates Newton's law for the bob in $x$ and $y$.
            It gets the same $\theta(t)$ as this equation.
            The tests `test_rk4_period_matches_the_elliptic_integral` and `test_rest_angle_matches_a_long_simulation`
            check RK4 runs of this equation against its period and rest-angle formulas.
            The test `test_the_pendulum_spins_without_an_equilibrium` checks the bound for the spin.
            """),
            "Derivation: the period of a wide swing": mo.md(r"""
            Why start from the energy? It gives the speed at each angle without a run.
            Without damping and motor input, $E$ stays constant. A swing with the largest angle $\theta_m$ therefore has

            $$\dot\theta^2 = \frac{2g}{l}\,(\cos\theta - \cos\theta_m).$$

            Why integrate $1/\dot\theta$? Time is angle over angular speed.
            So a quarter swing takes $T/4 = \int_0^{\theta_m} d\theta / \dot\theta$.
            Why substitute? The substitution turns the integral into a standard form.
            Substitute $\sin(\theta/2) = k \sin\varphi$ with $k = \sin(\theta_m/2)$:

            $$T = 4\sqrt{l/g}\;K(k), \qquad K(k) = \int_0^{\pi/2} \frac{d\varphi}{\sqrt{1 - k^2 \sin^2\varphi}}.$$

            For small swings $K \to \pi/2$, so $T \to T_0 = 2\pi\sqrt{l/g}$. Near $\theta_m = 180^\circ$, $K$ and $T$ grow without bound.
            The helper computes $K$ with the arithmetic-geometric mean: $K(k) = \pi / \big(2\,\mathrm{AGM}(1, \sqrt{1-k^2})\big)$.
            Sources: Landau and Lifshitz, *Mechanics*, section 11, problem 1, for $T$.
            NIST *Digital Library of Mathematical Functions*, equation 19.8.5, for the AGM formula.
            The test `test_elliptic_integral_matches_a_grid_integral_and_a_textbook_value` checks $K$ and $T$.
            """),
            "Derivation: the energy balance": mo.md(r"""
            Why differentiate $E$? The sign of $\dot E$ says whether the bob gains or loses energy.
            Differentiate $E$ along a run with the chain rule and the slope of $\cos$ (T3). Then insert the equation of motion:

            $$\begin{aligned}
            \dot E &= m l^2\,\dot\theta\,\ddot\theta + m g l \sin\theta\,\dot\theta \\
                   &= m l^2\,\dot\theta\,\Big(\ddot\theta + \frac{g}{l}\sin\theta\Big) = m l^2\,\dot\theta\,(u - b\,\dot\theta).
            \end{aligned}$$

            With $u = 0$, $\dot E = -m l^2 b\,\dot\theta^2 \le 0$. So the energy only falls, and it stays constant for $b = 0$.
            Which energy does the top need? At rest upright, $E_{\text{top}} = m g l\,(1 - \cos 180^\circ) = 2 m g l$.
            Without damping, a kick at the bottom passes the top only when $\tfrac12 m l^2 \dot\theta(0)^2 > 2 m g l$.
            So it needs $\dot\theta(0) > 2\sqrt{g/l}$. At equality the bob creeps toward the top and never reaches it.
            With damping, no closed form gives the smallest kick.
            That kick starts a motion that creeps toward the top and never quite reaches it.
            Why follow it backward? The eigenvalues fix its end near the top. Its start at the bottom is the unknown kick.
            The helper `damped_kick_to_reach_the_top` follows this motion backward, from the top down to the bottom.
            With $\varphi = 180^\circ - \theta$ and $z = \dot\theta$, the equation of motion becomes

            $$\frac{dz}{d\varphi} = \frac{g}{l}\,\frac{\sin\varphi}{z} + b.$$

            Near the top, $z = -\lambda_2\,\varphi$. Here $\lambda_2 = \tfrac12\big(-b - \sqrt{b^2 + 4g/l}\big)$ is the negative top eigenvalue.
            The derivation of the eigenvalues below shows it.
            RK4 in $\varphi$ from $0$ to $180^\circ$ then gives the kick: the value of $z$ at the bottom.
            The tests `test_energy_rate_matches_a_finite_difference`, `test_energy_loss_equals_the_damping_work`,
            `test_kick_reaches_the_top_only_above_the_threshold` and `test_damped_kick_matches_runs_in_time` check these steps.
            """),
            "Derivation: the eigenvalues": mo.md(r"""
            Why keep only the linear term? Near $\theta^*$ the slope of $\sin$ (T3) gives the closest line.
            A linear equation has solutions of the form $e^{\lambda t}$.
            Write the state as $x = (\delta, \dot\delta)$ with $\theta = \theta^* + \delta$.
            Expand $\sin\theta$ around $\theta^*$, and keep the linear term:

            $$\dot x = A\,x, \qquad A = \begin{bmatrix} 0 & 1 \\ -\frac{g}{l}\cos\theta^* & -b \end{bmatrix}.$$

            Why the eigenvalues? Each one gives a solution $e^{\lambda t}$, and its real part decides growth or decay (T4).
            The eigenvalues solve $\det(\lambda I - A) = \lambda^2 + b\,\lambda + \frac{g}{l}\cos\theta^* = 0$.
            The bottom has $\cos\theta^* = 1$, and the top has $\cos\theta^* = -1$.
            The quadratic formula then gives the two lines of the widget.
            Why look at the sum and the product? They give the signs without the square root.
            The two eigenvalues add up to the trace $-b$. Their product is $\det A = \frac{g}{l}\cos\theta^*$.
            At the top the product is negative, so one eigenvalue is positive for every $b$.
            At the bottom with $b^2 < 4g/l$, $\lambda = -b/2 \pm i\,\omega_d$ with $\omega_d = \sqrt{g/l - b^2/4}$.
            A start from $\delta(0) = \delta_0$ and $\dot\delta(0) = 0$ then gives

            $$\delta(t) = \delta_0\, e^{-bt/2}\Big(\cos\omega_d t + \frac{b}{2\omega_d}\sin\omega_d t\Big).$$

            At the top the eigenvalues are real, $\lambda_1 > 0 > \lambda_2$. The same start gives

            $$\delta(t) = \delta_0\,\frac{\lambda_1 e^{\lambda_2 t} - \lambda_2 e^{\lambda_1 t}}{\lambda_1 - \lambda_2}.$$

            Without damping this is $\delta_0 \cosh(\lambda_1 t)$, so the first doubling takes $\operatorname{acosh}(2)/\lambda_1$.
            Later doublings approach $\ln 2/\lambda_1$, because the term $e^{\lambda_2 t}$ dies out.
            Source: Strogatz, *Nonlinear Dynamics and Chaos*, sections 5.2 and 6.3.
            The tests `test_eigenvalues_match_a_finite_difference_jacobian`, `test_linear_response_matches_the_matrix_exponential`,
            `test_critical_damping_matches_numpy_eigenvalues` and `test_doubling_times_match_a_run_near_the_top` check these steps.

            Why add a spring? Damping alone never holds the top, so the motor must push back.
            Add a joint spring $u = -\kappa\,\delta$ at the top. The lower left entry of $A$ becomes $g/l - \kappa$.
            The product of the eigenvalues is then $\kappa - g/l$.
            For $\kappa < g/l$ the product is negative, so one eigenvalue is positive for every $b$.
            For $\kappa > g/l$ and $b > 0$, the sum $-b$ is negative and the product positive, so both real parts are negative.
            Multiply by $m l^2$: $\kappa > g/l$ reads $k > m g l$. The joint stiffness must exceed the gravity term.
            The test `test_joint_spring_holds_the_top_only_above_m_g_l` checks the eigenvalues, and runs 5 % above and below the bound.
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

            **Teach back.** One pendulum hangs down, and a second one balances upright. You nudge both a little.
            Explain to a friend why the first returns and the second falls. Use the words energy and eigenvalue.
            Then say how fast a small offset grows for the upright one, with $l = {_n["l"]:.0f}$ m and no damping.
            Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(rf"""
            At the bottom, an offset lifts the bob. Gravity pulls it back: the linear term is $-(g/l)\,\delta$.
            The bottom is the minimum of the potential energy.
            Without damping its eigenvalues are $\pm i\sqrt{{g/l}}$: a swing that neither grows nor shrinks.
            At the top, an offset lowers the bob. Gravity pulls it further away: the term is $+(g/l)\,\delta$.
            The top is the maximum of the potential energy.
            Its eigenvalues are $\pm\lambda$ with $\lambda = \sqrt{{g/l}} = {_n["lam"]:.2f}\ \text{{s}}^{{-1}}$.
            A nudge released at rest follows $\delta_0 \cosh({_n["lam"]:.2f}\,t)$: half of it grows, and half dies out.
            So the offset first doubles after $\operatorname{{acosh}}(2)/\lambda = {_n["first"]:.3f}$ s.
            After that the growing half dominates, and the doubling time approaches $\ln 2/\lambda = {_n["doubling"]:.3f}$ s.
            A balancing controller must react faster than this growth.
            """)}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread sections 2 and 3 and the derivation of the eigenvalues.
            Then read Strogatz, *Nonlinear Dynamics and Chaos*, section 6.7, or Tedrake, *Underactuated Robotics*, chapter 2.
            For a humanoid that stands on this rule, read the section Models of [`integrations/rp1/README.md`](../../integrations/rp1/README.md).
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
