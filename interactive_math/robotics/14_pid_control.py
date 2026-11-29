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
    if abs(x) >= 1e4:
        return f"{x:.2e}"
    return f"{round(x, digits) + 0.0:.{digits}f}"


@app.function
def expm(a):
    """Matrix exponential e^A: scaling and squaring of a Taylor series (numpy only, no scipy).

    After the scaling, the 1-norm of A / 2^s is at most 1/2, so 17 Taylor terms leave an error below 1e-20.
    """
    a = np.asarray(a, dtype=float)
    norm = float(np.abs(a).sum(axis=0).max())
    squarings = max(0, math.ceil(math.log2(norm)) + 1) if norm > 0.0 else 0
    small = a / 2.0**squarings
    term = np.eye(len(a))
    total = term.copy()
    for k in range(1, 18):
        term = term @ small / k
        total = total + term
    for _ in range(squarings):
        total = total @ total
    return total


@app.function
def step_response(kp, ki, kd, m=1.0, r=1.0, d=0.0, t_end=10.0, h=0.01):
    """Exact samples of the continuous loop m y'' = u - d, u = kp e + ki int(e) + kd e', after a step to r.

    State x = (y, y', integral of e). The mass starts at rest at y = 0. The reference stays at r,
    so e' = -y' and the D term is -kd y' (no spike at t = 0). The loop is linear and affine,
    x' = A x + c, so one step is x(t + h) = Phi x(t) + Gamma with [[Phi, Gamma], [0, 1]] = expm([[A, c], [0, 0]] h).
    Returns the times, y, y' and the three terms of u.
    """
    a = np.array([[0.0, 1.0, 0.0], [-kp / m, -kd / m, ki / m], [-1.0, 0.0, 0.0]])
    c = np.array([0.0, (kp * r - d) / m, r])
    big = np.zeros((4, 4))
    big[:3, :3], big[:3, 3] = a, c
    one_step = expm(big * h)
    phi, gamma = one_step[:3, :3], one_step[:3, 3]
    n = int(round(t_end / h))
    states = np.zeros((n + 1, 3))
    for k in range(n):
        states[k + 1] = phi @ states[k] + gamma
    y, v, z = states.T
    return {"t": np.arange(n + 1) * h, "y": y, "v": v, "p_term": kp * (r - y), "i_term": ki * z, "d_term": -kd * v}


@app.function
def rk4_loop(kp, ki, kd, m, r, d, t_end, h):
    """The same loop, integrated by brute force with classic Runge-Kutta steps. The tests use it as a second method.

    The right-hand side comes straight from the physics, not from the matrix of step_response.
    Returns the times and the states (y, y', integral of e) as rows.
    """

    def slope(x):
        y, v, z = x
        u = kp * (r - y) + ki * z + kd * (-v)
        return np.array([v, (u - d) / m, r - y])

    n = int(round(t_end / h))
    states = np.zeros((n + 1, 3))
    for k in range(n):
        x = states[k]
        k1 = slope(x)
        k2 = slope(x + 0.5 * h * k1)
        k3 = slope(x + 0.5 * h * k2)
        k4 = slope(x + h * k3)
        states[k + 1] = x + h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return np.arange(n + 1) * h, states


@app.function
def first_peak(t, y, v):
    """Time and height of the first maximum of y, where the speed v turns from + to -. None if y only rises."""
    turns = np.nonzero((v[:-1] > 0.0) & (v[1:] <= 0.0))[0]
    if len(turns) == 0:
        return None
    k = int(turns[0])
    k = k + 1 if y[k + 1] > y[k] else k
    return float(t[k]), float(y[k])


@app.function
def pd_numbers(kp, kd, m=1.0):
    """The PD loop m e'' + kd e' + kp e = 0 as a damped spring.

    natural frequency wn = sqrt(kp/m), damping ratio zeta = kd / (2 sqrt(kp m)),
    overshoot exp(-pi zeta / sqrt(1 - zeta^2)) and peak time pi / (wn sqrt(1 - zeta^2)) for zeta < 1,
    fade rate of the peaks zeta wn = kd / (2m), and the kd that gives zeta = 1.
    """
    wn = math.sqrt(kp / m)
    zeta = kd / (2.0 * math.sqrt(kp * m))
    if zeta < 1.0:
        root = math.sqrt(1.0 - zeta * zeta)
        overshoot, peak_time = math.exp(-math.pi * zeta / root), math.pi / (wn * root)
    else:
        overshoot, peak_time = 0.0, math.inf
    return {"wn": wn, "zeta": zeta, "overshoot": overshoot, "peak_time": peak_time,
            "decay": kd / (2.0 * m), "kd_critical": 2.0 * math.sqrt(kp * m)}


@app.function
def peak_height(r, overshoot):
    """Highest position of the step response, r (1 + overshoot). Without overshoot the mass creeps up to r."""
    return r * (1.0 + overshoot)


@app.function
def pd_offset(kp, d):
    """Offset of PD under a constant load d: at rest only the P term holds the load, kp e = d."""
    return d / kp


@app.function
def pid_ki_limit(kp, kd, m=1.0):
    """Routh-Hurwitz bound of PID on a mass: m s^3 + kd s^2 + kp s + ki is stable only for ki < kp kd / m."""
    return kp * kd / m


@app.function
def pid_is_stable(kp, ki, kd, m=1.0):
    """Stability by the Routh-Hurwitz test. With ki = 0 the loop is PD: stable for kp > 0 and kd > 0."""
    if ki == 0.0:
        return kp > 0.0 and kd > 0.0
    return kp > 0.0 and kd > 0.0 and ki > 0.0 and ki < pid_ki_limit(kp, kd, m)


@app.function
def pid_poles(kp, ki, kd, m=1.0):
    """Roots of the characteristic polynomial m s^3 + kd s^2 + kp s + ki (m s^2 + kd s + kp for PD)."""
    return np.roots([m, kd, kp, ki]) if ki != 0.0 else np.roots([m, kd, kp])


@app.function
def sampled_pid(kp, ki, kd, dt, m=1.0, r=1.0, d=0.0, sigma=0.0, t_end=3.0, seed=0):
    """The loop on a computer, with the sampling rule of fundamentals/closed_loop/pid.py.

    Each step reads y + noise, adds e dt to the sum, takes the difference quotient (0 at the first step)
    and holds u for dt. The mass moves exactly under the held force: y += v dt + a dt^2 / 2, v += a dt.
    """
    noise = np.random.default_rng(seed).normal(0.0, 1.0, int(round(t_end / dt))) * sigma
    y = v = integral = 0.0
    last = None
    ys, us, ds = [], [], []
    for n_k in noise:
        e = r - (y + n_k)
        integral += e * dt
        d_term = 0.0 if last is None else kd * (e - last) / dt
        last = e
        u = kp * e + ki * integral + d_term
        ys.append(y)
        us.append(u)
        ds.append(d_term)
        a = (u - d) / m
        y, v = y + v * dt + 0.5 * a * dt * dt, v + a * dt
    return {"t": np.arange(len(noise)) * dt, "y": np.array(ys), "u": np.array(us), "d_term": np.array(ds)}


@app.function
def d_term_noise(kd, sigma, dt):
    """Standard deviation of the D term from sensor noise: kd (n_k - n_(k-1)) / dt has sqrt(2) kd sigma / dt."""
    return math.sqrt(2.0) * kd * sigma / dt


@app.function
def p_term_noise(kp, sigma):
    """Standard deviation of the P term from sensor noise: kp n_k has kp sigma."""
    return kp * sigma


@app.function
def d_to_p_noise_ratio(kp, kd, dt):
    """How many times more noise the D term carries than the P term: sqrt(2) kd / (kp dt). Sigma cancels."""
    return math.sqrt(2.0) * kd / (kp * dt)


@app.function
def d_noise_monte_carlo(kd, sigma, dt, n=20_000, seed=0):
    """Monte Carlo value of the D-term noise: n + 1 seeded sensor readings, then the difference quotients."""
    noise = np.random.default_rng(seed).normal(0.0, 1.0, n + 1) * sigma
    return float(np.std(kd * np.diff(noise) / dt))


@app.function
def lesson_loop():
    """Gains, load and mass of the lesson test test_integral_term_removes_the_steady_state_error."""
    return {"kp": 4.0, "ki": 2.0, "kd": 3.0, "d": 2.0, "m": 1.0, "r": 1.0}


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("What does each of the three PID terms look at?",
         "P: the error now. I: the sum of the past errors. D: the speed of the error."),
        ("PD control moves a mass m. What are the natural frequency and the damping ratio?",
         "omega_n = sqrt(Kp / m) and zeta = Kd / (2 sqrt(Kp m)). At zeta = 1 the swing stops. A larger Kd only slows the mass."),
        ("What is the overshoot of an underdamped step response, and what sets how fast the peaks fade?",
         "Overshoot = exp(-pi zeta / sqrt(1 - zeta^2)). The peaks fade as exp(-Kd t / (2m)), so only Kd / m sets the fade."),
        ("A constant load d acts on a mass under PD control. Where does the mass stop, and what does the I term change?",
         "PD stops d / Kp short. With I, the integral grows until Ki times the integral equals d. Then the error is zero."),
        ("When is PID on a mass m stable?",
         "When all gains are positive and Ki < Kp Kd / m. This is the Routh-Hurwitz test on m s^3 + Kd s^2 + Kp s + Ki."),
        ("Why does a faster control loop make the D term noisier?",
         "The D term divides the difference of two errors by dt. Two noisy readings differ by sqrt(2) sigma, "
         "so sigma_D = sqrt(2) Kd sigma / dt grows when dt shrinks."),
    ]


@app.function
def test_expm_matches_the_rotation_closed_form():
    w, t = 2.3, 0.7
    got = expm(np.array([[0.0, 1.0], [-w * w, 0.0]]) * t)
    want = np.array([[math.cos(w * t), math.sin(w * t) / w], [-w * math.sin(w * t), math.cos(w * t)]])
    assert np.abs(got - want).max() < 1e-12
    # A stiff triangular matrix needs many squarings. Closed form of [[a, b], [0, c]]: off-diagonal b (e^a - e^c)/(a - c).
    a, b, c = -50.0, 3.0, -0.5
    got = expm(np.array([[a, b], [0.0, c]]))
    want = np.array([[math.exp(a), b * (math.exp(a) - math.exp(c)) / (a - c)], [0.0, math.exp(c)]])
    assert np.abs(got - want).max() < 1e-12


@app.function
def test_exact_steps_match_a_fine_rk4():
    for kp, ki, kd, m, r, d in [(4.0, 0.0, 1.0, 1.0, 1.0, 0.0), (4.0, 2.0, 3.0, 1.0, 1.0, 2.0), (20.0, 5.0, 2.0, 0.5, 1.5, 1.0)]:
        exact = step_response(kp, ki, kd, m=m, r=r, d=d, t_end=8.0, h=0.01)
        _, states = rk4_loop(kp, ki, kd, m, r, d, t_end=8.0, h=0.001)
        assert np.abs(exact["y"] - states[::10, 0]).max() < 1e-8


@app.function
def test_overshoot_and_peak_time_match_a_fine_simulation():
    # Brute-force RK4 with h = 1e-3: the first peak on the grid lies within h/2 of the true peak.
    for kp, kd, m in [(4.0, 1.0, 1.0), (4.0, 0.0, 1.0), (10.0, 2.0, 2.0), (0.5, 0.2, 5.0)]:
        shape = pd_numbers(kp, kd, m)
        t, states = rk4_loop(kp, 0.0, kd, m, 1.0, 0.0, t_end=1.2 * shape["peak_time"], h=0.001)
        peak_time, peak = first_peak(t, states[:, 0], states[:, 1])
        assert abs((peak - 1.0) - shape["overshoot"]) < 1e-5
        assert abs(peak_time - shape["peak_time"]) < 1e-3
    # The loop is linear: a step to r = 1.7 keeps the overshoot in percent, so the peak scales with r.
    shape = pd_numbers(4.0, 1.0, 1.0)
    t, states = rk4_loop(4.0, 0.0, 1.0, 1.0, 1.7, 0.0, t_end=1.2 * shape["peak_time"], h=0.001)
    assert abs(first_peak(t, states[:, 0], states[:, 1])[1] - peak_height(1.7, shape["overshoot"])) < 2e-5


@app.function
def test_peaks_lie_on_the_envelope():
    kp, kd, m, r, h = 4.0, 1.0, 1.0, 1.0, 0.001
    run = step_response(kp, 0.0, kd, m=m, r=r, t_end=8.0, h=h)
    y, v = run["y"], run["v"]
    turns = np.nonzero(np.sign(v[1:-1]) != np.sign(v[2:]))[0] + 1     # extrema after the start at rest
    assert len(turns) >= 4
    decay = pd_numbers(kp, kd, m)["decay"]
    for k in turns[:4]:
        k = k + 1 if abs(y[k + 1] - r) > abs(y[k] - r) else k
        # A parabola through three samples finds the extremum between the grid points.
        left, mid, right = y[k - 1], y[k], y[k + 1]
        curve = left - 2.0 * mid + right
        shift = 0.5 * (left - right) / curve
        height = mid - 0.25 * (left - right) * shift
        assert abs(abs(height - r) - r * math.exp(-decay * (run["t"][k] + shift * h))) < 1e-6


@app.function
def test_critical_damping_ends_the_overshoot():
    kp, m = 4.0, 1.5
    kd = pd_numbers(kp, 0.0, m)["kd_critical"]
    assert abs(pd_numbers(kp, kd, m)["zeta"] - 1.0) < 1e-12
    runs = [step_response(kp, 0.0, factor * kd, m=m, r=1.0, t_end=40.0, h=0.01) for factor in (1.0, 2.0, 4.0)]
    assert runs[0]["y"].max() <= 1.0 + 1e-9                     # zeta = 1: no overshoot
    rise = [float(run["t"][np.argmax(run["y"] >= 0.9)]) for run in runs]
    assert rise[0] < rise[1] < rise[2]                          # a larger Kd only slows the mass


@app.function
def test_pd_offset_equals_load_over_kp():
    for kp, kd, m, d in [(4.0, 3.0, 1.0, 2.0), (10.0, 1.0, 0.5, 3.0), (1.5, 2.0, 2.0, 0.7)]:
        run = step_response(kp, 0.0, kd, m=m, r=1.0, d=d, t_end=80.0, h=0.01)
        assert abs((1.0 - run["y"][-1]) - pd_offset(kp, d)) < 1e-6
    # The sampled loop of pid.py stops at the same place, as the lesson test checks.
    loop = sampled_pid(4.0, 0.0, 3.0, 0.01, d=2.0, t_end=30.0)
    assert abs((1.0 - loop["y"][-1]) - pd_offset(4.0, 2.0)) < 1e-3


@app.function
def test_integral_term_holds_the_load():
    for kp, ki, kd, m, d in [(4.0, 2.0, 3.0, 1.0, 2.0), (10.0, 5.0, 2.0, 0.5, 3.0)]:
        assert pid_is_stable(kp, ki, kd, m)
        run = step_response(kp, ki, kd, m=m, r=1.0, d=d, t_end=80.0, h=0.01)
        assert abs(1.0 - run["y"][-1]) < 1e-6
        assert abs(run["i_term"][-1] - d) < 1e-6
    loop = sampled_pid(4.0, 2.0, 3.0, 0.01, d=2.0, t_end=40.0)
    assert abs(1.0 - loop["y"][-1]) < 1e-3


@app.function
def test_routh_hurwitz_rule_matches_the_poles():
    checked = 0
    for kp in (0.5, 2.0, 8.0):
        for kd in (0.2, 1.0, 4.0):
            for m in (0.5, 1.0, 3.0):
                limit = pid_ki_limit(kp, kd, m)
                for ki in (0.1 * limit, 0.9 * limit, 1.1 * limit, 3.0 * limit):
                    assert pid_is_stable(kp, ki, kd, m) == (pid_poles(kp, ki, kd, m).real.max() < 0.0)
                    checked += 1
    assert checked == 108


@app.function
def test_derivative_noise_matches_monte_carlo():
    # 200,000 readings give the standard deviation to about 0.2 %. Neighbouring differences correlate
    # with -1/2, which widens the plain 1/sqrt(2n) error by sqrt(1.5). A 2 % tolerance is about
    # 10 standard errors, so a correct formula fails with a probability far below 1e-12.
    for kp, kd, sigma, dt in [(4.0, 3.0, 0.01, 0.01), (1.0, 1.0, 0.05, 0.002)]:
        measured = d_noise_monte_carlo(kd, sigma, dt, n=200_000, seed=4)
        assert abs(measured / d_term_noise(kd, sigma, dt) - 1.0) < 0.02
        readings = np.random.default_rng(5).normal(0.0, sigma, 200_000)
        p_measured = float(np.std(kp * readings))
        assert abs(p_measured / p_term_noise(kp, sigma) - 1.0) < 0.02
        assert abs(measured / p_measured / d_to_p_noise_ratio(kp, kd, dt) - 1.0) < 0.04


@app.function
def test_sampled_loop_approaches_the_continuous_loop():
    errors = []
    for dt in (0.01, 0.001):
        sampled = sampled_pid(4.0, 2.0, 3.0, dt, d=2.0, t_end=6.0)
        exact = step_response(4.0, 2.0, 3.0, m=1.0, r=1.0, d=2.0, t_end=6.0, h=dt)
        errors.append(np.abs(sampled["y"] - exact["y"][: len(sampled["y"])]).max())
    assert errors[1] < 2e-3                      # a fast loop follows the continuous law closely
    assert 5.0 < errors[0] / errors[1] < 20.0    # first order: ten times smaller dt, ten times smaller error


@app.cell(hide_code=True)
def _():
    import marimo as mo
    from wigglystuff import ObservablePlot, TangleLatex

    # Role palette of interactive_math/curriculum.json: one color for each role, in every notebook.
    UNCERTAINTY = {"light": "#b45b1b", "dark": "#ffad66"}
    DATA = {"light": "#147a68", "dark": "#5ed5bd"}
    WEIGHT = {"light": "#a23b78", "dark": "#f08bc2"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    return DATA, MODEL, ObservablePlot, TangleLatex, UNCERTAINTY, WEIGHT, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # PID control: the three terms and the step response

    A robot joint must move to a new angle and stay there. A motor pushes, a load pulls, and you have no exact model.
    A PID controller computes the motor input from the error alone. This notebook lets you move each gain of that rule.

    | Where this idea lives in the repository | File |
    |---|---|
    | PID lesson: PoRA section 3.1.1 and Example 3.1.1 | [`fundamentals/closed_loop/README.md`](../../fundamentals/closed_loop/README.md) |
    | The sampled PID class of the lesson | [`fundamentals/closed_loop/pid.py`](../../fundamentals/closed_loop/pid.py) |
    | PD, PID and LQR on the SO-101 arm | [`fundamentals/closed_loop/so101.py`](../../fundamentals/closed_loop/so101.py) |
    | Tests of the PID claims of the lesson | [`fundamentals/closed_loop/tests/test_closed_loop.py`](../../fundamentals/closed_loop/tests/test_closed_loop.py) |
    | Exercise: write `pid_control` yourself | [`robot_control_mdps/exercises/ex2.py`](../../robot_control_mdps/exercises/ex2.py) |

    Notation: $y$ is the position, $r$ the reference and $e = r - y$ the error. $u$ is the motor force.
    PoRA writes the gains as $k_p, k_i, k_d$. Units: $K_p$ in N/m, $K_d$ in N s/m, $K_i$ in N/(m s).

    | Source | Formulas in this notebook |
    |---|---|
    | PoRA chapter 3: equation (3.3) and Example 3.1.1 | the PID law, PD control of a mass |
    | Franklin, Powell and Emami-Naeini, *Feedback Control of Dynamic Systems*, sections 3.4 and 3.6 | overshoot and peak time, the Routh test |
    | Åström and Murray, *Feedback Systems*, the PID chapter | integral action, sensor noise and the filtered D term |
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. P and D: a spring and a damper

    Take a mass $m$ that the motor pushes with the force $u$: $m\ddot y = u$ (PoRA Example 3.1.1).
    The mass starts at rest at $y = 0$, and the reference jumps to $r$ at $t = 0$.
    The P term $K_p e$ pulls the mass toward $r$, like a spring with the stiffness $K_p$.
    The reference stays at $r$ after the jump, so $\dot e = -\dot y$.
    The D term $K_d \dot e$ thus pushes against the speed, like a damper.
    Together they give $m\ddot e + K_d \dot e + K_p e = 0$: a mass on a spring with a damper.
    Its natural frequency is $\omega_n = \sqrt{K_p/m}$, and its damping ratio is $\zeta = K_d / (2\sqrt{K_p m})$.

    Drag the colored numbers sideways. Click a number to type a value.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, TangleLatex, WEIGHT, mo):
    pd_loop = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"u &= \note{spring}{\tangle{kp}} \cdot e + \note{damper}{\tangle{kd}} \cdot \dot e \\"
                r"\note{mass}{\tangle{m}} \cdot \ddot y &= u, \qquad r = \note{target}{\tangle{r}}"
                r"\end{aligned}"
            ),
            parameters={
                "kp": {"value": 4.0, "min_value": 0.5, "max_value": 25, "step": 0.1, "digits": 1, "color": WEIGHT},
                "kd": {"value": 1.0, "min_value": 0.0, "max_value": 20, "step": 0.1, "digits": 1, "color": WEIGHT},
                "m": {"value": 1.0, "min_value": 0.2, "max_value": 5, "step": 0.1, "digits": 1, "color": MODEL},
                "r": {"value": 1.0, "min_value": 0.2, "max_value": 2, "step": 0.1, "digits": 1, "color": DATA},
            },
            notes={
                "spring": "spring: force per meter of error",
                "damper": "damper: force per unit of error speed",
                "mass": "mass that the motor moves",
                "target": "reference: where the mass should go",
            },
            theme="light",
        )
    )
    return (pd_loop,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, pd_loop):
    _v, _v0 = pd_loop.values, pd_loop.committed_values
    pd_shape = pd_numbers(_v["kp"], _v["kd"], _v["m"])
    # A long run finds the first peak of slow loops too. The plot shows the first 10 s.
    _run = step_response(_v["kp"], 0.0, _v["kd"], m=_v["m"], r=_v["r"], t_end=60.0, h=0.01)
    _peak = first_peak(_run["t"], _run["y"], _run["v"])
    pd_sim = {
        "overshoot": 0.0 if _peak is None else max(0.0, (_peak[1] - _v["r"]) / _v["r"]),
        "peak_time": math.inf if _peak is None else _peak[0],
        "height": math.nan if _peak is None else _peak[1],
        "height_formula": peak_height(_v["r"], pd_shape["overshoot"]),
    }
    _swings = pd_shape["overshoot"] >= 1e-3   # below 0.1 % overshoot the peak time means little
    _before = step_response(_v0["kp"], 0.0, _v0["kd"], m=_v0["m"], r=_v0["r"], t_end=10.0, h=0.02)
    _shown = slice(0, 1001, 2)
    _envelope = []
    if pd_shape["zeta"] < 1.0:
        _envelope = [{"t": float(_t), "hi": _v["r"] * (1.0 + math.exp(-pd_shape["decay"] * _t)),
                      "lo": _v["r"] * (1.0 - math.exp(-pd_shape["decay"] * _t))} for _t in np.linspace(0.0, 10.0, 101)]
    _predicted, _measured = [], []
    if _swings and pd_shape["peak_time"] <= 10.0:
        _predicted = [{"t": pd_shape["peak_time"], "y": _v["r"] * (1.0 + pd_shape["overshoot"])}]
    if _swings and _peak is not None and _peak[0] <= 10.0:
        _measured = [{"t": _peak[0], "y": _peak[1]}]
    _plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 48, marginRight: 16, marginTop: 24, marginBottom: 40,
            x: { domain: [0, 10], label: "time t (s)" },
            y: { grid: true, label: "position y (m)" },
            marks: [
                Plot.ruleY([0], { stroke: "#cccccc" }),
                Plot.ruleY([target], { stroke: "#147a68", strokeWidth: 2 }),
                Plot.line(envelope, { x: "t", y: "hi", stroke: "#a23b78", strokeWidth: 1.5, strokeDasharray: "2,3" }),
                Plot.line(envelope, { x: "t", y: "lo", stroke: "#a23b78", strokeWidth: 1.5, strokeDasharray: "2,3" }),
                Plot.line(before, { x: "t", y: "y", stroke: "#888888", strokeWidth: 1.5, strokeDasharray: "4,4" }),
                Plot.line(rows, { x: "t", y: "y", stroke: "#246bce", strokeWidth: 2.5 }),
                Plot.dot(predicted, { x: "t", y: "y", stroke: "#a23b78", strokeWidth: 2, r: 7 }),
                Plot.dot(measured, { x: "t", y: "y", fill: "#246bce", r: 3.5 }),
            ],
        })
        """,
        variables={
            "rows": [{"t": float(_t), "y": float(_y)} for _t, _y in zip(_run["t"][_shown], _run["y"][_shown])],
            "before": [{"t": float(_t), "y": float(_y)} for _t, _y in zip(_before["t"], _before["y"])],
            "envelope": _envelope,
            "predicted": _predicted,
            "measured": _measured,
            "target": _v["r"],
        },
        width=540,
        height=320,
    )
    _tp = num(pd_shape["peak_time"], 2) + " s" if _swings else "no peak"
    _tp_sim = num(pd_sim["peak_time"], 2) + " s" if _swings and _peak is not None else "no peak"
    _top = num(pd_sim["height_formula"], 3) + " m" if _swings else "no peak"
    _top_sim = num(pd_sim["height"], 3) + " m" if _swings and _peak is not None else "no peak"
    _numbers = mo.vstack(
        [
            mo.md(
                rf"""
                | Step response | Formula | Value |
                |---|---|---|
                | natural frequency | $\omega_n = \sqrt{{K_p/m}}$ | {num(pd_shape["wn"], 2)} rad/s |
                | damping ratio | $\zeta = K_d/(2\sqrt{{K_p m}})$ | {num(pd_shape["zeta"], 3)} |
                | fade rate of the peaks | $\zeta\omega_n = K_d/(2m)$ | {num(pd_shape["decay"], 3)} 1/s |
                | overshoot | $\exp\big(-\pi\zeta/\sqrt{{1-\zeta^2}}\big)$ | {num(100 * pd_shape["overshoot"], 1)} % |
                | overshoot, simulation | first peak | {num(100 * pd_sim["overshoot"], 1)} % |
                | first peak height | $r\,(1 + \text{{overshoot}})$ | {_top} |
                | first peak height, simulation | first peak | {_top_sim} |
                | peak time | $\pi/(\omega_n\sqrt{{1-\zeta^2}})$ | {_tp} |
                | peak time, simulation | first peak | {_tp_sim} |
                """
            ),
            mo.md(
                r"Blue: the position $y$. Teal: the reference $r$. Magenta dotted lines: the peak envelope $r\,(1 \pm e^{-K_d t/(2m)})$. "
                "Magenta ring: the peak of the formula. Gray dashed: the response before your last drag."
            ),
        ],
        gap=0.8,
    )
    mo.vstack([pd_loop, mo.hstack([_plot, _numbers], justify="start", align="center", gap=1.5)], gap=0.6)
    return pd_shape, pd_sim


@app.cell(hide_code=True)
def _(mo, pd_shape, pd_sim):
    mo.md(rf"""
    **Analogy.** A car body rests on springs and shock absorbers. Worn shock absorbers let the car bounce many times after a bump.
    Here $K_p$ is the spring and $K_d$ is the shock absorber.

    **Do.** Predict first, then drag to check:

    1. Set $K_d$ to 0. Does the swing ever stop?
    2. Double $K_p$. Does the overshoot grow or shrink? Does the envelope change?
    3. Double $m$. Which gains bring the old curve back?

    **Observe.** Now $\zeta = {num(pd_shape["zeta"], 3)}$. The formula predicts {num(100 * pd_shape["overshoot"], 1)} % overshoot.
    The simulation shows {num(100 * pd_sim["overshoot"], 1)} %.
    While $\zeta < 1$, the peaks fade at the rate $K_d/(2m) = {num(pd_shape["decay"], 3)}$ per second, for any $K_p$.
    The value $\zeta = 1$ needs $K_d = 2\sqrt{{K_p m}} = {num(pd_shape["kd_critical"], 2)}$.
    There the swing stops, and a larger $K_d$ only slows the mass.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. The I term: a memory that cancels a constant load

    Now a constant load $d$ pulls the mass back, for example gravity on an arm.
    The mass obeys $m\ddot y = u - d$. This section uses $m = 1$ and $r = 1$.
    At rest $\dot e = 0$, so PD must hold the load with the P term alone: $K_p e = d$.
    PD therefore stops short of $r$ by the offset $e_\infty = d/K_p$.
    The I term adds $K_i \int e\,dt$: $K_i$ times the area under the error curve.
    This area changes while any error remains.
    So the mass can rest only where $e = 0$, and there the I term holds the whole load.
    The price is a third state, and the characteristic polynomial becomes $m s^3 + K_d s^2 + K_p s + K_i$.
    With positive gains, the Routh-Hurwitz test gives the stability rule $K_i < K_p K_d / m$.
    """)
    return


@app.cell(hide_code=True)
def _(TangleLatex, UNCERTAINTY, WEIGHT, mo):
    pid_loop = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"u &= \note{p}{\tangle{kp}} \cdot e + \note{i}{\tangle{ki}} \cdot \int e\,dt + \note{dd}{\tangle{kd}} \cdot \dot e \\"
                r"m\,\ddot y &= u - \note{load}{\tangle{d}}, \qquad m = r = 1"
                r"\end{aligned}"
            ),
            parameters={
                "kp": {"value": 4.0, "min_value": 1, "max_value": 20, "step": 0.1, "digits": 1, "color": WEIGHT},
                "ki": {"value": 2.0, "min_value": 0, "max_value": 30, "step": 0.1, "digits": 1, "color": WEIGHT},
                "kd": {"value": 3.0, "min_value": 0, "max_value": 10, "step": 0.1, "digits": 1, "color": WEIGHT},
                "d": {"value": 2.0, "min_value": 0, "max_value": 5, "step": 0.1, "digits": 1, "color": UNCERTAINTY},
            },
            notes={
                "p": "P: reacts to the error now",
                "i": "I: reacts to the summed past error",
                "dd": "D: reacts to the error speed",
                "load": "constant load that pulls the mass back",
            },
            theme="light",
        )
    )
    return (pid_loop,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, pid_loop):
    _v, _v0 = pid_loop.values, pid_loop.committed_values
    _t_end = 15.0
    _pid = step_response(_v["kp"], _v["ki"], _v["kd"], m=1.0, r=1.0, d=_v["d"], t_end=_t_end, h=0.01)
    _pd = step_response(_v["kp"], 0.0, _v["kd"], m=1.0, r=1.0, d=_v["d"], t_end=_t_end, h=0.01)
    _before = step_response(_v0["kp"], _v0["ki"], _v0["kd"], m=1.0, r=1.0, d=_v0["d"], t_end=_t_end, h=0.05)
    _re = float(pid_poles(_v["kp"], _v["ki"], _v["kd"], 1.0).real.max())
    pid_result = {
        "t_end": _t_end,
        "offset": pd_offset(_v["kp"], _v["d"]),
        "pd_err": float(1.0 - _pd["y"][-1]),
        "pd_settles": pid_is_stable(_v["kp"], 0.0, _v["kd"], 1.0),
        "pid_err": float(1.0 - _pid["y"][-1]),
        "i_end": float(_pid["i_term"][-1]),
        "bound": pid_ki_limit(_v["kp"], _v["kd"], 1.0),
        "routh": pid_is_stable(_v["kp"], _v["ki"], _v["kd"], 1.0),
        "re_max": _re,
        "verdict": "stable" if _re < -1e-9 else ("unstable" if _re > 1e-9 else "on the edge of stability"),
    }
    _shown = slice(0, None, 3)

    def _rows(run, key, curve):
        _vals = np.clip(run[key][_shown], -50.0, 50.0)   # an unstable loop leaves the frame; the clip keeps the SVG small
        return [{"t": float(_t), "y": float(_y), "curve": curve} for _t, _y in zip(run["t"][_shown], _vals)]

    _position = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 48, marginRight: 16, marginTop: 24, marginBottom: 40,
            x: { domain: [0, tEnd], label: "time t (s)" },
            y: { domain: [-1, 2.5], grid: true, label: "position y (m)" },
            color: { legend: true, domain: ["PID", "PD, Ki = 0"], range: ["#246bce", "#444444"] },
            marks: [
                Plot.ruleY([1], { stroke: "#147a68", strokeWidth: 2 }),
                Plot.line(before, { x: "t", y: "y", stroke: "#888888", strokeWidth: 1.5, strokeDasharray: "4,4", clip: true }),
                Plot.line(rows, { x: "t", y: "y", stroke: "curve", strokeWidth: 2.2, clip: true }),
            ],
        })
        """,
        variables={
            "rows": _rows(_pd, "y", "PD, Ki = 0") + _rows(_pid, "y", "PID"),
            "before": [{"t": float(_t), "y": float(_y)} for _t, _y in zip(_before["t"], np.clip(_before["y"], -50.0, 50.0))],
            "tEnd": _t_end,
        },
        width=480,
        height=300,
    )
    _force = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 48, marginRight: 16, marginTop: 24, marginBottom: 40,
            x: { domain: [0, tEnd], label: "time t (s)" },
            y: { domain: [-0.5, top], grid: true, label: "force (N)" },
            color: { legend: true, domain: ["I term", "load d"], range: ["#a23b78", "#b45b1b"] },
            marks: [
                Plot.ruleY([0], { stroke: "#cccccc" }),
                Plot.line(load, { x: "t", y: "y", stroke: "curve", strokeWidth: 2, strokeDasharray: "6,4" }),
                Plot.line(rows, { x: "t", y: "y", stroke: "curve", strokeWidth: 2.2, clip: true }),
            ],
        })
        """,
        variables={
            "rows": _rows(_pid, "i_term", "I term"),
            "load": [{"t": 0.0, "y": _v["d"], "curve": "load d"}, {"t": _t_end, "y": _v["d"], "curve": "load d"}],
            "top": max(2.5, 1.6 * _v["d"]),
            "tEnd": _t_end,
        },
        width=420,
        height=300,
    )
    _table = mo.md(
        rf"""
        | Quantity | Formula | Value |
        |---|---|---|
        | PD offset | $e_\infty = d/K_p$ | {num(pid_result["offset"], 3)} m |
        | PD error at $t = {_t_end:.0f}$ s, simulation | $r - y$ | {num(pid_result["pd_err"], 3)} m |
        | PID error at $t = {_t_end:.0f}$ s, simulation | $r - y$ | {num(pid_result["pid_err"], 4)} m |
        | I term at $t = {_t_end:.0f}$ s | $K_i \int e\,dt$, at rest equal to $d$ | {num(pid_result["i_end"], 3)} N |
        | stability bound | $K_p K_d / m$ | {num(pid_result["bound"], 2)} |
        | largest real part of the poles | roots of $m s^3 + K_d s^2 + K_p s + K_i$ | {num(_re, 3)} 1/s |
        """
    )
    _caption = mo.md(
        "Left: the position under PID (blue) and under PD with the same $K_p$ and $K_d$ (dark gray). "
        "Teal: the reference. Gray dashed: PID before your last drag. "
        "Right: the I term (magenta) climbs until it equals the load $d$ (orange dashed)."
    )
    mo.vstack([pid_loop, mo.hstack([_position, _force], justify="start", align="end", gap=1), _caption, _table], gap=0.6)
    return (pid_result,)


@app.cell(hide_code=True)
def _(mo, pid_loop, pid_result):
    _v = pid_loop.values
    if pid_result["pd_settles"]:
        _pd = (f"PD stops {num(pid_result['offset'], 3)} m short, as $d/K_p$ predicts. "
               f"At $t = {pid_result['t_end']:.0f}$ s the simulation shows {num(pid_result['pd_err'], 3)} m.")
    else:
        _pd = "PD never settles here, because $K_d = 0$ leaves no damping."
    if pid_result["verdict"] == "stable":
        _pid = (f"PID ends {num(pid_result['pid_err'], 4)} m from $r$. "
                f"Its I term holds {num(pid_result['i_end'], 3)} N against the load $d = {num(_v['d'], 1)}$ N.")
    elif pid_result["verdict"] == "unstable":
        _pid = f"The PID error grows to {num(pid_result['pid_err'], 2)} m by $t = {pid_result['t_end']:.0f}$ s."
    else:
        _pid = "PID swings forever, because two poles lie on the imaginary axis."
    _gap = _v["ki"] - pid_result["bound"]
    _rule = "lies below" if _gap < -1e-9 else ("lies above" if _gap > 1e-9 else "equals")
    mo.md(rf"""
    **Analogy.** Cruise control climbs a hill. With P alone, the car must lose some speed to get the extra push.
    The I term keeps adding throttle while any speed is missing.

    **Do.** Predict first, then drag to check:

    1. Set $K_i$ to 0. Where does the mass stop?
    2. Double the load $d$. What is the PID error at the end?
    3. Raise $K_i$ above $K_p K_d / m$. Does the swing grow or fade?

    **Observe.** {_pd}
    {_pid}
    Now $K_i = {num(_v["ki"], 1)}$ {_rule} the bound $K_p K_d / m = {num(pid_result["bound"], 2)}$.
    The largest real part of the poles is ${num(pid_result["re_max"], 3)}$, so the loop is {pid_result["verdict"]}.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    _loop = lesson_loop()
    mo.md(rf"""
    ## 3. On a computer: the D term amplifies sensor noise

    A computer runs the law once every $\Delta t$ seconds, as `pid.py` does.
    It replaces the integral with a sum and $\dot e$ with a difference of two errors.
    The sensor adds noise $n_k$ with the standard deviation $\sigma$ to each position reading.
    The difference of two independent readings has the standard deviation $\sqrt{{2}}\,\sigma$.
    So the D term carries noise with $\sigma_D = \sqrt{{2}}\,K_d\,\sigma/\Delta t$, but the P term only $K_p\,\sigma$.
    A faster loop makes the D noise larger, not smaller.

    The loop starts with the values of the lesson test `test_integral_term_removes_the_steady_state_error`.
    These are $K_p = {_loop["kp"]:.0f}$, $K_i = {_loop["ki"]:.0f}$, $K_d = {_loop["kd"]:.0f}$, the load $d = {_loop["d"]:.0f}$ and $m = {_loop["m"]:.0f}$.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, UNCERTAINTY, WEIGHT, mo):
    noise_loop = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"D_k &= \note{gain}{\tangle{kd}} \cdot \big(e_k - e_{k-1}\big) \,/\, \note{period}{\tangle{dt}} \\"
                r"e_k &= r - (y_k + n_k), \quad n_k \sim \mathcal{N}(0,\ \note{noise}{\tangle{sigma}}^2)"
                r"\end{aligned}"
            ),
            parameters={
                "kd": {"value": 3.0, "min_value": 1, "max_value": 10, "step": 0.1, "digits": 1, "color": WEIGHT},
                "dt": {"value": 0.01, "min_value": 0.002, "max_value": 0.05, "step": 0.001, "digits": 3, "color": MODEL},
                "sigma": {"value": 0.01, "min_value": 0.0, "max_value": 0.05, "step": 0.001, "digits": 3,
                          "color": UNCERTAINTY},
            },
            notes={
                "gain": "D gain: brakes against the error speed",
                "period": "time between two controller steps",
                "noise": "sensor noise: standard deviation in m",
            },
            theme="light",
        )
    )
    return (noise_loop,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, noise_loop):
    _v, _v0 = noise_loop.values, noise_loop.committed_values
    _loop = lesson_loop()
    _common = {"m": _loop["m"], "r": _loop["r"], "d": _loop["d"], "t_end": 3.0}
    _noisy = sampled_pid(_loop["kp"], _loop["ki"], _v["kd"], _v["dt"], sigma=_v["sigma"], seed=11, **_common)
    _clean = sampled_pid(_loop["kp"], _loop["ki"], _v["kd"], _v["dt"], **_common)
    _clean0 = sampled_pid(_loop["kp"], _loop["ki"], _v0["kd"], _v0["dt"], **_common)
    _band, _band0 = d_term_noise(_v["kd"], _v["sigma"], _v["dt"]), d_term_noise(_v0["kd"], _v0["sigma"], _v0["dt"])
    noise_result = {
        "sd": _band,
        "n": 20_000,
        "sd_mc": d_noise_monte_carlo(_v["kd"], _v["sigma"], _v["dt"], n=20_000, seed=3),
        "sp": p_term_noise(_loop["kp"], _v["sigma"]),
        "ratio": d_to_p_noise_ratio(_loop["kp"], _v["kd"], _v["dt"]),
        "jitter": float(np.std(_noisy["y"] - _clean["y"])),
    }
    _plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 52, marginRight: 16, marginTop: 24, marginBottom: 40,
            x: { domain: [0, 3], label: "time t (s)" },
            y: { grid: true, label: "motor force u (N)" },
            marks: [
                Plot.areaY(band, { x: "t", y1: "lo", y2: "hi", fill: "#b45b1b", fillOpacity: 0.15 }),
                Plot.line(before, { x: "t", y: "lo", stroke: "#888888", strokeWidth: 1.5, strokeDasharray: "4,4" }),
                Plot.line(before, { x: "t", y: "hi", stroke: "#888888", strokeWidth: 1.5, strokeDasharray: "4,4" }),
                Plot.line(noisy, { x: "t", y: "u", stroke: "#b45b1b", strokeWidth: 1 }),
                Plot.line(noisy, { x: "t", y: "clean", stroke: "#222222", strokeWidth: 2 }),
            ],
        })
        """,
        variables={
            "noisy": [{"t": float(_t), "u": float(_u), "clean": float(_c)}
                      for _t, _u, _c in zip(_noisy["t"], _noisy["u"], _clean["u"])],
            "band": [{"t": float(_t), "lo": float(_c - 2.0 * _band), "hi": float(_c + 2.0 * _band)}
                     for _t, _c in zip(_clean["t"], _clean["u"])],
            "before": [{"t": float(_t), "lo": float(_c - 2.0 * _band0), "hi": float(_c + 2.0 * _band0)}
                       for _t, _c in zip(_clean0["t"], _clean0["u"])],
        },
        width=500,
        height=320,
    )
    _numbers = mo.vstack(
        [
            mo.md(
                rf"""
                | Quantity | Formula | Value |
                |---|---|---|
                | D-term noise | $\sigma_D = \sqrt{{2}}\,K_d\,\sigma/\Delta t$ | {num(noise_result["sd"], 3)} N |
                | D-term noise, Monte Carlo | {noise_result["n"]:,} readings | {num(noise_result["sd_mc"], 3)} N |
                | P-term noise | $\sigma_P = K_p\,\sigma$ | {num(noise_result["sp"], 4)} N |
                | ratio | $\sigma_D/\sigma_P = \sqrt{{2}}\,K_d/(K_p\,\Delta t)$ | {num(noise_result["ratio"], 1)} |
                | position jitter | $\operatorname{{std}}(y - y_{{\text{{no noise}}}})$ | {num(noise_result["jitter"], 4)} m |
                """
            ),
            mo.md(
                r"Orange: the motor force $u_k$ with sensor noise. Dark gray: $u_k$ without noise. "
                r"Orange band: $\pm 2\sigma_D$ around it. Gray dashed: the band before your last drag."
            ),
        ],
        gap=0.8,
    )
    mo.vstack([noise_loop, mo.hstack([_plot, _numbers], justify="start", align="center", gap=1.5)], gap=0.6)
    return (noise_result,)


@app.cell(hide_code=True)
def _(mo, noise_result):
    mo.md(rf"""
    **Analogy.** You judge the speed of a car from two photos taken a moment apart.
    A small position error in each photo makes a large speed error.

    **Do.** Predict first, then drag to check:

    1. Halve $\Delta t$. Does $\sigma_D$ halve or double?
    2. Double $\sigma$. What is the new $\sigma_D$?
    3. Drag $K_d$ to its smallest value. How much noise remains in the D term?

    **Observe.** Now $\sigma_D = {num(noise_result["sd"], 3)}$ N, and the Monte Carlo run gives {num(noise_result["sd_mc"], 3)} N.
    The P term adds only {num(noise_result["sp"], 4)} N, so the D term carries {num(noise_result["ratio"], 1)} times more noise.
    The position moves only {num(noise_result["jitter"], 4)} m, because the mass smooths the fast pushes.
    For this reason many real controllers filter the D term (Åström and Murray, PID chapter).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: overshoot and peak time of the PD step response": mo.md(r"""
            The reference stays at $r$ after the jump, so $\dot e = -\dot y$ and $\ddot e = -\ddot y$.
            Put $u = K_p e + K_d \dot e$ into $m\ddot y = u$:

            $$m\ddot e + K_d \dot e + K_p e = 0 \quad\Longleftrightarrow\quad \ddot e + 2\zeta\omega_n \dot e + \omega_n^2 e = 0,
              \qquad \omega_n^2 = \frac{K_p}{m},\quad 2\zeta\omega_n = \frac{K_d}{m}.$$

            For $\zeta < 1$ set $\omega_d = \omega_n\sqrt{1-\zeta^2}$. The start $e(0) = r$, $\dot e(0) = 0$ gives

            $$e(t) = r\,e^{-\zeta\omega_n t}\Big(\cos\omega_d t + \tfrac{\zeta}{\sqrt{1-\zeta^2}}\sin\omega_d t\Big), \qquad
              \dot e(t) = -\frac{r\,\omega_n}{\sqrt{1-\zeta^2}}\,e^{-\zeta\omega_n t}\sin\omega_d t.$$

            The speed is zero at $t_k = k\pi/\omega_d$. There $e(t_k) = (-1)^k\, r\, e^{-\zeta\omega_n t_k}$, so the peaks lie on the envelope.
            The first peak gives the peak time $t_p = \pi/\omega_d$ and the overshoot $e^{-\pi\zeta/\sqrt{1-\zeta^2}}$.
            The controller starts after the jump of $r$, so $\dot e$ holds no spike at $t = 0$.
            `pid.py` does the same: its first derivative is 0.
            The function `expm` gives the exact solution of this linear loop for the plots.
            Tests: `test_expm_matches_the_rotation_closed_form`, `test_exact_steps_match_a_fine_rk4`,
            `test_overshoot_and_peak_time_match_a_fine_simulation`, `test_peaks_lie_on_the_envelope`, `test_critical_damping_ends_the_overshoot`.
            """),
            "Derivation: the PD offset and the PID stability rule": mo.md(r"""
            With the load, $m\ddot y = K_p e + K_i \int e\,dt + K_d \dot e - d$. At rest $\ddot y = \dot y = 0$.
            Without I, this leaves $K_p e - d = 0$, so $e_\infty = d/K_p$.
            With I, put $\ddot y = -\ddot e$ and take one more time derivative. The constant $d$ drops out:

            $$m\,\dddot e + K_d\,\ddot e + K_p\,\dot e + K_i\,e = 0 \quad\Longrightarrow\quad m s^3 + K_d s^2 + K_p s + K_i = 0.$$

            The Routh-Hurwitz test for a cubic $a_3 s^3 + a_2 s^2 + a_1 s + a_0$ with $a_3 > 0$ reads as follows.
            All roots lie in the left half plane exactly when all $a_i > 0$ and $a_2 a_1 > a_3 a_0$.
            Here this gives $K_d K_p > m K_i$.
            At rest the integral stops changing, so $e = 0$. The force balance then leaves $K_i \int e\,dt = d$.
            Tests: `test_pd_offset_equals_load_over_kp`, `test_integral_term_holds_the_load`, `test_routh_hurwitz_rule_matches_the_poles`.
            """),
            "Derivation: the noise of a difference": mo.md(r"""
            In the sampled loop $e_k = r - y_k - n_k$. The mass moves little in one step, so the noise makes up most of $e_k - e_{k-1}$.
            For independent readings the variances add: $\operatorname{Var}(n_k - n_{k-1}) = \sigma^2 + \sigma^2 = 2\sigma^2$.
            Thus $\sigma_D = \sqrt{2}\,K_d\,\sigma/\Delta t$, and the P term gives $\sigma_P = K_p\,\sigma$.
            Their ratio $\sqrt{2}\,K_d/(K_p\,\Delta t)$ does not depend on $\sigma$.
            Without noise, the sampled loop follows the continuous loop. Its error shrinks in proportion to $\Delta t$.
            Tests: `test_derivative_noise_matches_monte_carlo`, `test_sampled_loop_approaches_the_continuous_loop`.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.vstack(
        [
            mo.md(r"""
            ## 4. Teach back

            **Teach back.** A mass of 2 kg carries a load of 4 N. The PD gains are $K_p = 8$ N/m and $K_d = 4$ N s/m.
            Where does PD stop, and why? Which $K_i$ values keep PID stable? Answer aloud before you open the answer.
            """),
            mo.accordion(
                {
                    "Answer": mo.md(
                        f"PD stops {pd_offset(8.0, 4.0):.2f} m short, because at rest only the P term can hold the load. "
                        f"PID is stable for $0 < K_i < K_p K_d / m = {pid_ki_limit(8.0, 4.0, 2.0):.0f}$. "
                        "Then the error goes to 0, and the I term holds the 4 N load."
                    )
                }
            ),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread section 2 and the second derivation.
            Then read PoRA section 3.1.1 and the digest [`third_party/_digests/pora/closed-loop-control.md`](../../third_party/_digests/pora/closed-loop-control.md).
            The PID chapter of Åström and Murray, *Feedback Systems*, goes deeper.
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
