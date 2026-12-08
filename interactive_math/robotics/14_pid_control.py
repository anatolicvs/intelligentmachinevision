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
    Returns the times, y, y', the error e = r - y and the three terms of u.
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
    return {"t": np.arange(n + 1) * h, "y": y, "v": v, "e": r - y,
            "p_term": kp * (r - y), "i_term": ki * z, "d_term": -kd * v}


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
def grid_extremum(t, y, k):
    """Time and value of the extremum near sample k: the vertex of the parabola through the samples k - 1, k, k + 1."""
    left, mid, right = y[k - 1], y[k], y[k + 1]
    curve = left - 2.0 * mid + right
    if curve == 0.0:
        return float(t[k]), float(mid)
    shift = 0.5 * (left - right) / curve
    return float(t[k] + shift * (t[k + 1] - t[k])), float(mid - 0.25 * (left - right) * shift)


@app.function
def first_peak(t, y, v):
    """Time and height of the first maximum of y, where the speed v turns from + to -. None if y only rises.

    The parabola of grid_extremum finds the peak between the grid points.
    """
    turns = np.nonzero((v[:-1] > 0.0) & (v[1:] <= 0.0))[0]
    if len(turns) == 0:
        return None
    k = int(turns[0])
    k = k + 1 if y[k + 1] > y[k] else k
    if k == 0 or k + 1 >= len(y):
        return float(t[k]), float(y[k])
    return grid_extremum(t, y, k)


@app.function
def pd_numbers(kp, kd, m=1.0):
    """The PD loop m e'' + kd e' + kp e = 0 as a damped spring.

    natural frequency wn = sqrt(kp/m), damping ratio zeta = kd / (2 sqrt(kp m)),
    overshoot exp(-pi zeta / sqrt(1 - zeta^2)) and peak time pi / (wn sqrt(1 - zeta^2)) for zeta < 1,
    fade rate of the peaks zeta wn = kd / (2m), and the kd that gives zeta = 1.
    slow_rate: how fast the error fades. For zeta < 1 it is kd / (2m). For zeta >= 1 there are no peaks,
    and the slower root of m s^2 + kd s + kp sets it: (kd - sqrt(kd^2 - 4 kp m)) / (2m).
    """
    wn = math.sqrt(kp / m)
    zeta = kd / (2.0 * math.sqrt(kp * m))
    if zeta < 1.0:
        root = math.sqrt(1.0 - zeta * zeta)
        overshoot, peak_time = math.exp(-math.pi * zeta / root), math.pi / (wn * root)
        slow_rate = kd / (2.0 * m)
    else:
        overshoot, peak_time = 0.0, math.inf
        slow_rate = (kd - math.sqrt(max(kd * kd - 4.0 * kp * m, 0.0))) / (2.0 * m)
    return {"wn": wn, "zeta": zeta, "overshoot": overshoot, "peak_time": peak_time,
            "decay": kd / (2.0 * m), "slow_rate": slow_rate, "kd_critical": 2.0 * math.sqrt(kp * m)}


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
    """Roots of the characteristic polynomial m s^3 + kd s^2 + kp s + ki.

    With ki = 0 the I state does not act on y, so only the roots of m s^2 + kd s + kp matter.
    """
    return np.roots([m, kd, kp, ki]) if ki != 0.0 else np.roots([m, kd, kp])


@app.function
def at_rest(run, e_rest, i_rest=None, window=2.0, tol=1e-3):
    """True when a run of step_response ends at rest at the predicted point.

    Over the last `window` seconds the error stays within tol (m) of e_rest. With i_rest, the I term at the end
    also lies within 1 % of i_rest, or within 0.01 N when i_rest is below 1 N. The text says "stops" or "ends" only then.
    """
    late = run["t"] >= run["t"][-1] - window
    if np.abs(run["e"][late] - e_rest).max() >= tol:
        return False
    return i_rest is None or abs(run["i_term"][-1] - i_rest) <= 0.01 * max(abs(i_rest), 1.0)


@app.function
def swing(run, t0, t1):
    """Size of the swing between the times t0 and t1: the largest |e| of a run of step_response there."""
    part = (run["t"] >= t0) & (run["t"] <= t1)
    return float(np.abs(run["e"][part]).max())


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
    """Standard deviation of the D term from the readings alone: kd (n_k - n_(k-1)) / dt has sqrt(2) kd sigma / dt."""
    return math.sqrt(2.0) * kd * sigma / dt


@app.function
def d_term_noise_in_loop(kd, sigma, dt, m=1.0):
    """First-order D-term noise of the closed loop: sigma_D sqrt(1 + eps + eps^2) with eps = kd dt / (2m).

    The noise also pushes the mass. To first order the D pushes move it by -eps (n_(k-1) + n_(k-2)) in one step,
    so e_k - e_(k-1) carries the noise -n_k + (1 + eps) n_(k-1) + eps n_(k-2).
    """
    eps = kd * dt / (2.0 * m)
    return d_term_noise(kd, sigma, dt) * math.sqrt(1.0 + eps + eps * eps)


@app.function
def loop_d_noise(kp, ki, kd, dt, noise, m=1.0):
    """D_k - D_k(without noise) in the sampled loop of sampled_pid. Each row of `noise` (in m) is one run.

    The loop is linear, so this difference is the D term of the same loop with r = d = 0, driven by the noise alone.
    The rows run in parallel. The first step has no D term, so each run gives one value less than it has steps.
    """
    runs, steps = noise.shape
    y, v, integral = np.zeros(runs), np.zeros(runs), np.zeros(runs)
    last = -noise[:, 0]
    values = np.zeros((steps - 1, runs))
    for k in range(steps):
        e = -(y + noise[:, k])
        integral = integral + e * dt
        d_term = kd * (e - last) / dt          # 0 at the first step, as in sampled_pid
        if k > 0:
            values[k - 1] = d_term
        last = e
        a = (kp * e + ki * integral + d_term) / m
        y, v = y + v * dt + 0.5 * a * dt * dt, v + a * dt
    return values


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
    """Monte Carlo value of the D-term noise of the readings: n + 1 seeded readings give n difference quotients."""
    noise = np.random.default_rng(seed).normal(0.0, 1.0, n + 1) * sigma
    return float(np.std(kd * np.diff(noise) / dt))


@app.function
def pd_start():
    """Start values of the section 1 formula. The Reset button of the widget returns to them."""
    return {"kp": 4.0, "kd": 1.0, "m": 1.0, "r": 1.0}


@app.function
def lesson_loop():
    """Gains, load and mass of the lesson test test_integral_term_removes_the_steady_state_error."""
    return {"kp": 4.0, "ki": 2.0, "kd": 3.0, "d": 2.0, "m": 1.0, "r": 1.0}


@app.function
def cascade_rates(kp, kd, m=1.0):
    """PD read as two loops, rates in 1/s. Inner speed loop: u = kd (v_c - y'), so y' follows v_c at the rate kd / m.

    Outer position loop: v_c = (kp / kd) e. Then zeta = sqrt(inner / outer) / 2, which equals kd / (2 sqrt(kp m)).
    With kd = 0 there is no inner loop: inner 0, outer infinite, zeta 0.
    """
    if kd <= 0.0:
        return {"inner": 0.0, "outer": math.inf, "ratio": 0.0, "zeta": 0.0}
    inner, outer = kd / m, kp / kd
    return {"inner": inner, "outer": outer, "ratio": inner / outer, "zeta": 0.5 * math.sqrt(inner / outer)}


@app.function
def drone_attitude_cascade():
    """The attitude cascade of the X2 drone lesson, read per axis as the two loops of cascade_rates.

    Inner: the rate loop tau = J K (omega_des - omega) + omega x J omega, so omega follows omega_des at the rate K.
    Outer: omega_des = -k e_R, about -k times a small angle error. Motor lag, delay and sampling are left out.
    """
    rate_gain = {"roll": 20.0, "pitch": 20.0, "yaw": 8.0}  # 1/s, RateController.kp in integrations/drone_mujoco/rl/physics.py
    angle_gain = {"roll": 12.0, "pitch": 12.0, "yaw": 2.0}  # 1/s, PIDGains.k_att, k_att, k_yaw in integrations/drone_mujoco/rl/pid_baseline.py
    rate_hz, angle_hz = 250.0, 50.0  # rate loop and policy (attitude loop) rates in integrations/drone_mujoco/rl/x2_gate_env.py
    axes = {a: {"inner": rate_gain[a], "outer": angle_gain[a], "zeta": 0.5 * math.sqrt(rate_gain[a] / angle_gain[a])}
            for a in rate_gain}
    return {"axes": axes, "rate_hz": rate_hz, "angle_hz": angle_hz}


@app.function
def sampled_attitude_swing(inner, outer, inner_hz, outer_hz, angle0=0.1, t_end=3.0):
    """Largest swing past zero, as a share of the start angle, of one axis of the drone cascade on a computer.

    The axis obeys theta'' = tau. Each 1/outer_hz s the outer loop sets omega_des = -outer theta and holds it.
    Each 1/inner_hz s the inner loop sets tau = inner (omega_des - theta') and holds it. Exact motion under a held tau.
    """
    steps = max(1, round(inner_hz / outer_hz))
    dt = 1.0 / inner_hz
    theta, omega, lowest = angle0, 0.0, angle0
    for _ in range(int(round(t_end * outer_hz))):
        omega_des = -outer * theta
        for _ in range(steps):
            tau = inner * (omega_des - omega)
            theta, omega = theta + omega * dt + 0.5 * tau * dt * dt, omega + tau * dt
            lowest = min(lowest, theta)
    return max(0.0, -lowest / angle0)


@app.function
def wall_example():
    """Fixed number of the wall example in section 2: the wall stands 1 cm nearer than planned."""
    return {"wall_error": 0.01}  # m


@app.function
def wall_force(kp, depth):
    """Force (N) with which PD presses on a rigid wall at rest: K_p times the depth (m) of the set point behind the wall.

    At rest y' = 0, so the D term is zero. A set point in front of the wall (depth <= 0) gives no contact and no force.
    """
    return kp * max(depth, 0.0)


@app.function
def press_on_wall(kp, kd, m, depth, wall_stiffness=1e5, t_end=20.0, h=1e-3):
    """Simulation of PD against a stiff wall at y = 0. The set point lies `depth` behind the wall, at y = depth.

    The mass starts at rest 0.1 m in front of the wall. The wall is a spring of wall_stiffness (N/m) with critical
    damping, and it only pushes. Classic RK4 with the step h. Returns the wall force at the end, in N.
    """
    c_wall = 2.0 * math.sqrt(wall_stiffness * m)

    def wall(y, v):
        return max(0.0, wall_stiffness * y + c_wall * v) if y > 0.0 else 0.0

    def slope(x):
        y, v = x
        return np.array([v, (kp * (depth - y) - kd * v - wall(y, v)) / m])

    x = np.array([-0.1, 0.0])
    for _ in range(int(round(t_end / h))):
        k1 = slope(x)
        k2 = slope(x + 0.5 * h * k1)
        k3 = slope(x + 0.5 * h * k2)
        k4 = slope(x + h * k3)
        x = x + h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return wall(*x)


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("What does each of the three PID terms look at?",
         "P: the error now. I: the sum of the past errors. D: the speed of the error."),
        ("PD control moves a mass m. What are the natural frequency and the damping ratio?",
         "omega_n = sqrt(Kp / m) and zeta = Kd / (2 sqrt(Kp m)). At zeta = 1 the swing stops. "
         "Above Kd = 2 sqrt(Kp m), a larger Kd only slows the mass."),
        ("What is the overshoot of an underdamped step response, and what sets how fast the peaks fade?",
         "Overshoot = exp(-pi zeta / sqrt(1 - zeta^2)). The peaks fade as exp(-Kd t / (2m)), so only Kd / m sets the fade."),
        ("A constant load d acts on a mass under PD control. Where does the mass stop, and what does the I term change?",
         "PD stops d / Kp short. With I, the mass can rest only where e = 0. There Ki times the integral equals d. "
         "On the way the I term can overshoot d."),
        ("When is PID on a mass m stable?",
         "When all gains are positive and Ki < Kp Kd / m. This is the Routh-Hurwitz test on m s^3 + Kd s^2 + Kp s + Ki. "
         "In a swing the I term acts like negative damping. At the bound it cancels Kd."),
        ("Why does a faster control loop make the D term noisier?",
         "The D term divides the difference of two errors by dt. The difference of two noisy readings has the "
         "standard deviation sqrt(2) sigma. So sigma_D = sqrt(2) Kd sigma / dt grows when dt shrinks."),
        ("Read PD as a chain of two loops. Which loop must be faster, and by how much?",
         "u = Kd (v_c - y') with v_c = (Kp / Kd) e. The inner speed loop has the rate Kd / m, the outer loop Kp / Kd. "
         "zeta = 1/2 sqrt(inner / outer), so zeta = 1 needs an inner loop four times faster than the outer loop."),
        ("How does PD press on a wall with a chosen force, and why use a soft spring?",
         "At rest only the P term acts: F = Kp Delta, with the set point Delta behind the wall. A wall error delta "
         "changes F by Kp delta. A soft spring with a long Delta gives the same force and forgives position errors."),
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
    # Brute-force RK4 with h = 1e-3. The parabola of first_peak finds the first peak between the grid points.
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
def test_peaks_lie_on_the_peak_curves():
    kp, kd, m, r, h = 4.0, 1.0, 1.0, 1.0, 0.001
    run = step_response(kp, 0.0, kd, m=m, r=r, t_end=8.0, h=h)
    y, v = run["y"], run["v"]
    turns = np.nonzero(np.sign(v[1:-1]) != np.sign(v[2:]))[0] + 1     # extrema after the start at rest
    assert len(turns) >= 4
    decay = pd_numbers(kp, kd, m)["decay"]
    for k in turns[:4]:
        k = k + 1 if abs(y[k + 1] - r) > abs(y[k] - r) else k
        time, height = grid_extremum(run["t"], y, k)
        assert abs(abs(height - r) - r * math.exp(-decay * time)) < 1e-6


@app.function
def test_response_crosses_the_peak_curves_inside_the_bound():
    # e(t) = r e^(-zeta wn t) (cos wd t + zeta / sqrt(1 - zeta^2) sin wd t) has the amplitude r e^(-zeta wn t) / sqrt(1 - zeta^2).
    for kp, kd, m in [(4.0, 1.0, 1.0), (4.0, 2.8, 1.0), (25.0, 0.3, 0.2)]:
        shape = pd_numbers(kp, kd, m)
        run = step_response(kp, 0.0, kd, m=m, r=1.0, t_end=10.0, h=0.001)
        gap = np.abs(run["e"])
        peak_curve = np.exp(-shape["decay"] * run["t"])
        bound = peak_curve / math.sqrt(1.0 - shape["zeta"] ** 2)
        assert (gap <= bound + 1e-9).all()             # the bound holds at every time
        assert (gap / bound).max() > 0.999             # and |e| touches it
        assert (gap - peak_curve).max() > 1e-3         # but |e| rises above the peak curves


@app.function
def test_overdamped_error_fades_at_the_slower_root():
    # For zeta > 1, r - y = A e^(-p1 t) + B e^(-p2 t) with p1 < p2. Late in the run only the slower root p1 is left.
    for kp, kd, m in [(4.0, 8.0, 1.0), (1.0, 5.0, 2.0), (2.0, 10.0, 1.0)]:
        shape = pd_numbers(kp, kd, m)
        assert shape["zeta"] > 1.0
        run = step_response(kp, 0.0, kd, m=m, r=1.0, t_end=20.0, h=0.01)
        measured = math.log(run["e"][1000] / run["e"][2000]) / (run["t"][2000] - run["t"][1000])
        assert abs(measured - shape["slow_rate"]) < 1e-6


@app.function
def test_critical_damping_ends_the_overshoot():
    kp, m = 4.0, 1.5
    kd = pd_numbers(kp, 0.0, m)["kd_critical"]
    roots = np.roots([m, kd, kp])                               # a double root -kd/(2m): the limit of swinging
    assert np.abs(roots.imag).max() < 1e-6 and np.abs(roots.real + kd / (2.0 * m)).max() < 1e-6
    runs = [step_response(kp, 0.0, factor * kd, m=m, r=1.0, t_end=40.0, h=0.01) for factor in (1.0, 2.0, 4.0)]
    assert runs[0]["y"].max() <= 1.0 + 1e-9                     # zeta = 1: no overshoot
    rise = [float(run["t"][np.argmax(run["y"] >= 0.9)]) for run in runs]
    assert rise[0] < rise[1] < rise[2]                          # above kd_critical, a larger Kd only slows the mass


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
    # On the way the I term rises above d: at the start values of section 2 by more than 5 %. RK4 agrees.
    start = lesson_loop()
    run = step_response(start["kp"], start["ki"], start["kd"], m=start["m"], r=start["r"], d=start["d"], t_end=15.0, h=0.01)
    _, states = rk4_loop(start["kp"], start["ki"], start["kd"], start["m"], start["r"], start["d"], t_end=15.0, h=0.001)
    assert run["i_term"].max() > 1.05 * start["d"]
    assert abs(run["i_term"].max() - start["ki"] * states[:, 2].max()) < 1e-4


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
def test_bound_puts_two_poles_on_the_imaginary_axis():
    # At ki = kp kd / m the cubic factors as (s^2 + kp/m)(m s + kd): poles at +-j sqrt(kp/m) and -kd/m.
    for kp, kd, m in [(4.0, 3.0, 1.0), (10.0, 0.5, 2.0), (0.5, 4.0, 0.3)]:
        roots = np.roots([m, kd, kp, pid_ki_limit(kp, kd, m)])
        wn = math.sqrt(kp / m)
        for want in (-kd / m, 1j * wn, -1j * wn):
            assert np.abs(roots - want).min() < 1e-9


@app.function
def test_rest_check_and_swing_follow_the_poles():
    def run(kp, ki, kd):
        return step_response(kp, ki, kd, m=1.0, r=1.0, d=2.0, t_end=15.0, h=0.01)

    # Poles far left of the axis: PID and PD rest by t = 15 s at the predicted points.
    assert pid_poles(4.0, 2.0, 3.0).real.max() < -0.9 and at_rest(run(4.0, 2.0, 3.0), 0.0, 2.0)
    assert at_rest(run(4.0, 0.0, 3.0), pd_offset(4.0, 2.0))
    # A pole close to the axis: the loop is stable but has not settled.
    for kp, ki, kd in [(4.0, 11.9, 3.0), (4.0, 0.1, 3.0)]:
        assert -0.03 < pid_poles(kp, ki, kd).real.max() < 0.0 and not at_rest(run(kp, ki, kd), 0.0, 2.0)
    assert -0.06 < pid_poles(1.0, 0.0, 0.1).real.max() < 0.0 and not at_rest(run(1.0, 0.0, 0.1), pd_offset(1.0, 2.0))
    # Just above the bound a pole lies right of the axis: the swing grows from one window to the next.
    above = run(4.0, 12.1, 3.0)
    assert pid_poles(4.0, 12.1, 3.0).real.max() > 0.0 and swing(above, 10.0, 15.0) > swing(above, 5.0, 10.0)
    # A slowly growing pair beside a slowly fading real pole: up to 15 s the fading part hides the growth.
    # A longer run shows it: from about 60 s on, the swing grows from one window to the next.
    hidden = step_response(2.0, 0.1, 0.0, m=1.0, r=1.0, d=2.0, t_end=90.0, h=0.01)
    assert pid_poles(2.0, 0.1, 0.0).real.max() > 0.0 and swing(hidden, 10.0, 15.0) < swing(hidden, 5.0, 10.0)
    assert swing(hidden, 75.0, 90.0) > swing(hidden, 60.0, 75.0)


@app.function
def test_derivative_noise_matches_monte_carlo():
    # 200,000 differences give the standard deviation to about 0.2 %. Neighbouring differences correlate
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
def test_loop_d_noise_is_the_noisy_minus_the_clean_d_term():
    # The loop is linear: D(noisy run) - D(clean run) of sampled_pid equals the D term of the noise-only loop.
    # The identity is exact, so no seed can make this test fail.
    for kd, dt in [(3.0, 0.01), (10.0, 0.05)]:
        draws = np.random.default_rng(7).normal(0.0, 1.0, int(round(3.0 / dt))) * 0.02
        noisy = sampled_pid(4.0, 2.0, kd, dt, d=2.0, sigma=0.02, seed=7)
        clean = sampled_pid(4.0, 2.0, kd, dt, d=2.0)
        part = loop_d_noise(4.0, 2.0, kd, dt, draws[None, :])[:, 0]
        assert np.abs((noisy["d_term"] - clean["d_term"])[1:] - part).max() < 1e-9


@app.function
def test_loop_raises_the_d_noise_as_derived():
    # About 400,000 D values give the standard deviation to about 0.15 %. Terms beyond first order move the
    # factor by at most 1 % at these points, so a 2 % tolerance fails a correct rule with a probability below 1e-9.
    for kd, dt, m in [(3.0, 0.01, 1.0), (1.0, 0.002, 1.0), (10.0, 0.02, 0.5), (10.0, 0.05, 1.0)]:
        steps = int(round(3.0 / dt))
        draws = np.random.default_rng(8).normal(0.0, 0.01, (400_000 // steps + 1, steps))
        measured = float(np.std(loop_d_noise(4.0, 2.0, kd, dt, draws, m=m)))
        assert abs(measured / d_term_noise_in_loop(kd, 0.01, dt, m) - 1.0) < 0.02
    # At the largest eps = kd dt / (2m) = 0.25 of section 3, the loop adds more than 10 % to the noise of the readings.
    assert measured > 1.1 * d_term_noise(10.0, 0.01, 0.05)


@app.function
def test_sampled_loop_approaches_the_continuous_loop():
    errors = []
    for dt in (0.01, 0.001):
        sampled = sampled_pid(4.0, 2.0, 3.0, dt, d=2.0, t_end=6.0)
        exact = step_response(4.0, 2.0, 3.0, m=1.0, r=1.0, d=2.0, t_end=6.0, h=dt)
        errors.append(np.abs(sampled["y"] - exact["y"][: len(sampled["y"])]).max())
    assert errors[1] < 2e-3                      # a fast loop follows the continuous law closely
    assert 5.0 < errors[0] / errors[1] < 20.0    # first order: ten times smaller dt, ten times smaller error


@app.function
def test_pd_is_a_cascade_of_two_loops():
    # Independent routes: an RK4 run of the two loops as written (speed command, then force), the roots of the
    # characteristic polynomial, and a sampled run of the drone axis. Deterministic: no random numbers.
    for kp, kd, m in [(4.0, 1.0, 1.0), (4.0, 4.0, 1.0), (10.0, 2.0, 2.0), (0.5, 3.0, 5.0)]:
        c = cascade_rates(kp, kd, m)
        assert abs(c["zeta"] - pd_numbers(kp, kd, m)["zeta"]) < 1e-12
        inner, outer, r, h = c["inner"], c["outer"], 1.0, 1e-3

        def slope(x, inner=inner, outer=outer, m=m):
            v_c = outer * (r - x[0])        # outer loop: position error -> speed command
            u = m * inner * (v_c - x[1])    # inner loop: speed error -> force, with K_d = m * inner
            return np.array([x[1], u / m])

        x, ys = np.zeros(2), [0.0]
        for _ in range(int(round(6.0 / h))):
            k1 = slope(x)
            k2 = slope(x + 0.5 * h * k1)
            k3 = slope(x + 0.5 * h * k2)
            k4 = slope(x + h * k3)
            x = x + h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            ys.append(x[0])
        exact = step_response(kp, 0.0, kd, m=m, r=r, t_end=6.0, h=h)
        assert np.abs(np.array(ys) - exact["y"]).max() < 1e-9
    assert cascade_rates(4.0, 0.0)["zeta"] == 0.0
    # The drone axis theta'' = K (-k theta - theta'): s^2 + K s + K k. Its roots give the same zeta.
    drone = drone_attitude_cascade()
    for axis in drone["axes"].values():
        roots = np.roots([1.0, axis["inner"], axis["inner"] * axis["outer"]])
        zeta = float(-roots.real.sum()) / (2.0 * math.sqrt(float(np.prod(roots).real)))
        assert abs(zeta - axis["zeta"]) < 1e-9
    # Fast sampling gives the overshoot of the continuous loop. The rates of the lesson give a larger swing.
    roll = drone["axes"]["roll"]
    continuous = math.exp(-math.pi * roll["zeta"] / math.sqrt(1.0 - roll["zeta"] ** 2))
    fast = sampled_attitude_swing(roll["inner"], roll["outer"], 10_000.0, 10_000.0)
    lesson = sampled_attitude_swing(roll["inner"], roll["outer"], drone["rate_hz"], drone["angle_hz"])
    assert abs(fast - continuous) < 1e-3 and lesson > continuous + 0.02


@app.function
def test_pd_presses_a_wall_with_kp_times_depth():
    # Independent route: an RK4 run of PD against a stiff wall (a spring of k_w). At rest the P spring and the wall
    # spring act in series, so the force is K_p depth k_w / (K_p + k_w), close to K_p depth. Deterministic.
    k_wall, delta = 1e5, wall_example()["wall_error"]
    for kp, depth in [(4.0, 0.5), (40.0, 0.05), (400.0, 0.005)]:   # the same 2 N, from a soft and a stiff spring
        kd = pd_numbers(kp, 0.0)["kd_critical"]
        series = k_wall / (kp + k_wall)
        force = press_on_wall(kp, kd, 1.0, depth, wall_stiffness=k_wall, t_end=10.0)
        assert abs(force - wall_force(kp, depth) * series) < 1e-6 * force
        nearer = press_on_wall(kp, kd, 1.0, depth + delta, wall_stiffness=k_wall, t_end=10.0)
        assert abs((nearer - force) - kp * delta * series) < 1e-6 * force
    # A set point in front of the wall: no contact, no force.
    assert wall_force(4.0, -0.05) == 0.0 and press_on_wall(4.0, 4.0, 1.0, -0.05, t_end=10.0) == 0.0


@app.cell(hide_code=True)
def _():
    import marimo as mo
    from wigglystuff import ObservablePlot, TangleLatex

    # Role palette of interactive_math/curriculum.json: one color for each role, in every notebook.
    # The load d gets the uncertainty color: it is an unknown disturbance, like noise.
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
    | A policy that predicts a stiffness and a virtual displacement: PD with a moving set point | [`integrations/compvla/README.md`](../../integrations/compvla/README.md) |
    | The impedance law of that policy as tested code, on a point mass at a wall | [`vla/vla_lab/compvla_methods.py`](../../vla/vla_lab/compvla_methods.py) |
    | A cascade PID on the X2 drone: body-rate loop under the attitude loop, the baseline of a PPO policy | [`integrations/drone_mujoco/rl/README.md`](../../integrations/drone_mujoco/rl/README.md) |
    | The gains of that cascade | [`integrations/drone_mujoco/rl/pid_baseline.py`](../../integrations/drone_mujoco/rl/pid_baseline.py) |

    Notation: $y$ is the position, $r$ the reference and $e = r - y$ the error. $u$ is the motor force.
    PoRA writes the gains as $k_p, k_i, k_d$. Units: $K_p$ in N/m, $K_d$ in N s/m, $K_i$ in N/(m s).

    | Source | Formulas in this notebook |
    |---|---|
    | PoRA chapter 3: equation (3.3) and Example 3.1.1 | the PID law, PD control of a unit mass |
    | Franklin, Powell and Emami-Naeini, *Feedback Control of Dynamic Systems*, sections 3.4 and 3.6 | overshoot and peak time, the Routh test |
    | Åström and Murray, *Feedback Systems*, the PID chapter | integral action, sensor noise and the filtered D term |
    | CompVLA, arXiv 2609.23614, appendix A.2 | the impedance law $F = -K(x - x_v) - D\dot x_e$ with $D = 2\sqrt{K}$ |
    | Lee, Leok and McClamroch, arXiv 1003.2005, equation 8 | the attitude error $e_R$ of the drone cascade |
    | The derivations of this notebook, checked by its tests | the bound of the step response, the D noise in the closed loop |
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. P and D: a spring and a damper

    Take a mass $m$ that the motor pushes with the force $u$: $m\ddot y = u$.
    PoRA Example 3.1.1 uses $m = 1$ and the target 0. Here we add the mass $m$ and the target $r$.
    The mass starts at rest at $y = 0$, and the reference jumps to $r$ at $t = 0$.
    The P term $K_p e$ pulls the mass toward $r$, like a spring with the stiffness $K_p$.
    The reference stays at $r$ after the jump, so $\dot e = -\dot y$.
    The D term $K_d \dot e$ thus pushes against the speed, like a damper.
    Together they give $m\ddot e + K_d \dot e + K_p e = 0$: a mass on a spring with a damper.
    Its natural frequency is $\omega_n = \sqrt{K_p/m}$, and its damping ratio is $\zeta = K_d / (2\sqrt{K_p m})$.

    PD is also a chain of two loops. Write it as $u = K_d\,(v_c - \dot y)$ with the speed command $v_c = (K_p/K_d)\,e$.
    The inner loop makes $\dot y$ follow $v_c$ at the rate $K_d/m$.
    The outer loop turns the error into $v_c$ at the rate $K_p/K_d$.
    Then $\zeta = \tfrac12\sqrt{(K_d/m)/(K_p/K_d)}$. For $\zeta = 1$ the inner loop must be four times faster than the outer loop.
    A drone has such a chain on each axis: a body-rate loop under an attitude loop.

    Drag the colored numbers sideways. Click a number to type a value.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, TangleLatex, WEIGHT, mo):
    _start = pd_start()
    pd_loop = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"u &= \note{spring}{\tangle{kp}} \cdot e + \note{damper}{\tangle{kd}} \cdot \dot e \\"
                r"\note{mass}{\tangle{m}} \cdot \ddot y &= u, \qquad r = \note{target}{\tangle{r}}"
                r"\end{aligned}"
            ),
            parameters={
                "kp": {"value": _start["kp"], "min_value": 0.5, "max_value": 25, "step": 0.1, "digits": 1, "color": WEIGHT},
                "kd": {"value": _start["kd"], "min_value": 0.0, "max_value": 20, "step": 0.1, "digits": 1, "color": WEIGHT},
                "m": {"value": _start["m"], "min_value": 0.2, "max_value": 5, "step": 0.1, "digits": 1, "color": MODEL},
                "r": {"value": _start["r"], "min_value": 0.2, "max_value": 2, "step": 0.1, "digits": 1, "color": DATA},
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
        "cascade": cascade_rates(_v["kp"], _v["kd"], _v["m"]),
    }
    _under = pd_shape["zeta"] < 1.0
    _swings = pd_shape["overshoot"] >= 1e-3   # below 0.1 % overshoot the peak time means little
    _before = []
    if _v0 != _v:   # the widget keeps the old values only while a number is dragged
        _old = step_response(_v0["kp"], 0.0, _v0["kd"], m=_v0["m"], r=_v0["r"], t_end=10.0, h=0.02)
        _before = [{"t": float(_t), "y": float(_y)} for _t, _y in zip(_old["t"], _old["y"])]
    _shown = slice(0, 1001, 2)
    _curves = []
    if _under:
        _curves = [{"t": float(_t), "hi": _v["r"] * (1.0 + math.exp(-pd_shape["decay"] * _t)),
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
                Plot.line(peaks, { x: "t", y: "hi", stroke: "#a23b78", strokeWidth: 1.5, strokeDasharray: "2,3" }),
                Plot.line(peaks, { x: "t", y: "lo", stroke: "#a23b78", strokeWidth: 1.5, strokeDasharray: "2,3" }),
                Plot.line(before, { x: "t", y: "y", stroke: "#888888", strokeWidth: 1.5, strokeDasharray: "4,4" }),
                Plot.line(rows, { x: "t", y: "y", stroke: "#246bce", strokeWidth: 2.5 }),
                Plot.dot(predicted, { x: "t", y: "y", stroke: "#a23b78", strokeWidth: 2, r: 7 }),
                Plot.dot(measured, { x: "t", y: "y", fill: "#246bce", r: 3.5 }),
            ],
        })
        """,
        variables={
            "rows": [{"t": float(_t), "y": float(_y)} for _t, _y in zip(_run["t"][_shown], _run["y"][_shown])],
            "before": _before,
            "peaks": _curves,
            "predicted": _predicted,
            "measured": _measured,
            "target": _v["r"],
        },
        width=540,
        height=320,
    )
    if _under:
        _fade = rf"| fade rate of the peaks | $\zeta\omega_n = K_d/(2m)$ | {num(pd_shape['decay'], 3)} 1/s |"
        _over = rf"| overshoot | $\exp\big(-\pi\zeta/\sqrt{{1-\zeta^2}}\big)$ | {num(100 * pd_shape['overshoot'], 1)} % |"
    else:
        _fade = (r"| fade rate, no peaks | slower root $\big(K_d - \sqrt{K_d^2 - 4K_p m}\big)/(2m)$ | "
                 rf"{num(pd_shape['slow_rate'], 3)} 1/s |")
        _over = r"| overshoot | none for $\zeta \ge 1$ | no peak |"
    _os_sim = "no peak" if _peak is None else num(100 * pd_sim["overshoot"], 1) + " %"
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
                {_fade}
                {_over}
                | overshoot, simulation | first peak | {_os_sim} |
                | first peak height | $r\,(1 + \text{{overshoot}})$ | {_top} |
                | first peak height, simulation | first peak | {_top_sim} |
                | peak time | $\pi/(\omega_n\sqrt{{1-\zeta^2}})$ | {_tp} |
                | peak time, simulation | first peak | {_tp_sim} |
                """
            ),
            mo.md(
                r"Blue: the position $y$. Blue dot: the first peak of the simulation. Teal: the reference $r$. "
                r"Magenta dotted lines, for $\zeta < 1$: the peak curves $r\,(1 \pm e^{-K_d t/(2m)})$. "
                "The peaks lie on them, but the blue curve also crosses them. "
                "Magenta ring: the peak of the formula. Gray dashed: the response before the drag. It shows only while you drag."
            ),
        ],
        gap=0.8,
    )
    mo.vstack([pd_loop, mo.hstack([_plot, _numbers], justify="start", align="center", gap=1.5)], gap=0.6)
    return pd_shape, pd_sim


@app.cell(hide_code=True)
def _(mo, pd_shape, pd_sim):
    _start = pd_start()
    _s0 = pd_numbers(_start["kp"], _start["kd"], _start["m"])
    if pd_shape["zeta"] < 1.0:
        _os = rf"The formula predicts {num(100 * pd_shape['overshoot'], 1)} % overshoot."
        _fade = (rf"While $\zeta < 1$, the peaks fade at the rate $K_d/(2m) = {num(pd_shape['decay'], 3)}$ per second, "
                 "for any $K_p$.")
    else:
        _os = r"The formula predicts no overshoot for $\zeta \ge 1$."
        _fade = (rf"With $\zeta \ge 1$ there are no peaks. The error fades at the rate {num(pd_shape['slow_rate'], 3)} per second. "
                 r"The slower root of $m s^2 + K_d s + K_p$ sets it (first derivation).")
    if math.isinf(pd_sim["peak_time"]):
        _sim = "The simulation finds no peak."
    else:
        _sim = f"The simulation shows {num(100 * pd_sim['overshoot'], 1)} %."
    _c = pd_sim["cascade"]
    if _c["inner"] == 0.0:
        _chain = "Read as two loops, $K_d = 0$ leaves no inner speed loop, and nothing damps the swing."
    else:
        _chain = (rf"Read as two loops, the inner speed loop has the rate $K_d/m = {num(_c['inner'], 2)}$ 1/s. "
                  rf"The outer loop has $K_p/K_d = {num(_c['outer'], 2)}$ 1/s. "
                  rf"Their ratio {num(_c['ratio'], 2)} gives $\zeta = \tfrac12\sqrt{{{num(_c['ratio'], 2)}}} = {num(_c['zeta'], 3)}$.")
    mo.md(rf"""
    **Analogy.** A car body rests on springs and shock absorbers. Worn shock absorbers let the car bounce many times after a bump.
    Here $K_p$ is the spring and $K_d$ is the shock absorber.

    **Do.** Predict first, then drag to check:

    1. Set $K_d$ to 0. Does the swing ever stop?
    2. Double $K_p$. Does the overshoot grow or shrink? Do the dotted peak curves change?
    3. Press Reset: $K_p = {_start["kp"]:.1f}$, $K_d = {_start["kd"]:.1f}$ and $m = {_start["m"]:.1f}$.
       This gives $\zeta = {num(_s0["zeta"], 3)}$ and $\omega_n = {num(_s0["wn"], 2)}$ rad/s.
       Double $m$. Which gains bring both numbers back?
    4. Make the inner rate $K_d/m$ four times the outer rate $K_p/K_d$. Which $\zeta$ do you get?

    **Observe.** Now $\zeta = {num(pd_shape["zeta"], 3)}$. {_os}
    {_sim}
    {_fade}
    The value $\zeta = 1$ needs $K_d = 2\sqrt{{K_p m}} = {num(pd_shape["kd_critical"], 2)}$.
    There the swing stops. Above that value, a larger $K_d$ only slows the mass.
    {_chain}
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. The I term: a memory that cancels a constant load

    Now a constant load $d$ pulls the mass back, for example gravity on an arm: $m\ddot y = u - d$, with $m = r = 1$.
    At rest $\dot e = 0$, so PD holds the load with the P term alone. It stops short of $r$ by $e_\infty = d/K_p$.
    The I term adds $K_i \int e\,dt$: $K_i$ times the area under the error curve.
    This area changes while any error remains. So the mass can rest only at $e = 0$, where the I term holds the load.

    The I term has a price. In a swing it lags the error by a quarter period, so it acts like negative damping.
    Too much $K_i$ beats the damper $K_d$, and the swing grows.
    To see when, try $e = e^{st}$ in the loop equation. It gives $m s^3 + K_d s^2 + K_p s + K_i = 0$.
    Each root $s$ is a pole and adds a term $e^{st}$ to the error. This term fades only when the real part of $s$ is negative.
    The second derivation shows that all poles fade exactly when $K_i < K_p K_d / m$.

    Read the PD offset backward: at rest the P term pushes with $K_p$ times its error.
    A rigid wall gives such a load. Put the set point the depth $\Delta$ behind the wall, and PD presses with $F = K_p\,\Delta$.
    Impedance control uses this on purpose. The robot policy CompVLA predicts a stiffness and a virtual displacement at each step.
    A stiff spring with a short $\Delta$ and a soft spring with a long $\Delta$ give the same force.
    If the wall stands $\delta$ nearer than planned, the force grows by $K_p\,\delta$. So the soft spring forgives position errors.
    Such a controller has no I term. At the wall the error never reaches zero, so the integral would grow without bound.
    Its damper follows the spring, $K_d = 2\sqrt{K_p m}$, so each predicted stiffness keeps $\zeta = 1$.
    """)
    return


@app.cell(hide_code=True)
def _(TangleLatex, UNCERTAINTY, WEIGHT, mo):
    _start = lesson_loop()
    pid_loop = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"u &= \note{p}{\tangle{kp}} \cdot e + \note{i}{\tangle{ki}} \cdot \int e\,dt + \note{dd}{\tangle{kd}} \cdot \dot e \\"
                r"m\,\ddot y &= u - \note{load}{\tangle{d}}, \qquad m = r = 1"
                r"\end{aligned}"
            ),
            parameters={
                "kp": {"value": _start["kp"], "min_value": 1, "max_value": 20, "step": 0.1, "digits": 1, "color": WEIGHT},
                "ki": {"value": _start["ki"], "min_value": 0, "max_value": 30, "step": 0.1, "digits": 1, "color": WEIGHT},
                "kd": {"value": _start["kd"], "min_value": 0, "max_value": 10, "step": 0.1, "digits": 1, "color": WEIGHT},
                "d": {"value": _start["d"], "min_value": 0, "max_value": 5, "step": 0.1, "digits": 1, "color": UNCERTAINTY},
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
    _t_end, _window, _span = 15.0, 2.0, 5.0
    _pid = step_response(_v["kp"], _v["ki"], _v["kd"], m=1.0, r=1.0, d=_v["d"], t_end=_t_end, h=0.01)
    _pd = step_response(_v["kp"], 0.0, _v["kd"], m=1.0, r=1.0, d=_v["d"], t_end=_t_end, h=0.01)
    _re = float(pid_poles(_v["kp"], _v["ki"], _v["kd"], 1.0).real.max())
    pid_result = {
        "t_end": _t_end,
        "window": _window,
        "span": _span,
        "offset": pd_offset(_v["kp"], _v["d"]),
        "pd_err": float(_pd["e"][-1]),
        "pd_settles": pid_is_stable(_v["kp"], 0.0, _v["kd"], 1.0),
        "pd_at_rest": at_rest(_pd, pd_offset(_v["kp"], _v["d"]), window=_window),
        "pid_err": float(_pid["e"][-1]),
        "pid_at_rest": at_rest(_pid, 0.0, _v["d"], window=_window),
        "late": swing(_pid, _t_end - _window, _t_end),
        "swing_mid": swing(_pid, _t_end - 2.0 * _span, _t_end - _span),
        "swing_end": swing(_pid, _t_end - _span, _t_end),
        "i_end": float(_pid["i_term"][-1]),
        "bound": pid_ki_limit(_v["kp"], _v["kd"], 1.0),
        "re_max": _re,
        "verdict": "stable" if _re < -1e-9 else ("unstable" if _re > 1e-9 else "on the edge of stability"),
    }
    _shown = slice(0, None, 3)

    def _rows(run, key, curve):
        _vals = np.clip(run[key][_shown], -50.0, 50.0)   # an unstable loop leaves the frame; the clip keeps the SVG small
        return [{"t": float(_t), "y": float(_y), "curve": curve} for _t, _y in zip(run["t"][_shown], _vals)]

    _before = []
    if _v0 != _v:   # the widget keeps the old values only while a number is dragged
        _old = step_response(_v0["kp"], _v0["ki"], _v0["kd"], m=1.0, r=1.0, d=_v0["d"], t_end=_t_end, h=0.05)
        _before = [{"t": float(_t), "y": float(_y)} for _t, _y in zip(_old["t"], np.clip(_old["y"], -50.0, 50.0))]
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
            "before": _before,
            "tEnd": _t_end,
        },
        width=480,
        height=300,
    )
    _i_rows = _rows(_pid, "i_term", "I term")
    _force = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 48, marginRight: 16, marginTop: 24, marginBottom: 40,
            x: { domain: [0, tEnd], label: "time t (s)" },
            y: { domain: [bottom, top], grid: true, label: "force (N)" },
            color: { legend: true, domain: ["I term", "load d"], range: ["#a23b78", "#b45b1b"] },
            marks: [
                Plot.ruleY([0], { stroke: "#cccccc" }),
                Plot.line(load, { x: "t", y: "y", stroke: "curve", strokeWidth: 2, strokeDasharray: "6,4" }),
                Plot.line(rows, { x: "t", y: "y", stroke: "curve", strokeWidth: 2.2, clip: true }),
            ],
        })
        """,
        variables={
            "rows": _i_rows,
            "load": [{"t": 0.0, "y": _v["d"], "curve": "load d"}, {"t": _t_end, "y": _v["d"], "curve": "load d"}],
            "top": max(2.5, 1.6 * _v["d"], 1.1 * max(_row["y"] for _row in _i_rows)),
            "bottom": min(-0.5, 1.1 * min(_row["y"] for _row in _i_rows)),
            "tEnd": _t_end,
        },
        width=420,
        height=300,
    )
    _poly = r"$m s^2 + K_d s + K_p$, as $K_i = 0$" if _v["ki"] == 0.0 else r"$m s^3 + K_d s^2 + K_p s + K_i$"
    _table = mo.md(
        rf"""
        | Quantity | Formula | Value |
        |---|---|---|
        | PD offset | $e_\infty = d/K_p$ | {num(pid_result["offset"], 3)} m |
        | PD error at $t = {_t_end:.0f}$ s, simulation | $r - y$ | {num(pid_result["pd_err"], 3)} m |
        | PID error at $t = {_t_end:.0f}$ s, simulation | $r - y$ | {num(pid_result["pid_err"], 4)} m |
        | I term at $t = {_t_end:.0f}$ s | $K_i \int e\,dt$, at rest equal to $d$ | {num(pid_result["i_end"], 3)} N |
        | stability bound | $K_p K_d / m$ | {num(pid_result["bound"], 2)} |
        | largest real part of the poles | roots of {_poly} | {num(_re, 3)} 1/s |
        """
    )
    _caption = mo.md(
        "Left: the position under PID (blue) and under PD with the same $K_p$ and $K_d$ (dark gray). "
        "Teal: the reference. Gray dashed: PID before the drag. It shows only while you drag. "
        "Right: the I term (magenta) and the load $d$ (orange dashed). "
        "In a stable loop the I term settles at $d$. On the way it can overshoot."
    )
    mo.vstack([pid_loop, mo.hstack([_position, _force], justify="start", align="end", gap=1), _caption, _table], gap=0.6)
    return (pid_result,)


@app.cell(hide_code=True)
def _(mo, pid_loop, pid_result):
    _v = pid_loop.values
    _t_end, _window, _span = pid_result["t_end"], pid_result["window"], pid_result["span"]
    if not pid_result["pd_settles"]:
        _pd = "PD never settles here, because $K_d = 0$ leaves no damping."
    elif pid_result["pd_at_rest"]:
        _pd = (f"PD stops {num(pid_result['offset'], 3)} m short, as $d/K_p$ predicts. "
               f"At $t = {_t_end:.0f}$ s the simulation shows {num(pid_result['pd_err'], 3)} m.")
    else:
        _pd = (f"PD has not settled by $t = {_t_end:.0f}$ s: its error there is {num(pid_result['pd_err'], 3)} m. "
               f"At rest it stops $d/K_p = {num(pid_result['offset'], 3)}$ m short.")
    if _v["ki"] == 0.0:
        _pid = "With $K_i = 0$ there is no I term, so PID equals PD here."
    elif pid_result["verdict"] == "stable" and pid_result["pid_at_rest"]:
        _pid = (f"PID ends {num(pid_result['pid_err'], 4)} m from $r$. "
                f"Its I term holds {num(pid_result['i_end'], 3)} N against the load $d = {num(_v['d'], 1)}$ N.")
    elif pid_result["verdict"] == "stable":
        if pid_result["late"] >= 1e-3:
            _left = f"in the last {_window:.0f} s, $|e|$ still reaches {num(pid_result['late'], 3)} m."
        else:
            _left = f"its I term is at {num(pid_result['i_end'], 3)} N, not yet at $d = {num(_v['d'], 1)}$ N."
        _pid = (f"PID has not settled by $t = {_t_end:.0f}$ s: {_left} "
                rf"The slowest pole fades with the time constant $1/|\operatorname{{Re}}\, s| = {num(-1.0 / pid_result['re_max'], 0)}$ s.")
    elif pid_result["verdict"] == "unstable" and pid_result["swing_end"] > pid_result["swing_mid"]:
        _pid = (f"The PID swing grows. The largest $|e|$ is {num(pid_result['swing_mid'], 3)} m "
                f"from {_t_end - 2.0 * _span:.0f} to {_t_end - _span:.0f} s, "
                f"and {num(pid_result['swing_end'], 3)} m from {_t_end - _span:.0f} to {_t_end:.0f} s.")
    elif pid_result["verdict"] == "unstable":
        _pid = (f"The pole with the largest real part makes a swing grow by the factor "
                f"{num(math.exp(_span * pid_result['re_max']), 3)} every {_span:.0f} s. "
                f"Up to $t = {_t_end:.0f}$ s, parts of the error that fade still hide this growth.")
    else:
        _pid = "PID swings forever, because two poles lie on the imaginary axis."
    _gap = _v["ki"] - pid_result["bound"]
    _rule = "lies below" if _gap < -1e-9 else ("lies above" if _gap > 1e-9 else "equals")
    _wall = wall_example()["wall_error"]
    if _v["d"] > 0.0:
        _depth = _v["d"] / _v["kp"]
        _more = wall_force(_v["kp"], _depth + _wall) - wall_force(_v["kp"], _depth)
        _press = (rf"On a wall, PD presses with $d = {num(_v['d'], 1)}$ N when the set point lies $d/K_p = {num(_depth, 3)}$ m behind it. "
                  rf"A wall {100 * _wall:g} cm nearer adds $K_p \cdot {_wall:g}$ m $= {num(_more, 3)}$ N, "
                  rf"or {num(100 * _more / _v['d'], 1)} % of the force.")
    else:
        _press = "With $d = 0$ the set point lies on the wall, and PD presses with no force."
    mo.md(rf"""
    **Analogy.** Cruise control climbs a hill. With P alone, the car must lose some speed to get the extra push.
    The I term keeps adding throttle while any speed is missing.

    **Do.** Predict first, then drag to check:

    1. Halve $K_p$. What is the new PD offset?
    2. Double the load $d$. What is the PID error at the end?
    3. Raise $K_i$ above $K_p K_d / m$. Does the swing grow or fade?
    4. Read $d$ as the force on a wall. Halve $K_p$. How deep must the set point lie, and what does a wall error do?

    **Observe.** {_pd}
    {_pid}
    Now $K_i = {num(_v["ki"], 1)}$ {_rule} the bound $K_p K_d / m = {num(pid_result["bound"], 2)}$.
    The largest real part of the poles is ${num(pid_result["re_max"], 3)}$, so the loop is {pid_result["verdict"]}.
    {_press}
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
    So the readings put the noise $\sigma_D = \sqrt{{2}}\,K_d\,\sigma/\Delta t$ into the D term, but only $K_p\,\sigma$ into the P term.
    A faster loop makes the D noise larger, not smaller. In the loop the noise also pushes the mass, which adds a little more.

    The loop starts with the values of the lesson test `test_integral_term_removes_the_steady_state_error`.
    These are $K_p = {_loop["kp"]:.0f}$, $K_i = {_loop["ki"]:.0f}$, $K_d = {_loop["kd"]:.0f}$, the load $d = {_loop["d"]:.0f}$ and $m = {_loop["m"]:.0f}$.
    """)
    return


@app.cell(hide_code=True)
def _(TangleLatex, UNCERTAINTY, WEIGHT, mo):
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
                "dt": {"value": 0.01, "min_value": 0.002, "max_value": 0.05, "step": 0.001, "digits": 3, "color": WEIGHT},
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
    _band = d_term_noise(_v["kd"], _v["sigma"], _v["dt"])
    # Fresh noise for many runs of the plotted loop: about 60,000 D values in all, seeded.
    _steps = len(_clean["t"])
    _runs = max(1, 60_000 // _steps)
    _draws = np.random.default_rng(3).normal(0.0, 1.0, (_runs, _steps)) * _v["sigma"]
    noise_result = {
        "sigma": _v["sigma"],
        "sd": _band,
        "eps": _v["kd"] * _v["dt"] / (2.0 * _loop["m"]),
        "sd_loop": d_term_noise_in_loop(_v["kd"], _v["sigma"], _v["dt"], _loop["m"]),
        "sd_sim": float(np.std(loop_d_noise(_loop["kp"], _loop["ki"], _v["kd"], _v["dt"], _draws, m=_loop["m"]))),
        "runs": _runs,
        "sp": p_term_noise(_loop["kp"], _v["sigma"]),
        "ratio": d_to_p_noise_ratio(_loop["kp"], _v["kd"], _v["dt"]),
        "jitter": float(np.std(_noisy["y"] - _clean["y"])),
    }
    _before = []
    if _v0 != _v:   # the widget keeps the old values only while a number is dragged
        _clean0 = sampled_pid(_loop["kp"], _loop["ki"], _v0["kd"], _v0["dt"], **_common)
        _band0 = d_term_noise(_v0["kd"], _v0["sigma"], _v0["dt"])
        _before = [{"t": float(_t), "lo": float(_c - 2.0 * _band0), "hi": float(_c + 2.0 * _band0)}
                   for _t, _c in zip(_clean0["t"], _clean0["u"])]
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
            "before": _before,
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
                | D-term noise of the readings | $\sigma_D = \sqrt{{2}}\,K_d\,\sigma/\Delta t$ | {num(noise_result["sd"], 3)} N |
                | D-term noise in the loop, first order | $\sigma_D\sqrt{{1 + \varepsilon + \varepsilon^2}}$, $\varepsilon = K_d\Delta t/(2m)$ | {num(noise_result["sd_loop"], 3)} N |
                | D-term noise in the loop, simulation | $\operatorname{{std}}(D_k - D_k^{{\text{{no noise}}}})$, {noise_result["runs"]:,} runs of {_common["t_end"]:.0f} s | {num(noise_result["sd_sim"], 3)} N |
                | P-term noise | $\sigma_P = K_p\,\sigma$ | {num(noise_result["sp"], 4)} N |
                | ratio | $\sigma_D/\sigma_P = \sqrt{{2}}\,K_d/(K_p\,\Delta t)$ | {num(noise_result["ratio"], 1)} |
                | position jitter | $\operatorname{{std}}(y - y_{{\text{{no noise}}}})$ | {num(noise_result["jitter"], 4)} m |
                """
            ),
            mo.md(
                r"Orange: the motor force $u_k$ with sensor noise. Dark gray: $u_k$ without noise. "
                r"Orange band: $\pm 2\sigma_D$ around it. Gray dashed: the band before the drag. It shows only while you drag."
            ),
        ],
        gap=0.8,
    )
    mo.vstack([noise_loop, mo.hstack([_plot, _numbers], justify="start", align="center", gap=1.5)], gap=0.6)
    return (noise_result,)


@app.cell(hide_code=True)
def _(mo, noise_result):
    if noise_result["sigma"] > 0.0:
        _seen = (rf"Now $\sigma_D = {num(noise_result['sd'], 3)}$ N from the readings alone. "
                 rf"The noise also pushes the mass, with $\varepsilon = K_d\,\Delta t/(2m) = {num(noise_result['eps'], 3)}$. "
                 rf"To first order the loop then carries {num(noise_result['sd_loop'], 3)} N, "
                 rf"and a simulation of the loop gives {num(noise_result['sd_sim'], 3)} N. "
                 rf"The P term adds only {num(noise_result['sp'], 4)} N, "
                 rf"so the D term carries {num(noise_result['ratio'], 1)} times more noise. "
                 rf"The position moves only {num(noise_result['jitter'], 4)} m, because the mass smooths the fast pushes. "
                 "Many real controllers therefore filter the D term (Åström and Murray, PID chapter).")
    else:
        _seen = (r"Now $\sigma = 0$. Without sensor noise, the D term, the P term and the position carry no noise. "
                 "Real sensors always add some noise, so many real controllers filter the D term (Åström and Murray, PID chapter).")
    mo.md(rf"""
    **Analogy.** You judge the speed of a car from two photos taken a moment apart.
    A small position error in each photo makes a large speed error.

    **Do.** Predict first, then drag to check:

    1. Halve $\Delta t$. Does $\sigma_D$ halve or double?
    2. Double $\sigma$. What is the new $\sigma_D$?
    3. Set $K_d$ to 1. Predict $\sigma_D$. Is the D noise still larger than the P noise, and by how much?

    **Observe.** {_seen}
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    _drone = drone_attitude_cascade()
    _roll, _yaw = _drone["axes"]["roll"], _drone["axes"]["yaw"]
    _smooth = math.exp(-math.pi * _roll["zeta"] / math.sqrt(1.0 - _roll["zeta"] ** 2))
    _held = sampled_attitude_swing(_roll["inner"], _roll["outer"], _drone["rate_hz"], _drone["angle_hz"])
    _wall = wall_example()["wall_error"]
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

            The speed is zero at $t_k = k\pi/\omega_d$. There $e(t_k) = (-1)^k\, r\, e^{-\zeta\omega_n t_k}$.
            So the peaks lie on the peak curves $r\,(1 \pm e^{-\zeta\omega_n t})$, but between the peaks $|e|$ can rise above them.
            The bracket is one cosine with the amplitude $1/\sqrt{1-\zeta^2}$.
            So $|e(t)| \le r\,e^{-\zeta\omega_n t}/\sqrt{1-\zeta^2}$ at every time, and $|e|$ touches this bound.
            The first peak gives the peak time $t_p = \pi/\omega_d$ and the overshoot $e^{-\pi\zeta/\sqrt{1-\zeta^2}}$.

            Try $e = e^{st}$: the loop gives $m s^2 + K_d s + K_p = 0$.
            For $\zeta \ge 1$ both roots are real and negative, so the error has no peaks.
            The slower root sets the fade rate $\big(K_d - \sqrt{K_d^2 - 4K_p m}\big)/(2m)$.

            The controller starts after the jump of $r$, so $\dot e$ holds no spike at $t = 0$.
            `pid.py` does the same: its first derivative is 0.
            The function `expm` gives the exact solution of this linear loop for the plots.
            Tests: `test_expm_matches_the_rotation_closed_form`, `test_exact_steps_match_a_fine_rk4`,
            `test_overshoot_and_peak_time_match_a_fine_simulation`, `test_peaks_lie_on_the_peak_curves`,
            `test_response_crosses_the_peak_curves_inside_the_bound`, `test_overdamped_error_fades_at_the_slower_root`,
            `test_critical_damping_ends_the_overshoot`.
            """),
            "Derivation: PD as a chain of two loops": mo.md(rf"""
            Put $v_c = (K_p/K_d)\,e$ into $u = K_d\,(v_c - \dot y)$. With $\dot e = -\dot y$ this gives $u = K_p e + K_d \dot e$.
            Name the two rates $\omega_i = K_d/m$ and $\omega_o = K_p/K_d$. Then $K_p/m = \omega_i \omega_o$ and $K_d/m = \omega_i$, so

            $$\zeta = \frac{{K_d}}{{2\sqrt{{K_p m}}}} = \frac12\sqrt{{\frac{{\omega_i}}{{\omega_o}}}}.$$

            With a perfect inner loop $\dot y = v_c$, and the error fades as $e^{{-\omega_o t}}$ without a swing.
            A slow inner loop lags behind its command, and the swing starts.
            The X2 drone lesson has this chain on each axis.
            Its rate loop makes the body rate follow its command at the rate $K$.
            That is $K = {_roll["inner"]:g}$ 1/s for roll and pitch, and ${_yaw["inner"]:g}$ 1/s for yaw.
            The attitude loop commands $\omega = -k\,e_R$, about $-k\theta$ for a small angle $\theta$.
            Its gains are $k = {_roll["outer"]:g}$ 1/s for roll and pitch, and ${_yaw["outer"]:g}$ 1/s for yaw.
            So $\ddot\theta = K\,(-k\theta - \dot\theta)$, and $\zeta = \tfrac12\sqrt{{K/k}}$.
            This gives $\zeta = {_roll["zeta"]:.2f}$ for roll and pitch, and ${_yaw["zeta"]:.2f}$ for yaw.
            The model leaves out the motor lag, the delay and the sampling.
            The lesson runs the rate loop at {_drone["rate_hz"]:g} Hz and the attitude loop at {_drone["angle_hz"]:g} Hz.
            Each loop holds its output until its next tick.
            With these holds a roll step swings {100 * _held:.1f} % past zero. The continuous loop swings {100 * _smooth:.1f} %.
            The holds act like a delay, and a delay adds swing.
            The test `test_pd_is_a_cascade_of_two_loops` runs the two loops as written and checks $\zeta$ and both swings.
            """),
            "Derivation: the PD offset and the PID stability rule": mo.md(r"""
            With the load, $m\ddot y = K_p e + K_i \int e\,dt + K_d \dot e - d$. At rest $\ddot y = \dot y = 0$.
            Without I, this leaves $K_p e - d = 0$, so $e_\infty = d/K_p$.
            With I, put $\ddot y = -\ddot e$ and take one more time derivative. The constant $d$ drops out:

            $$m\,\frac{d^3 e}{dt^3} + K_d\,\frac{d^2 e}{dt^2} + K_p\,\frac{de}{dt} + K_i\,e = 0.$$

            Try $e = e^{st}$. Each time derivative gives one factor $s$, so $m s^3 + K_d s^2 + K_p s + K_i = 0$.
            Its roots are the poles. Each pole adds a term $e^{st}$ to $e(t)$, and this term fades only when $\operatorname{Re} s < 0$.
            With $K_i = 0$ the I state does not act on $y$, so only the roots of $m s^2 + K_d s + K_p$ matter.

            The Routh-Hurwitz test for a cubic $a_3 s^3 + a_2 s^2 + a_1 s + a_0$ with $a_3 > 0$ reads as follows.
            All roots lie in the left half plane exactly when all $a_i > 0$ and $a_2 a_1 > a_3 a_0$.
            Here this gives $K_d K_p > m K_i$.
            At the bound the cubic factors as $(s^2 + K_p/m)(m s + K_d)$, so two poles sit at $s = \pm j\omega_n$.
            There the swing $e = A\cos\omega_n t$ has $\int e\,dt = -\dot e/\omega_n^2$.
            So the I term acts like the damping $-K_i/\omega_n^2 = -K_i m/K_p$. At the bound it cancels $K_d$ exactly.

            At rest the integral stops changing, so $e = 0$. The force balance then leaves $K_i \int e\,dt = d$.
            On the way the I term can rise above $d$.
            Tests: `test_pd_offset_equals_load_over_kp`, `test_integral_term_holds_the_load`, `test_routh_hurwitz_rule_matches_the_poles`,
            `test_bound_puts_two_poles_on_the_imaginary_axis`, `test_rest_check_and_swing_follow_the_poles`.
            """),
            "Derivation: PD against a wall": mo.md(rf"""
            A rigid wall stands at $y_w$, and the set point lies at $r = y_w + \Delta$.
            The mass comes to rest on the wall, so $\dot y = 0$ and $y = y_w$. The D term is zero there.
            The wall pushes back with the force that balances the P term:

            $$F = K_p\,(r - y_w) = K_p\,\Delta.$$

            A wall at $y_w + \delta$ gives $F = K_p\,(\Delta - \delta)$. So each metre of wall error changes $F$ by $K_p$.
            For a fixed force a soft spring needs the long depth $\Delta = F/K_p$.
            The same wall error then changes $F$ only by the share $\delta/\Delta$.
            The widget of section 2 uses $\delta = {_wall:g}$ m.
            A real wall is a stiff spring $k_w$ in series with $K_p$, so $F = K_p \Delta\, k_w/(K_p + k_w)$.
            An I term would need $e = 0$ at rest, and the wall does not allow that. The integral grows, and with it the force.
            CompVLA writes this law in six dimensions: $F = -K\,(x - x_v) - D\,\dot x_e$.
            Here $x_v$ is the virtual target, $\dot x_e$ the speed error, and $D = 2\sqrt{{K}}$ for a unit inertia.
            The test `test_pd_presses_a_wall_with_kp_times_depth` presses a soft and a stiff spring with the same force.
            """),
            "Derivation: the noise of a difference": mo.md(r"""
            In the sampled loop $e_k = r - y_k - n_k$, so $e_k - e_{k-1} = -(y_k - y_{k-1}) - (n_k - n_{k-1})$.
            For independent readings the variances add: $\operatorname{Var}(n_k - n_{k-1}) = \sigma^2 + \sigma^2 = 2\sigma^2$.
            The readings alone thus give $\sigma_D = \sqrt{2}\,K_d\,\sigma/\Delta t$, and the P term gives $\sigma_P = K_p\,\sigma$.
            Their ratio $\sqrt{2}\,K_d/(K_p\,\Delta t)$ does not depend on $\sigma$.

            The noise also pushes the mass, so $y_k - y_{k-1}$ carries noise too. To first order only the D pushes count.
            The push of step $j$ changes the speed by $-K_d\,(n_j - n_{j-1})/m$.
            Apart from a start term, these changes add up to $-K_d\, n_{k-1}/m$.
            Within one step the mass then moves by $-\varepsilon\,(n_{k-1} + n_{k-2})$, with $\varepsilon = K_d\,\Delta t/(2m)$.
            So $e_k - e_{k-1}$ carries the noise $-n_k + (1 + \varepsilon)\,n_{k-1} + \varepsilon\,n_{k-2}$.
            Its variance is $2\sigma^2(1 + \varepsilon + \varepsilon^2)$, so the D term of the loop carries about $\sigma_D\sqrt{1 + \varepsilon + \varepsilon^2}$.
            On the sliders of section 3 this rule lies within 2 % of a simulation of the loop.
            Without noise, the sampled loop follows the continuous loop. Its error shrinks in proportion to $\Delta t$.
            Tests: `test_derivative_noise_matches_monte_carlo`, `test_loop_d_noise_is_the_noisy_minus_the_clean_d_term`,
            `test_loop_raises_the_d_noise_as_derived`, `test_sampled_loop_approaches_the_continuous_loop`.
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
            The lesson test `test_integral_term_removes_the_steady_state_error` in [`fundamentals/closed_loop/README.md`](../../fundamentals/closed_loop/README.md) shows the PD offset.
            For the stability rule, read the Routh test in Franklin, Powell and Emami-Naeini, section 3.6.
            The PID chapter of Åström and Murray, *Feedback Systems*, explains integral action in more depth.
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
