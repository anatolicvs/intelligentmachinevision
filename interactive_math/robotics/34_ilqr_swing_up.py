# /// script
# requires-python = ">=3.11"
# dependencies = ["marimo>=0.23.3", "wigglystuff==0.6.2", "numpy"]
# ///

import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")

with app.setup:
    import numpy as np

    # the swing-up of third_party/pora-exercises/ch03/exercises/cartpole_iterative_lqr.ipynb: masses, length, gravity, time step, horizon, cost
    mp, mc, L, g, dt, N = 2.0, 10.0, 1.0, 9.81, 0.1, 99
    Q, R, QN, s_goal = np.diag([10.0, 10.0, 2.0, 2.0]), 1e-2 * np.eye(1), 1e2 * np.eye(4), np.array([0.0, np.pi, 0.0, 0.0])
    # the drive of third_party/pora-exercises/ch03/exercises/unicycle_trajectory_tracking.ipynb: states (x, y, v, th), final time, noise
    s_0, s_f, t_f, noise_scale = (0.0, 0.0, 0.5, -np.pi / 2), (5.0, 5.0, 0.5, -np.pi / 2), 25.0, np.sqrt(0.2)


@app.function
def fd(s, u):
    # from cartpole_utils.py beside the notebook: cartpole_dynamics inside the Euler step `fd`; s = [x, θ, dx, dθ], also in batches
    θ, dx, dθ, F = s[..., 1], s[..., 2], s[..., 3], u[..., 0]
    sinθ, cosθ = np.sin(θ), np.cos(θ)
    h = mc + mp * sinθ**2
    ds = [dx, dθ, (mp * sinθ * (L * dθ**2 + g * cosθ) + F) / h,
          -((mc + mp) * g * sinθ + mp * L * dθ**2 * sinθ * cosθ + F * cosθ) / (h * L)]
    return s + dt * np.stack(ds, axis=-1)


@app.function
def linearize(f, s, u, eps=1e-6):
    # from fundamentals/closed_loop/systems.py: central differences, here for all steps of a plan in one call (notebook: jax.jacobian)
    z, n = np.hstack([s, u]), s.shape[1]
    d = eps * np.eye(z.shape[1])[:, None]
    J = ((f((z + d)[..., :n], (z + d)[..., n:]) - f((z - d)[..., :n], (z - d)[..., n:])) / (2 * eps)).transpose(1, 2, 0)
    return J[..., :n], J[..., n:]


@app.function
def backward_pass(s_bar, u_bar):
    # from the notebook, discreteIterativeLQR.solve: the affine LQR recursion along the plan (book, equations 3.29 to 3.31)
    A, B = linearize(fd, s_bar[:-1], u_bar)
    Y, y, drop = np.zeros((N, 1, 4)), np.zeros((N, 1)), 0.0
    P, p = QN, QN @ (s_bar[-1] - s_goal)
    for k in reversed(range(N)):
        hx, hu = Q @ (s_bar[k] - s_goal) + A[k].T @ p, R @ u_bar[k] + B[k].T @ p
        Hxx, Hxu, Huu = Q + A[k].T @ P @ A[k], A[k].T @ P @ B[k], R + B[k].T @ P @ B[k]
        Y[k], y[k] = np.linalg.solve(Huu, Hxu.T), np.linalg.solve(Huu, hu)
        P, p, drop = Hxx - Hxu @ Y[k], hx - Hxu @ y[k], drop + 0.5 * hu @ y[k]  # drop: what the model expects to save (β, equation 3.31)
    return Y, y, drop


@app.function
def forward_pass(s_bar, u_bar, Y, y, alpha=1.0, s0=None):
    # the forward pass of the notebook (book, equation 3.48) with the step length of fundamentals/closed_loop/ilqr.py
    s, u = [s_bar[0] if s0 is None else s0], []
    for k in range(N):
        u.append(u_bar[k] - alpha * y[k] - Y[k] @ (s[k] - s_bar[k]))
        s.append(fd(s[k], u[k]))
    s, u, e = np.array(s), np.array(u), np.array(s) - s_goal
    return s, u, 0.5 * (np.sum(e[:-1] @ Q * e[:-1]) + np.sum(u @ R * u) + e[-1] @ QN @ e[-1])  # cost: book, equation 3.64


@app.function
def ilqr(eps=1e-3, max_iters=1000):
    # the loop of discreteIterativeLQR.solve: start with zero force, stop when no force changes by more than eps
    Y, y = np.zeros((N, 1, 4)), np.zeros((N, 1))
    plans = [forward_pass(np.zeros((N + 1, 4)), y, Y, y)]
    for _ in range(max_iters):
        Y, y, drop = backward_pass(*plans[-1][:2])
        plans.append(forward_pass(*plans[-1][:2], Y, y))
        if np.max(np.abs(plans[-1][1] - plans[-2][1])) < eps:
            break
    return plans, Y, y


@app.function
def compute_traj_coeffs(s_0, s_f, t_f):
    # from the unicycle notebook: position and velocity at both ends fix a cubic for x (column 0) and one for y (column 1)
    M = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [1, t_f, t_f**2, t_f**3], [0, 1, 2 * t_f, 3 * t_f**2]])
    (x0, y0, v0, th0), (xf, yf, vf, thf) = s_0, s_f
    return np.linalg.solve(M, [[x0, y0], [v0 * np.cos(th0), v0 * np.sin(th0)], [xf, yf], [vf * np.cos(thf), vf * np.sin(thf)]])


@app.function
def compute_control(coeffs, t, s, k):
    # from the notebook, TrajectoryTracker.compute_control with kpx = kpy = kdx = kdy = k (book, equations 3.7 and 3.6)
    x, y, v, th = s
    z_d, dz_d, ddz_d = (np.array(row) @ coeffs for row in ([1, t, t**2, t**3], [0, 1, 2 * t, 3 * t**2], [0, 0, 2, 6 * t]))
    w = ddz_d + k * (z_d - [x, y]) + k * (dz_d - [v * np.cos(th), v * np.sin(th)])
    v = v if abs(v) >= 1e-4 else 1e-4  # V_THRES of the notebook: J has no inverse at v = 0
    return w @ [np.cos(th), np.sin(th)], np.clip(w @ [-np.sin(th), np.cos(th)] / v, -1, 1)  # (a, om) = J⁻¹ w, with om_max = 1


@app.function
def simulate_unicycle(coeffs, k, seed=0, steps=500):
    # from unicycle_utils.py, simulate_unicycle: noise on the speed and on the turn rate, held for one step; the seed is ours
    noise = noise_scale * np.random.default_rng(seed).standard_normal((steps, 2))
    h, traj = t_f / steps, [np.array(s_0)]
    for i in range(steps):
        a, om = compute_control(coeffs, i * h, traj[-1], k)
        v, th = traj[-1][2] + noise[i, 0] + 0.5 * h * a, traj[-1][3] + 0.5 * h * (om + noise[i, 1])  # in the middle of the step
        traj.append(traj[-1] + h * np.array([v * np.cos(th), v * np.sin(th), a, om + noise[i, 1]]))  # the notebook calls odeint
    return np.array(traj)


@app.function
def test_ilqr_repeats_the_lesson_and_only_feedback_survives_a_push():
    plans, Y, y = ilqr()
    (s_bar, u_bar, _), costs = plans[-1], [cost for _, _, cost in plans]
    # fundamentals/closed_loop/README.md, section 7, table: 177 iterations, cost 5379 at the start and 1224 at the end
    assert len(plans) - 1 == 177 and round(costs[0]) == 5379 and round(costs[-1]) == 1224
    assert np.all(np.diff(costs) < 0)  # the full step lowers the cost in each iteration
    def miss(push, Y, y):  # distance of the pole from upright at the end
        return abs(forward_pass(s_bar, u_bar, Y, y, s0=np.array([0, 0, 0, push]))[0][-1, 1] - np.pi)
    assert miss(0.0, 0 * Y, 0 * y) < 1e-4 and miss(0.1, 0 * Y, 0 * y) > 1.0  # the replay holds the pole only without a push
    assert all(miss(push, Y, y) < 1e-3 for push in np.arange(-3, 3.01, 0.1))


@app.function
def test_the_model_is_right_for_a_short_step_and_wrong_for_a_long_step():
    s, u, old = forward_pass(np.zeros((N + 1, 4)), np.zeros((N, 1)), np.zeros((N, 1, 4)), np.zeros((N, 1)))
    Y, y, drop = backward_pass(s, u)
    new = [forward_pass(s, u, Y, y, alpha)[2] for alpha in (0.01, 1.0, 1.5)]
    assert abs((old - new[0]) / ((2 * 0.01 - 0.01**2) * drop) - 1) < 0.01  # a short step gives the drop that the model expects
    assert new[1] < old < new[2]  # the full step lowers the cost, a step 1.5 times as long raises it


@app.function
def test_flat_tracking_repeats_the_table_of_the_lesson():
    coeffs = compute_traj_coeffs(s_0, s_f, t_f)
    assert np.allclose(np.array([[1, t_f, t_f**2, t_f**3], [0, 1, 2 * t_f, 3 * t_f**2]]) @ coeffs, [[5, 5], [0, -0.5]])  # the cubic ends in s_f
    # fundamentals/closed_loop/README.md, section 5, table: closed loop with kp = kd = 2, 5 noise seeds, 0.04 m to 0.21 m to the goal
    miss = [np.hypot(*(simulate_unicycle(coeffs, 2.0, seed)[-1, :2] - 5)) for seed in range(5)]
    assert round(min(miss), 2) == 0.04 and round(max(miss), 2) == 0.21


@app.cell(hide_code=True)
def _():
    import marimo as mo
    from wigglystuff import ObservablePlot, TangleLatex

    plans, Y, y = ilqr()  # the whole solve runs once; a drag below runs the model once or twice
    coeffs = compute_traj_coeffs(s_0, s_f, t_f)
    ref = np.vander(np.linspace(0, t_f, 501), 4, increasing=True) @ coeffs  # the planned positions at the 501 time points
    return ObservablePlot, TangleLatex, Y, coeffs, mo, plans, ref, y


@app.cell(hide_code=True)
def _(TangleLatex, mo, plans):
    (_s, _u, _old), _alphas = plans[0], np.linspace(0, 2, 41)  # the plan "no force" and each position of the control below
    _Y, _y, _drop = backward_pass(_s, _u)
    curves = {"old": _old, "real": [[a, forward_pass(_s, _u, _Y, _y, a)[2]] for a in _alphas],
              "model": [[a, _old - (2 * a - a * a) * _drop] for a in _alphas]}
    step = mo.ui.anywidget(TangleLatex(
        latex=r"u_k = \bar u_k - \note{alpha}{\tangle{alpha}}\,y_k - Y_k\,(s_k - \bar s_k)", notes={"alpha": "step length"},
        parameters={"alpha": {"value": 1.0, "min_value": 0.0, "max_value": 2.0, "step": 0.05, "digits": 2, "color": "#a23b78"}}, theme="light"))
    mo.vstack([mo.md(rf"""
    # Iterative LQR and flat tracking

    A pole hangs from a cart on a track. The cart must swing the pole up and hold it there.
    LQR ([chapter 15](15_lqr.py)) needs a linear model. No single linear model describes this swing.
    Iterative LQR (iLQR) makes a new linear model around each plan and improves the plan step by step.
    Source: [Principles of Robot Autonomy, chapter 3](https://porabook.com/book/closed-loop-control/), section 3.3.3 and Problem 3.

    ## 1. One iteration: how far to trust the backward pass

    The scene is [`third_party/pora-exercises/ch03/exercises/cartpole_iterative_lqr.ipynb`](https://github.com/StanfordASL/pora-exercises/blob/main/ch03/exercises/cartpole_iterative_lqr.ipynb).
    The state $s$ holds the cart position, the pole angle $\theta$ and their two rates. The pole hangs at $\theta = 0$ and is upright at $\theta = \pi$.
    The control $u$ is the force on the cart. A plan has {N} forces $\bar u_k$, one for each step of {dt} s. The states $\bar s_k$ follow from them.
    The goal is upright and at rest. The cost is a sum of squares: distance to the goal at each step, force, distance at the end.

    iLQR starts with the plan "no force": the pole hangs, and the cost is {_old:.0f}. Each iteration has two passes.
    The backward pass linearizes the model along the plan and solves that LQR problem (book, equation 3.31).
    It returns an offset $y_k$ and a gain $Y_k$ for each step. The book names them $k_t$ and $K_t$.
    The forward pass runs the nonlinear model with the new law (book, equation 3.48).
    A step length $\alpha$ scales the offset, as in [`fundamentals/closed_loop/ilqr.py`](../../fundamentals/closed_loop/ilqr.py):
    """), step, mo.md(r"The linear model of the backward pass expects the lowest cost at $\alpha = 1$ (the $\beta$ of equation 3.31). "
                      r"Where is the lowest cost of the nonlinear model: below 1, at 1 or above 1? Decide, then drag $\alpha$.")])
    return curves, step


@app.cell(hide_code=True)
def _(ObservablePlot, curves, mo, step):
    _now = curves["real"][round(20 * step.values["alpha"])]
    _plot = ObservablePlot("""
        Plot.plot({ width, height, marginLeft: 60, marginBottom: 45, style: { fontSize: "15px" },
            x: { label: "step length α" }, y: { grid: true, label: "cost of the new plan" },
            marks: [
                Plot.ruleY([old], { stroke: "#444444", strokeWidth: 2 }),
                Plot.line(model, { stroke: "#666666", strokeWidth: 2.5, strokeDasharray: "6,5" }),
                Plot.line(real, { stroke: "#246bce", strokeWidth: 3.5 }),
                Plot.dot([now], { fill: "#246bce", r: 8 }),
            ] })
        """, variables={**curves, "now": _now}, width=620, height=300)
    mo.vstack([_plot, mo.md(f"With $\\alpha$ = {_now[0]:.2f} the new plan costs {_now[1]:.0f} (dot). The old plan costs {curves['old']:.0f} (line). "
                            "The model expects the dashed curve.")])
    return


@app.cell(hide_code=True)
def _(TangleLatex, curves, mo, plans):
    _best = min(curves["real"], key=lambda point: point[1])[0]
    _up = dt * np.argmax(np.abs(plans[-1][0][:, 1] - np.pi) < 0.1)  # when the last plan comes within 0.1 rad of upright
    push = mo.ui.anywidget(TangleLatex(
        latex=r"u_k = \bar u_k - y_k - Y_k\,(s_k - \bar s_k), \qquad \dot\theta_0 = \note{push}{\tangle{push}}", notes={"push": "push in rad/s"},
        parameters={"push": {"value": 0.0, "min_value": -3.0, "max_value": 3.0, "step": 0.1, "digits": 1, "color": "#b45b1b"}}, theme="light"))
    mo.vstack([mo.accordion({"Answer": mo.md(f"""
    Below 1: the lowest cost is near $\\alpha$ = {_best:.2f}. With $\\alpha = 1.5$ the new plan costs {curves['real'][30][1]:.0f}, more than the old plan.
    The model is right only near the old plan. A line search guards against a step that is too long.
    It tries $\\alpha = 1$ and halves the step until the cost falls (`ilqr.py`; book, section 3.3.3, practical considerations).
    In this swing-up the full step lowers the cost in each iteration. The loop of the notebook takes the full step each time.
    """)}), mo.md(rf"""
    ## 2. A push: replay against feedback

    The loop repeats the two passes until the forces stop changing: here {len(plans) - 1} iterations.
    The last plan costs {plans[-1][2]:.0f}. Its pole is within 0.1 rad of upright after {_up:.1f} s.
    A replay sends the planned forces $\bar u_k$ and never looks at the state: open loop. Feedback uses the full law: closed loop.
    Before the start, a push gives the pole the angular velocity $\dot\theta_0$. The plan does not know it.
    """), push, mo.md("Take a small push of 0.1 rad/s. Which of the two still holds the pole upright at the end? Decide, then drag the push.")])
    return (push,)


@app.cell(hide_code=True)
def _(ObservablePlot, Y, mo, plans, push, y):
    _s0, _t = np.array([0.0, 0.0, 0.0, push.values["push"]]), dt * np.arange(N + 1)
    _replay = forward_pass(*plans[-1][:2], 0 * Y, 0 * y, s0=_s0)[0][:, 1]
    _closed = forward_pass(*plans[-1][:2], Y, y, s0=_s0)[0][:, 1]
    _plot = ObservablePlot("""
        Plot.plot({ width, height, marginLeft: 50, marginBottom: 45, style: { fontSize: "15px" },
            x: { label: "time in s" }, y: { domain: [-2, 4.5], grid: true, label: "pole angle θ in rad" },
            marks: [
                Plot.ruleY([Math.PI], { stroke: "#147a68", strokeWidth: 2.5 }),
                Plot.line(plan, { stroke: "#666666", strokeWidth: 2.5, strokeDasharray: "6,5" }),
                Plot.line(replay, { stroke: "#b45b1b", strokeWidth: 3, clip: true }),
                Plot.line(closed, { stroke: "#246bce", strokeWidth: 3.5 }),
            ] })
        """, variables={"plan": np.c_[_t, plans[-1][0][:, 1]].tolist(), "replay": np.c_[_t, _replay].tolist(),
                        "closed": np.c_[_t, _closed].tolist()}, width=620, height=300)
    mo.vstack([_plot, mo.md(f"At the end the angle of the replay (orange) is {abs(_replay[-1] - np.pi):.1f} rad away from π (green), full turns included. "
                            f"With feedback (blue) it is {abs(_closed[-1] - np.pi):.3f} rad away. The dashed line is the plan.")])
    return


@app.cell(hide_code=True)
def _(TangleLatex, mo):
    _growth = np.abs(np.linalg.eigvals(linearize(fd, s_goal[None], np.zeros((1, 1)))[0][0])).max()
    gain = mo.ui.anywidget(TangleLatex(
        latex=r"w = \ddot z_d + \note{k}{\tangle{k}}\,(z_d - z) + \tangle{k}\,(\dot z_d - \dot z)", notes={"k": "gain"},
        parameters={"k": {"value": 2.0, "min_value": 0.0, "max_value": 4.0, "step": 0.1, "digits": 1, "color": "#a23b78"}}, theme="light"))
    mo.vstack([mo.accordion({"Answer": mo.md(f"""
    Only the feedback. Upright is an unstable point. In the linear model there, the unstable part of an error grows {_growth:.2f} times in each step.
    The replay cannot see the error. The gains push the state back to the plan.
    The notebook has no push. It runs the plan on the continuous-time cart-pole, not on the Euler model of the plan.
    That small difference is enough: the replay fails and the feedback holds the pole (book, Problem 3).
    """)}), mo.md(r"""
    ## 3. Flat tracking: feedback without an optimization

    The unicycle of [`third_party/pora-exercises/ch03/exercises/unicycle_trajectory_tracking.ipynb`](https://github.com/StanfordASL/pora-exercises/blob/main/ch03/exercises/unicycle_trajectory_tracking.ipynb)
    has the state $(x, y, v, \theta)$. Its controls are the acceleration $a$ and the turn rate $\omega$.
    It is differentially flat: the position $z = (x, y)$ and its derivatives fix the state and the controls (book, section 3.1.2).
    So the plan is a curve $z_d(t)$, here one cubic polynomial for $x$ and one for $y$.
    The acceleration $\ddot z$ of the robot is a virtual control $w$ with $(a, \omega) = J(\theta, v)^{-1}\,w$ (book, equation 3.6). A PD law sets $w$ (equation 3.7):
    """), gain, mo.md("The notebook adds noise to the speed and to the turn rate in each step. Its gain is $k = 2$. "
                      "Does twice that gain halve the distance to the plan? Decide, then drag $k$.")])
    return (gain,)


@app.cell(hide_code=True)
def _(ObservablePlot, coeffs, gain, mo, ref):
    _traj = simulate_unicycle(coeffs, gain.values["k"])
    _away = np.hypot(*(_traj[:, :2] - ref).T)
    _plot = ObservablePlot("""
        Plot.plot({ width, height, aspectRatio: 1, marginLeft: 50, marginBottom: 45, style: { fontSize: "15px" },
            x: { domain: [-1.5, 6.5], label: "x in m" }, y: { domain: [-1.5, 6.5], label: "y in m" },
            marks: [
                Plot.line(ref, { stroke: "#666666", strokeWidth: 2.5, strokeDasharray: "6,5" }),
                Plot.line(path, { stroke: "#246bce", strokeWidth: 3 }),
                Plot.dot([[5, 5]], { symbol: "star", fill: "#147a68", r: 10 }),
            ] })
        """, variables={"ref": ref.tolist(), "path": _traj[:, :2].tolist()}, width=620, height=420)
    mo.vstack([_plot, mo.md(f"On average the robot (blue) is {_away.mean():.3f} m from its planned position on the dashed path. It ends {_away[-1]:.3f} m from the goal, the star.")])
    return


@app.cell(hide_code=True)
def _(coeffs, mo, ref):
    _mean = [np.hypot(*(simulate_unicycle(coeffs, k)[:, :2] - ref).T).mean() for k in (0.0, 2.0, 4.0)]
    mo.accordion({"Answer": mo.md(f"""
    No. All three runs here use the noise of the plot, one seed. The mean distance to the planned position is {_mean[0]:.3f} m without correction. It is {_mean[1]:.3f} m with $k = 2$ and {_mean[2]:.3f} m with $k = 4$.
    The speed noise has a standard deviation of {noise_scale:.2f} m/s. The robot itself starts with {s_0[2]} m/s.
    Five noise seeds with $k = 2$ end 0.04 m to 0.21 m from the goal ([`fundamentals/closed_loop/README.md`](../../fundamentals/closed_loop/README.md), section 5).
    """)})
    return


if __name__ == "__main__":
    app.run()
