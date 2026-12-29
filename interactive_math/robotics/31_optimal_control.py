# /// script
# requires-python = ">=3.11"
# dependencies = ["marimo>=0.23.3", "wigglystuff==0.6.2", "numpy", "scipy"]
# ///

import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")

with app.setup:
    import numpy as np
    from scipy.integrate import solve_bvp, solve_ivp
    from scipy.optimize import Bounds, minimize

    # the scene of third_party/pora-exercises/ch02/zermelos_problem.ipynb: target (M, ell), boat speed v, final time t_f, N steps
    M, v, ell, t_f, N = 10, 1, 5, 10, 20


@app.function
def flow(y):
    # the current of the same notebook: zero at both banks, 0.35 in the middle
    return 0.35 / (ell**2 / 4) * y * (ell - y)


@app.function
def rollout(u, t_f):
    # the `dynamics` and `cost` lines of zermelo_direct_shooting: forward Euler steps, cost = sum of h u²
    h = t_f / len(u)
    x, y = [0.0], [0.0]
    for ui in u:
        x.append(x[-1] + h * (v * np.cos(ui) + flow(y[-1])))
        y.append(y[-1] + h * v * np.sin(ui))
    return np.array(x), np.array(y), h * np.sum(np.square(u))


@app.function
def zermelo_direct_shooting(t_f, N, u_max=1.0):
    # from the same notebook, cut: the N headings are the unknowns, the start guess is the heading 0.5 u_max
    def inequality_constraints(u):  # each entry >= 0: inside the river at each step, at the target at the end
        x, y, _ = rollout(u, t_f)
        return np.concatenate([x[1:], y[1:], M - x[1:], ell - y[1:], [x[-1] - M, y[-1] - ell]])

    return minimize(lambda u: np.sum(t_f / N * np.square(u)), 0.5 * u_max * np.ones(N), bounds=Bounds(-u_max, u_max),
                    constraints={"type": "ineq", "fun": inequality_constraints}, options={"maxiter": 1000}).x


@app.function
def g(t, z):
    # from third_party/pora-exercises/ch02/tpbvp.ipynb: the dynamics ż = g(z, t)
    return np.vstack((z[1], -z[0]))


@app.function
def l(z0, zf):
    # same notebook: the boundary conditions in standard form l(z0, zf) = 0
    return np.array([z0[0], zf[0] + 2])


@app.function
def free_final_time_double_integrator(t, z, β=1):
    # from third_party/pora-exercises/ch02/free_final_time_optimal_control.ipynb: z = [x1, x2, p1, p2, tf] over τ = t / tf
    x1, x2, p1, p2, tf = z
    u = -p2 / β
    return tf * np.array([x2, u, np.zeros_like(t), -p1, np.zeros_like(t)])


@app.function
def free_final_time_double_integrator_bcs(z0, zf, α=1, β=1):
    # same notebook: rest at x = 10, rest at x = 0, and the condition of the free final time
    x1_0, x2_0, p1_0, p2_0, tf_0 = z0
    x1_f, x2_f, p1_f, p2_f, tf_f = zf
    u_f = -p2_f / β
    return np.array([x1_0 - 10, x2_0, x1_f, x2_f, 0.5 * β * u_f**2 + p1_f * x2_f + p2_f * u_f + α * tf_f])


@app.function
def free_final_time(α=1, β=1, N=20):
    # the solve cell of the same notebook. Returns tf, the times, x and the control effort ∫ ½ β u² dt.
    tau = np.linspace(0, 1, N + 1)
    guess = np.array([np.linspace(10, 0, N + 1), np.zeros(N + 1), np.zeros(N + 1), np.zeros(N + 1), np.ones(N + 1)])
    sol = solve_bvp(lambda t, z: free_final_time_double_integrator(t, z, β),
                    lambda z0, zf: free_final_time_double_integrator_bcs(z0, zf, α, β), tau, guess)
    tf, tau = sol.y[-1, 0], np.linspace(0, 1, 101)
    x, u = sol.sol(tau)[0], -sol.sol(tau)[3] / β
    return tf, tf * tau, x, tf * np.mean(0.5 * β * (u[1:] ** 2 + u[:-1] ** 2) / 2)


@app.function
def test_shooting_reaches_the_target_and_one_heading_does_not():
    x, y, cost = rollout(zermelo_direct_shooting(t_f, N), t_f)
    assert np.allclose([x[-1], y[-1]], [M, ell], atol=1e-4)
    assert abs(cost - 3.6778) < 1e-3  # `fun` in the output of the shooting cell of zermelos_problem.ipynb
    x, y, _ = rollout(np.full(N, np.arcsin(ell / (v * t_f))), t_f)  # the constant heading that ends on the far bank
    assert abs(y[-1] - ell) < 1e-9 and x[-1] - M > 0.9


@app.function
def test_the_slope_of_solve_bvp_shoots_to_the_end_value():
    slope = solve_bvp(g, l, np.linspace(0, 4, 5), np.zeros((2, 5))).sol(0.0)[1]  # the call of tpbvp.ipynb
    assert abs(slope + 2 / np.sin(4)) < 1e-3  # the exact solution is z1 = slope sin(t)
    assert abs(solve_ivp(g, (0, 4), [0.0, slope], vectorized=True, rtol=1e-8).y[0, -1] + 2) < 1e-3


@app.function
def test_free_final_time_equals_the_notebook_and_a_closed_form():
    assert abs(free_final_time(1)[0] - 4.4777) < 1e-4  # "Computed optimal final time" in the output of the notebook
    # Second way: for a fixed tf the least effort is 600 β / tf³, so ½ α tf² + 600 β / tf³ is lowest at tf⁵ = 1800 β / α.
    for α in (0.2, 1, 4, 8):
        tf, t, x, effort = free_final_time(α)
        assert abs(tf - (1800 / α) ** 0.2) < 1e-3 and abs(effort - 600 / tf**3) < 1e-2 * effort
        assert abs(x[0] - 10) < 1e-6 and abs(x[-1]) < 1e-6


@app.cell(hide_code=True)
def _():
    import marimo as mo
    from wigglystuff import ObservablePlot, TangleLatex

    best = rollout(zermelo_direct_shooting(t_f, N), t_f)  # path and cost of the plan of the optimizer
    return ObservablePlot, TangleLatex, best, mo


@app.cell(hide_code=True)
def _(TangleLatex, mo):
    heading = mo.ui.anywidget(TangleLatex(
        latex=r"\dot x = v\cos(\note{u}{\tangle{u}}) + \mathrm{flow}(y), \qquad \dot y = v\sin(\tangle{u})",
        parameters={"u": {"value": 0.5, "min_value": 0.2, "max_value": 0.7, "step": 0.01, "digits": 2, "color": "#246bce"}},
        notes={"u": "heading in radians"}, theme="light"))
    mo.vstack([mo.md(rf"""
    # Open-loop optimal control

    A boat crosses a river with a current. It must reach a target point on the other bank.
    Its speed $v$ is constant. It can only choose its heading $u$, the angle away from the river direction.
    Open-loop control computes the whole plan $u(t)$ before the trip, from the start state alone.
    An optimal plan is the one with the lowest cost.
    Source: [Principles of Robot Autonomy, chapter 2](https://porabook.com/book/open-loop-control/) and its notebooks.

    ## 1. Shoot by hand: one heading

    The scene is Zermelo's problem of [`third_party/pora-exercises/ch02/zermelos_problem.ipynb`](https://github.com/StanfordASL/pora-exercises/blob/main/ch02/zermelos_problem.ipynb).
    The river is {ell} wide and the target is {M} downstream. The boat has $v = {v}$ and the trip takes $t_f = {t_f}$.
    The current is zero at both banks and {flow(ell / 2):.2f} in the middle.

    Can one constant heading bring the boat to the target? Decide which heading you would try. Then drag $u$.
    """), heading])
    return (heading,)


@app.cell(hide_code=True)
def _(ObservablePlot, best, heading, mo):
    _x, _y, _ = rollout(np.full(N, heading.values["u"]), t_f)
    _plot = ObservablePlot("""
        Plot.plot({
            width, height, aspectRatio: 1, marginLeft: 50, marginBottom: 45, style: { fontSize: "15px" },
            x: { domain: [0, 12.5], label: "x, along the river" },
            y: { domain: [0, 6.6], label: "y, across the river" },
            marks: [
                Plot.ruleY([0, 5], { stroke: "#444444", strokeWidth: 2 }),
                Plot.line(best, { stroke: "#666666", strokeWidth: 2.5, strokeDasharray: "6,5" }),
                Plot.line(path, { stroke: "#246bce", strokeWidth: 3.5 }),
                Plot.dot([[10, 5]], { symbol: "star", fill: "#147a68", r: 10 }),
            ],
        })
        """, variables={"path": np.c_[_x, _y].tolist(), "best": np.c_[best[0], best[1]].tolist()}, width=620, height=350)
    mo.vstack([_plot, mo.md(f"The blue path ends at ({_x[-1]:.2f}, {_y[-1]:.2f}). The target, the star, is at ({M}, {ell}).")])
    return


@app.cell(hide_code=True)
def _(TangleLatex, best, mo):
    _u = np.arcsin(ell / (v * t_f))  # the constant heading that ends on the far bank
    _x, _y, _cost = rollout(np.full(N, _u), t_f)
    slope = mo.ui.anywidget(TangleLatex(
        latex=r"z_1(0) = 0, \qquad z_2(0) = \note{s}{\tangle{s}}, \qquad z_1(4) = -2",
        parameters={"s": {"value": 0.0, "min_value": -4.0, "max_value": 4.0, "step": 0.05, "digits": 2, "color": "#246bce"}},
        notes={"s": "your guess"}, theme="light"))
    mo.vstack([mo.accordion({"Answer": mo.md(f"""
    No. The heading {_u:.2f} ends on the far bank, but {_x[-1] - M:.2f} past the target.
    The end has two conditions, $x = {M}$ and $y = {ell}$. Here one number cannot meet both.
    The heading must change with time.
    """)}), mo.md(rf"""
    The dashed path comes from direct shooting (book, section 2.3.2). It does what you did, with {N} numbers.
    Each number $u_i$ is the heading for one step of length $h = {t_f / N}$.
    The optimizer `scipy.optimize.minimize` simulates the boat, looks where it ends and changes the numbers.
    The boat must stay in the river and end at the target. The cost is the control effort $\sum h\,u_i^2$.

    The dashed plan costs {best[2]:.2f}. The constant heading {_u:.2f} costs {_cost:.2f}, but it does not arrive.
    The optimum is the cheapest plan that arrives.

    ## 2. The other way: conditions at both ends

    An indirect method first writes the necessary conditions of optimality (book, section 2.2).
    Each optimal plan satisfies these equations. Then the method solves them.
    For $n$ states, the conditions are $2n$ differential equations with boundary values at the start and at the end.
    That is a two-point boundary value problem (TPBVP).

    The example of [`third_party/pora-exercises/ch02/tpbvp.ipynb`](https://github.com/StanfordASL/pora-exercises/blob/main/ch02/tpbvp.ipynb) is $\dot z_1 = z_2$, $\dot z_2 = -z_1$.
    It gives $z_1$ at both ends, but no start value for $z_2$.
    Shooting guesses the missing start value and integrates forward (book, section 2.2.4).

    The end value must be $-2$. Does the guess have to be negative? Decide, then drag it.
    """), slope])
    return (slope,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, slope):
    _t = np.linspace(0, 4, 81)
    _z1 = solve_ivp(g, (0, 4), [0.0, slope.values["s"]], t_eval=_t, vectorized=True, rtol=1e-8).y[0]
    _plot = ObservablePlot("""
        Plot.plot({
            width, height, marginLeft: 50, marginBottom: 45, style: { fontSize: "15px" },
            x: { label: "time t", inset: 14 },
            y: { domain: [-4.4, 4.4], grid: true, label: "z1" },
            marks: [
                Plot.ruleY([0], { stroke: "#444444" }),
                Plot.line(curve, { stroke: "#246bce", strokeWidth: 3.5 }),
                Plot.dot([[0, 0], [4, -2]], { symbol: "star", fill: "#147a68", r: 10 }),
            ],
        })
        """, variables={"curve": np.c_[_t, _z1].tolist()}, width=620, height=300)
    mo.vstack([_plot, mo.md(f"This guess ends at $z_1(4) = {_z1[-1]:.2f}$. The stars are the two given values.")])
    return


@app.cell(hide_code=True)
def _(TangleLatex, mo):
    _slope = solve_bvp(g, l, np.linspace(0, 4, 5), np.zeros((2, 5))).sol(0.0)[1]
    weight = mo.ui.anywidget(TangleLatex(
        latex=r"J = \tfrac{1}{2}\,\note{alpha}{\tangle{alpha}}\,t_f^2 + \int_0^{t_f} \tfrac{1}{2}\,\beta\,u(t)^2\,dt, \qquad \beta = 1",
        parameters={"alpha": {"value": 1.0, "min_value": 0.2, "max_value": 8.0, "step": 0.2, "digits": 1, "color": "#a23b78"}},
        notes={"alpha": "price of time"}, theme="light"))
    mo.vstack([mo.accordion({"Answer": mo.md(f"""
    No. It must be positive: `scipy.integrate.solve_bvp` finds $z_2(0) = {_slope:.2f}$.
    The curve rises first and comes back through zero before $t = 4$.
    The solver gets the equations `g`, the boundary function `l`, a time mesh and a first guess.
    """)}), mo.md(rf"""
    ## 3. Free final time: how long must the trip take?

    Now the final time $t_f$ is unknown too.
    The example of [`third_party/pora-exercises/ch02/free_final_time_optimal_control.ipynb`](https://github.com/StanfordASL/pora-exercises/blob/main/ch02/free_final_time_optimal_control.ipynb)
    is a double integrator: the control is the acceleration, $\ddot x = u$.
    It starts at rest at $x = 10$ and must stop at $x = 0$. The cost $J$ has a price for time and a price for control effort.
    """), weight, mo.md(rf"""
    The notebook gives the necessary conditions:

    $$\dot x_1 = x_2, \qquad \dot x_2 = u, \qquad \dot p_1 = 0, \qquad \dot p_2 = -p_1, \qquad u = -p_2 / \beta.$$

    Here $x_1 = x$ and $x_2 = \dot x$. Each state has a second variable, its costate: $p_1$ and $p_2$.
    The four boundary values are all on the state. The costates have none.
    The notebook makes $t_f$ a fifth state that stays constant. It scales the time to $\tau = t / t_f$ (book, section 2.2.4).
    Then `solve_bvp` works on the fixed interval from 0 to 1.
    The free final time adds one condition at the end: $\tfrac12 \beta u^2 + p_1 x_2 + p_2 u + \alpha t_f = 0$.

    With $\alpha = 1$ the trip takes {free_final_time(1)[0]:.2f}. Make time four times as expensive.
    Does the trip take a quarter of the time? Decide, then drag $\alpha$.
    """)])
    return (weight,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, weight):
    _alpha = weight.values["alpha"]
    _tf, _t, _x, _effort = free_final_time(_alpha)
    _ref = free_final_time(1)
    _plot = ObservablePlot("""
        Plot.plot({
            width, height, marginLeft: 50, marginBottom: 45, style: { fontSize: "15px" },
            x: { domain: [0, 6.5], label: "time t" },
            y: { domain: [0, 10.5], grid: true, label: "position x" },
            marks: [
                Plot.line(before, { stroke: "#666666", strokeWidth: 2.5, strokeDasharray: "6,5" }),
                Plot.line(now, { stroke: "#246bce", strokeWidth: 3.5 }),
                Plot.dot([now[now.length - 1]], { fill: "#246bce", r: 7 }),
            ],
        })
        """, variables={"now": np.c_[_t, _x].tolist(), "before": np.c_[_ref[1], _ref[2]].tolist()}, width=620, height=300)
    mo.vstack([_plot, mo.md(f"The trip takes $t_f$ = {_tf:.2f}. The time costs {0.5 * _alpha * _tf**2:.1f}, "
                            f"the control effort costs {_effort:.1f}. The dashed line is $\\alpha = 1$.")])
    return


@app.cell(hide_code=True)
def _(mo):
    _one, _four = free_final_time(1), free_final_time(4)
    mo.accordion({"Answer": mo.md(f"""
    No. With $\\alpha = 4$ the trip takes {_four[0]:.2f}, not {_one[0] / 4:.2f}.
    A shorter trip needs a harder push: the control effort rises from {_one[3]:.1f} to {_four[3]:.1f}.
    The exercise [`unicycle_optimal_control.ipynb`](https://github.com/StanfordASL/pora-exercises/blob/main/ch02/exercises/unicycle_optimal_control.ipynb)
    asks you to shoot a unicycle with a free final time.
    """)})
    return


if __name__ == "__main__":
    app.run()
