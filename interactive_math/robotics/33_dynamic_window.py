# /// script
# requires-python = ">=3.11"
# dependencies = ["marimo>=0.23.3", "wigglystuff==0.6.2", "numpy", "scipy"]
# ///

import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")

with app.setup:
    import heapq
    import math
    import numpy as np
    from scipy import ndimage

    # RobotParams of mobile_robotics/sheet11_planning/helpers.py: limits, accelerations, control period DT, arc horizon T (m, s, rad)
    V_MAX, W_MAX, A_V, A_W, DT, T = 1.0, 1.5, 0.5, 2.0, 0.1, 1.0
    RADIUS, MARGIN, GOAL_RADIUS, N_V, N_W, RES = 0.2, 0.05, 0.3, 11, 21, 0.05   # disc, margin, goal, window samples, grid cell
    # t_junction_world of the same file: wall boxes (x0, y0, x1, y1) in a frame of 10 m x 6 m, goal, start pose
    BOXES, SIZE = [(0.0, 0.0, 4.5, 3.0), (5.5, 0.0, 10.0, 3.0), (0.0, 4.4, 10.0, 6.0)], (10.0, 6.0)
    GOAL, START = (5.0, 0.6), (9.2, 3.7, math.pi)
    BETA, GAMMA, DELTA = 0.5, 1.0, 1.0   # run.py: W_CAREFUL and W_FAST differ only in alpha, 0.6 and 1.5
    SWEEP_GOALS = {0.9: 8, 1.2: 2}   # goals of 8 moved starts: figures/results.json, dwa.alpha_sweep.tjunction, keys "0.9", "1.2"


@app.function
def make_grid_world(boxes=BOXES, size=SIZE, goal=GOAL, robot_radius=RADIUS + MARGIN):
    # from helpers.py, make_grid_world and GridWorld: the distance to the walls and the navigation function on a grid
    nx, ny = round(size[0] / RES), round(size[1] / RES)
    X, Y = np.meshgrid((np.arange(nx) + 0.5) * RES, (np.arange(ny) + 0.5) * RES, indexing="ij")
    occupied = ~np.pad(np.ones((nx - 2, ny - 2), bool), 1)   # the frame is a wall
    for x0, y0, x1, y1 in boxes:
        occupied |= (X >= x0) & (X <= x1) & (Y >= y0) & (Y <= y1)
    distance = ndimage.distance_transform_edt(~occupied) * RES
    nf, cell = np.full((nx, ny), np.inf), (int(goal[0] / RES), int(goal[1] / RES))
    nf[cell], heap = 0.0, [(0.0, cell)]
    steps = [(dx, dy, RES * math.hypot(dx, dy)) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy]
    while heap:   # Dijkstra from the goal over the cells where the disc fits: nf is the length of the shortest path to the goal
        d, (i, j) = heapq.heappop(heap)
        for dx, dy, c in (steps if d <= nf[i, j] else ()):   # an old heap entry gives no steps
            if distance[i + dx, j + dy] > robot_radius and d + c < nf[i + dx, j + dy]:
                nf[i + dx, j + dy] = d + c
                heapq.heappush(heap, (d + c, (i + dx, j + dy)))
    gap, (ii, jj) = ndimage.distance_transform_edt(~np.isfinite(nf), return_indices=True)
    nf = nf[ii, jj] + 2.0 * gap * RES   # outside these cells the field rises, so its slope leads back
    return distance, nf, np.gradient(nf, RES), goal


@app.function
def bilinear(grid, x, y):
    # GridWorld._bilinear of helpers.py: the value of a grid between its cell centres
    u, v = np.clip(x / RES - 0.5, 0.0, grid.shape[0] - 1.001), np.clip(y / RES - 0.5, 0.0, grid.shape[1] - 1.001)
    i, j = u.astype(int), v.astype(int)
    fu, fv = u - i, v - j
    return (1 - fu) * (1 - fv) * grid[i, j] + fu * (1 - fv) * grid[i + 1, j] + (1 - fu) * fv * grid[i, j + 1] + fu * fv * grid[i + 1, j + 1]


@app.function
def arc_points(state, v, w, s):
    # arc_points of helpers.py: the pose after the arc length s on the circle of the pair (v, w), for v > 0
    x, y, theta = state[:3]
    straight = np.abs(w) < 1e-9
    r = v / np.where(straight, 1.0, w)
    return (np.where(straight, x + s * math.cos(theta), x + r * (np.sin(theta + s / r) - math.sin(theta))),
            np.where(straight, y + s * math.sin(theta), y - r * (np.cos(theta + s / r) - math.cos(theta))),
            np.where(straight, theta, theta + s / r))


@app.function
def dynamic_window(v, omega):
    # from solution.py of the same lesson (deck p8-9): the pairs that the robot reaches within one control period, inside its limits
    return max(0.0, v - A_V * DT), min(V_MAX, v + A_V * DT), max(-W_MAX, omega - A_W * DT), min(W_MAX, omega + A_W * DT)


@app.function
def admissible(v, omega, dist):
    # from solution.py (deck p7): the robot can stop before the obstacle at the arc length dist, and it can stop its turn
    if not math.isfinite(dist) or v <= 0.0:
        return True
    dist = max(dist, 0.0)   # the turn test uses the turn angle left on the arc, dist |omega| / v
    return v <= math.sqrt(2.0 * dist * A_V) and abs(omega) <= math.sqrt(2.0 * (dist * abs(omega) / v) * A_W)


@app.function
def nf_terms(world, state, v, end):
    # from solution.py, nf_terms: the terms vel, nf, dnf and goal for arcs from `state` to the poses `end`
    _, nf, (gx, gy), goal = world
    ex, ey, etheta = end
    gx, gy = bilinear(gx, ex, ey), bilinear(gy, ex, ey)
    norm = np.hypot(gx, gy)
    align = np.where(norm > 1e-9, -(np.cos(etheta) * gx + np.sin(etheta) * gy) / np.maximum(norm, 1e-9), 0.0)
    progress = bilinear(nf, state[0], state[1]) - bilinear(nf, ex, ey)
    return np.stack([v / V_MAX, align, progress / (V_MAX * T), np.hypot(ex - goal[0], ey - goal[1]) <= GOAL_RADIUS], axis=-1)


@app.function
def rate_window(world, state):
    # one control period of simulate_dwa in helpers.py: the pairs of the window, which of them are admissible, their terms
    v_lo, v_hi, w_lo, w_hi = dynamic_window(state[3], state[4])
    V, W = (a.ravel() for a in np.meshgrid(np.linspace(v_lo, v_hi, N_V), np.linspace(w_lo, w_hi, N_W), indexing="ij"))
    go, step = V > 0.0, 0.02   # a disc that turns on the spot touches nothing new
    s = np.arange(step, V_MAX**2 / (2 * A_V) + V_MAX * (T + DT) + step, step)
    px, py, _ = arc_points(state, np.where(go, V, 1.0)[:, None], W[:, None], s)
    hit = go[:, None] & (bilinear(world[0], px, py) - 0.5 * RES <= RADIUS + MARGIN)
    dist = np.where(hit.any(axis=1), s[np.argmax(hit, axis=1)] - step, np.inf)   # arc length to the first contact
    # the robot holds a pair for one period before it can brake, so the test gets dist - v DT
    ok = np.array([admissible(*pair) for pair in zip(V.tolist(), W.tolist(), (dist - V * DT).tolist())])
    ex, ey, etheta = arc_points(state, np.where(go, V, 1.0), W, np.where(go, V, 1.0) * T)
    end = np.where(go, ex, state[0]), np.where(go, ey, state[1]), np.where(go, etheta, state[2] + W * T)
    return V, W, ok, nf_terms(world, state, V, end)


@app.function
def simulate_dwa(world, alpha, start=START, v0=1.0, max_time=40.0):
    # simulate_dwa of helpers.py: in each control period, drive the admissible pair with the highest NF
    states, outcome = [np.array([*start, v0, 0.0])], "no goal"
    while outcome == "no goal" and len(states) <= round(max_time / DT):
        x, y, theta, v, w = state = states[-1]
        V, W, ok, terms = rate_window(world, state)
        best = np.argmax(np.where(ok, terms @ [alpha, BETA, GAMMA, DELTA], -np.inf))
        v, w = (V[best], W[best]) if ok.any() else (max(0.0, v - A_V * DT), math.copysign(max(0.0, abs(w) - A_W * DT), w))   # or brake
        x, y, theta = arc_points(state, v, w, v * DT) if v > 0.0 else (x, y, theta + w * DT)
        states.append(np.array([x, y, theta, v, w]))
        if np.hypot(x - world[3][0], y - world[3][1]) <= GOAL_RADIUS:
            outcome = "goal"
    states = np.array(states)
    return outcome, round((len(states) - 1) * DT, 6), states, np.linalg.norm(np.diff(states[:, :2], axis=0), axis=1).sum()


@app.function
def course_numbers():
    # numbers that the lesson measured: name -> (results file, key, value as the text shows it)
    file, run = "mobile_robotics/sheet11_planning/figures/results.json", "dwa.showcase.tjunction_"
    return {"careful": (file, run + "careful.time", 7.1), "starts": (file, "dwa.alpha_sweep.start_jitter_seeds", 8),
            "limit": (file, run + "fast.time", 40.0), "fast": (file, run + "fast.path_length", 31.7)}


@app.function
def test_window_admissible_and_terms():
    assert np.allclose([*dynamic_window(0.0, 0.0), *dynamic_window(1.0, 1.5)], [0.0, 0.05, -0.2, 0.2, 0.95, 1.0, 1.3, 1.5])
    assert admissible(1.0, 0.5, math.inf) and admissible(0.6 - 1e-9, 0.0, 0.36) and not admissible(0.6 + 1e-6, 0.0, 0.36)   # 0.6² / 2 a_v
    world = make_grid_world([], (4.0, 2.0), (3.5, 1.0))   # the empty room of the lesson's tests: nf is a path length
    east, west = nf_terms(world, [1.0, 1.0], np.array([0.5, 0.5]), (np.array([1.5, 0.5]), np.ones(2), np.array([0.0, math.pi])))
    assert abs(bilinear(world[1], np.array(1.5), np.array(1.0)) - 2.0) < 0.05 and np.allclose([east[1], west[1]], [1.0, -1.0], atol=0.05)
    assert east[0] == 0.5 and east[3] == 0 and east[2] > 0.4 and west[2] < -0.4


@app.function
def test_runs_equal_the_lesson():
    world, n = make_grid_world(), {name: value for name, (_, _, value) in course_numbers().items()}
    careful, fast = simulate_dwa(world, 0.6), simulate_dwa(world, 1.5)   # W_careful and W_fast of the lesson
    assert careful[:2] == ("goal", n["careful"]) and fast[:2] == ("no goal", n["limit"]) and round(fast[3], 1) == n["fast"]
    for _, _, s, _ in (careful, fast, *(simulate_dwa(world, a, max_time=13.0) for a in (0.3, 0.9, 1.2, 1.8))):   # no run touches a wall
        assert (bilinear(world[0], s[:, 0], s[:, 1]) - 0.5 * RES).min() > RADIUS + MARGIN - 1e-3
    move = lambda g: np.array([g.uniform(-0.15, 0.15), g.uniform(-0.1, 0.1), math.radians(g.uniform(-10, 10))])   # dwa_job in run.py
    for alpha, goals in SWEEP_GOALS.items():
        starts = [START + move(np.random.default_rng(seed)) for seed in range(n["starts"])]
        assert sum(simulate_dwa(world, alpha, start)[0] == "goal" for start in starts) == goals


@app.function
def test_the_answers():
    world = make_grid_world()
    s = simulate_dwa(world, 0.6)[2]
    top = [(ok & (W == W.max())).any() for _, W, ok, _ in (rate_window(world, state) for state in s[:45])]
    assert not any(top[8:38]) and all(top[38:])   # answer 1: the highest turn rate is not admissible for 3 s, then it is
    assert abs(s[38, 0] - BOXES[1][0]) < 0.005 and np.allclose(np.diff(s[38:46, 4]), A_W * DT)   # beside the corner, 7 full steps
    runs = {alpha: simulate_dwa(world, alpha, max_time=13.0) for alpha in (0.3, 0.9, 1.2, 1.5, 1.8)}
    assert [runs[a][:2] for a in (0.3, 0.9)] == [("goal", 7.1), ("goal", 12.0)] and runs[0.9][2][:, 3].min() < 0.05
    assert all(runs[a][0] == "no goal" and runs[a][2][:, 0].min() < 0.5 for a in (1.2, 1.5, 1.8))   # they reach the far wall
    V, W, ok, terms = rate_window(world, runs[1.5][2][np.argmax(runs[1.5][2][:, 0] < BOXES[0][2])])   # past the side corridor
    nav = np.where(ok, terms @ [0.0, BETA, GAMMA, DELTA], -np.inf).reshape(N_V, N_W).argmax(axis=1)   # best turn rate per speed
    slow, full = terms.reshape(N_V, N_W, 4)[[0, -1], nav[[0, -1]]]
    assert np.allclose(full - slow, [A_V * DT, 0.0, -A_V * DT, 0.0], atol=1e-3)   # answer 2: the speed gained is the progress lost
    assert all(V[np.argmax(np.where(ok, terms @ [a, BETA, GAMMA, DELTA], -np.inf))] == v for a, v in ((0.9, V.min()), (1.1, V.max())))


@app.cell(hide_code=True)
def _():
    import marimo as mo
    from wigglystuff import ObservablePlot, TangleLatex

    world = make_grid_world()
    careful = simulate_dwa(world, 0.6)   # W_careful of the lesson

    def number(latex, note, **parameter):
        return mo.ui.anywidget(TangleLatex(latex=latex, parameters={"v": parameter}, notes={"v": note}, theme="light"))

    def scene(xd, yd, path, arcs=(), best=()):   # 550 pixels for the x range, the same scale for y
        return ObservablePlot("""Plot.plot({
            width, height, marginLeft: 50, marginRight: 20, marginTop: 20, marginBottom: 45, style: { fontSize: "15px" },
            x: { domain: xd, label: "x (m)" }, y: { domain: yd, label: "y (m)" },
            marks: [
                Plot.rect(walls, { x1: "0", y1: "1", x2: "2", y2: "3", fill: "#c9c9c9", clip: true }),
                Plot.line(arcs, { x: "0", y: "1", z: "2", stroke: "3", strokeWidth: 2, clip: true }),
                Plot.line(path, { stroke: "#246bce", strokeWidth: 3.5, clip: true }),
                Plot.line(best, { stroke: "#222222", strokeWidth: 3.5, clip: true }),
                Plot.dot([path[path.length - 1]], { r: radius, stroke: "#222222", strokeWidth: 2.5 }),
                Plot.dot([goal], { symbol: "star", fill: "#147a68", r: 10 }),
            ] })""", variables=dict(xd=xd, yd=yd, walls=BOXES, goal=GOAL, path=path.tolist(), arcs=arcs, best=best,
                                    radius=RADIUS * 550 / (xd[1] - xd[0])),
            width=620, height=round((yd[1] - yd[0]) / (xd[1] - xd[0]) * 550) + 65)
    return careful, mo, number, scene, world


@app.cell(hide_code=True)
def _(mo, number):
    moment = number(r"V_d = [v \pm a_v \Delta t] \times [\omega \pm a_\omega \Delta t], \quad t = \note{v}{\tangle{v}}\,\mathrm{s}",
                    "time of the run", value=3.0, min_value=1.5, max_value=7.0, step=0.1, digits=1, color="#246bce")
    mo.vstack([mo.md(rf"""
    # The dynamic window approach

    A robot drives along a corridor at {V_MAX:g} m/s. Its goal lies in a narrow side corridor.
    A\* in [chapter 13](13_path_planning.py) finds the cheapest path on a grid map. But the motors limit how fast the speed can change.
    The dynamic window approach (DWA) avoids collisions under this limit. In each control period $\Delta t$ = {DT} s it picks a velocity pair: a speed $v$ and a turn rate $\omega$.
    Source: [`mobile_robotics/sheet11_planning`](../../mobile_robotics/sheet11_planning/README.md), lecture deck `19-pathplanning` p6-26.

    ## 1. What the robot may choose

    A pair $(v, \omega)$ drives the robot on a circular arc.
    The dynamic window $V_d$ holds the pairs that the motors reach within one control period (deck p8-9).
    With $a_v$ = {A_V} m/s² and $a_\omega$ = {A_W:g} rad/s² it is {2 * A_V * DT} m/s wide and {2 * A_W * DT} rad/s high.
    The limits $v_{{max}}$ = {V_MAX:g} m/s and $\omega_{{max}}$ = {W_MAX} rad/s cut it: at $v_{{max}}$ only half of its width is left.
    A pair is admissible if the robot can still stop before the first obstacle on its arc (deck p7):
    ${{v \le \sqrt{{2\,\mathrm{{dist}}(v, \omega)\,a_v}}}}$. Here $\mathrm{{dist}}$ is the arc length to that obstacle.
    The lesson puts in $\mathrm{{dist}} - v\,\Delta t$, because the robot holds a pair for one period before it brakes.

    The plot shows a run of the lesson, with the {N_W} turn rates of the window at the chosen speed. Each arc shows the next {T:g} s. Blue arcs are admissible, orange arcs are not. The black arc is the choice.

    The side corridor begins at $x$ = {BOXES[1][0]} m. Where is the robot when its turn begins? Decide, then drag $t$.
    """), moment])
    return (moment,)


@app.cell(hide_code=True)
def _(careful, mo, moment, scene, world):
    _k = round(moment.values["v"] / DT)
    _s = careful[2][_k]
    _V, _W, _ok, _terms = rate_window(world, _s)
    _i, _j = divmod(int(np.argmax(np.where(_ok, _terms @ [0.6, BETA, GAMMA, DELTA], -np.inf))), N_W)
    _row = slice(_i * N_W, (_i + 1) * N_W)   # the turn rates of the window at the chosen speed
    _x, _y, _ = arc_points(_s, _V[_row, None], _W[_row, None], _V[_row, None] * np.linspace(0, T, 9))
    _arcs = [[a, b, n, "#246bce" if _ok[_row][n] else "#b45b1b"] for n in range(N_W) for a, b in np.c_[_x[n], _y[n]].tolist()]
    mo.vstack([scene([3.2, 8.2], [0.2, 4.6], careful[2][:_k + 1, :2], _arcs, np.c_[_x[_j], _y[_j]].tolist()),
               mo.md(f"At $t$ = {_k * DT:.1f} s the robot is at $x$ = {_s[0]:.2f} m. Its window holds speeds from {_V.min():.2f} to "
                     f"{_V.max():.2f} m/s and turn rates from {_W.min():+.2f} to {_W.max():+.2f} rad/s. "
                     f"**{_ok.sum()} of its {_ok.size} pairs are admissible.**")])
    return


@app.cell(hide_code=True)
def _(careful, mo, number, world):
    _up = 30 + np.flatnonzero(np.isclose(np.diff(careful[2][30:60, 4]), A_W * DT))   # the turn rate rises by the whole window
    runs = {0.6: careful, **{a: simulate_dwa(world, a, max_time=13.0) for a in (0.3, 0.9, 1.2, 1.5, 1.8)}}   # alphas of the lesson's sweep
    weight = number(r"\text{NF} = \note{v}{\tangle{v}}\,\text{vel} + \beta\,\text{nf} + \gamma\,\Delta\text{nf} + \delta\,\text{goal}",
                    "weight of speed", value=0.6, min_value=0.3, max_value=1.8, step=0.3, digits=1, color="#a23b78")
    mo.vstack([mo.accordion({"Answer": mo.md(f"""
    At $x$ = {careful[2][_up[0], 0]:.2f} m, beside the corner: the turn begins at $t$ = {_up[0] * DT:.1f} s.
    In the three seconds before, each pair with the highest turn rate of the window is orange.
    The robot drives close to the wall, and a sharper arc toward the side corridor meets this wall too early.
    Then the turn rate rises by {A_W * DT} rad/s in each of {len(_up)} control periods: the motors allow no more.
    """)}), mo.md(rf"""
    ## 2. The score picks one pair

    Among the admissible pairs of the window, the DWA takes the pair with the highest score NF (deck p11).
    The lesson fills the terms after Brock and Khatib (1999), with $\beta$ = {BETA}, $\gamma$ = {GAMMA} and $\delta$ = {DELTA}.
    The term vel is $v / v_{{max}}$. The term goal is 1 if the arc of the next {T:g} s ends within {GOAL_RADIUS} m of the goal.
    The navigation function is the length of the shortest collision-free path to the goal. Dijkstra's algorithm computes it on a grid.
    The term nf is the cosine between the heading at the arc end and the direction of this path.
    The term $\Delta$nf counts how many metres shorter this path gets along the arc, divided by $v_{{max}} T$.

    The shortest path leads into the side corridor. Does a robot with $\alpha$ = 1.5 follow it? Decide, then drag $\alpha$.
    """), weight])
    return runs, weight


@app.cell(hide_code=True)
def _(mo, runs, scene, weight):
    _alpha, _n = round(weight.values["v"], 1), {name: value for name, (_, _, value) in course_numbers().items()}
    _outcome, _t, _s, _m = runs[_alpha]
    mo.vstack([scene([0, 10], [0, 4.6], _s[:, :2]),
               mo.md(f"With $\\alpha$ = {_alpha}: **{_outcome}** after {_t:.1f} s and {_m:.1f} m. The page stops each run after 13 s."),
               mo.accordion({"Answer": mo.md(f"""
    No. With $\\alpha$ = 1.2 and more, the robot passes the side corridor and drives on to the far wall.
    The lesson ran $\\alpha$ = 1.5 for {_n['limit']:.0f} s: no goal after {_n['fast']} m. Its run with $\\alpha$ = 0.6 took {_n['careful']} s.

    Past the side corridor each metre takes the robot away from the goal.
    There a pair that is {A_V * DT} m/s slower loses {A_V * DT} $\\alpha$ in vel and gains {A_V * DT} $\\gamma$ in $\\Delta$nf.
    So braking wins only if $\\alpha$ is below $\\gamma$ = {GAMMA}. With $\\alpha$ = 0.9 the robot also drives past the turn.
    But it brakes, turns and arrives after {runs[0.9][1]} s. Above $\\gamma$ the robot returns to {V_MAX:g} m/s and drives on until it must brake for the far wall.

    The lesson started each $\\alpha$ from {_n['starts']} poses, each moved a little.
    With $\\alpha$ = 0.9, {SWEEP_GOALS[0.9]} of them reach the goal. With $\\alpha$ = 1.2, {SWEEP_GOALS[1.2]} do.
    """)})])
    return


if __name__ == "__main__":
    app.run()
