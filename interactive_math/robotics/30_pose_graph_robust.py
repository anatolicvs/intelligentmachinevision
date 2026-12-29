# /// script
# requires-python = ">=3.11"
# dependencies = ["marimo>=0.23.3", "wigglystuff==0.6.2", "numpy", "scipy"]
# ///

import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")

with app.setup:
    import numpy as np
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla


# The functions below come from mobile_robotics/lecture16_graph_slam/solution.py and helpers.py, cut to the idea.
@app.function
def edge_error(xi, xj, z):
    """The error of edges: the predicted pose of node j, seen from its measured pose z."""
    ci, si, cz, sz = np.cos(xi[..., 2]), np.sin(xi[..., 2]), np.cos(z[..., 2]), np.sin(z[..., 2])
    dx, dy = xj[..., 0] - xi[..., 0], xj[..., 1] - xi[..., 1]
    qx, qy = ci * dx + si * dy - z[..., 0], -si * dx + ci * dy - z[..., 1]         # Ri^T (tj - ti) - tz
    turn = (xj[..., 2] - xi[..., 2] - z[..., 2] + np.pi) % (2.0 * np.pi) - np.pi   # wrap into [-pi, pi)
    return np.stack([cz * qx + sz * qy, -sz * qx + cz * qy, turn], axis=-1)


@app.function
def edge_jacobians(xi, xj, z):
    """A = de/dxi and B = de/dxj, each of shape (edges, 3, 3)."""
    ci, si, cz, sz = np.cos(xi[..., 2]), np.sin(xi[..., 2]), np.cos(z[..., 2]), np.sin(z[..., 2])
    dx, dy = xj[..., 0] - xi[..., 0], xj[..., 1] - xi[..., 1]
    c, s = np.cos(xi[..., 2] + z[..., 2]), np.sin(xi[..., 2] + z[..., 2])          # Rz^T Ri^T
    gx, gy = -si * dx + ci * dy, -ci * dx - si * dy                                # dRi^T/dtheta_i (tj - ti)
    a, b = np.zeros(xi.shape[:-1] + (3, 3)), np.zeros(xi.shape[:-1] + (3, 3))
    a[..., 0, 0], a[..., 0, 1], a[..., 1, 0], a[..., 1, 1] = -c, -s, s, -c
    a[..., 0, 2], a[..., 1, 2], a[..., 2, 2] = cz * gx + sz * gy, -sz * gx + cz * gy, -1.0
    b[..., 0, 0], b[..., 0, 1], b[..., 1, 0], b[..., 1, 1], b[..., 2, 2] = c, s, -s, c, 1.0
    return a, b


@app.function
def build_system(x, graph, weights):
    """H and b of the linearization at x. One edge fills four 3 x 3 blocks of H and two of b."""
    i, j, r3 = graph["i"], graph["j"], np.arange(3)
    e = edge_error(x[i], x[j], graph["z"])
    a, bj = edge_jacobians(x[i], x[j], graph["z"])
    w = graph["info"] * weights[:, None, None]
    at, bt = a.transpose(0, 2, 1) @ w, bj.transpose(0, 2, 1) @ w                   # A^T W and B^T W
    blocks = [(i, i, at @ a), (i, j, at @ bj), (j, i, bt @ a), (j, j, bt @ bj)]
    rows = np.concatenate([np.broadcast_to(3 * p[:, None, None] + r3[:, None], v.shape).ravel() for p, _, v in blocks])
    cols = np.concatenate([np.broadcast_to(3 * q[:, None, None] + r3, v.shape).ravel() for _, q, v in blocks])
    vals = np.concatenate([v.ravel() for _, _, v in blocks])
    H = sp.coo_matrix((vals, (rows, cols)), shape=(3 * len(x), 3 * len(x))).tocsc()  # tocsc() sums the blocks
    b = np.zeros((len(x), 3))
    np.add.at(b, i, (at @ e[..., None])[..., 0])
    np.add.at(b, j, (bt @ e[..., None])[..., 0])
    return H, b.ravel()


@app.function
def robust_kernel(s, kernel="l2", delta=1.0):
    """The cost rho(s) of an edge with the squared error s, and its weight w = d rho / d s."""
    if kernel == "cauchy":
        return delta**2 * np.log1p(s / delta**2), 1.0 / (1.0 + s / delta**2)
    return s, np.ones_like(s)


@app.function
def optimize(graph, kernel="l2", delta=1.0, max_iters=100, rel_tol=1e-6):
    """Gauss-Newton from the odometry guess. A kernel gives each edge a new weight before each step."""
    x, chi2, cost = graph["poses"].copy(), [], []
    while True:
        e = edge_error(x[graph["i"]], x[graph["j"]], graph["z"])
        s = np.einsum("ma,mab,mb->m", e, graph["info"], e)                         # s_k = e_k^T Omega_k e_k
        rho, w = robust_kernel(s, kernel, delta)
        chi2.append(float(s.sum()))
        cost.append(float(rho.sum()))
        if len(cost) > max_iters or (len(cost) > 1 and abs(cost[-2] - cost[-1]) <= rel_tol * cost[-2]):
            return x, {"chi2": chi2, "s": s, "weights": w}
        H, b = build_system(x, graph, w)
        x[1:] += spla.spsolve(H[3:, 3:], -b[3:]).reshape(-1, 3)                     # pose 0 stays fixed: the anchor


@app.function
def simulate_manhattan(n_poses=500, seed=0, grid=12, p_turn=0.25, p_loop=0.5, min_gap=20, sigma=(0.05, 0.05, np.deg2rad(1.0))):
    """A walk on a grid of 1 m cells: odometry edges, loop closures in cells it visits again, true poses."""
    rng, moves = np.random.default_rng(seed), np.array([[1, 0], [0, 1], [-1, 0], [0, -1]])
    cell, heading, truth, visits = np.array([grid // 2, grid // 2]), 0, np.zeros((n_poses, 3)), {}
    truth[0, :2] = cell
    for t in range(1, n_poses):
        if rng.random() < p_turn:
            heading = (heading + rng.choice([1, 3])) % 4
        for turn in (0, 1, 3, 2):                                                  # straight, left, right, back
            nxt = cell + moves[(heading + turn) % 4]
            if nxt.min() >= 0 and nxt.max() < grid:                                # the first move that stays inside
                heading, cell = (heading + turn) % 4, nxt
                break
        truth[t] = *cell, heading * (np.pi / 2)
    edges = [(t, t + 1) for t in range(n_poses - 1)]                               # odometry: pose t to pose t + 1
    for t in range(n_poses):
        for k in visits.setdefault(tuple(truth[t, :2]), []):
            if t - k >= min_gap and rng.random() < p_loop:                         # loop closure: same cell, later
                edges.append((k, t))
        visits[tuple(truth[t, :2])].append(t)
    i, j = np.array(edges).T
    c, s, d = np.cos(truth[i, 2]), np.sin(truth[i, 2]), truth[j] - truth[i]
    z = np.column_stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1], d[:, 2]])   # pose j seen from pose i
    z += rng.normal(size=z.shape) * sigma
    poses = truth.copy()                                                           # the guess: chain the odometry
    for t in range(n_poses - 1):
        c, s = np.cos(poses[t, 2]), np.sin(poses[t, 2])
        poses[t + 1] = poses[t] + [c * z[t, 0] - s * z[t, 1], s * z[t, 0] + c * z[t, 1], z[t, 2]]
    info = np.tile(np.diag(1.0 / np.square(sigma)), (len(i), 1, 1))
    return {"poses": poses, "i": i, "j": j, "z": z, "info": info, "truth": truth, "kind": np.where(j == i + 1, 0, 1)}


@app.function
def add_false_loops(graph, count, seed=0, min_gap=20):
    """Append false loop closures (kind 2): two random poses "at the same place", as sure as a true one."""
    rng = np.random.default_rng(seed)
    info = graph["info"][rng.choice(np.flatnonzero(graph["kind"] == 1), size=count)]
    pairs = []
    while len(pairs) < count:
        pair = np.sort(rng.integers(0, len(graph["poses"]), size=2))
        if pair[1] - pair[0] >= min_gap:
            pairs.append(pair)
    z = np.column_stack([rng.normal(size=(count, 2)) / np.sqrt(info[:, [0, 1], [0, 1]]), rng.uniform(-np.pi, np.pi, count)])
    more = {"i": np.array(pairs)[:, 0], "j": np.array(pairs)[:, 1], "z": z, "info": info, "kind": np.full(count, 2)}
    return dict(graph, **{k: np.concatenate([graph[k], v]) for k, v in more.items()})


@app.function
def ate_rmse(est, ref):
    """Absolute trajectory error: RMS distance of the positions after a rigid fit, and the fitted positions."""
    a, b = est[:, :2], ref[:, :2]
    u, _, vt = np.linalg.svd((b - b.mean(axis=0)).T @ (a - a.mean(axis=0)))
    r = u @ np.diag([1.0, np.sign(np.linalg.det(u @ vt))]) @ vt                     # a rotation, no reflection
    fit = (a - a.mean(axis=0)) @ r.T + b.mean(axis=0)
    return float(np.sqrt(np.mean(np.sum((fit - b) ** 2, axis=1)))), fit


@app.function
def course_numbers():
    """Numbers that the lesson measured: name -> (results file, key, value as the text shows it)."""
    f = "mobile_robotics/lecture16_graph_slam/figures/results.json"
    step, intel, sim, bad = "task2.one_step_simulated.", "task3.datasets.intel.", "task4.simulated.", "task4.intel.summary."
    return {
        "edges": (f, step + "edges", 449), "chi2_start": (f, step + "chi2_before", 440482), "chi2_one_step": (f, step + "chi2_after", 1969),
        "intel_poses": (f, intel + "poses", 1228), "intel_edges": (f, intel + "edges", 1483), "intel_steps": (f, intel + "gn.iterations", 6),
        "intel_chi2_0": (f, intel + "gn.chi2_curve.0", 5149721), "intel_chi2_1": (f, intel + "gn.chi2_curve.1", 160186414),
        "delta": (f, "delta", 2.8), "sim_poses": (f, sim + "poses", 500), "sim_seeds": (f, sim + "seeds", 20), "share": (f, sim + "fractions.1", 0.05),
        "l2_clean": (f, sim + "summary.0.ate.median", 0.065), "l2_false": (f, sim + "summary.4.ate.median", 3.57),
        "cauchy_false": (f, sim + "summary.6.ate.median", 0.065), "intel_false": (f, bad + "2.false", 13), "intel_runs": (f, "task4.intel.seeds", 5),
        "intel_from_odometry": (f, bad + "2.deviation.median", 1.97), "intel_from_clean": (f, bad + "3.deviation.median", 0.11),
    }


@app.function
def test_jacobians_equal_finite_differences():
    xi, xj, z = np.random.default_rng(0).uniform(-3, 3, (3, 200, 3))
    a, b = edge_jacobians(xi, xj, z)
    for k, d in enumerate(np.eye(3) * 1e-6):
        assert np.allclose(a[:, :, k], (edge_error(xi + d, xj, z) - edge_error(xi - d, xj, z)) / 2e-6, atol=1e-6)
        assert np.allclose(b[:, :, k], (edge_error(xi, xj + d, z) - edge_error(xi, xj - d, z)) / 2e-6, atol=1e-6)


@app.function
def test_the_first_step_equals_the_lesson():
    graph, cn = simulate_manhattan(300, seed=0), {k: v[2] for k, v in course_numbers().items()}
    chi2 = optimize(graph, max_iters=1)[1]["chi2"]
    assert len(graph["i"]) == cn["edges"] and [round(c) for c in chi2] == [cn["chi2_start"], cn["chi2_one_step"]]


@app.function
def test_one_false_loop_closure_bends_the_l2_map_only():
    clean = simulate_manhattan(300, seed=0)
    wrong, truth = add_false_loops(clean, 1, seed=1000), clean["truth"]
    base = ate_rmse(optimize(clean)[0], truth)[0]
    x, log = optimize(wrong, "cauchy", 2.8)
    assert ate_rmse(optimize(wrong)[0], truth)[0] > 10 * base and abs(ate_rmse(x, truth)[0] - base) < 0.005
    assert log["weights"][-1] < 0.1 and log["weights"][:-1].min() > 0.1
    rho = lambda s: robust_kernel(s, "cauchy", 2.8)[0]                              # the weight is the slope of rho
    assert np.allclose(log["weights"], (rho(log["s"] + 1e-4) - rho(log["s"] - 1e-4)) / 2e-4)


@app.cell(hide_code=True)
def _():
    import marimo as mo
    from wigglystuff import ObservablePlot, TangleLatex

    clean, cn = simulate_manhattan(300, seed=0), {k: v[2] for k, v in course_numbers().items()}
    wrong, n_steps = add_false_loops(clean, 1, seed=1000), len(optimize(clean)[1]["chi2"]) - 1
    root_s = np.sqrt(optimize(dict(wrong, poses=clean["truth"]), max_iters=0)[1]["s"])     # sqrt(s) of each edge at the true poses
    ate_clean, ate_l2 = (ate_rmse(optimize(g)[0], g["truth"])[0] for g in (clean, wrong))
    steps = mo.ui.anywidget(TangleLatex(r"H\,\Delta x = -b, \qquad x \leftarrow x + \Delta x, \qquad \note{k}{\tangle{k}}\ \text{times}", {"k": {
        "value": 0, "min_value": 0, "max_value": n_steps, "step": 1, "digits": 0, "pixels_per_step": 30, "color": "#6f5cbd"}},
        notes={"k": "Gauss-Newton steps"}, theme="light"))
    width = mo.ui.anywidget(TangleLatex(r"w_k = \frac{1}{1 + s_k / \note{d}{\tangle{d}}^{\,2}}, \qquad s_k = e_k^\top \Omega_k\, e_k", {"d": {
        "value": 100 * cn["delta"], "min_value": cn["delta"], "max_value": 100 * cn["delta"], "step": cn["delta"], "digits": 1,
        "pixels_per_step": 4, "color": "#a23b78"}}, notes={"d": "kernel width δ"}, theme="light"))

    def draw(est, graph):
        ate, fit = ate_rmse(est, graph["truth"])
        path = lambda p: [{"x": float(x), "y": float(y)} for x, y in p[:, :2]]
        ends = [(*fit[graph["i"][k]], *fit[graph["j"][k]]) for k in np.flatnonzero(graph["kind"] == 2)]
        return ate, ObservablePlot(
            """
            Plot.plot({ width, height, aspectRatio: 1, x: { domain: [-2, 13], label: "x [m]" }, y: { domain: [-2, 13], label: "y [m]" }, marks: [
                Plot.line(truth, { x: "x", y: "y", stroke: "#bbbbbb", strokeWidth: 7 }),
                Plot.line(est, { x: "x", y: "y", stroke: "#246bce", strokeWidth: 2.5, clip: true }),
                Plot.link(ends, { x1: "0", y1: "1", x2: "2", y2: "3", stroke: "#b45b1b", strokeWidth: 5, clip: true }),
            ] })
            """, variables={"truth": path(graph["truth"]), "est": path(fit), "ends": np.array(ends).tolist()}, width=600, height=600)
    return ate_clean, ate_l2, clean, cn, draw, mo, n_steps, root_s, steps, width, wrong


@app.cell(hide_code=True)
def _(clean, cn, draw, mo, n_steps, steps):
    _x, _log = optimize(clean, max_iters=int(steps.values["k"]))
    _ate, _plot = draw(_x, clean)
    mo.vstack([mo.md(rf"""
    # Pose graph with headings and a false loop closure

    A robot drives and measures its motion. Sometimes it recognizes a place that it saw before.
    Each measurement ties two poses together: it is an edge of the pose graph.
    [Chapter 11](11_pose_graph.py) solved a graph of positions with one linear solve.
    Here each pose also has a heading, $x_i = (x_i, y_i, \theta_i)$, and one loop closure is false.

    The graph is `simulate_manhattan(300, seed=0)` of the lesson
    [`mobile_robotics/lecture16_graph_slam/`](../../mobile_robotics/lecture16_graph_slam/README.md).
    The numbers of the lesson are in its file `figures/results.json`. The graph has {len(clean["poses"])} poses on a grid of 1 m cells,
    {int(np.sum(clean["kind"] == 0))} odometry edges and {int(np.sum(clean["kind"] == 1))} loop closures.
    A loop closure ties two poses in one cell, far apart in time.
    Each measurement has a noise of {clean["info"][0, 0, 0] ** -0.5:.2f} m and {np.rad2deg(clean["info"][0, 2, 2] ** -0.5):.0f}°.

    The error of an edge is the predicted pose of node $j$, seen from its measured pose (Grisetti and others 2010, eq. 30; lecture deck `16-graph-slam`, p21):

    $$e_{{ij}} = \begin{{bmatrix}} R_z^\top \big(R_i^\top (t_j - t_i) - t_z\big) \\ \mathrm{{wrap}}(\theta_j - \theta_i - \theta_z) \end{{bmatrix}},
    \qquad s_k = e_k^\top \Omega_k\, e_k, \qquad \chi^2 = \sum_k s_k$$

    $t$ is a position, $R$ is the rotation of a heading and $z$ is the measurement. $\Omega_k$ is its information matrix (inverse covariance).
    ATE, the absolute trajectory error, is the RMS distance to the true positions after a rigid fit.

    ## 1. How many Gauss-Newton steps does the map need?

    Gauss-Newton linearizes the errors at the current map and solves $H\,\Delta x = -b$ (deck p27). Then it adds $\Delta x$: one step.
    The start is the odometry guess. Predict how many steps the map needs. Then drag $k$.
    """), steps, _plot, mo.md(rf"""
    Gray: the true path. Blue: the map. $\chi^2$ after each step: {" → ".join(f"{c:,.0f}" for c in _log["chi2"])}. ATE: {_ate:.2f} m.
    """), mo.accordion({"The answer": mo.md(rf"""
    The stop rule of the lesson ends the loop after {n_steps} steps. The last step changes $\chi^2$ by less than a millionth of its value.
    One step is not enough, because the heading $\theta_i$ sits inside the rotation $R_i^\top$.
    So the error is not a straight line in the poses, and each step needs a new linearization.
    Task 2 of the lesson shows the other side. With exact measurements and right headings, one step gives the true positions.

    The lesson measured the same first step on this graph: $\chi^2$ from {cn["chi2_start"]:,} to {cn["chi2_one_step"]:,}.
    On the Intel Research Lab graph ({cn["intel_poses"]:,} poses, {cn["intel_edges"]:,} edges) Gauss-Newton needs {cn["intel_steps"]} steps.
    Its first step raises $\chi^2$ from {cn["intel_chi2_0"]:,} to {cn["intel_chi2_1"]:,}.
    """)})])
    return


@app.cell(hide_code=True)
def _(ate_clean, ate_l2, cn, draw, mo, root_s, width, wrong):
    _x, _log = optimize(wrong, "cauchy", width.values["d"])
    _ate, _plot = draw(_x, wrong)
    mo.vstack([mo.md(rf"""
    ## 2. What does one false loop closure do to the map?

    A false loop closure ties two places that only look alike. `add_false_loops` of the lesson ties two random poses.
    The edge gets the information matrix of a true loop closure, so the solver trusts it as much.
    With a squared error every edge has the weight 1. Then this one loop closure raises the ATE from {ate_clean:.2f} m to {ate_l2:.2f} m.

    A robust kernel gives each edge a weight $w_k$ that falls with its own $s_k$. Each step uses $w_k\,\Omega_k$ in place of $\Omega_k$.
    This is the Cauchy kernel of g2o (lesson, Task 4). With a large width $\delta$ all weights go to 1: the squared error.
    At the true poses the false loop closure has $\sqrt{{s}}$ = {root_s[-1]:.0f}. The largest $\sqrt{{s}}$ of a true edge is {root_s[:-1].max():.1f}.
    Predict the width $\delta$ at which the map follows the true path again. Then drag $\delta$ down.
    """), width, _plot, mo.md(rf"""
    Orange: the false loop closure, drawn between its two poses in the map.
    Its weight: {_log["weights"][-1]:.4f}. Smallest weight of a true edge: {_log["weights"][:-1].min():.2f}. ATE: {_ate:.2f} m.
    """), mo.accordion({"The answer": mo.md(rf"""
    At the true poses the false loop closure gets the weight 0.5 at $\delta$ = {root_s[-1]:.0f}. The map needs a far smaller $\delta$.
    The pull of an edge is $2 w \sqrt{{s}}$. With the Cauchy weight a far edge pulls with about $2 \delta^2 / \sqrt{{s}}$ (lesson, Task 4).
    At $\delta$ = {np.sqrt(root_s[-1]):.0f} the false loop closure pulls like one true edge with $s = 1$. Compare with the width that you found.
    The lesson uses $\delta$ = {cn["delta"]:.2f}: $\delta^2$ is the 95 % quantile of $\chi^2$ with 3 degrees of freedom.

    The lesson ran {cn["sim_seeds"]} graphs with {cn["sim_poses"]} poses and {100 * cn["share"]:.0f} false per 100 true loop closures.
    The median ATE is {cn["l2_false"]} m with the squared error and {cn["cauchy_false"]} m with Cauchy. Without false loop closures it is {cn["l2_clean"]} m.
    These runs start from the odometry guess. For Cauchy it is good enough there, but not on the Intel graph.
    The lesson added {cn["intel_false"]} false loop closures to the Intel graph and started Cauchy twice.
    From the odometry guess the map ends {cn["intel_from_odometry"]} m from the map without them. From that map it ends {cn["intel_from_clean"]} m away.
    Both are medians of {cn["intel_runs"]} runs. At this odometry guess many true loop closures have larger errors than some false ones.
    So the kernel cannot tell them apart.
    """)})])
    return


if __name__ == "__main__":
    app.run()
