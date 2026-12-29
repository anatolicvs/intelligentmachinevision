# /// script
# requires-python = ">=3.11"
# dependencies = ["marimo>=0.23.3", "wigglystuff==0.6.2", "numpy"]
# ///

import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")

with app.setup:
    import math

    import numpy as np

    # the laser, the sensor model and the odometry noise of mobile_robotics/lecture15_grid_slam/helpers.py
    ANGLES, MAX_RANGE, RES = np.linspace(-np.pi, np.pi, 120, endpoint=False), 3.5, 0.1
    SIGMA_HIT, Z_HIT, Z_RAND, D_CAP = 0.1, 0.9, 0.1, 1.0
    ALPHA, STEP = np.array([0.05, 0.05, 0.1, 0.02]), np.array([0.0, 0.3, 0.0])  # STEP: one true step (rot1, trans, rot2)
    ORIGIN, SHAPE = np.array([4.95, -1.05]), (76, 91)  # the lesson's local window of the grid at step 25
    BOX = {n: np.stack(np.meshgrid(*[np.arange(n) - n // 2] * 3, indexing="ij"), -1).reshape(-1, 3) for n in (3, 5, 7)}


@app.function
def simulate_scan(pose, walls, rng):
    # from mobile_robotics/sheet08_mapping/helpers.py: the nearest wall along each beam, plus 1 cm of noise
    d = np.stack([np.cos(pose[2] + ANGLES), np.sin(pose[2] + ANGLES)], axis=1)[:, None]
    q, w = walls[:, 2:] - walls[:, :2], walls[:, :2] - pose[:2]
    den = d[..., 0] * q[:, 1] - d[..., 1] * q[:, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (w[:, 0] * q[:, 1] - w[:, 1] * q[:, 0]) / den  # distance along the beam
        s = (w[:, 0] * d[..., 1] - w[:, 1] * d[..., 0]) / den  # place on the wall
    r = np.where((np.abs(den) > 1e-12) & (t > 1e-9) & (s >= 0.0) & (s <= 1.0), t, np.inf).min(axis=1)
    return np.minimum(r + rng.normal(0.0, 0.01, size=r.shape), MAX_RANGE)


@app.function
def integrate_scan(logodds, pose, ranges):
    # from mobile_robotics/sheet08_mapping/solution.py: mapping with a known pose on Bresenham lines, in place
    ends = pose[:2] + ranges[:, None] * np.stack([np.cos(pose[2] + ANGLES), np.sin(pose[2] + ANGLES)], axis=1)
    start, end = (np.floor((p - ORIGIN) / RES).astype(int)[..., ::-1] for p in (pose[:2], ends))  # (row, col)
    n = np.abs(end - start).max(axis=1)[:, None, None]
    i = np.minimum(np.arange(n.max() + 1)[None, :, None], n)  # the steps along each beam
    cells = start + np.floor_divide(2 * i * (end - start)[:, None] + np.maximum(n, 1), 2 * np.maximum(n, 1))
    inside, last = np.all((cells >= 0) & (cells < SHAPE), axis=2), (i == n)[..., 0]
    flat = cells[..., 0] * SHAPE[1] + cells[..., 1]
    occupied = np.unique(flat[last & inside & (ranges < MAX_RANGE)[:, None]])
    logodds.flat[np.setdiff1d(flat[~last & inside], occupied)] += math.log(0.4 / 0.6)  # a cell before the end: free
    logodds.flat[occupied] += math.log(0.7 / 0.3)  # the end cell of a hit: occupied


@app.function
def scan_log_likelihood(dist, poses, ranges):
    # from mobile_robotics/lecture15_grid_slam/solution.py (Task 1): log p(z | x, m) for each pose (P, 3)
    hit = ranges < MAX_RANGE
    heading = poses[:, 2:3] + ANGLES[hit]
    col = (poses[:, 0:1] + ranges[hit] * np.cos(heading) - ORIGIN[0]) / RES - 0.5
    row = (poses[:, 1:2] + ranges[hit] * np.sin(heading) - ORIGIN[1]) / RES - 0.5
    i, j = np.clip(np.floor(row).astype(int), 0, SHAPE[0] - 2), np.clip(np.floor(col).astype(int), 0, SHAPE[1] - 2)
    d = ((1 - row + i) * ((1 - col + j) * dist[i, j] + (col - j) * dist[i, j + 1])  # between four cell centers
         + (row - i) * ((1 - col + j) * dist[i + 1, j] + (col - j) * dist[i + 1, j + 1]))
    p = Z_HIT * np.exp(-0.5 * (d / SIGMA_HIT) ** 2) / (math.sqrt(2 * math.pi) * SIGMA_HIT) + Z_RAND / MAX_RANGE
    return np.log(p).sum(axis=1)


@app.function
def sample_motion_model(rng, u, prev, alpha, n):
    # from fundamentals/mcl/motion.py (deck 06 p13, p24): each part of u = (rot1, trans, rot2) gets its own noise
    std = np.array([[alpha[0], alpha[1], 0], [alpha[3], alpha[2], alpha[3]], [0, alpha[1], alpha[0]]]) @ np.abs(u)
    rot1, trans, rot2 = (u + rng.standard_normal((n, 3)) * std).T
    return prev + np.stack([trans * np.cos(prev[2] + rot1), trans * np.sin(prev[2] + rot1), rot1 + rot2], axis=1)


@app.function
def log_pose_density(x_next, u, prev, alpha):
    # from mobile_robotics/lecture15_grid_slam/helpers.py: log p(x_next | prev, u), a density over the pose
    std = np.array([[alpha[0], alpha[1], 0], [alpha[3], alpha[2], alpha[3]], [0, alpha[1], alpha[0]]]) @ np.abs(u)
    dx, dy = x_next[:, 0] - prev[0], x_next[:, 1] - prev[1]
    trans, rot1 = np.hypot(dx, dy), np.arctan2(dy, dx) - prev[2]
    d = u - np.stack([rot1, trans, x_next[:, 2] - prev[2] - rot1], axis=1)
    return (-0.5 * (d / std) ** 2 - np.log(math.sqrt(2 * math.pi) * std)).sum(axis=1) - np.log(trans)


@app.function
def lesson_scene(step=25):
    # from mobile_robotics/lecture15_grid_slam/helpers.py (loop_world, simulate_run) and run.py (task4_shapes): run seed 0
    lines = [[(0, 6), (0, 0), (5, 0), (5, -0.5), (6, -0.5), (6, 0), (12, 0), (12, -0.5), (13.2, -0.5), (13.2, 0), (24, 0)],
             [(4, 8), (4, 4), (8.5, 4), (8.5, 4.4), (9.5, 4.4), (9.5, 4), (20, 4)]]  # only the walls in reach until this step
    columns = [(2.6, 0), (9, 0), (5.6, 3.6), (11.8, 3.6), (0, 3), (3.6, 5.4)]  # each 0.4 m wide
    lines += [[(x, y), (x + 0.4, y), (x + 0.4, y + 0.4), (x, y + 0.4), (x, y)] for x, y in columns]
    walls = np.array([(*a, *b) for line in lines for a, b in zip(line[:-1], line[1:])], dtype=float)
    rng = np.random.default_rng(0)
    slip = rng.normal(size=(220, 3))[step - 1] * 0.3 * ALPHA[[1, 2, 1]]  # the odometry error of this step (of 220)
    truth = np.array([[2.0 + 0.3 * t, 2.0, 0.0] for t in range(step + 1)])  # the first corridor is straight
    scans = [simulate_scan(pose, walls, rng) for pose in truth]
    logodds = np.zeros(SHAPE)
    for pose, scan in zip(truth[:-1], scans[:-1]):  # the particle followed the true path: its map is right
        integrate_scan(logodds, pose, scan)
    occupied = np.argwhere(logodds > 0)
    d = np.sqrt(((np.indices(SHAPE).reshape(2, -1).T[:, None] - occupied) ** 2).sum(axis=2)).min(axis=1)
    return {"prev": truth[-2], "truth": truth[-1], "slip": slip, "u": STEP + slip, "alpha": ALPHA, "scan": scans[-1],
            "dist": np.minimum(RES * d.reshape(SHAPE), D_CAP), "cells": occupied[:, ::-1] * RES + ORIGIN + RES / 2}


@app.function
def improved_proposal(s):
    # from mobile_robotics/lecture15_grid_slam/solution.py (Task 4) and helpers.py (proposal_points), for one particle
    def log_target(x):  # the log of p(z | x, m) p(x | x_prev, u), the target of Grisetti et al. 2007, eq. 15-17
        return scan_log_likelihood(s["dist"], x, s["scan"]) + log_pose_density(x, s["u"], s["prev"], s["alpha"])

    c = sample_motion_model(np.random.default_rng(), s["u"], s["prev"], 0 * s["alpha"], 1)[0]  # the odometry guess
    coarse, stencil = BOX[5] * [0.01, 0.01, 0.004], np.array([0.004, 0.004, 0.0015])
    for _ in range(40):  # a box of 5^3 points (1 cm, 4 mrad apart) walks until its best point lies inside
        c = c + coarse[best := int(np.argmax(log_target(c + coarse)))]
        if np.abs(BOX[5][best]).max() < 2:
            break
    f = log_target(c + BOX[3] * stencil).reshape(3, 3, 3)  # 27 points give the curvature H at the maximum
    H = np.array([[np.gradient(np.gradient(f, axis=a), axis=b)[1, 1, 1] for b in range(3)] for a in range(3)])
    H[range(3), range(3)] = [np.diff(f, 2, axis=a).take(0, axis=a)[1, 1] for a in range(3)]
    lam, V = np.linalg.eigh(-H)
    sd = np.clip(1.0 / np.sqrt(np.maximum(lam, 1e-300)), 0.25, 12.5)  # standard deviations in stencil units
    points = c + (BOX[7] * sd) @ V.T * stencil  # K = 343 points around the maximum (deck 15, p27), one standard deviation apart
    tau = log_target(points)
    w = np.exp(tau - tau.max())
    mu = w @ points / w.sum()  # deck 15, p28
    cov = (w[:, None] * (points - mu)).T @ (points - mu) / w.sum()
    return mu, cov, tau.max() + math.log(w.sum() * np.prod(stencil * sd))  # the log weight log(eta dV), p29


@app.function
def course_numbers():
    # numbers that the lesson measured: name -> (results file, key, value as the text shows it)
    f, place = "mobile_robotics/lecture15_grid_slam/figures/results.json", "task4_proposal.corridor with columns."
    return {
        "motion_sd": (f, place + "motion_sd.2", 0.0214), "improved_sd": (f, place + "paper.sd.2", 0.0070),
        "log_weight": (f, place + "paper.log_weight", 88.97), "counted": (f, place + "monte_carlo.effective_samples", 3455),
        "runs": (f, "study.8.runs", 20), "good_m": (f, "settings.success_max_error", 0.5),
        "odometry_m": (f, "study.22.ate.median", 2.78), "improved_ms": (f, "study.8.ms_per_step.median", 25.0),
        "improved_n": (f, "study.8.particles", 5), "improved_good": (f, "study.8.successes", 13),
        "few_n": (f, "study.16.particles", 10), "few_good": (f, "study.16.successes", 4),
        "motion_n": (f, "study.17.particles", 30), "motion_good": (f, "study.17.successes", 16),
        "motion_ms": (f, "study.17.ms_per_step.median", 24.9),
        "noisy_motion_n": (f, "study.29.particles", 300), "noisy_motion_good": (f, "study.29.successes", 0),
        "noisy_improved_n": (f, "study.25.particles", 15), "noisy_improved_good": (f, "study.25.successes", 2),
    }


@app.function
def test_weight_equals_monte_carlo_and_the_lesson():
    s, n = lesson_scene(), course_numbers()
    mu, cov, log_weight = improved_proposal(s)
    draws = sample_motion_model(np.random.default_rng(1), s["u"], s["prev"], s["alpha"], 40_000)  # as run.py
    ll = scan_log_likelihood(s["dist"], draws, s["scan"])
    w = np.exp(ll - ll.max())  # the log of their mean is the same integral, a second way
    assert max(abs(log_weight - ll.max() - math.log(w.mean())), abs(log_weight - n["log_weight"][2])) < 0.1
    assert abs(w.sum() ** 2 / np.sum(w * w) / n["counted"][2] - 1.0) < 0.05  # the draws that count
    assert abs(draws[:, 2].std() / n["motion_sd"][2] - 1.0) < 0.03
    assert abs(math.sqrt(cov[2, 2]) / n["improved_sd"][2] - 1.0) < 0.1


@app.function
def test_the_true_pose_beats_shifted_poses():
    s, shift = lesson_scene(), np.vstack([np.zeros(3), np.diag([0.1, 0.1, 0.05]), -np.diag([0.1, 0.1, 0.05])])
    assert np.argmax(scan_log_likelihood(s["dist"], s["truth"] + shift, s["scan"])) == 0  # as task1_check of run.py


@app.function
def test_improved_heading_stays_narrow_for_each_noise():
    base = lesson_scene()
    for k in (0.5, 1.0, 2.0):  # the odometry noise grows 4-fold, the heading of the improved proposal stays
        mu, cov, _ = improved_proposal({**base, "u": STEP + k * base["slip"], "alpha": k * ALPHA})
        assert abs(mu[2]) < 0.01 and 0.005 < math.sqrt(cov[2, 2]) < 0.008


@app.cell(hide_code=True)
def _():
    import marimo as mo
    from wigglystuff import ObservablePlot, TangleLatex
    scene = lesson_scene()
    mo.md(r"""
    # Grid SLAM with a Rao-Blackwellized particle filter

    A robot maps a building with a laser scanner and wheel odometry. It has no landmarks and no map.
    Odometry alone is not enough: its errors add up, and the map breaks.
    A Rao-Blackwellized particle filter keeps a set of particles. Each particle is one guess of the whole path.
    With a known path a map is easy to build. So each particle builds its own grid map (Freiburg lecture deck 15, p6):

    $$p(x_{1:t}, m \mid z_{1:t}, u_{0:t-1}) = \underbrace{p(x_{1:t} \mid z_{1:t}, u_{0:t-1})}_{\text{path: particles}}
    \cdot \underbrace{p(m \mid x_{1:t}, z_{1:t})}_{\text{map: known poses}}$$

    At each step a particle draws a new pose and gets a weight from the scan. Then it adds the scan to its map.
    The scene is step 25 of the lesson
    [`mobile_robotics/lecture15_grid_slam/`](../../mobile_robotics/lecture15_grid_slam/README.md), in a corridor with columns.
    The particle followed the true path until now, so its map is correct.
    """)
    return ObservablePlot, TangleLatex, mo, scene


@app.cell(hide_code=True)
def _(TangleLatex, mo):
    turn = mo.ui.anywidget(TangleLatex(
        latex=(r"\begin{aligned}\log p(z_t \mid x, m) &= \sum_k \log\Big(z_{hit}\,\mathcal N(d_k; 0, \sigma_{hit}^2)"
               r" + \frac{z_{rand}}{r_{max}}\Big) \\ x &= x_{true}\ \text{turned by}\ \note{turn}{\tangle{turn}}^\circ\end{aligned}"),
        parameters={"turn": {"value": 0.0, "min_value": -3.0, "max_value": 3.0, "step": 0.2, "digits": 1, "color": "#246bce"}},
        notes={"turn": "heading error of the pose"}, theme="light"))
    mo.vstack([mo.md(f"""
    ## 1. How does the scan weigh a pose?

    The particle puts the end point of each beam into its own map. There it reads the distance $d_k$ to the closest
    occupied cell. Small distances give a large weight (beam endpoint model, Task 1 of the lesson).
    After one odometry step the heading has a standard deviation of {math.degrees(course_numbers()["motion_sd"][2]):.1f} degrees.
    Predict first: with such a turn, does the pose keep half of its weight, a tenth, or less?
    """), turn])
    return (turn,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, scene, turn):
    _sd, _hit = round(math.degrees(course_numbers()["motion_sd"][2]), 1), scene["scan"] < MAX_RANGE
    _poses = scene["truth"] + np.radians([[0, 0, 0], [0, 0, turn.values["turn"]], [0, 0, _sd]])  # true, turned, typical
    _a = _poses[1, 2] + ANGLES[_hit]
    _ends = _poses[1, :2] + scene["scan"][_hit, None] * np.stack([np.cos(_a), np.sin(_a)], axis=1)
    _ll = scan_log_likelihood(scene["dist"], _poses, scene["scan"])
    _plot = ObservablePlot("""Plot.plot({ style: { fontSize: "15px" }, marginLeft: 52, marginBottom: 46, marginTop: 30,
        width, height, x: { domain: [4.9, 12.5], label: "x (m)" }, y: { domain: [-1, 5], label: "y (m)" },
        marks: [Plot.dot(cells, { r: 4.5, symbol: "square", fill: "#8a8a8a" }), Plot.dot(ends, { r: 4, fill: "#147a68" }),
                Plot.dot([pose], { r: 8, fill: "#246bce" })] })""",
        variables={"cells": scene["cells"], "ends": _ends, "pose": _poses[1, :2]}, width=640, height=525)
    mo.vstack([_plot, mo.md(f"""
    Grey: the occupied cells of the particle's map. Green: the end points of the scan. Blue: the pose.
    The turned pose keeps **1/{math.exp(_ll[0] - _ll[1]):,.0f}** of the weight of the true pose.
    """), mo.accordion({"Answer": mo.md(f"""
    Less than a tenth: a turn of {_sd} degrees leaves **1/{math.exp(_ll[0] - _ll[2]):.0f}** of the weight. The end points
    move by a few centimeters only, but {int(_hit.sum())} beams judge together. So the scan is a sharp judge of the heading.
    """)})])
    return


@app.cell(hide_code=True)
def _(TangleLatex, mo):
    noise = mo.ui.anywidget(TangleLatex(
        latex=(r"\begin{aligned}\text{noise}\quad & \alpha = \note{k}{\tangle{k}} \cdot (0.05,\ 0.05,\ 0.1,\ 0.02) \\"
               r"\text{motion}\quad & x_t \sim p(x_t \mid x_{t-1}, u_t) \\"
               r"\text{improved}\quad & x_t \sim \mathcal N(\mu, \Sigma) \approx \tfrac{1}{\eta}\,"
               r"p(z_t \mid x_t, m)\, p(x_t \mid x_{t-1}, u_t)\end{aligned}"),
        parameters={"k": {"value": 1.0, "min_value": 0.5, "max_value": 2.0, "step": 0.1, "digits": 1, "color": "#b45b1b"}},
        notes={"k": "odometry noise, 1 = the lesson"}, theme="light"))
    mo.vstack([mo.md(rf"""
    ## 2. Draw first, or look at the scan first?

    The motion proposal draws the new pose from the odometry model alone (noise $\alpha$: deck 06, p13). The scan can only
    weigh the draw afterwards. The improved proposal multiplies the odometry model by the scan likelihood before it draws
    (deck 15, p25). A Gaussian $\mathcal N(\mu, \Sigma)$ approximates this product from {len(BOX[7])} points near its maximum
    (Grisetti et al. 2007, eq. 15-17). The weight $\eta\,\Delta V$ of the particle does not depend on the drawn pose (deck 15, p29).
    Set the odometry noise to 2. Predict first: which cloud gets taller, the orange one, the blue one, or both?
    """), noise])
    return (noise,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, noise, scene):
    _s = {**scene, "u": STEP + noise.values["k"] * scene["slip"], "alpha": noise.values["k"] * ALPHA}
    _draws = sample_motion_model(np.random.default_rng(8), _s["u"], _s["prev"], _s["alpha"], 150)
    _w = np.exp(scan_log_likelihood(_s["dist"], _draws, _s["scan"]))  # the weights of the motion draws
    _mu, _cov, _ = improved_proposal(_s)
    _plot = ObservablePlot("""const cm = d => 100 * d[0], degrees = d => 180 / Math.PI * d[2]; return Plot.plot({
        width, height, r: { type: "identity" }, style: { fontSize: "15px" }, marginLeft: 52, marginBottom: 46, marginTop: 30,
        x: { domain: [-22, 12], label: "error along the corridor (cm)" }, y: { domain: [-2, 12], label: "heading error (degrees)" },
        marks: [Plot.dot(motion, { x: cm, y: degrees, r: (d, i) => radius[i], fill: "#b45b1b", fillOpacity: 0.55 }),
                Plot.dot(improved, { x: cm, y: degrees, r: 3.5, fill: "#246bce", fillOpacity: 0.7 }),
                Plot.dot([[0, 0]], { r: 9, symbol: "plus", stroke: "#111", strokeWidth: 3 })] })""", width=640, height=420,
        variables={"motion": _draws - _s["truth"], "radius": 3 + 10 * np.sqrt(_w / _w.max()),
                   "improved": np.random.default_rng(3).multivariate_normal(_mu, _cov, 150) - _s["truth"]})
    _n = type("Numbers", (), {name: entry[2] for name, entry in course_numbers().items()})  # the lesson's numbers: _n.name
    mo.vstack([_plot, mo.md(rf"""
    Orange: 150 draws of the motion proposal, a larger dot has a larger weight. Blue: 150 draws of the improved proposal.
    Cross: the true pose. Draws that count, $n_{{eff}} = 1 / \sum_i \tilde w_i^2$ (deck 15, p34):
    **{_w.sum() ** 2 / np.sum(_w * _w):.0f} of 150** orange. The blue draws share one weight, so the formula gives 150 for them. Heading spread:
    **{math.degrees(_draws[:, 2].std()):.1f}** degrees against **{math.degrees(math.sqrt(_cov[2, 2])):.1f}** degrees.
    """), mo.accordion({"Answer": mo.md(f"""
    Only the orange cloud gets taller. The scan fixes the heading, so the blue cloud stays flat.
    Both clouds get wider: the scan says little about the position along the walls.
    The motion proposal spends most of its draws on headings that the scan rejects.
    At its own noise the lesson measured a heading spread of {_n.motion_sd} rad against {_n.improved_sd:.4f} rad.
    """)}), mo.md(f"""
    ## The whole filter

    The lesson ran each filter {_n.runs} times around its ring of corridors. Odometry alone had a path error of
    {_n.odometry_m} m (median RMSE). A run is good when the path of the best particle stays within {_n.good_m} m of the true path.
    The improved proposal gave {_n.improved_good} good runs with {_n.improved_n} particles.
    The motion proposal gave {_n.few_good} good runs with {_n.few_n} particles and {_n.motion_good} with {_n.motion_n}.
    An improved particle costs more time: {_n.improved_n} of them took {_n.improved_ms} ms a step,
    {_n.motion_n} motion particles {_n.motion_ms} ms. Doubled odometry noise broke both. Good runs:
    {_n.noisy_motion_good} with {_n.noisy_motion_n} motion particles, {_n.noisy_improved_good} with {_n.noisy_improved_n} improved particles.
    This last filter resamples only when $n_{{eff}}$ falls below half of its particles. The others resample at each step.
    """)])
    return


if __name__ == "__main__":
    app.run()
