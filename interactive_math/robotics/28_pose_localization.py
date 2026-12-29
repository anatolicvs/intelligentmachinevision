# /// script
# requires-python = ">=3.11"
# dependencies = ["marimo>=0.23.3", "wigglystuff==0.6.2", "numpy"]
# ///

import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")

with app.setup:
    import numpy as np
    # The waypoints of the simulated drives of both sheets: fundamentals/landmark_slam/simulator.py
    WAYPOINTS = np.array([[1.0, 1.5], [1.0, 7.5], [2.5, 9.2], [6.0, 9.8], [9.0, 8.4],
                          [9.8, 6.0], [9.9, 2.0], [8.6, 1.1], [5.0, 1.3], [5.0, 5.0]])
    ALPHA = (0.1, 0.1, 0.05, 0.05)       # odometry noise of the simulator and of sheet 06, Ex 2a
    Q_SHEET = np.diag([0.2, 0.2, 0.02])  # motion noise Q_t of sheet 07, Ex 2b
    R_SHEET = 0.5                        # range noise R_t = 0.5 I of sheet 07, Ex 3b
    SIGMA_R = 0.2                        # range noise [m] in the particle weights of sheet 06, Ex 2b
    CIRCLE_95 = np.sqrt(-2 * np.log(0.05)) * np.array([[np.cos(a), np.sin(a)] for a in np.linspace(0, 2 * np.pi, 25)]).T


@app.function
def motion(pose, u, noise=0.0):
    # from fundamentals/landmark_slam/models.py: odometry model g, u = (rot1, trans, rot2), noise as on deck 06, page 24
    r1, t, r2 = np.abs(u)
    u = u + noise * np.array([ALPHA[0] * r1 + ALPHA[1] * t, ALPHA[2] * t + ALPHA[3] * (r1 + r2), ALPHA[0] * r2 + ALPHA[1] * t])
    heading = pose[..., 2] + u[..., 0]
    return np.stack([pose[..., 0] + u[..., 1] * np.cos(heading), pose[..., 1] + u[..., 1] * np.sin(heading),
                     (heading + u[..., 2] + np.pi) % (2 * np.pi) - np.pi], axis=-1)


@app.function
def simulate(seed):
    # from fundamentals/landmark_slam/simulator.py, default configuration: the same drive for the same seed
    rng = np.random.default_rng(seed)
    landmarks = []
    while len(landmarks) < 9:  # uniform in [0, 10]^2, at least 1.67 m apart
        p = rng.uniform(0.0, 10.0, 2)
        if all(np.hypot(*(p - q)) >= 5.0 / 3.0 for q in landmarks):
            landmarks.append(p)
    landmarks = np.array(landmarks)
    x, wp, truth, steps = np.zeros(3), 0, [np.zeros(3)], []
    while True:  # turn towards the next waypoint, at most 0.25 rad, then drive 0.1 m
        while wp < len(WAYPOINTS) and np.hypot(*(WAYPOINTS[wp] - x[:2])) < 0.15:
            wp += 1
        if wp == len(WAYPOINTS):
            break
        turn = np.arctan2(WAYPOINTS[wp, 1] - x[1], WAYPOINTS[wp, 0] - x[0]) - x[2]
        u = np.array([np.clip((turn + np.pi) % (2 * np.pi) - np.pi, -0.25, 0.25), 0.1, 0.0])
        x = motion(x, u, rng.standard_normal(3))  # the true motion is the odometry plus noise
        r = np.hypot(landmarks[:, 0] - x[0], landmarks[:, 1] - x[1])
        ids = np.flatnonzero(r < 5.0)
        noise = rng.multivariate_normal(np.zeros(2), np.diag([0.1**2, 0.05**2]), size=ids.size)  # range, bearing
        truth.append(x)
        steps.append((u, ids, r[ids] + noise[:, 0]))  # the filters of both sheets use the ranges only
    return {"landmarks": landmarks, "truth": np.array(truth), "steps": steps}


@app.function
def prediction_step(mu, sigma, u, Q):
    # from mobile_robotics/sheet07_ekf/solution.py: mu_bar = g(u, mu), Sigma_bar = G Sigma G^T + Q
    a = mu[2] + u[0]
    G = np.array([[1.0, 0.0, -u[1] * np.sin(a)], [0.0, 1.0, u[1] * np.cos(a)], [0.0, 0.0, 1.0]])
    return motion(mu, u), G @ sigma @ G.T + Q


@app.function
def correction_step(mu_bar, sigma_bar, landmarks, ranges, range_var):
    # from mobile_robotics/sheet07_ekf/solution.py: K = Sigma_bar H^T (H Sigma_bar H^T + R)^-1, then mean and covariance
    d = mu_bar[:2] - landmarks                                   # robot minus landmark, one row for each range
    z_hat = np.hypot(d[:, 0], d[:, 1])                           # h(mu_bar): the ranges that the mean expects
    H = np.column_stack([d / z_hat[:, None], np.zeros(len(d))])  # the heading column is 0
    K = np.linalg.solve(H @ sigma_bar @ H.T + range_var * np.eye(len(d)), H @ sigma_bar).T
    return mu_bar + K @ (ranges - z_hat), (np.eye(3) - K @ H) @ sigma_bar


@app.function
def run_ekf(run, q=1.0, mu0=(0.0, 0.0, 0.0)):
    # from mobile_robotics/sheet07_ekf/helpers.py: the filter loop with the noise q Q_t and R_t, start covariance I
    mu, sigma = np.array(mu0, dtype=float), np.eye(3)
    beliefs = [(mu, sigma)]
    for u, ids, z in run["steps"]:
        mu, sigma = prediction_step(mu, sigma, u, q * Q_SHEET)
        mu, sigma = correction_step(mu, sigma, run["landmarks"][ids], z, R_SHEET)
        beliefs.append((mu, sigma))
    return tuple(np.array(part) for part in zip(*beliefs))  # means (T + 1, 3) and covariances (T + 1, 3, 3)


@app.function
def errors(run, means, covs):
    # from mobile_robotics/sheet07_ekf/helpers.py: distance to the robot at each step, its RMS, the mean pose NEES
    e = run["truth"] - means
    e[:, 2] = np.arctan2(np.sin(e[:, 2]), np.cos(e[:, 2]))
    nees = np.einsum("ti,ti->t", e, np.linalg.solve(covs, e[..., None])[..., 0])  # e^T Sigma^-1 e
    return np.hypot(e[:, 0], e[:, 1]), np.sqrt(np.mean(e[:, 0] ** 2 + e[:, 1] ** 2)), nees[1:].mean()


@app.function
def particle_filter(run, n, seed, steps):
    # from mobile_robotics/sheet06_discrete_pf: the three tasks of solution.py in the loop of helpers.py
    rng = np.random.default_rng(seed)
    p = np.column_stack([rng.uniform(-1.0, 12.0, n), rng.uniform(0.0, 10.0, n), rng.uniform(-np.pi, np.pi, n)])
    clouds = [p]  # a global start: uniform in the map, any heading
    for u, ids, z in run["steps"][:steps]:
        p = motion(p, u, rng.standard_normal((n, 3)))                     # Ex 2a: each particle draws its own noise
        lm = run["landmarks"][ids]
        expected = np.hypot(lm[:, 0] - p[:, :1], lm[:, 1] - p[:, 1:2])    # the ranges that each particle expects
        log_w = -0.5 * (((z - expected) / SIGMA_R) ** 2).sum(axis=1)     # Ex 2b: log of the weight
        c = np.cumsum(np.exp(log_w - log_w.max()))
        pointers = (np.arange(n) + 1.0 - rng.random()) / n * c[-1]      # Ex 2c: one random number, n pointers
        p = p[np.minimum(np.searchsorted(c, pointers), n - 1)]
        clouds.append(p)
    return clouds


@app.function
def course_numbers():
    # Numbers that the two lessons measured: name -> (results file, key, value as the text shows it)
    pf, kf = (f"mobile_robotics/{sheet}/figures/results.json" for sheet in ("sheet06_discrete_pf", "sheet07_ekf"))
    return {
        "drives": (kf, "study.seeds", 100),
        "odometry_end": (kf, "study.filters.odometry only.final_pos_err.mean", 1.41),
        "sheet_error": (kf, "study.filters.EKF, sheet noise.ate.mean", 0.078),
        "sheet_nees": (kf, "study.filters.EKF, sheet noise.nees_time_mean.mean", 0.035),
        "matched_error": (kf, "study.filters.EKF, matched noise.ate.mean", 0.047),
        "matched_nees": (kf, "study.filters.EKF, matched noise.nees_time_mean.mean", 3.04),
        "starts": (pf, "seeds_per_row", 30),
        "found_300": (pf, "ex2.sim_global_N300.successes", 9),
        "found_1000": (pf, "ex2.sim_global_N1000.successes", 16),
        "found_3000": (pf, "ex2.sim_global_N3000.successes", 26),
        "found_known": (pf, "ex2.sim_tracking_N1000.successes", 30),
        "found_limit": (pf, "success_rule.simulated_pos_err_last50_below_m", 0.5),
    }


@app.function
def test_the_drive_and_the_ekf_are_those_of_the_lesson():
    run = simulate(1)  # expected values: simulator.py and sheet07_ekf/helpers.py of the lesson, seed 1
    assert len(run["steps"]) == 321 and np.allclose(run["truth"][-1], [4.98471222, 4.87007282, 1.50974463], atol=1e-8)
    rms, nees = zip(*(errors(run, *run_ekf(run, 10.0**k))[1:] for k in (0.0, -1.0, -2.5, -4.0)))
    assert abs(rms[0] - 0.06888506) < 1e-7 and abs(nees[0] - 0.03609720) < 1e-7
    assert 2.5 < nees[2] < 3.5 and nees[3] > 50 and rms[1] < rms[0] < rms[2] < rms[3]  # the answer of section 1


@app.function
def test_both_steps_match_numerical_jacobians():
    rng = np.random.default_rng(0)
    mu, u, lm = np.array([1.0, 2.0, 0.7]), np.array([0.3, 0.5, -0.2]), rng.uniform(0.0, 10.0, (3, 2))
    sigma = np.cov(rng.standard_normal((3, 9)))
    G, H = (np.column_stack([(f(mu + d) - f(mu - d)) / 2e-6 for d in 1e-6 * np.eye(3)])
            for f in (lambda p: motion(p, u), lambda p: np.hypot(*(p[:2] - lm).T)))
    assert np.allclose(prediction_step(mu, sigma, u, Q_SHEET)[1], G @ sigma @ G.T + Q_SHEET, atol=1e-7)
    after = correction_step(mu, sigma, lm, np.array([4.0, 5.0, 6.0]), R_SHEET)[1]
    assert np.allclose(np.linalg.inv(after), np.linalg.inv(sigma) + H.T @ H / R_SHEET, atol=1e-6)  # information form


@app.function
def test_a_global_start_with_particles_and_with_one_gaussian():
    run = simulate(1)
    truth, (a, b) = run["truth"], run["landmarks"][run["steps"][2][1]]  # steps 3 to 8 see these two landmarks
    few, many = (particle_filter(run, n, 0, 50) for n in (300, 3000))
    ring = np.hypot(*(many[1][:, :2] - run["landmarks"][run["steps"][0][1][0]]).T)
    assert np.all(np.abs(ring - run["steps"][0][2][0]) < 4 * SIGMA_R)  # after one range the particles lie on a ring
    near = [np.hypot(*(c[t][:, :2] - truth[t, :2]).T).min() for c in (few, many) for t in (10, 50)]
    assert min(near[:2]) > 1.0 and max(near[2:]) < 0.2  # 300 particles lose the place of the robot, 3,000 keep it
    means, covs = run_ekf(run, mu0=(5.5, 5.0, 0.0))
    side = [np.sign((b[0] - a[0]) * (p[:, 1] - a[1]) - (b[1] - a[1]) * (p[:, 0] - a[0])) for p in (means, truth, many[5], many[9])]
    assert 0.3 < np.mean(side[2] == side[1][5]) < 0.7 and np.all(side[3] == side[1][9])  # two places, then one
    assert np.all(side[0][:38] != side[1][:38]) and errors(run, means, covs)[0][38:].max() < 0.5  # wrong side until 37


@app.cell(hide_code=True)
def _():
    import marimo as mo
    from wigglystuff import ObservablePlot, TangleLatex
    run, cn = simulate(1), {k: v[2] for k, v in course_numbers().items()}  # seed 1: the drive in the figure of sheet 06
    clouds = {n: particle_filter(run, n, 0, 100) for n in (300, 3000)}     # a global start with 300 and 3,000 particles
    lost = run_ekf(run, mu0=(5.5, 5.0, 0.0))                               # an EKF that starts in the middle of the map
    fixed = {k: errors(run, *run_ekf(run, 10.0**k))[1:] for k in (0.0, -1.0, -2.5, -4.0)}  # for the answer of section 1
    noise = mo.ui.anywidget(TangleLatex(
        latex=r"\bar\Sigma_t = G_t\,\Sigma_{t-1}\,G_t^\top + q\,Q_t, \qquad \log_{10} q = \note{e}{\tangle{e}}",
        parameters={"e": {"value": 0.0, "min_value": -4.0, "max_value": 0.0, "step": 0.5, "digits": 1, "color": "#b45b1b"}},
        notes={"e": "0 is the sheet"}, theme="light"))
    step = mo.ui.slider(0, 100, value=0, label="step", show_value=True, full_width=True)
    mo.md(rf"""
    # Localization on a pose: EKF against particle filter
    A robot drives {0.1 * len(run["steps"]):.0f} m between {len(run["landmarks"])} landmarks at known places.
    Its wheels report each step of 0.1 m as a turn, a drive and a turn. This report is the odometry.
    Its errors add up: after such a drive the odometry alone is {cn["odometry_end"]} m off (mean of {cn["drives"]} drives).
    A sensor reads the range to each landmark within 5 m, with a noise of 0.1 m.
    A localization filter joins both sources to a belief about the pose $(x, y, \theta)$.
    The drive and the functions come from two lessons on the Freiburg course "Introduction to Mobile Robotics":
    [`mobile_robotics/sheet07_ekf/`](../../mobile_robotics/sheet07_ekf/README.md) and
    [`mobile_robotics/sheet06_discrete_pf/`](../../mobile_robotics/sheet06_discrete_pf/README.md).
    """)
    return ObservablePlot, clouds, cn, fixed, lost, mo, noise, run, step


@app.cell(hide_code=True)
def _(ObservablePlot, cn, fixed, mo, noise, run):
    _means, _covs = run_ekf(run, 10.0 ** noise.values["e"])
    _ellipses = [{"k": k, "x": float(x), "y": float(y)} for k in range(0, len(_means), 15)
                 for x, y in (_means[k, :2, None] + np.linalg.cholesky(_covs[k, :2, :2]) @ CIRCLE_95).T]
    _lines = {name: [{"x": float(x), "y": float(y)} for x, y in a[:, :2]]
              for name, a in (("truth", run["truth"]), ("mean", _means), ("landmarks", run["landmarks"]))}
    _plot = ObservablePlot("""
        Plot.plot({
            width, aspectRatio: 1, marginBottom: 48, marginTop: 30, style: { fontSize: "15px" },
            x: { domain: [-3, 12.5], label: "x [m]" }, y: { domain: [-3, 12.5], label: "y [m]" },
            marks: [
                Plot.line(truth, { x: "x", y: "y", stroke: "#bbbbbb", strokeWidth: 7 }),
                Plot.line(ellipses, { x: "x", y: "y", z: "k", stroke: "#b45b1b", strokeWidth: 1.5, clip: true }),
                Plot.line(mean, { x: "x", y: "y", stroke: "#246bce", strokeWidth: 2, clip: true }),
                Plot.dot(landmarks, { x: "x", y: "y", symbol: "plus", stroke: "#222222", strokeWidth: 2.5, r: 7 }),
            ] })
        """, variables={"ellipses": _ellipses, **_lines}, width=640)
    _, _rms, _nees = errors(run, _means, _covs)
    mo.vstack([mo.md(rf"""
    ## 1. What does a wrong motion noise do to the EKF?
    The extended Kalman filter (EKF) keeps the belief as one Gaussian: a mean $\mu_t$ and a covariance $\Sigma_t$.
    The prediction moves the mean with the odometry and widens the covariance by the motion noise $Q_t$.
    The correction pulls the mean towards the ranges. The range noise $R_t$ says how far it trusts them (lecture deck 11, page 18).
    Sheet 07 sets $Q_t = \mathrm{{diag}}(0.2,\ 0.2,\ 0.02)$ and $R_t = 0.5\,I$.
    This $Q_t$ gives $x$ and $y$ a standard deviation of {np.sqrt(Q_SHEET[0, 0]):.2f} m in each step of 0.1 m.
    Predict: does a smaller $Q_t$ bring the mean closer to the true path? Then drag the number.
    """), noise, _plot, mo.md(rf"""
    Gray: the true path. Blue: the mean of the EKF. Orange: its 95 % ellipse at each 15th step. Crosses: the landmarks.
    RMS position error over the drive: **{_rms:.3f} m**. Mean of the pose NEES: **{_nees:.3g}**.
    The NEES is the normalized estimation error squared, $e^\top \Sigma_t^{{-1}} e$. A filter that knows its error has 3 on average.
    """), mo.accordion({"The answer": mo.md(rf"""
    At first yes: at $-1$ the error falls from {fixed[0.0][0]:.3f} m to {fixed[-1.0][0]:.3f} m. Then no.
    At $-4$ the filter trusts its wheels too much, and the error grows to {fixed[-4.0][0]:.2f} m.
    Its small ellipses miss the true path: NEES {fixed[-4.0][1]:.0f}.
    With the $Q_t$ of the sheet the ellipses are far too wide: NEES {fixed[0.0][1]:.3f}.
    At $-2.5$ the NEES is {fixed[-2.5][1]:.1f}, but the error is {fixed[-2.5][0]:.2f} m.
    So the NEES tells whether the ellipses fit the error. It does not tell whether the error is small.

    The lesson measured {cn["drives"]} drives. The sheet values give a NEES of {cn["sheet_nees"]} and an error of {cn["sheet_error"]} m.
    Noise values that fit the simulator give a NEES of {cn["matched_nees"]} and an error of {cn["matched_error"]} m.
    """)})])
    return


@app.cell(hide_code=True)
def _(ObservablePlot, clouds, cn, lost, mo, run, step):
    _t, _truth, _seen = step.value, run["truth"], [len(ids) for _, ids, _ in run["steps"]]
    _off = {n: np.hypot(*(clouds[n][_t][:, :2].mean(axis=0) - _truth[_t, :2])) for n in clouds}
    _ekf = errors(run, *lost)[0]
    _back = int(np.flatnonzero(_ekf >= cn["found_limit"])[-1]) + 1
    _dots = [{"x": float(x), "y": float(y), "who": f"{n:,} particles"} for n in clouds for x, y in clouds[n][_t][:, :2]]
    _ring = [{"x": float(x), "y": float(y), "who": "EKF"}
             for x, y in (lost[0][_t, :2, None] + np.linalg.cholesky(lost[1][_t, :2, :2]) @ CIRCLE_95).T]
    _plot = ObservablePlot("""
        Plot.plot({
            width, aspectRatio: 1, marginBottom: 48, marginTop: 44, style: { fontSize: "15px" },
            x: { domain: [-3.5, 12.5], label: "x [m]" }, y: { domain: [-1.5, 11], label: "y [m]" },
            fx: { domain: ["300 particles", "3,000 particles", "EKF"], label: null },
            marks: [
                Plot.dot(dots, { x: "x", y: "y", fx: "who", fill: "#246bce", r: 1.5, clip: true }),
                Plot.line(ring, { x: "x", y: "y", fx: "who", stroke: "#b45b1b", strokeWidth: 3, clip: true }),
                Plot.dot(landmarks, { x: "x", y: "y", symbol: "plus", stroke: "#222222", strokeWidth: 2, r: 6 }),
                Plot.dot([robot], { x: "x", y: "y", stroke: "#222222", strokeWidth: 3, r: 10 }),
            ] })
        """, variables={"dots": _dots, "ring": _ring, "landmarks": [{"x": float(x), "y": float(y)} for x, y in run["landmarks"]],
                        "robot": {"x": float(_truth[_t, 0]), "y": float(_truth[_t, 1])}}, width=900)
    mo.vstack([mo.md(r"""
    ## 2. The robot does not know its start. Which belief finds it?
    The particle filter keeps the belief as $N$ guesses of the pose: the particles (lecture deck 09, page 2).
    At a global start they lie all over the map. In each step a particle moves with the odometry and its own noise.
    Then its weight says how well the ranges $z_j$ to the landmarks $l_j$ fit its place (sheet 06, Ex 2b):

    $$w^{[k]} \propto \prod_j \mathcal N\big(z_j;\ \lVert l_j - (x^{[k]}, y^{[k]}) \rVert,\ 0.2^2\big)$$

    Resampling draws $N$ new particles from the old ones. On average, the number of copies is proportional to the weight.
    The EKF has one mean only. Here it starts in the middle of the map, with the noise values of sheet 07.
    Predict: step 1 brings one range. Which shape do the particles form after it? Then move the slider.
    """), step, _plot, mo.md(rf"""
    Blue: the particles. Orange: the 95 % ellipse of the EKF. Ring: the robot. Crosses: the landmarks.
    Ranges in step {_t}: {_seen[_t - 1] if _t else 0}. Distance from the mean to the robot:
    **{_off[300]:.2f} m** with 300 particles and **{_off[3000]:.2f} m** with 3,000 particles. The EKF is **{_ekf[_t]:.2f} m** off.
    """), mo.accordion({"The answer": mo.md(rf"""
    A ring around one landmark. One range gives the distance, not the direction, so each place on the ring fits.
    Steps {_seen.index(2) + 1} to {_seen.index(3)} bring two ranges. Two places fit, one on each side of the line through the two landmarks.
    The 3,000 particles keep both places. Step {_seen.index(3) + 1} brings a third range, and they drop the wrong place.
    One Gaussian holds one place only. This EKF starts on the wrong side of the line and stays there until step {_back - 1}.
    From step {_back} on it is within {cn["found_limit"]} m of the robot.
    The 300 particles lose the right place. Resampling only copies particles.
    In a straight step the motion noise along the path is {1000 * ALPHA[2] * 0.1:.0f} mm (one standard deviation).

    The lesson counted {cn["starts"]} global starts, each in a new world, until the end of the drive.
    300 particles found the robot in {cn["found_300"]} runs, 1,000 in {cn["found_1000"]} and 3,000 in {cn["found_3000"]}.
    "Found" means that the mean stays within {cn["found_limit"]} m of the robot over the last 50 steps.
    From a known start, all {cn["found_known"]} runs with 1,000 particles met this condition.
    """)})])
    return


if __name__ == "__main__":
    app.run()
