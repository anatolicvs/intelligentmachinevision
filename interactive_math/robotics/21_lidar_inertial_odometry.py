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
def scan_period():
    """Time between two LiDAR scans in s: 10 turns each second (integrations/plain_slam/rig.py, LidarConfig)."""
    return 0.1


@app.function
def rig_imu():
    """Accelerometer errors of the simulated rig of the lesson (integrations/plain_slam/rig.py, ImuNoise).

    The rig gives the white noise as the standard deviation of one sample at 200 Hz. The density N is that
    value times sqrt(1 / 200 Hz). The bias is the standard deviation of the constant part of the bias.
    """
    rate = 200.0
    return {"density": 2.5e-2 * math.sqrt(1.0 / rate), "bias": 5.0e-2, "rate": rate}


@app.function
def drift_view():
    """Size of the seeded Monte Carlo of section 1: steps, paths, paths drawn, seed (ours)."""
    return {"steps": 200, "paths": 60, "shown": 12, "seed": 7}


@app.function
def scan_view():
    """Size of the seeded Monte Carlo of section 2: noisy scans, Gauss-Newton steps, seed (ours)."""
    return {"draws": 200, "iterations": 2, "seed": 3}


@app.function
def fusion_scene():
    """The scan of section 3: points, point noise in m, and the seeds of the two directions (ours)."""
    return {"n_points": 40, "sigma": 0.02, "seed_weak": 5, "seed_strong": 4}


@app.function
def ellipse_level():
    """Probability mass inside the drawn covariance ellipses."""
    return 0.95


@app.function
def drift_mean(b, t):
    """Position error of dead reckoning from a constant accelerometer bias b: e(t) = b t^2 / 2."""
    return 0.5 * b * np.asarray(t, dtype=float) ** 2


@app.function
def drift_std(density, t):
    """Standard deviation of the position error from white acceleration noise of density N: N t^(3/2) / sqrt(3)."""
    return density * np.asarray(t, dtype=float) ** 1.5 / math.sqrt(3.0)


@app.function
def drift_std_steps(density, n, dt):
    """Exact standard deviation after n steps of p += v dt + a dt^2 / 2, v += a dt.

    Each sample has the noise N / sqrt(dt). The position is dt^2 * sum_m (m - 1/2) a_m,
    so its variance is N^2 dt^3 (n^3 / 3 - n / 12).
    """
    return density * math.sqrt(dt ** 3 * (n ** 3 / 3.0 - n / 12.0))


@app.function
def crossover_time(b, density):
    """Time at which b t^2 / 2 equals N t^(3/2) / sqrt(3): t* = 4 N^2 / (3 b^2). Infinite for b = 0."""
    return math.inf if b <= 0.0 else 4.0 * density ** 2 / (3.0 * b ** 2)


@app.function
def integrate_steps(accel, dt):
    """Dead reckoning in one axis, one sample at a time: p += v dt + a dt^2 / 2, then v += a dt.

    This is the position rule of the IMU integration of plain_slam_ros2 (src/imu_preintegrator.cpp:59-78)
    and of integrations/plain_slam/rig.py (integrate_imu), reduced to one axis without rotation.
    """
    p, v, out = 0.0, 0.0, [0.0]
    for a in accel:
        p = p + v * dt + 0.5 * a * dt * dt
        v = v + a * dt
        out.append(p)
    return np.array(out)


@app.function
def dead_reckoning(b, density, t_end, n_steps, n_paths, seed):
    """Seeded Monte Carlo of the position error of dead reckoning, all paths at once.

    Each sample reads a = b + w with w ~ N(0, N^2 / dt), and the rule is the one of integrate_steps.
    Returns the times (n_steps + 1,) and the errors (n_paths, n_steps + 1).
    """
    dt = t_end / n_steps
    rng = np.random.default_rng(seed)
    a = b + rng.normal(0.0, density / math.sqrt(dt), (n_paths, n_steps))
    v_before = np.concatenate([np.zeros((n_paths, 1)), np.cumsum(a, axis=1)[:, :-1] * dt], axis=1)
    p = np.cumsum(v_before * dt + 0.5 * a * dt * dt, axis=1)
    return np.linspace(0.0, t_end, n_steps + 1), np.concatenate([np.zeros((n_paths, 1)), p], axis=1)


@app.function
def rot2(theta):
    """2D rotation matrix for the angle theta in radians."""
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -s], [s, c]])


@app.function
def wall_scan(alpha_deg, n_points, half_width=1.5, half_length=2.0):
    """Scan points of four walls in two directions, seen from the true pose (the identity).

    Walls 1 and 2 run along x, with the normals (0, 1) and (0, -1). Walls 3 and 4 are walls 1 and 2,
    turned by alpha. Each wall is the line n^T q = half_width. It holds n_points / 4 points, evenly spaced
    from -half_length to half_length around its point nearest to the sensor.
    Returns the points (n, 2), their normals (n, 2) and the offsets c (n,) with n^T q = c.
    """
    m = max(int(n_points) // 4, 2)
    s = np.linspace(-half_length, half_length, m)
    n1 = np.array([0.0, 1.0])
    n2 = rot2(math.radians(alpha_deg)) @ n1
    points, normals = [], []
    for nv in (n1, -n1, n2, -n2):
        along = np.array([-nv[1], nv[0]])
        points.append(half_width * nv + s[:, None] * along)
        normals.append(np.tile(nv, (m, 1)))
    points, normals = np.vstack(points), np.vstack(normals)
    return points, normals, np.full(len(points), half_width)


@app.function
def line_residuals(pose, points, normals, offsets):
    """Point-to-line residuals r_i = n_i^T (R p_i + t) - c_i with c_i = n_i^T q_i, for pose = (t_x, t_y, theta).

    2D form of the point-to-plane residual of plain_slam_ros2 (src/joint_optimizer.cpp:100, opposite sign).
    """
    pose = np.asarray(pose, dtype=float)
    moved = points @ rot2(pose[2]).T + pose[:2]
    return np.sum(normals * moved, axis=1) - offsets


@app.function
def line_jacobian(pose, points, normals):
    """Rows dr_i / d(t_x, t_y, theta) = (n_i^T, n_i^T S R p_i), with S the turn by 90 degrees.

    2D form of dr/dt = -n^T and dr/dR = n^T (R p)^ in plain_slam_ros2 (src/joint_optimizer.cpp:105-109),
    whose residual has the opposite sign.
    """
    rp = points @ rot2(float(pose[2])).T
    return np.column_stack([normals, normals[:, 0] * (-rp[:, 1]) + normals[:, 1] * rp[:, 0]])


@app.function
def information_matrix(alpha_deg, n_points, sigma):
    """H = J^T J / sigma^2 at the true pose: a 3 x 3 matrix over (t_x, t_y, theta)."""
    points, normals, _ = wall_scan(alpha_deg, n_points)
    jac = line_jacobian(np.zeros(3), points, normals)
    return jac.T @ jac / sigma ** 2


@app.function
def translation_eigenvalues(alpha_deg, n_points, sigma):
    """Closed form of the eigenvalues of the translation block of H: n (1 -+ cos alpha) / (2 sigma^2), small first."""
    c = math.cos(math.radians(alpha_deg))
    scale = n_points / (2.0 * sigma ** 2)
    return np.array([scale * (1.0 - c), scale * (1.0 + c)])


@app.function
def gauss_newton(points, normals, offsets, pose0, iterations):
    """Gauss-Newton on the point-to-line cost for M scans at once.

    points has the shape (M, n, 2). Each step solves (J^T J) delta = -J^T r, as the scan-matching chapter
    of the plain_slam_ros2 book does. Returns the poses (iterations + 1, M, 3), the start first.
    """
    pts = np.asarray(points, dtype=float)
    x = np.tile(np.asarray(pose0, dtype=float), (pts.shape[0], 1))
    out = [x.copy()]
    for _ in range(iterations):
        c, s = np.cos(x[:, 2]), np.sin(x[:, 2])
        rx = c[:, None] * pts[..., 0] - s[:, None] * pts[..., 1]
        ry = s[:, None] * pts[..., 0] + c[:, None] * pts[..., 1]
        r = normals[None, :, 0] * (rx + x[:, None, 0]) + normals[None, :, 1] * (ry + x[:, None, 1]) - offsets[None]
        turn = normals[None, :, 0] * (-ry) + normals[None, :, 1] * rx
        jac = np.stack([np.broadcast_to(normals[None, :, 0], r.shape), np.broadcast_to(normals[None, :, 1], r.shape),
                        turn], axis=-1)
        hessian = np.einsum("mni,mnj->mij", jac, jac)
        gradient = np.einsum("mni,mn->mi", jac, r)
        x = x - np.linalg.solve(hessian, gradient[..., None])[..., 0]
        out.append(x.copy())
    return np.array(out)


@app.function
def scan_estimates(alpha_deg, n_points, sigma, draws, seed, iterations=2):
    """Pose estimates (draws, 3) of Gauss-Newton from the true pose, for seeded noisy copies of the scan.

    Each point gets isotropic Gaussian noise with the standard deviation sigma in x and in y.
    """
    points, normals, offsets = wall_scan(alpha_deg, n_points)
    rng = np.random.default_rng(seed)
    noisy = points[None] + rng.normal(0.0, sigma, (draws,) + points.shape)
    return gauss_newton(noisy, normals, offsets, np.zeros(3), iterations)[-1]


@app.function
def ellipse(cov, level=0.95, k=73):
    """Points (k, 2) of the ellipse that holds the share `level` of a 2D Gaussian with covariance cov around 0."""
    lam, vec = np.linalg.eigh(np.asarray(cov, dtype=float))
    radius = math.sqrt(-2.0 * math.log(1.0 - level))
    phi = np.linspace(0.0, 2.0 * math.pi, k)
    circle = np.stack([np.cos(phi), np.sin(phi)])
    return (vec @ (np.sqrt(np.maximum(lam, 0.0))[:, None] * circle) * radius).T


@app.function
def imu_error_model(dt, density):
    """F and Q of the error state (position, velocity, accelerometer bias) over one scan period dt.

    White acceleration noise of density N drives the velocity; the bias stays constant. Q is the exact
    integral N^2 [[dt^3/3, dt^2/2], [dt^2/2, dt]] for (position, velocity).
    """
    f = np.array([[1.0, dt, 0.5 * dt * dt], [0.0, 1.0, dt], [0.0, 0.0, 1.0]])
    q = density ** 2 * np.array([[dt ** 3 / 3.0, dt ** 2 / 2.0, 0.0], [dt ** 2 / 2.0, dt, 0.0], [0.0, 0.0, 0.0]])
    return f, q


@app.function
def scan_update(x_hat, cov, z, info):
    """Kalman update of the error state with one scan that measures the position with information `info`.

    `info` is 1 / variance of the measured position. K = info P h^T / (1 + info h P h^T) with h = (1, 0, 0),
    so info = 0 gives K = 0, and the prior stays. x_hat has the shape (runs, 3) and z the shape (runs,).
    Returns the new estimates and the new covariance.
    """
    gain = info * cov[:, 0] / (1.0 + info * cov[0, 0])
    if info > 0.0:
        x_hat = x_hat + np.outer(z - x_hat[:, 0], gain)
    new = cov - np.outer(gain, cov[0, :])
    return x_hat, 0.5 * (new + new.T)


@app.function
def fuse_axis(info, t_end, density, bias_sigma, true_bias, seed, runs=1):
    """Error-state Kalman filter along one direction: IMU prediction, then one scan update per scan period.

    The state is (position error, velocity error, accelerometer bias). The IMU alone gives the error of
    section 1; each scan measures the position with the information `info`. The bias of the truth is
    `true_bias`, or a draw from N(0, bias_sigma^2) for each run if it is None. Seeded.
    Returns the times, the standard deviations of the position (prior, fused, IMU only), the errors of each
    run (fused and IMU only, shape (steps, runs)) and the final covariance.
    """
    dt = scan_period()
    f, q = imu_error_model(dt, density)
    chol = np.linalg.cholesky(q[:2, :2])
    rng = np.random.default_rng(seed)
    steps = int(round(t_end / dt))
    bias = np.full(runs, float(true_bias)) if true_bias is not None else rng.normal(0.0, bias_sigma, runs)
    x = np.zeros((runs, 3))
    x[:, 2] = bias
    x_hat = np.zeros((runs, 3))
    cov = np.diag([0.0, 0.0, bias_sigma ** 2])
    cov_imu = cov.copy()
    out = {"t": [], "std_prior": [], "std": [], "std_imu": [], "err": [], "err_imu": []}
    for k in range(steps):
        x = x @ f.T
        x[:, :2] += rng.standard_normal((runs, 2)) @ chol.T
        x_hat = x_hat @ f.T
        cov = f @ cov @ f.T + q
        cov_imu = f @ cov_imu @ f.T + q
        out["std_prior"].append(math.sqrt(cov[0, 0]))
        noise = rng.standard_normal(runs)
        z = x[:, 0] + (noise / math.sqrt(info) if info > 0.0 else 0.0)
        x_hat, cov = scan_update(x_hat, cov, z, info)
        out["t"].append((k + 1) * dt)
        out["std"].append(math.sqrt(max(cov[0, 0], 0.0)))
        out["std_imu"].append(math.sqrt(cov_imu[0, 0]))
        out["err"].append(x[:, 0] - x_hat[:, 0])
        out["err_imu"].append(x[:, 0].copy())
    result = {key: np.array(val) for key, val in out.items()}
    result["cov"] = cov
    return result


@app.function
def tex_sci(x, digits=3):
    """A number as LaTeX: plain from 0.001 up to 10^digits, else a mantissa times a power of ten."""
    x = float(x)
    if x == 0.0 or not math.isfinite(x):
        return "0" if x == 0.0 else r"\infty"
    e = math.floor(math.log10(abs(x)))
    if -3 <= e < digits:
        return f"{x:.{digits}g}"
    m = round(x / 10.0 ** e, digits - 1)
    if abs(m) >= 10.0:
        m, e = m / 10.0, e + 1
    return rf"{m:.{digits}g} \cdot 10^{{{e}}}"


@app.function
def length_text(x, digits=3):
    """A length in m as text: in mm below 0.5 m, else in m."""
    x = float(x)
    if abs(x) < 0.5:
        return f"{1000.0 * x:.{digits}g} mm"
    return f"{x:.{digits}g} m" if abs(x) < 1000.0 else f"{x:.0f} m"


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("How does the position error of dead reckoning grow with a constant accelerometer bias b?",
         "e(t) = b $t^{2}$ / 2. Double the time, and the error grows four times."),
        ("How does white accelerometer noise of density N grow into a position error?",
         "The velocity becomes a random walk. The position has the standard deviation N $t^{3/2}$ / sqrt(3)."),
        ("Write the point-to-plane residual and its derivative with respect to the translation.",
         "$r_{i}$ = $n_{i}^{\\top}$ (R $p_{i}$ + t - $q_{i}$), dr_i / dt = $n_{i}^{\\top}$. Only a motion along the normal changes it."),
        ("When is scan matching degenerate, and how do you see it?",
         "When the normals do not span all directions, as in a bare corridor. $J^{\\top}$ J then has an eigenvalue "
         "near 0. Its eigenvector is the direction that the scan cannot fix."),
        ("How does the IMU prior join the scan update?",
         "Information adds: Sigma+ = ($\\Sigma_{\\mathrm{bar}}^{-1}$ + $J^{\\top}$ J / $\\sigma^{2}$)${}^{-1}$. Where the scan adds no information, "
         "the posterior equals the IMU prior, so the IMU drift returns there."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Position integrates acceleration twice",
         "From rest at the origin, velocity is the time integral of acceleration, "
         "and position is the time integral of velocity."),
        ("T2", "Independent variances add",
         "The variance of a sum of independent random variables is the sum of their variances."),
        ("T3", "Signed distance to a line",
         r"For a unit normal $n$, the signed distance of a point $x$ to the line $n^\top x = c$ is $n^\top x - c$."),
        ("T4", "Bayes: multiply the evidence",
         "Bayes rule: the updated density is the prior density times the likelihood, scaled to area 1."),
        ("T5", "Eigenvector: only stretched by H",
         r"A nonzero vector $v$ with $H\,v = \lambda\,v$ is an eigenvector of the matrix $H$. "
         r"The number $\lambda$ is its eigenvalue."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("D", "IMU alone drifts without bound", ["T1", "T2"]),
        ("R", "Residual sees only normal motion", ["T3"]),
        ("W", "Small eigenvalue marks weak direction", ["R", "T5"]),
        ("I", "Information adds in the update", ["T4"]),
        ("G", "Corridor: the IMU drift returns", ["D", "W", "I"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "Two independent errors have the standard deviations 3 mm and 4 mm. "
                    "What is the standard deviation of their sum?",
         "5 mm", ["7 mm", "25 mm"],
         "Variances add: 9 + 16 = 25 mm², and its square root is 5 mm. "
         "Adding the standard deviations gives 7 mm: that is the trap. The number 25 is the variance, not the spread. "
         "If this was new, read [Gaussians](../foundations/05_gaussians.py), section 3."),
        ("footing", "A least-squares fit has the information matrix H = diag(100, 1). "
                    "What are the standard deviations of its two unknowns?",
         "0.1 and 1", ["100 and 1", "0.01 and 1", "10 and 1"],
         r"The covariance is the inverse of the information: $\Sigma = H^{-1} = \operatorname{diag}(0.01, 1)$. "
         "The standard deviations are its square roots: 0.1 and 1. "
         "The answer 0.01 forgets the square root; 100 and 10 forget the inverse. "
         "If this was new, read [Weighted least squares and BLUE](../math_for_robotics/03_blue_weighted_least_squares.py), "
         "section 1."),
        ("footing", "A prior with the variance 4 meets a reading with the variance 4. What is the updated variance?",
         "2", ["8", "4", "0"],
         "Informations add: 1/4 + 1/4 = 1/2, so the updated variance is 2. "
         "The answer 8 adds the variances: a prediction does that, an update does not. "
         "If this was new, read [the Kalman filter in one dimension](06_kalman_1d.py), section 1."),
        (1, "Without scans, the bias part of the error is 2.5 m after 10 s. What is it after 20 s?",
         "10 m", ["5 m", "7.1 m", "20 m"],
         r"The bias part $\tfrac{1}{2} b\,t^2$ grows with the square of the time: twice the time, four times the error. "
         r"The answer 7.1 m uses the factor $2^{3/2} = 2.83$ of the noise part. The answer 5 m assumes a linear growth."),
        (1, "The rig draws a bias of 0.05 m/s². How large is the bias part after one scan period of 0.1 s?",
         "0.25 mm", ["0.5 mm", "5 mm"],
         r"$\tfrac{1}{2} \cdot 0.05 \cdot 0.1^2 = 0.00025$ m, so 0.25 mm. The answer 0.5 mm forgets the factor 1/2. "
         r"The answer 5 mm integrates only once: $b\,t = 0.005$ m/s is a velocity, not a position (T1). "
         "So each scan finds the IMU still close to the truth."),
        (2, "All walls are parallel (α = 0). Which motion does the scan leave free?",
         "A shift along the walls", ["A shift across the walls", "A turn about the sensor"],
         r"A residual is a distance along the normal (T3). A shift along the walls moves no point off its wall. "
         r"So every residual stays, and $J^\top J$ has the eigenvalue 0 for this shift (T5). "
         "A turn moves the points off the walls, so even parallel walls fix the heading."),
        (2, "At α = 60°, what is the ratio of the two eigenvalues of the translation block, large over small?",
         "3", ["1.73", "1"],
         r"The eigenvalues are $n\,(1 \mp \cos\alpha)/(2\sigma^2)$, so the ratio is $(1 + 0.5)/(1 - 0.5) = 3$. "
         r"The numbers $n$ and $\sigma$ cancel. The answer 1.73 is the ratio of the ellipse axes. "
         r"A standard deviation goes with $1/\sqrt{\lambda}$. The ratio 1 holds only at $\alpha = 90^\circ$."),
        (3, "In a bare corridor (α = 0), what is the fused position spread along the walls?",
         "Equal to the spread of the IMU alone",
         ["Equal to the spread across the walls", "A little below the spread of the IMU alone"],
         r"Along the walls the scan adds the information $\lambda_{\min} = 0$. Informations add (T4). "
         "So the posterior equals the IMU prior: after 20 s both spreads are 10.0 m. "
         "The trap is the belief that each scan helps a little in every direction. It helps only along its normals."),
        (3, "Each scan measures only the position. Which parts of the state does the update correct?",
         "Position, velocity and bias", ["Only the position", "Position and velocity, not the bias"],
         r"The prediction couples the three: the velocity moves the position, and the bias moves the velocity. "
         r"So the prior has entries off its diagonal. The gain $K = \lambda\,\bar P h^\top/(1 + \lambda\,h \bar P h^\top)$ "
         "then has three nonzero entries. At the start values the bias spread falls from 0.05 to below 0.001 m/s² in 20 s. "
         "A sensor corrects more than it measures when the prior links the states."),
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
def test_bias_error_is_half_b_t_squared_at_every_step():
    # Without noise the step rule gives dt^2 b sum_m (m - 1/2) = b (n dt)^2 / 2: no discretization error.
    # The independent side is the loop of integrate_steps, one sample at a time.
    b, dt, n = 0.07, 0.01, 500
    path = integrate_steps(np.full(n, b), dt)
    assert np.max(np.abs(path - drift_mean(b, dt * np.arange(n + 1)))) < 1e-12
    # The vectorized Monte Carlo uses the same rule: with zero noise it returns the same path.
    _, err = dead_reckoning(b, 0.0, n * dt, n, 2, seed=0)
    assert np.max(np.abs(err - path)) < 1e-12


@app.function
def test_noise_spread_matches_the_t_three_halves_law():
    # 4000 seeded runs. The sample variance of 4000 normal draws has a relative standard error of
    # sqrt(2 / 3999) = 0.022. The tolerance 0.12 is 5.4 standard errors, so a correct helper fails
    # with a probability below 2e-7 for a random seed (two time points).
    density, t_end, n = 0.05, 8.0, 400
    _, err = dead_reckoning(0.0, density, t_end, n, 4000, seed=11)
    for k in (100, 400):
        ratio = err[:, k].var(ddof=1) / drift_std_steps(density, k, t_end / n) ** 2
        assert abs(ratio - 1.0) < 0.12
    # The step formula tends to N^2 t^3 / 3 as dt shrinks: the relative gap of the variance is (dt / t)^2 / 4.
    assert abs(drift_std_steps(density, 4000, t_end / 4000) / drift_std(density, t_end) - 1.0) < 1e-6
    # Four times the time gives 4^(3/2) = 8 times the spread.
    assert abs(drift_std(density, 4.0 * t_end) / drift_std(density, t_end) - 8.0) < 1e-12


@app.function
def test_jacobian_matches_central_differences():
    # Central differences of the residuals at a pose away from the truth, on noisy points. Their error is
    # about h^2 = 1e-12 times a third derivative, plus round-off near 1e-10: 1e-8 is a wide margin.
    rng = np.random.default_rng(2)
    points, normals, offsets = wall_scan(35.0, 24)
    points = points + rng.normal(0.0, 0.05, points.shape)
    pose = np.array([0.3, -0.2, 0.4])
    jac = line_jacobian(pose, points, normals)
    h = 1e-6
    for k in range(3):
        step = np.zeros(3)
        step[k] = h
        num = (line_residuals(pose + step, points, normals, offsets)
               - line_residuals(pose - step, points, normals, offsets)) / (2.0 * h)
        assert np.max(np.abs(num - jac[:, k])) < 1e-8


@app.function
def test_translation_eigenvalues_match_the_closed_form():
    # numpy's symmetric eigensolver against n (1 -+ cos alpha) / (2 sigma^2), over the slider range.
    # The even point layout makes the translation and the turn independent: the cross terms vanish.
    for alpha in (1.0, 7.0, 30.0, 60.0, 89.0, 90.0):
        for n, sigma in ((8, 0.005), (40, 0.02), (200, 0.1)):
            info = information_matrix(alpha, n, sigma)
            closed = translation_eigenvalues(alpha, n, sigma)
            assert np.allclose(np.linalg.eigvalsh(info[:2, :2]), closed, rtol=1e-9, atol=1e-12 * closed[1])
            assert np.max(np.abs(info[:2, 2])) < 1e-9 * closed[1]


@app.function
def test_parallel_walls_leave_the_corridor_direction_unobservable():
    # alpha = 0: all normals are (0, +-1). H has rank 2, and its null vector is the shift along the walls.
    lam, vec = np.linalg.eigh(information_matrix(0.0, 40, 0.02))
    assert lam[0] < 1e-12 * lam[-1]
    assert abs(abs(vec[0, 0]) - 1.0) < 1e-9
    # The independent side: a shift along the walls changes no residual.
    points, normals, offsets = wall_scan(0.0, 40)
    assert np.max(np.abs(line_residuals(np.array([0.7, 0.0, 0.0]), points, normals, offsets))) < 1e-12


@app.function
def test_gauss_newton_spread_matches_the_inverse_information():
    # 4000 seeded noisy scans, 4 Gauss-Newton steps each, against Sigma = (J^T J / sigma^2)^-1.
    # A sample variance of 4000 draws has a relative standard error of 0.022; the tolerance 0.12 is
    # 5.4 standard errors. A sample correlation has a standard error of 0.016; the tolerance 0.1 is 6.
    # A correct helper fails with a probability below 1e-6 for a random seed (six comparisons).
    alpha, n, sigma = 50.0, 40, 0.02
    est = scan_estimates(alpha, n, sigma, 4000, seed=21, iterations=4)
    cov = np.linalg.inv(information_matrix(alpha, n, sigma))
    sample = np.cov(est.T)
    for k in range(3):
        assert abs(sample[k, k] / cov[k, k] - 1.0) < 0.12
    for i, j in ((0, 1), (0, 2), (1, 2)):
        assert abs(sample[i, j] - cov[i, j]) < 0.1 * math.sqrt(cov[i, i] * cov[j, j])


@app.function
def test_iterated_update_converges_from_a_rotation_error():
    # A noise-free scan, the start 10 degrees and 0.2 m off. The residual is linear in the shift but not in
    # the turn, so one step leaves an error of second order: e_(k+1) < e_k^2 here. One step is not enough.
    points, normals, offsets = wall_scan(60.0, 40)
    start = np.array([0.2, -0.1, math.radians(10.0)])
    path = gauss_newton(points[None], normals, offsets, start, 4)[:, 0, :]
    errors = np.linalg.norm(path, axis=1)  # the true pose is (0, 0, 0)
    assert errors[1] > 1e-4
    for k in range(2):
        assert errors[k + 1] < errors[k] ** 2
    assert errors[3] < 1e-12


@app.function
def test_information_adds_in_the_scan_update():
    # The Kalman form of scan_update against the information form (P^-1 + lambda h^T h)^-1, and the
    # position rule 1 / P+_pp = 1 / P_pp + lambda. 30 predictions make the prior invertible.
    f, q = imu_error_model(scan_period(), 0.01)
    prior = np.diag([1e-4, 1e-4, 0.05 ** 2])
    for _ in range(30):
        prior = f @ prior @ f.T + q
    h = np.array([1.0, 0.0, 0.0])
    for lam in (0.0, 3.0, 400.0, 2.5e5):
        _, post = scan_update(np.zeros((1, 3)), prior, np.zeros(1), lam)
        info_form = np.linalg.inv(np.linalg.inv(prior) + lam * np.outer(h, h))
        assert np.allclose(post, info_form, rtol=1e-6, atol=1e-12 * np.max(np.abs(prior)))
        assert abs(1.0 / post[0, 0] - (1.0 / prior[0, 0] + lam)) < 1e-6 / post[0, 0]


@app.function
def test_without_scan_information_the_filter_drifts_like_dead_reckoning():
    # lambda = 0 gives no update. The position variance must then follow the two laws of section 1:
    # (s_b t^2 / 2)^2 + N^2 t^3 / 3, because Q is the exact integral of white acceleration noise.
    run = fuse_axis(0.0, 12.0, 0.01, 0.05, 0.0, seed=1)
    closed = np.hypot(drift_mean(0.05, run["t"]), drift_std(0.01, run["t"]))
    assert np.max(np.abs(run["std"] / closed - 1.0)) < 1e-9
    assert np.max(np.abs(run["std_imu"] / closed - 1.0)) < 1e-9


@app.function
def test_fused_errors_match_the_filter_variance():
    # 4000 seeded runs whose bias comes from the prior. A consistent filter has an error variance equal to
    # P_pp. Relative standard error sqrt(2 / 3999) = 0.022; tolerance 0.12 (5.4 standard errors): a correct
    # filter fails with a probability below 2e-7 for a random seed, for each of the four comparisons.
    for info in (8.0, 5.0e4):
        run = fuse_axis(info, 10.0, 0.01, 0.05, None, seed=17, runs=4000)
        assert abs(run["err"][-1].var(ddof=1) / run["std"][-1] ** 2 - 1.0) < 0.12
        assert abs(run["err_imu"][-1].var(ddof=1) / run["std_imu"][-1] ** 2 - 1.0) < 0.12


@app.function
def test_quiz_answers():
    # Footing: the spread of a sum of independent errors of 3 mm and 4 mm is 5 mm. 400,000 seeded draws: the
    # sample standard deviation has a relative standard error of about sqrt(1 / 800,000) = 0.11 %; a 1 % tolerance
    # (9 standard errors) fails a correct claim with p < 1e-15. The information diag(100, 1) gives the standard
    # deviations 0.1 and 1, and the variances 4 and 4 fuse to 2.
    rng = np.random.default_rng(11)
    total = rng.normal(0.0, 3.0, 400_000) + rng.normal(0.0, 4.0, 400_000)
    assert abs(float(np.std(total)) / 5.0 - 1.0) < 0.01
    assert np.allclose(np.sqrt(np.diag(np.linalg.inv(np.diag([100.0, 1.0])))), [0.1, 1.0])
    _, post = scan_update(np.zeros((1, 3)), np.diag([4.0, 1.0, 1.0]), np.zeros(1), 0.25)
    assert abs(post[0, 0] - 2.0) < 1e-12
    # Section 1: the bias part grows from 2.5 m after 10 s to 10 m after 20 s; the noise part grows by 2.83.
    # The rig bias 0.05 m/s^2 gives 0.25 mm over one scan period of 0.1 s.
    assert abs(drift_mean(0.05, 10.0) - 2.5) < 1e-12 and abs(drift_mean(0.05, 20.0) - 10.0) < 1e-12
    assert abs(drift_std(1.0, 20.0) / drift_std(1.0, 10.0) - 2.83) < 0.005
    assert scan_period() == 0.1 and rig_imu()["bias"] == 0.05
    assert abs(1000.0 * drift_mean(rig_imu()["bias"], scan_period()) - 0.25) < 1e-12
    # Section 2: parallel walls leave only the shift along them free; the shift across and the turn move the
    # residuals. At alpha = 60 degrees the eigenvalue ratio is 3 for every n and sigma, the axis ratio sqrt(3).
    points, normals, offsets = wall_scan(0.0, 40)
    assert np.max(np.abs(line_residuals(np.array([0.5, 0.0, 0.0]), points, normals, offsets))) < 1e-12
    assert np.min(np.abs(line_residuals(np.array([0.0, 0.1, 0.0]), points, normals, offsets))) > 0.05
    assert np.max(np.abs(line_residuals(np.array([0.0, 0.0, 0.1]), points, normals, offsets))) > 0.05
    assert np.linalg.eigvalsh(information_matrix(0.0, 40, 0.02))[1] > 1e4
    for n, sigma in ((8, 0.005), (40, 0.02), (200, 0.1)):
        lam = np.linalg.eigvalsh(information_matrix(60.0, n, sigma)[:2, :2])
        assert abs(lam[1] / lam[0] - 3.0) < 1e-9
    var = np.linalg.eigvalsh(np.linalg.inv(information_matrix(60.0, 40, 0.02))[:2, :2])
    assert abs(math.sqrt(var[1] / var[0]) - 1.73) < 0.005
    # Section 3: at alpha = 0 the fused spread along the walls equals the IMU alone, 10.0 m after 20 s.
    # One scan lowers all three variances; at the start values (alpha = 10 degrees) the bias spread falls from
    # 0.05 to below 0.001 m/s^2 in 20 s, along and across.
    imu, scene = rig_imu(), fusion_scene()
    lam0 = translation_eigenvalues(0.0, scene["n_points"], scene["sigma"])
    run = fuse_axis(float(lam0[0]), 20.0, imu["density"], imu["bias"], 0.05, scene["seed_weak"])
    assert lam0[0] == 0.0 and np.max(np.abs(run["std"] - run["std_imu"])) < 1e-9
    assert abs(run["std"][-1] - 10.0) < 0.05
    f, q = imu_error_model(scan_period(), imu["density"])
    prior = np.diag([0.0, 0.0, imu["bias"] ** 2])
    for _ in range(5):
        prior = f @ prior @ f.T + q
    _, post = scan_update(np.zeros((1, 3)), prior, np.zeros(1), 100.0)
    assert np.all(np.diag(post) < (1.0 - 1e-3) * np.diag(prior))
    assert imu["bias"] == 0.05
    for lam in translation_eigenvalues(10.0, scene["n_points"], scene["sigma"]):
        run = fuse_axis(float(lam), 20.0, imu["density"], imu["bias"], 0.05, scene["seed_strong"])
        assert math.sqrt(run["cov"][2, 2]) < 0.001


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
    UNCERTAINTY = {"light": "#b45b1b", "dark": "#ffad66"}
    DATA = {"light": "#147a68", "dark": "#5ed5bd"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    return DATA, MODEL, ObservablePlot, TangleLatex, UNCERTAINTY, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # LiDAR-inertial odometry: IMU drift, point-to-plane updates, degeneracy

    A robot carries a 3D LiDAR and an IMU. The IMU predicts the motion between two scans.
    Each scan then corrects the prediction against the walls of the map.
    This notebook shows why the IMU alone drifts, what one scan fixes, and where a scan fixes nothing.

    | Where this idea lives in the repository | File |
    |---|---|
    | LiDAR-inertial odometry lesson: IMU errors, coupling, one ring, loop closure | [`integrations/plain_slam/`](../../integrations/plain_slam/README.md) |
    | The simulated IMU: `ImuNoise`, `add_imu_errors`, `integrate_imu` | [`plain_slam/rig.py`](../../integrations/plain_slam/rig.py) |
    | Drift as a number: ATE and RPE against the truth | [`plain_slam/metrics.py`](../../integrations/plain_slam/metrics.py) |
    | A second LIO lesson with a corridor experiment | [`fundamentals/lidar_inertial_odometry/`](../../fundamentals/lidar_inertial_odometry/README.md) |
    | Plane residuals and the condition numbers of $J^\top J$ | [`lidar_inertial_odometry/residuals.py`](../../fundamentals/lidar_inertial_odometry/residuals.py) |
    | An iterated error-state Kalman filter | [`lidar_inertial_odometry/eskf.py`](../../fundamentals/lidar_inertial_odometry/eskf.py) |
    | Point-to-point matching with the SVD | [ICP and the SVD alignment](12_icp_procrustes.py) |
    | Loop closure removes the drift that remains | [Pose-graph SLAM as least squares](11_pose_graph.py) |

    The upstream program is [plain_slam_ros2 at commit 0c4b610](https://github.com/NaokiAkai/plain_slam_ros2/tree/0c4b610f6a486a906d51dd32e897bc787f67b208).
    Its license allows no commercial use. This notebook rebuilds the mathematics in 2D and copies no code.

    Notation: $b$ is the accelerometer bias, and $N$ is the noise density of the accelerometer.
    The plane under the scan point $p_i$ has the normal $n_i$ and holds the point $q_i$.
    The point noise is $\sigma$. In 2D a plane is a line, and the pose is $(t_x, t_y, \theta)$.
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
    ## 1. The IMU alone: a bias drifts like $t^2$, noise like $t^{3/2}$

    Between two scans, only the IMU tells the robot where it is. How fast does that guess go wrong?
    The accelerometer measures acceleration. So the robot integrates it twice: to the velocity, then to the position (T1).
    A constant bias $b$ in the reading adds $b\,t$ to the velocity and $\tfrac{1}{2} b\,t^2$ to the position.
    White noise with the density $N$ gives the velocity independent kicks. Their variances add (T2).
    So the velocity is a random walk with the variance $N^2 t$.
    The position integrates that walk once more. Its variance is $N^2 t^3/3$, so its spread grows like $t^{3/2}$.
    The integration rule is the one of plain_slam_ros2, reduced to one axis
    ([`imu_preintegrator.cpp`](https://github.com/NaokiAkai/plain_slam_ros2/blob/0c4b610f6a486a906d51dd32e897bc787f67b208/src/imu_preintegrator.cpp#L59-L78)).

    Drag the colored numbers sideways. Click a number to type a value.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, UNCERTAINTY, mo):
    drift = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"e(t) &= \tfrac{1}{2}\,\note{nb}{\tangle{b}}\,t^2 + \int_0^t\!\!\int_0^s w(u)\,du\,ds \\[8pt]"
                r"\sigma_e(t) &= \note{nN}{\tangle{N}} \cdot t^{3/2}/\sqrt{3}, \quad t \le \note{nT}{\tangle{T}}\ \text{s}"
                r"\end{aligned}"
            ),
            parameters={
                "b": {"value": 0.05, "min_value": 0.0, "max_value": 0.2, "step": 0.005, "digits": 3, "color": UNCERTAINTY},
                "N": {"value": 0.02, "min_value": 0.001, "max_value": 0.1, "step": 0.001, "digits": 3, "color": UNCERTAINTY},
                "T": {"value": 10, "min_value": 1, "max_value": 60, "step": 1, "digits": 0, "color": MODEL},
            },
            notes={
                "nb": {"text": "accelerometer bias in m/s²", "side": "top"},
                "nN": {"text": "noise density in m/s²/√Hz", "side": "bottom"},
                "nT": {"text": "drive time without a scan", "side": "bottom"},
            },
            theme="light",
        )
    )
    return (drift,)


@app.cell(hide_code=True)
def _(ObservablePlot, drift, mo):
    _v, _v0 = drift.values, drift.committed_values
    _view = drift_view()
    _t, _err = dead_reckoning(_v["b"], _v["N"], _v["T"], _view["steps"], _view["paths"], _view["seed"])
    _mean = drift_mean(_v["b"], _t)
    _sd = drift_std(_v["N"], _t)
    _mc_mean = _err.mean(axis=0)
    _mc_sd = _err.std(axis=0, ddof=1)
    _band = [{"t": float(a), "mean": float(m), "lo": float(m - 2 * s), "hi": float(m + 2 * s),
              "mlo": float(c - 2 * d), "mhi": float(c + 2 * d)}
             for a, m, s, c, d in zip(_t, _mean, _sd, _mc_mean, _mc_sd)]
    _paths = [{"t": float(a), "e": float(e), "k": k}
              for k in range(_view["shown"]) for a, e in zip(_t, _err[k])]
    _before = [{"t": float(a), "m": float(m)} for a, m in zip(_t, drift_mean(_v0["b"], _t))]
    paths_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { label: "time t [s]" },
            y: { grid: true, label: "position error e [m]" },
            marks: [
                Plot.ruleY([0], { stroke: "#bbbbbb" }),
                Plot.areaY(band, { x: "t", y1: "lo", y2: "hi", fill: "#b45b1b", fillOpacity: 0.15 }),
                Plot.line(paths, { x: "t", y: "e", z: "k", stroke: "#999999", strokeWidth: 0.8 }),
                Plot.line(band, { x: "t", y: "mlo", stroke: "#222222", strokeDasharray: "2,2" }),
                Plot.line(band, { x: "t", y: "mhi", stroke: "#222222", strokeDasharray: "2,2" }),
                Plot.line(before, { x: "t", y: "m", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(band, { x: "t", y: "mean", stroke: "#246bce", strokeWidth: 2.5 }),
            ],
        })
        """,
        variables={"band": _band, "paths": _paths, "before": _before},
        width=420,
        height=300,
    )
    _tl = np.geomspace(_v["T"] / 100.0, _v["T"], 60)
    _bias_rows = [{"t": float(a), "y": float(y)} for a, y in zip(_tl, drift_mean(_v["b"], _tl))] if _v["b"] > 0 else []
    _noise_rows = [{"t": float(a), "y": float(y)} for a, y in zip(_tl, drift_std(_v["N"], _tl))]
    _picks = np.unique(np.geomspace(2, _view["steps"], 12).astype(int))
    _mc_rows = [{"t": float(_t[i]), "y": float(_mc_sd[i])} for i in _picks]
    _t_cross = crossover_time(_v["b"], _v["N"])
    _cross = [float(_t_cross)] if _v["T"] / 100.0 <= _t_cross <= _v["T"] else []
    laws_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { type: "log", tickFormat: "~g", label: "t [s]" },
            y: { type: "log", tickFormat: "~g", grid: true, label: "size [m]" },
            marks: [
                Plot.ruleX(cross, { stroke: "#444444", strokeDasharray: "4,3" }),
                Plot.line(bias, { x: "t", y: "y", stroke: "#246bce", strokeWidth: 2 }),
                Plot.line(noise, { x: "t", y: "y", stroke: "#b45b1b", strokeWidth: 2 }),
                Plot.dot(mc, { x: "t", y: "y", fill: "#222222", r: 2.5 }),
            ],
        })
        """,
        variables={"bias": _bias_rows, "noise": _noise_rows, "mc": _mc_rows, "cross": _cross},
        width=280,
        height=300,
    )
    drift_out = {
        "bias_T": float(drift_mean(_v["b"], _v["T"])),
        "sd_T": float(drift_std(_v["N"], _v["T"])),
        "mc_sd_T": float(_mc_sd[-1]),
        "mc_mean_T": float(_mc_mean[-1]),
        "t_cross": _t_cross,
    }
    mo.vstack(
        [
            drift,
            mo.hstack([paths_plot, laws_plot], justify="start", gap=1),
            mo.md(
                rf"""
                Left: {_view["shown"]} of {_view["paths"]} seeded runs (gray) and the bias part $\tfrac{{1}}{{2}} b\,t^2$ (blue).
                Orange: the band $\pm 2\sigma_e$ of the closed form. Dotted black: the band of the {_view["paths"]} runs.
                Dashed gray: the bias part before your last drag.
                Right, in log scale on both axes: the bias part (blue, slope 2) and $\sigma_e$ (orange, slope 3/2).
                The dots show the spread of the runs.
                The dashed rule marks the time $t^*$ where the two parts are equal.
                """
            ),
        ],
        gap=0.6,
    )
    return (drift_out,)


@app.cell(hide_code=True)
def _(drift, drift_out, mo):
    _v = drift.values
    _imu = rig_imu()
    _dt = scan_period()
    _cross = "never" if math.isinf(drift_out["t_cross"]) else f"after $t^* = 4N^2/(3b^2) = {tex_sci(drift_out['t_cross'])}$ s"
    _scan_bias_mm = 1000.0 * float(drift_mean(_imu["bias"], _dt))
    _scan_noise_mm = 1000.0 * float(drift_std(_imu["density"], _dt))
    mo.md(rf"""
    **Analogy.** You walk with closed eyes and count your steps. If each step is a little too long, the error adds up in one direction.
    A random wobble of each step partly cancels. So the steady error wins over a long walk.

    **Do.** Predict first, then drag to check:

    1. Drag $N$ to its smallest value. Which curve in the right plot moves?
    2. Double $T$. By what factor does each part grow?
    3. Set $b$ to 0.02 and $T$ to 10 s. This is the wrong gravity of exercise 1 in the lesson. Predict the error.

    **Observe.** At $T = {_v["T"]:.0f}$ s the bias part is $\tfrac{{1}}{{2}} b\,T^2 = {drift_out["bias_T"]:.3g}$ m.
    The noise part has $\sigma_e = {drift_out["sd_T"]:.3g}$ m. The {drift_view()["paths"]} seeded runs give {drift_out["mc_sd_T"]:.3g} m.
    The bias part wins {_cross}.
    A doubled time multiplies the bias part by {float(drift_mean(1.0, 2.0) / drift_mean(1.0, 1.0)):.0f} and the noise part by {float(drift_std(1.0, 2.0) / drift_std(1.0, 1.0)):.2f}.
    The rig of the lesson draws a bias with the standard deviation {_imu["bias"]:.2f} m/s² and has $N = {_imu["density"]:.5f}$.
    Over one scan period of {_dt:.1f} s these give only {_scan_bias_mm:.2f} mm and {_scan_noise_mm:.4f} mm.
    Thus each scan corrects the IMU long before it drifts far.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_drift = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_drift])
    return (check_drift,)


@app.cell(hide_code=True)
def _(check_drift, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_drift.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. One scan: point-to-plane residuals and the information matrix

    The IMU alone drifts (section 1). So the robot needs a sensor that sees the walls. Which motions can one scan fix?
    The scan matcher pairs each scan point $p_i$ with a plane of the map. Each plane has a point $q_i$ and a normal $n_i$.
    The residual $r_i = n_i^\top(R\,p_i + t - q_i)$ is the distance of the moved point to its plane (T3).
    A shift along the plane changes no residual. Only the part of the motion along $n_i$ counts.
    Gauss-Newton stacks the rows $J_i = \partial r_i / \partial(t_x, t_y, \theta)$ and solves $J^\top J\,\delta = -J^\top r$.
    With the point noise $\sigma$, the estimate has the covariance $\Sigma = (J^\top J/\sigma^2)^{-1}$.
    The plain_slam_ros2 book defines this cost and this step
    ([cost](https://github.com/NaokiAkai/plain_slam_ros2/blob/0c4b610f6a486a906d51dd32e897bc787f67b208/doc/en/scan_matching.tex#L47-L50),
    [step](https://github.com/NaokiAkai/plain_slam_ros2/blob/0c4b610f6a486a906d51dd32e897bc787f67b208/doc/en/scan_matching.tex#L189-L198)).
    It calls a scene degenerate when $J^\top J$ has a tiny eigenvalue
    ([degeneracy](https://github.com/NaokiAkai/plain_slam_ros2/blob/0c4b610f6a486a906d51dd32e897bc787f67b208/doc/en/scan_matching.tex#L240-L247)).
    Why does a tiny eigenvalue matter? A step along a unit eigenvector $v$ changes the residuals by $J v$.
    Its squared length is $\lVert J v \rVert^2 = v^\top J^\top J\,v = \lambda$ (T5). So the scan barely sees that step.

    Here the scan sees four walls in two directions. Direction 2 is direction 1, turned by the angle $\alpha$.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, TangleLatex, UNCERTAINTY, mo):
    scan = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"r_i &= n_i^\top (R\,p_i + t - q_i), \quad i = 1, \dots, \note{nn}{\tangle{n}} \\[8pt]"
                r"\Sigma &= \big(J^\top J / \note{ns}{\tangle{sigma}}^2\big)^{-1} \\[8pt]"
                r"n_2 &= R(\note{na}{\tangle{alpha}}^\circ)\, n_1"
                r"\end{aligned}"
            ),
            parameters={
                "n": {"value": 40, "min_value": 8, "max_value": 200, "step": 4, "digits": 0, "color": DATA},
                "sigma": {"value": 0.02, "min_value": 0.005, "max_value": 0.1, "step": 0.005, "digits": 3, "color": UNCERTAINTY},
                "alpha": {"value": 60, "min_value": 1, "max_value": 90, "step": 1, "digits": 0, "color": MODEL},
            },
            notes={
                "nn": {"text": "scan points on the walls", "side": "top"},
                "ns": {"text": "point noise in m", "side": "bottom"},
                "na": {"text": "angle between the wall directions", "side": "bottom"},
            },
            theme="light",
        )
    )
    return (scan,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, scan):
    _v, _v0 = scan.values, scan.committed_values
    _alpha, _sigma = float(_v["alpha"]), float(_v["sigma"])
    _n = 4 * max(int(round(_v["n"] / 4)), 2)
    _view = scan_view()
    _points, _normals, _ = wall_scan(_alpha, _n)
    _info = information_matrix(_alpha, _n, _sigma)
    _cov = np.linalg.inv(_info)
    _var, _axes = np.linalg.eigh(_cov[:2, :2])
    _weak, _strong = _axes[:, 1], _axes[:, 0]
    _est = scan_estimates(_alpha, _n, _sigma, _view["draws"], _view["seed"], _view["iterations"])
    _lam = np.linalg.eigvalsh(_info[:2, :2])
    _level = ellipse_level()
    _ell = 1000.0 * ellipse(_cov[:2, :2], _level)
    _n0 = 4 * max(int(round(_v0["n"] / 4)), 2)
    _ell0 = 1000.0 * ellipse(np.linalg.inv(information_matrix(float(_v0["alpha"]), _n0, float(_v0["sigma"])))[:2, :2], _level)
    _m = 1.15 * float(np.max(np.abs(_ell)))
    _isotropic = _lam[1] / _lam[0] < 1.001
    _walls, _arrows = [], []
    for _k in range(4):
        _nv = _normals[_k * (_n // 4)]
        _along = np.array([-_nv[1], _nv[0]])
        _a, _b = 1.5 * _nv - 2.0 * _along, 1.5 * _nv + 2.0 * _along
        _walls.append({"x1": float(_a[0]), "y1": float(_a[1]), "x2": float(_b[0]), "y2": float(_b[1])})
        _arrows.append({"x1": float(1.5 * _nv[0]), "y1": float(1.5 * _nv[1]), "x2": float(1.95 * _nv[0]), "y2": float(1.95 * _nv[1])})
    _weak_arrows = [] if _isotropic else [
        {"x1": 0.0, "y1": 0.0, "x2": float(1.2 * _sgn * _weak[0]), "y2": float(1.2 * _sgn * _weak[1])} for _sgn in (1.0, -1.0)]
    scene_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: [-2.8, 2.8], label: "x [m]" },
            y: { domain: [-2.8, 2.8], label: "y [m]" },
            marks: [
                Plot.link(walls, { x1: "x1", y1: "y1", x2: "x2", y2: "y2", stroke: "#bbbbbb", strokeWidth: 4 }),
                Plot.dot(points, { x: "x", y: "y", fill: "#147a68", r: 2.2 }),
                Plot.arrow(normals, { x1: "x1", y1: "y1", x2: "x2", y2: "y2", stroke: "#6f5cbd", strokeWidth: 2, headLength: 7 }),
                Plot.arrow(weak, { x1: "x1", y1: "y1", x2: "x2", y2: "y2", stroke: "#b45b1b", strokeWidth: 3, headLength: 10 }),
                Plot.dot([{ x: 0, y: 0 }], { x: "x", y: "y", fill: "#246bce", r: 5 }),
            ],
        })
        """,
        variables={
            "walls": _walls,
            "points": [{"x": float(a), "y": float(b)} for a, b in _points],
            "normals": _arrows,
            "weak": _weak_arrows,
        },
        width=330,
        height=330,
    )
    estimate_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: [-m, m], label: "error of t_x [mm]" },
            y: { domain: [-m, m], grid: true, label: "error of t_y [mm]" },
            marks: [
                Plot.ruleX([0], { stroke: "#bbbbbb" }),
                Plot.ruleY([0], { stroke: "#bbbbbb" }),
                Plot.dot(est, { x: "x", y: "y", fill: "#246bce", fillOpacity: 0.45, r: 1.8, clip: true }),
                Plot.line(before, { x: "x", y: "y", stroke: "#888888", strokeDasharray: "4,4", clip: true }),
                Plot.line(ell, { x: "x", y: "y", stroke: "#b45b1b", strokeWidth: 2.5 }),
            ],
        })
        """,
        variables={
            "m": _m,
            "est": [{"x": float(1000.0 * a), "y": float(1000.0 * b)} for a, b in _est[:, :2]],
            "ell": [{"x": float(a), "y": float(b)} for a, b in _ell],
            "before": [{"x": float(a), "y": float(b)} for a, b in _ell0],
        },
        width=330,
        height=330,
    )
    scan_out = {
        "lam": _lam,
        "lam_cf": translation_eigenvalues(_alpha, _n, _sigma),
        "sd_weak": float(np.sqrt(_var[1])),
        "sd_strong": float(np.sqrt(_var[0])),
        "mc_weak": float(np.std(_est[:, :2] @ _weak, ddof=1)),
        "mc_strong": float(np.std(_est[:, :2] @ _strong, ddof=1)),
        "sd_heading": math.degrees(math.sqrt(_cov[2, 2])),
        "mc_heading": math.degrees(float(np.std(_est[:, 2], ddof=1))),
        "weak_deg": math.degrees(math.atan2(_weak[1], _weak[0])) % 180.0,
        "isotropic": bool(_isotropic),
        "n": _n,
    }
    mo.vstack(
        [
            scan,
            mo.hstack([scene_plot, estimate_plot], justify="start", gap=1.5),
            mo.md(
                rf"""
                Left: walls (gray), {_n} scan points (teal), normals (purple), sensor (blue)
                and the weak direction of $\Sigma$ (orange). Right: the pose errors of {_view["draws"]} seeded noisy scans in mm (blue).
                Each estimate took {_view["iterations"]} Gauss-Newton steps from the true pose.
                Orange: the ellipse of $\Sigma$ that holds {100 * _level:.0f} % of the estimates. Dashed gray: the ellipse before your last drag.
                """
            ),
        ],
        gap=0.6,
    )
    return (scan_out,)


@app.cell(hide_code=True)
def _(mo, scan, scan_out):
    _v = scan.values
    _lam, _cf = scan_out["lam"], scan_out["lam_cf"]
    if scan_out["isotropic"]:
        _dir = "Both eigenvalues are equal, so the scan has no weak direction."
    else:
        _dir = (rf"The weak direction lies at ${scan_out['weak_deg']:.1f}^\circ$ from the walls of direction 1. "
                rf"This is $\alpha/2$: the bisector of the two wall directions.")
    mo.md(rf"""
    **Analogy.** Put a book between two parallel walls. The walls stop a slide across them, but the book slides freely along them.
    A third wall at an angle stops that slide too.

    **Do.** Predict first, then drag to check:

    1. Drag $\alpha$ towards 1°. Which axis of the ellipse grows, and how fast?
    2. Double $n$. By what factor does each axis of the ellipse shrink?
    3. Halve $\sigma$. Compare the effect with task 2.

    **Observe.** The translation block of $J^\top J/\sigma^2$ has the eigenvalues
    $\lambda_{{\min}} = {tex_sci(_lam[0], 4)}$ and $\lambda_{{\max}} = {tex_sci(_lam[1], 4)}$ in $1/\mathrm{{m}}^2$.
    The closed form $n\,(1 \mp \cos\alpha)/(2\sigma^2)$ gives ${tex_sci(_cf[0], 4)}$ and ${tex_sci(_cf[1], 4)}$.
    Their ratio, the condition number, is ${tex_sci(_lam[1] / _lam[0])}$. {_dir}
    Along the weak direction the standard deviation is {length_text(scan_out["sd_weak"])}. The seeded scans give {length_text(scan_out["mc_weak"])}.
    Across it: {length_text(scan_out["sd_strong"])} and {length_text(scan_out["mc_strong"])}.
    The heading has a standard deviation of ${scan_out["sd_heading"]:.3g}^\circ$, and the scans give ${scan_out["mc_heading"]:.3g}^\circ$.
    The closed form of the heading does not depend on $\alpha$: each wall alone fixes the heading.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_scan = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_scan])
    return (check_scan,)


@app.cell(hide_code=True)
def _(check_scan, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_scan.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. IMU and scan together: information adds, and a corridor brings the drift back

    The IMU drifts in every direction (section 1). A scan fixes only the directions that its normals see (section 2).
    What does the robot know when it uses both?
    The IMU prediction is a prior with the covariance $\bar\Sigma$. The scan adds its information $J^\top J/\sigma^2$.
    Bayes rule multiplies the two Gaussian densities (T4). Their exponents add, and with them the informations.
    The filter adds the two informations and inverts the sum: $\Sigma^+ = (\bar\Sigma^{-1} + J^\top J/\sigma^2)^{-1}$.
    This is the update of the iterated Kalman filter of plain_slam_ros2
    ([book](https://github.com/NaokiAkai/plain_slam_ros2/blob/0c4b610f6a486a906d51dd32e897bc787f67b208/doc/en/tight_coupling.tex#L182-L219),
    [code](https://github.com/NaokiAkai/plain_slam_ros2/blob/0c4b610f6a486a906d51dd32e897bc787f67b208/src/joint_optimizer.cpp#L177-L196)).
    In 1D it is the rule $1/\sigma'^2 = 1/\sigma^2 + 1/r$ of [the Kalman filter in one dimension](06_kalman_1d.py).

    In a corridor, $J^\top J$ holds no information along the walls. There the posterior equals the IMU prior.
    So the drift of section 1 returns along the corridor.
    This section keeps the heading fixed and follows the position.
    Along each eigenvector of section 2, one filter with the state (position, velocity, bias) runs.
    Each scan measures only the position. The filter still corrects the velocity and the bias through the correlations of the prior.
    The upstream code does the same: it sets the scan Jacobians of velocity and bias to zero
    ([code](https://github.com/NaokiAkai/plain_slam_ros2/blob/0c4b610f6a486a906d51dd32e897bc787f67b208/src/joint_optimizer.cpp#L112-L122),
    [book](https://github.com/NaokiAkai/plain_slam_ros2/blob/0c4b610f6a486a906d51dd32e897bc787f67b208/doc/en/tight_coupling.tex#L257-L262)).
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, UNCERTAINTY, mo):
    fusion = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\lambda_{\min} &= \tfrac{n}{2\sigma^2}\big(1 - \cos \note{na}{\tangle{alpha}}^\circ\big) \\[8pt]"
                r"\Sigma^{+} &= \big(\bar\Sigma^{-1} + J^\top J/\sigma^2\big)^{-1} \\[8pt]"
                r"\bar e(t) &= \tfrac{1}{2}\,\note{nb}{\tangle{b}}\,t^2 + \dots, \quad t \le \note{nT}{\tangle{T}}\ \text{s}"
                r"\end{aligned}"
            ),
            parameters={
                "alpha": {"value": 10, "min_value": 0, "max_value": 90, "step": 0.5, "digits": 1, "color": MODEL},
                "b": {"value": 0.05, "min_value": 0.0, "max_value": 0.2, "step": 0.005, "digits": 3, "color": UNCERTAINTY},
                "T": {"value": 20, "min_value": 2, "max_value": 60, "step": 1, "digits": 0, "color": MODEL},
            },
            notes={
                "na": {"text": "angle between the wall directions", "side": "top"},
                "nb": {"text": "true accelerometer bias in m/s²", "side": "bottom"},
                "nT": {"text": "drive time, one scan each period", "side": "bottom"},
            },
            theme="light",
        )
    )
    return (fusion,)


@app.cell(hide_code=True)
def _(ObservablePlot, fusion, mo):
    _v, _v0 = fusion.values, fusion.committed_values
    _scene = fusion_scene()
    _imu = rig_imu()
    _lam = translation_eigenvalues(float(_v["alpha"]), _scene["n_points"], _scene["sigma"])
    _weak = fuse_axis(float(_lam[0]), float(_v["T"]), _imu["density"], _imu["bias"], float(_v["b"]), _scene["seed_weak"])
    _strong = fuse_axis(float(_lam[1]), float(_v["T"]), _imu["density"], _imu["bias"], float(_v["b"]), _scene["seed_strong"])
    _lam0 = translation_eigenvalues(float(_v0["alpha"]), _scene["n_points"], _scene["sigma"])
    _before = fuse_axis(float(_lam0[0]), float(_v0["T"]), _imu["density"], _imu["bias"], float(_v0["b"]), _scene["seed_weak"])
    _std_rows = [{"t": float(a), "imu": float(i), "weak": float(w), "strong": float(s)}
                 for a, i, w, s in zip(_weak["t"], _weak["std_imu"], _weak["std"], _strong["std"])]
    _before_rows = [{"t": float(a), "weak": float(w)} for a, w in zip(_before["t"], _before["std"])]
    std_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { label: "time [s]" },
            y: { type: "log", tickFormat: "~g", grid: true, label: "position std [m]" },
            marks: [
                Plot.line(before, { x: "t", y: "weak", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(rows, { x: "t", y: "imu", stroke: "#444444", strokeWidth: 1.5 }),
                Plot.line(rows, { x: "t", y: "strong", stroke: "#b45b1b", strokeWidth: 2, strokeDasharray: "2,3" }),
                Plot.line(rows, { x: "t", y: "weak", stroke: "#b45b1b", strokeWidth: 2.5 }),
            ],
        })
        """,
        variables={"rows": _std_rows, "before": _before_rows},
        width=340,
        height=280,
    )
    _err_rows = [{"t": float(a), "imu": float(i), "fused": float(e), "lo": float(-2 * s), "hi": float(2 * s)}
                 for a, i, e, s in zip(_weak["t"], _weak["err_imu"][:, 0], _weak["err"][:, 0], _weak["std"])]
    error_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { label: "time [s]" },
            y: { grid: true, label: "error along the weak direction [m]" },
            marks: [
                Plot.ruleY([0], { stroke: "#bbbbbb" }),
                Plot.areaY(rows, { x: "t", y1: "lo", y2: "hi", fill: "#b45b1b", fillOpacity: 0.2 }),
                Plot.line(rows, { x: "t", y: "imu", stroke: "#444444", strokeWidth: 1.5 }),
                Plot.line(rows, { x: "t", y: "fused", stroke: "#246bce", strokeWidth: 2 }),
            ],
        })
        """,
        variables={"rows": _err_rows},
        width=340,
        height=280,
    )
    fusion_out = {"lam": _lam, "weak": _weak, "strong": _strong, "scene": _scene, "imu": _imu}
    mo.vstack(
        [
            fusion,
            mo.hstack([std_plot, error_plot], justify="start", gap=1.5),
            mo.md(
                rf"""
                Left, log scale: the position standard deviation. Gray: the IMU alone. Orange: fused, along the weak direction.
                Dotted orange: fused, across it. Dashed gray: the weak direction before your last drag.
                Right: one seeded run along the weak direction. Gray: the error of the IMU alone.
                Blue: the error after fusion, with its band $\pm 2\sigma$ (orange).
                The scan has {_scene["n_points"]} points with the noise {_scene["sigma"]:.2f} m, one scan each {scan_period():.1f} s.
                The IMU has the density and the bias spread of the rig of the lesson.
                """
            ),
        ],
        gap=0.6,
    )
    return (fusion_out,)


@app.cell(hide_code=True)
def _(fusion, fusion_out, mo):
    _v = fusion.values
    _w, _s, _lam = fusion_out["weak"], fusion_out["strong"], fusion_out["lam"]
    _prior = float(_w["std_prior"][-1])
    _post = float(_w["std"][-1])
    _info_sum = 1.0 / _prior ** 2 + float(_lam[0])
    mo.md(rf"""
    **Analogy.** You walk along a long hedge in fog. You always know your distance to the hedge.
    Your place along the hedge comes only from counting steps.

    **Do.** Predict first, then drag to check:

    1. Set $\alpha$ to 0. Predict the solid orange line on the left, then drag to check.
    2. Raise $\alpha$ to 1°. How far does the fused error fall?
    3. Set $b$ to 0, then to its largest value. Which plot changes, and why only that one?

    **Observe.** After {_v["T"]:.0f} s the IMU alone has a standard deviation of {length_text(_w["std_imu"][-1])}.
    Fused, it is {length_text(_post)} along the weak direction and {length_text(_s["std"][-1])} across it.
    Each scan adds the information $\lambda_{{\min}} = {tex_sci(_lam[0], 4)}$ along the weak direction and $\lambda_{{\max}} = {tex_sci(_lam[1], 4)}$ across it.
    At the last scan the prior along the weak direction had $\bar\sigma$ = {length_text(_prior, 4)}.
    Information adds: $1/\bar\sigma^2 + \lambda_{{\min}} = {tex_sci(_info_sum, 4)}\ \mathrm{{m}}^{{-2}}$, so $\sigma^+$ = {length_text(1.0 / math.sqrt(_info_sum), 4)}.
    The run ends with the error {length_text(_w["err"][-1, 0])} after fusion and {length_text(_w["err_imu"][-1, 0])} for the IMU alone.
    The bias spread started at ${tex_sci(fusion_out["imu"]["bias"])}$ m/s². It ends at ${tex_sci(math.sqrt(_w["cov"][2, 2]))}$ m/s² along the weak direction
    and at ${tex_sci(math.sqrt(_s["cov"][2, 2]))}$ m/s² across it.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_fusion = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_fusion])
    return (check_fusion,)


@app.cell(hide_code=True)
def _(check_fusion, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_fusion.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: the two drift laws": mo.md(r"""
            Why integrate twice? The reading is an acceleration, and the position is its double integral (T1).
            Integrate the reading $a = b + w$ twice from rest. The bias part gives $v = b\,t$ and $e = \tfrac{1}{2} b\,t^2$.
            Why does the variance become an integral? The noise at different times is independent, so its variances add (T2).
            The noise part gives the position as one integral over the noise:

            $$e_w(t) = \int_0^t (t - s)\, w(s)\, ds, \qquad \operatorname{Var} e_w(t) = N^2 \int_0^t (t - s)^2\, ds = \frac{N^2 t^3}{3}.$$

            Why check the steps as well? The code integrates in steps of $\Delta t$, not continuously.
            The step rule $p \mathrel{+}= v\,\Delta t + \tfrac{1}{2} a\,\Delta t^2$, $v \mathrel{+}= a\,\Delta t$ gives after $n$ steps

            $$p_n = \Delta t^2 \sum_{m=1}^{n} \big(m - \tfrac{1}{2}\big)\, a_{n-m}.$$

            The weights add up to $n^2/2$, so the bias part is exactly $\tfrac{1}{2} b\,(n\Delta t)^2$.
            Each sample has the variance $N^2/\Delta t$, and the squared weights add up to $n^3/3 - n/12$.
            So $\operatorname{Var} p_n = N^2 \Delta t^3 (n^3/3 - n/12)$, which tends to $N^2 t^3/3$.
            The tests `test_bias_error_is_half_b_t_squared_at_every_step` and `test_noise_spread_matches_the_t_three_halves_law` check both laws.
            """),
            "Derivation: the Jacobian and the eigenvalues": mo.md(r"""
            Why differentiate? Gauss-Newton needs the slope of each residual in $(t_x, t_y, \theta)$.
            Write the turn by $90^\circ$ as $S = \begin{pmatrix} 0 & -1 \\ 1 & 0 \end{pmatrix}$, so $\partial R(\theta)/\partial\theta = S\,R(\theta)$. Then

            $$\frac{\partial r_i}{\partial t} = n_i^\top, \qquad \frac{\partial r_i}{\partial \theta} = n_i^\top S\,R\,p_i.$$

            plain_slam_ros2 uses the residual with the opposite sign, so its rows are $-n_i^\top$ and $n_i^\top (R\,p_i)^\wedge$ in 3D.
            On each wall the points lie evenly around the point nearest to the sensor. So the cross terms between $t$ and $\theta$ add up to zero.
            The translation block is then

            $$H_{tt} = \frac{1}{\sigma^2} \sum_i n_i n_i^\top = \frac{n}{2\sigma^2}\big(n_1 n_1^\top + n_2 n_2^\top\big).$$

            Why the eigenvalues? Along a unit eigenvector $v$, the information is $v^\top H\,v = \lambda$ (T5).
            The matrix $n_1 n_1^\top + n_2 n_2^\top$ has the eigenvectors $n_1 \pm n_2$ and the eigenvalues $1 \pm n_1^\top n_2 = 1 \pm \cos\alpha$.
            For $\alpha = 0$ the smaller one is 0: the shift along the walls is free.
            The tests `test_jacobian_matches_central_differences`, `test_translation_eigenvalues_match_the_closed_form`,
            `test_parallel_walls_leave_the_corridor_direction_unobservable` and `test_gauss_newton_spread_matches_the_inverse_information` check these steps.
            """),
            "Derivation: information adds": mo.md(r"""
            Why an information form? Bayes rule multiplies the prior and the likelihood (T4), so their exponents add.
            One scan measures the position $z = h\,x + \nu$ with $h = (1, 0, 0)$ and $\operatorname{Var}\nu = 1/\lambda$. The Kalman form is

            $$K = \frac{\bar P h^\top}{h \bar P h^\top + 1/\lambda} = \frac{\lambda\,\bar P h^\top}{1 + \lambda\,h \bar P h^\top}, \qquad P^+ = (I - K h)\,\bar P.$$

            The matrix inversion lemma turns it into the information form $P^+ = (\bar P^{-1} + \lambda\,h^\top h)^{-1}$.
            For the position alone this reads $1/P^+_{pp} = 1/\bar P_{pp} + \lambda$. The second form of $K$ allows $\lambda = 0$: then $K = 0$ and $P^+ = \bar P$.
            Without updates the prediction gives $\operatorname{Var} p = s_b^2\, t^4/4 + N^2 t^3/3$, the two laws of section 1 together.
            The tests `test_information_adds_in_the_scan_update`, `test_without_scan_information_the_filter_drifts_like_dead_reckoning`
            and `test_fused_errors_match_the_filter_variance` check this.
            """),
            "Derivation: why the filter iterates": mo.md(r"""
            Why iterate? The residual is linear in $t$ but not in $\theta$. One Gauss-Newton step from a wrong heading leaves an error of second order.
            A second step from the new point removes most of it, as Newton's method does near the answer.
            The upstream filter therefore repeats the update up to `num_max_iteration` times
            ([configuration](https://github.com/NaokiAkai/plain_slam_ros2/blob/0c4b610f6a486a906d51dd32e897bc787f67b208/config/lio_3d_params.yaml#L32-L38)).
            The test `test_iterated_update_converges_from_a_rotation_error` starts 10° and 0.2 m off a noise-free scan.
            The error falls below the square of the last error at each step.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _imu = rig_imu()
    _t = 20.0
    _drift = float(drift_mean(_imu["bias"], _t))
    mo.vstack(
        [
            mo.md(r"""
            ## 4. Teach back

            **Teach back.** A robot drives down a long bare corridor. Its map is sharp across the corridor, but it drifts along it.
            Explain both facts with one eigenvalue. Which sensor sets the error along the corridor? Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(rf"""
            Every normal is perpendicular to the corridor, so $J^\top J$ has the eigenvalue 0 along it.
            The scan adds no information there, and the posterior equals the IMU prior.
            The IMU drifts like $\tfrac{{1}}{{2}} b\,t^2$ plus a random walk that grows like $t^{{3/2}}$.
            A bias of {_imu["bias"]:.2f} m/s² alone gives {_drift:.0f} m after {_t:.0f} s.
            Across the corridor the large eigenvalue fixes the position at every scan.
            """)}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread sections 2 and 3.
            Then read the paragraph on degeneracy in the [plain_slam_ros2 book](https://github.com/NaokiAkai/plain_slam_ros2/blob/0c4b610f6a486a906d51dd32e897bc787f67b208/doc/en/scan_matching.tex#L240-L247).
            Last, do the one-ring exercise of the [lesson](../../integrations/plain_slam/README.md).
            A ring sees points on a line, and a line fixes no plane.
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
