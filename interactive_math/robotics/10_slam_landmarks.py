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
def first_sighting(cov, r):
    """Covariance after a new landmark m = x + z joins the state (one axis, state [x, m_1, ...]).

    The reading z = m - x + v has noise v independent of the state, so the new row copies the
    robot row: Cov(m, s) = Cov(x, s), and Var(m) = Var(x) + r. Deck 13-slam p27 with G_R = G_z = I.
    """
    n = cov.shape[0]
    out = np.zeros((n + 1, n + 1))
    out[:n, :n] = cov
    out[n, :n] = cov[0]
    out[:n, n] = cov[0]
    out[n, n] = cov[0, 0] + r
    return out


@app.function
def motion_step(cov, q):
    """Prediction x' = x + u + w with w ~ N(0, q), one axis. F = I, so only Sigma_RR grows (deck 13-slam p22)."""
    out = cov.copy()
    out[0, 0] += q
    return out


@app.function
def closure_update(cov, j, r):
    """Kalman update with a reading z = m_j - x + v of a known landmark j (state index j >= 1).

    H = e_j - e_R, S = H Sigma H^T + r, K = Sigma H^T / S (deck 13-slam p26). Returns (covariance, K, S).
    """
    h = np.zeros(cov.shape[0])
    h[0], h[j] = -1.0, 1.0
    ph = cov @ h
    s = float(h @ ph) + r
    gain = ph / s
    return cov - np.outer(gain, ph), gain, s


@app.function
def loop_covariances(n_landmarks, q, r):
    """EKF-SLAM covariance of one axis on the loop. State [x, m_1, ..., m_L].

    The start pose defines the frame (variance 0). Pose i - 1 sees landmark i for the first time.
    After L moves the robot is back at the start and reads landmark 1 again: the loop closure.
    """
    cov = first_sighting(np.zeros((1, 1)), r)
    for _ in range(n_landmarks - 1):
        cov = first_sighting(motion_step(cov, q), r)
    before = motion_step(cov, q)
    after, gain, s = closure_update(before, 1, r)
    return {"before": before, "after": after, "gain": gain, "s": s}


@app.function
def variance_after_closure(n_landmarks, q, r):
    """Closed form of the variances of landmarks i = 1..L after the closure, one axis.

    Before the closure Sigma_ii = (i - 1) q + r, Sigma_iR = (i - 1) q and Sigma_i1 = 0 for i >= 2.
    The update subtracts (Sigma_i1 - Sigma_iR)^2 / S with S = L q + 2 r; landmark 1 keeps r - r^2 / S.
    For i >= 2 this is a parabola in i - 1 with its top at S / (2 q) = L / 2 + r / q.
    """
    s = n_landmarks * q + 2.0 * r
    k = np.arange(n_landmarks, dtype=float)  # k = i - 1
    out = k * q + r - (k * q) ** 2 / s
    out[0] = r - r * r / s
    return out


@app.function
def bridge_variance(n_landmarks, q):
    """Variance of landmark i = 1..L after a closure with r -> 0: q (i - 1)(L - i + 1) / L.

    Landmark i sits at a fixed offset from pose i - 1, so it inherits W_{i-1}, the sum of i - 1 motion noises.
    The closure fixes W_L. Gaussian conditioning gives Var(W_k | W_L) = k q - (k q)^2 / (L q): a Brownian bridge.
    """
    i = np.arange(1, n_landmarks + 1)
    return q * (i - 1) * (n_landmarks - i + 1) / n_landmarks


@app.function
def robot_variance_after_closure(n_landmarks, q, r):
    """Two independent estimates of the final pose: dead reckoning (variance L q) and landmark 1 (variance 2 r).

    Information adds, as in the 1D Kalman update (Thrun, Burgard and Fox 2005, section 3.2):
    1 / var = 1 / (L q) + 1 / (2 r).
    """
    return 1.0 / (1.0 / (n_landmarks * q) + 1.0 / (2.0 * r))


@app.function
def correlation(cov):
    """Correlation matrix rho_ij = Sigma_ij / sqrt(Sigma_ii Sigma_jj). All diagonal entries must be positive."""
    sd = np.sqrt(np.diag(cov))
    return cov / np.outer(sd, sd)


@app.function
def landmark_pair(a, b, n_landmarks):
    """Two different landmarks of a loop with n_landmarks >= 2, from the requested numbers a and b.

    Each number is clamped to 1..L. If a and b then name the same landmark, b moves one landmark away:
    to the next one, or to the one before at the end of the loop.
    """
    a = min(max(int(round(a)), 1), n_landmarks)
    b = min(max(int(round(b)), 1), n_landmarks)
    if a == b:
        b = a + 1 if a < n_landmarks else a - 1
    return a, b


@app.function
def ekf_slam_loop_1d(u, z, z_close, q, r, x0=0.0):
    """EKF-SLAM on one axis of the loop: means and covariances before and after the closure.

    u: the L odometry steps. z: the L first readings z_i = m_i - x_{i-1} + v_i.
    z_close: landmark 1 read again from the last pose x_L. State [x_L, m_1, ..., m_L].
    """
    cov = loop_covariances(len(u), q, r)
    poses = x0 + np.concatenate([[0.0], np.cumsum(u)])  # dead reckoning x_0 .. x_L
    before = np.concatenate([[poses[-1]], poses[:-1] + np.asarray(z, dtype=float)])
    innovation = float(z_close) - (before[1] - before[0])
    return {
        "mean_before": before,
        "mean_after": before + cov["gain"] * innovation,
        "cov_before": cov["before"],
        "cov_after": cov["after"],
        "gain": cov["gain"],
        "s": cov["s"],
        "innovation": innovation,
    }


@app.function
def batch_posterior(u, z, z_close, q, r, x0=0.0, closure=True):
    """Full SLAM posterior on one axis by weighted least squares, with no recursion.

    Unknowns y = [x_1, ..., x_L, m_1, ..., m_L]; the start x_0 is known. Each odometry step, each
    reading and the closure gives one row of A y = b with the weight 1/q or 1/r.
    Returns the mean and the covariance (A^T W A)^-1 of y.
    """
    n = len(u)
    a = np.zeros((2 * n + 1, 2 * n))
    b = np.zeros(2 * n + 1)
    w = np.zeros(2 * n + 1)
    for t in range(n):  # x_{t+1} - x_t = u_t
        a[t, t] = 1.0
        if t > 0:
            a[t, t - 1] = -1.0
        b[t] = u[t] + (x0 if t == 0 else 0.0)
        w[t] = 1.0 / q
    for i in range(n):  # m_{i+1} - x_i = z_{i+1}
        a[n + i, n + i] = 1.0
        if i > 0:
            a[n + i, i - 1] = -1.0
        b[n + i] = z[i] + (x0 if i == 0 else 0.0)
        w[n + i] = 1.0 / r
    a[2 * n, n], a[2 * n, n - 1], b[2 * n], w[2 * n] = 1.0, -1.0, z_close, 1.0 / r  # m_1 - x_L = z_close
    if not closure:
        a, b, w = a[:-1], b[:-1], w[:-1]
    cov = np.linalg.inv(a.T @ (w[:, None] * a))
    return cov @ (a.T @ (w * b)), cov


@app.function
def landmark_filters_given_path(paths, z, z_close, r):
    """The small landmark EKFs of each particle (one axis), given its path x_0 .. x_L. paths: (n, L + 1).

    First sighting: mu_i = x_{i-1} + z_i, Sigma_i = r (H = I). Closure: a Kalman update of landmark 1
    with Q = Sigma_1 + r. Returns (mu, var, log likelihood of the closure reading) per particle.
    """
    paths = np.atleast_2d(np.asarray(paths, dtype=float))
    n_landmarks = paths.shape[1] - 1
    mu = paths[:, :n_landmarks] + np.asarray(z, dtype=float)[None, :]
    var = np.full(mu.shape, float(r))
    q_read = var[:, 0] + r
    innovation = z_close - (mu[:, 0] - paths[:, -1])
    loglik = -0.5 * innovation**2 / q_read - 0.5 * np.log(2.0 * math.pi * q_read)
    gain = var[:, 0] / q_read
    mu[:, 0] += gain * innovation
    var[:, 0] *= 1.0 - gain
    return mu, var, loglik


@app.function
def fastslam_loop_1d(u, z, z_close, q, r, noise, x0=0.0):
    """FastSLAM 1.0 on one axis. noise: (n, L) standard normals, one row per particle.

    Each particle samples its path from the motion model (the proposal). Given that path, it maps
    each landmark with its own EKF. The closure reading weighs the particle (sheet 09 (b)).
    """
    steps = np.asarray(u, dtype=float)[None, :] + math.sqrt(q) * noise
    paths = x0 + np.concatenate([np.zeros((noise.shape[0], 1)), np.cumsum(steps, axis=1)], axis=1)
    mu, var, logw = landmark_filters_given_path(paths, z, z_close, r)
    return {"paths": paths, "mu": mu, "var": var, "logw": logw}


@app.function
def normalized_weights(logw):
    """Weights that sum to 1. Subtracting the largest log weight first avoids an underflow."""
    w = np.exp(np.asarray(logw, dtype=float) - np.max(logw))
    return w / w.sum()


@app.function
def mixture_moments(states, variances, logw):
    """Law of total covariance (Brillinger 1969) for weighted particles that carry Gaussian landmarks.

    states (n, d): pose and landmark means of each particle. variances (n, d): the variance inside each
    particle, 0 for the pose. A particle has no cross terms (the factorization), so `within` is diagonal.
    n_eff = 1 / sum_k (w^[k])^2 for normalized weights (Kong, Liu and Wong, JASA 1994).
    """
    w = normalized_weights(logw)
    mean = w @ states
    dev = states - mean
    between = dev.T @ (w[:, None] * dev)
    within = np.diag(w @ variances)
    return {"mean": mean, "within": within, "between": between, "total": within + between,
            "n_eff": 1.0 / float(np.sum(w * w))}


@app.function
def effective_share(n_landmarks, q, r, offsets=(0.0, 0.0)):
    """Limit of n_eff / N for many particles after the closure. One factor per entry of offsets (one per axis).

    Per axis the end poses spread with A = L q, so the closure innovation has the variance A around its
    mean m (the offset). The weight is N(innovation; 0, B) with B = 2 r. Two Gaussian integrals give
    E[w]^2 / E[w^2] = sqrt(B (2A + B)) / (A + B) * exp(-m^2 A / ((A + B)(2A + B))).
    Two axes with m = 0 give the bound 4 r (L q + r) / (L q + 2 r)^2.
    """
    a, b = n_landmarks * q, 2.0 * r
    share = 1.0
    for m in offsets:
        share *= math.sqrt(b * (2.0 * a + b)) / (a + b) * math.exp(-m * m * a / ((a + b) * (2.0 * a + b)))
    return share


@app.function
def relative_gap(estimate, reference, rows):
    """Largest |estimate - reference| on the block rows x rows, as a share of the largest reference variance there."""
    block = np.ix_(rows, rows)
    return float(np.max(np.abs(estimate[block] - reference[block])) / np.max(np.diag(reference)[rows]))


@app.function
def loop_world(n_landmarks, q, r, seed=185):
    """One drive around a loop of L landmarks in the plane, with fixed noise draws (seed).

    Waypoints lie on a circle of radius 3 m. Landmark i stands 4.5 m out, a little ahead of waypoint i - 1.
    The true motion adds sqrt(q) times a fixed normal draw to each step, each reading sqrt(r) times another.
    So a drag of q or r moves the world smoothly.
    """
    rows = max(n_landmarks, 16)
    rng = np.random.default_rng(seed)
    eps_w = rng.standard_normal((rows, 2))[:n_landmarks]
    eps_v = rng.standard_normal((rows + 1, 2))
    angle = 2.0 * math.pi * np.arange(n_landmarks) / n_landmarks
    way = 3.0 * np.stack([np.cos(angle), np.sin(angle)], axis=1)
    ahead = angle + 0.3 * 2.0 * math.pi / n_landmarks
    landmarks = 4.5 * np.stack([np.cos(ahead), np.sin(ahead)], axis=1)
    u = np.roll(way, -1, axis=0) - way  # step t moves from waypoint t - 1 to t; the last step closes the loop
    path = way[0] + np.concatenate([np.zeros((1, 2)), np.cumsum(u + math.sqrt(q) * eps_w, axis=0)])
    z = landmarks - path[:-1] + math.sqrt(r) * eps_v[:n_landmarks]
    z_close = landmarks[0] - path[-1] + math.sqrt(r) * eps_v[n_landmarks]
    return {"way": way, "landmarks": landmarks, "u": u, "path": path, "z": z, "z_close": z_close}


@app.function
def ekf_slam_loop(world, q, r):
    """EKF-SLAM on both axes of the loop world. The noise is isotropic, so the x and y axes have the same covariance."""
    axes = [ekf_slam_loop_1d(world["u"][:, d], world["z"][:, d], world["z_close"][d], q, r, x0=world["way"][0, d])
            for d in range(2)]
    out = dict(axes[0])
    for key in ("mean_before", "mean_after"):
        out[key] = np.stack([ax[key] for ax in axes], axis=1)
    out["innovation"] = np.array([ax["innovation"] for ax in axes])
    return out


@app.function
def fastslam_loop(world, q, r, n_particles, seed=11):
    """FastSLAM 1.0 on the loop world: each particle has a 2D path and one 2x2 EKF (r I) per landmark.

    Particle k keeps its noise draws for every N, so a larger N keeps the old particles and adds new ones.
    The weight multiplies the likelihoods of the two axes.
    """
    n_landmarks = len(world["u"])
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal((max(n_particles, 2000), max(n_landmarks, 16), 2))[:n_particles, :n_landmarks]
    axes = [fastslam_loop_1d(world["u"][:, d], world["z"][:, d], world["z_close"][d], q, r, noise[:, :, d],
                             x0=world["way"][0, d])
            for d in range(2)]
    return {
        "paths": np.stack([ax["paths"] for ax in axes], axis=-1),
        "mu": np.stack([ax["mu"] for ax in axes], axis=-1),
        "var": axes[0]["var"],
        "logw": axes[0]["logw"] + axes[1]["logw"],
    }


@app.function
def particle_mixture(world, q, r, n_particles, seed=11):
    """FastSLAM on the loop world, and the weighted moments of its x axis. State [x_L, m_1, ..., m_L]."""
    fs = fastslam_loop(world, q, r, n_particles, seed=seed)
    mix = mixture_moments(np.column_stack([fs["paths"][:, -1, 0], fs["mu"][:, :, 0]]),
                          np.column_stack([np.zeros(n_particles), fs["var"]]), fs["logw"])
    return fs, mix


@app.function
def ellipse_points(center, cov, scale=2.0, n=64):
    """n points of the ellipse (p - c)^T cov^-1 (p - c) = scale^2: c + scale V sqrt(Lambda) (cos t, sin t).

    A singular cov gives a flat ellipse (a line segment), not an error.
    """
    vals, vecs = np.linalg.eigh(np.asarray(cov, dtype=float))
    t = np.linspace(0.0, 2.0 * math.pi, n)
    unit = np.stack([np.cos(t), np.sin(t)])
    return np.asarray(center, dtype=float) + (scale * vecs @ (np.sqrt(np.clip(vals, 0.0, None))[:, None] * unit)).T


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("What do the blocks $\\Sigma_{\\mathrm{RM}}$ of the EKF-SLAM covariance hold?",
         "The error that the robot pose and the landmarks share. A landmark seen from an uncertain pose inherits that error."),
        ("A robot with pose variance P sees a new landmark: z = m - x + v, v ~ N(0, r). What are Var(m) and Cov(x, m)?",
         "Var(m) = P + r and Cov(x, m) = P. The new row of Sigma copies the robot row."),
        ("Why does a loop closure also shrink landmarks that the robot does not see at that moment?",
         "Landmark j shrinks by $K_{j}^{2}$ S = ($\\Sigma_{j1}$ - $\\Sigma_{\\mathrm{jR}}$)${}^{2}$ / S. So it shrinks when its error correlates "
         "with the innovation, that is, when $\\Sigma_{j1}$ != $\\Sigma_{\\mathrm{jR}}$. On our loop $\\Sigma_{j1}$ = 0, so $\\Sigma_{\\mathrm{jR}}$ carries the whole correction."),
        ("State the FastSLAM factorization and the reason it holds.",
         "p($x_{1}$:t, m | z, u, c) = p($x_{1}$:t | z, u, c) prod_i p($m_{i}$ | $x_{1}$:t, z, c), with known correspondences c. "
         "Given the whole path, each reading involves one known landmark, so the landmarks are independent."),
        ("Where does the correlation of EKF-SLAM go in FastSLAM?",
         "Into the spread of the particles: Cov($m_{a}$, $m_{b}$) = E[Cov($m_{a}$, $m_{b}$ | path)] + Cov(E[$m_{a}$ | path], E[$m_{b}$ | path]). "
         "The first term is 0 for a != b."),
        ("Why does FastSLAM need many particles to close a large loop?",
         "The closure weighs whole paths. When L q is large against 2r, the paths spread much wider than "
         "the reading allows. For many particles, $n_{\\mathrm{eff}}$ / N tends to at most 4r(Lq + r) / (Lq + 2r)${}^{2}$."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Independent variances add",
         "The variance of a sum of two independent random variables is the sum of their variances."),
        ("T2", "Covariance: linear, zero if independent",
         "Covariance is linear in each argument, and two independent random variables have covariance zero."),
        ("T3", "Bayes: multiply the evidence",
         "Bayes rule: the updated density is the prior density times the likelihood, scaled to area 1."),
        ("T4", "Chain rule: joint from conditionals",
         r"For any two random variables $a$ and $b$, the chain rule gives $p(a, b) = p(a)\, p(b \mid a)$."),
        ("T5", "A reading sees one landmark",
         "Each reading depends only on the current pose and the one landmark that it sees."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("N", "New landmark copies robot row", ["T1", "T2"]),
        ("C", "Closure corrects correlated landmarks", ["N", "T3"]),
        ("F", "Given the path, landmarks independent", ["T4", "T5"]),
        ("P", "Particle spread carries the correlation", ["C", "F"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "x and w are independent, with variances 0.5 and 0.2. What is Cov(x + w, x)?",
         "0.5", ["0.7", "0", "0.2"],
         r"Covariance is linear: $\operatorname{Cov}(x + w, x) = \operatorname{Var}(x) + \operatorname{Cov}(w, x) = 0.5 + 0$. "
         r"The answer 0.7 is $\operatorname{Var}(x + w)$, the diagonal entry, not the cross entry. "
         "If this was new, read [Gaussians](../foundations/05_gaussians.py), section 2."),
        ("footing", "Two independent estimates of one position have the variances 0.8 and 0.4. "
                    "What variance does their best blend have?",
         "0.27", ["0.60", "1.20", "0.40"],
         r"Information adds: $1/0.8 + 1/0.4 = 3.75$, so the blend has the variance $1/3.75 = 0.27$, below both. "
         "The answer 0.60 averages the variances. The answer 0.40 keeps only the better estimate. "
         "If this was new, read [Kalman filter in one dimension](06_kalman_1d.py), section 1."),
        ("footing", "Four particles have the weights 0.5, 0.5, 0 and 0. What is $n_{\\mathrm{eff}}$ = 1 / sum of $w^{2}$?",
         "2", ["4", "1", "0.5"],
         r"$1/(0.5^2 + 0.5^2) = 2$: two particles carry the weight. "
         "The answer 4 counts every particle, also the ones with zero weight. "
         "If this was new, read [Particle filter](08_particle_filter.py), section 2."),
        (1, "Before the closure, $\\Sigma_{51}$ = 0. Does the closure reading of landmark 1 move landmark 5?",
         "Yes, through its covariance with the robot",
         ["No, the reading does not involve it", "Yes, by as much as landmark 1"],
         r"The gain is $K_5 = (\Sigma_{51} - \Sigma_{5R})/S$. Here $\Sigma_{51} = 0$, but $\Sigma_{5R} = 4q \neq 0$. "
         "The answer 'no' assumes that an update moves only the entries that the reading names (derivation 2)."),
        (1, "L = 8, q = 0.1 and r = 0.2. Which landmark has the largest variance after the closure?",
         "Landmark 7", ["Landmark 8", "Landmark 5", "Landmark 1"],
         r"The variance after the closure is a parabola in $i - 1$ with its top at $L/2 + r/q = 4 + 2 = 6$: landmark 7. "
         r"Landmark 5 is the top of the Brownian bridge for $r \to 0$. "
         "Landmark 8 forgets that the closure ties the end of the loop to its start."),
        (2, "Inside one FastSLAM particle, how do landmarks 3 and 5 relate?",
         "They are independent", ["They are correlated as in EKF-SLAM", "They are fully correlated"],
         "Given the path, each reading touches one landmark (T5), so the posterior splits per landmark (T4). "
         "A particle holds one path, so its small EKFs have no cross terms. "
         "The correlation of EKF-SLAM is real, but it lives in the spread between the particles."),
        (2, "L q stays 0.8, and r falls from 0.2 to 0.01. What happens to the limit of $n_{\\mathrm{eff}}$ / N?",
         "It falls", ["It rises", "It stays the same"],
         r"The closure weight has the variance $2r$, and the end poses spread with $Lq$. "
         r"A sharp reading leaves few paths with a real weight: $4r(Lq + r)/(Lq + 2r)^2$ falls from 0.556 to 0.048. "
         "The answer 'it rises' assumes that a better sensor always helps the particle filter."),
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
def test_first_sighting_copies_the_robot_row():
    # Monte Carlo of the errors e_m = e_x + v. With 400,000 draws each entry has a standard error near
    # 0.002; the tolerance 0.02 is about 10 standard errors and fails a correct formula with a
    # probability far below 1e-6.
    rng = np.random.default_rng(0)
    cov = np.array([[0.5, 0.2], [0.2, 0.8]])  # the robot and one old landmark
    r = 0.3
    e = rng.multivariate_normal(np.zeros(2), cov, size=400_000)
    e_new = e[:, 0] + rng.normal(0.0, math.sqrt(r), size=400_000)
    sample = np.cov(np.column_stack([e, e_new]).T)
    assert np.allclose(sample, first_sighting(cov, r), atol=0.02)


@app.function
def test_ekf_slam_equals_batch_least_squares():
    rng = np.random.default_rng(1)
    n, q, r, x0 = 7, 0.15, 0.4, 0.3
    u, z, z_close = rng.normal(1.0, 0.5, n), rng.normal(0.0, 2.0, n), float(rng.normal(0.0, 2.0))
    ekf = ekf_slam_loop_1d(u, z, z_close, q, r, x0=x0)
    keep = [n - 1] + list(range(n, 2 * n))  # [x_L, m_1 .. m_L] inside [x_1 .. x_L, m_1 .. m_L]
    for closure, when in [(False, "before"), (True, "after")]:
        mean, cov = batch_posterior(u, z, z_close, q, r, x0=x0, closure=closure)
        assert np.allclose(mean[keep], ekf["mean_" + when], atol=1e-9)
        assert np.allclose(cov[np.ix_(keep, keep)], ekf["cov_" + when], atol=1e-10)


@app.function
def test_closure_follows_the_brownian_bridge_for_tiny_r():
    n, q = 9, 0.2
    after = loop_covariances(n, q, 1e-10)["after"]
    assert np.allclose(np.diag(after)[1:], bridge_variance(n, q), atol=1e-8)


@app.function
def test_variance_after_closure_is_a_parabola():
    # The closed form against the EKF recursion, and the widest landmark at the top i - 1 = L/2 + r/q.
    for n in (3, 5, 8, 13, 16):
        for q in (0.03, 0.1, 0.7):
            for r in (0.01, 0.2, 0.9):
                after = np.diag(loop_covariances(n, q, r)["after"])[1:]
                assert np.allclose(after, variance_after_closure(n, q, r), rtol=1e-12, atol=1e-12)
                top = n / 2 + r / q
                if top < n - 1 and abs(top - math.floor(top) - 0.5) < 1e-6:
                    continue  # two landmarks tie
                assert int(np.argmax(after)) == min(math.floor(top + 0.5), n - 1)


@app.function
def test_robot_after_closure_combines_two_estimates():
    for n, q, r in [(8, 0.1, 0.2), (16, 1.0, 0.01), (3, 0.01, 1.0)]:
        cov = loop_covariances(n, q, r)
        assert abs(cov["before"][0, 0] - n * q) < 1e-12
        assert abs(cov["after"][0, 0] - robot_variance_after_closure(n, q, r)) < 1e-12
        assert cov["after"][0, 0] < min(n * q, 2.0 * r)


@app.function
def test_closure_gain_is_zero_without_cross_covariances():
    before = loop_covariances(8, 0.1, 0.2)["before"]
    _, gain, _ = closure_update(np.diag(np.diag(before)), 1, 0.2)
    assert np.all(gain[2:] == 0.0) and gain[0] != 0.0 and gain[1] != 0.0
    _, full_gain, _ = closure_update(before, 1, 0.2)
    assert np.all(np.abs(full_gain[2:]) > 0.01)


@app.function
def test_closure_fills_row_one_and_fades_the_robot_row():
    # Closed forms of the update with S = L q + 2 r: Sigma'_1j = r (j - 1) q / S and Sigma'_1R = L q r / S.
    for n, q, r in [(3, 0.01, 1.0), (8, 0.1, 0.2), (16, 1.0, 0.01), (5, 0.3, 0.05)]:
        cov = loop_covariances(n, q, r)
        before, after, s = cov["before"], cov["after"], n * q + 2.0 * r
        j = np.arange(2, n + 1)
        assert before[1, 0] == 0.0 and np.all(before[1, j] == 0.0)
        assert abs(after[1, 0] - n * q * r / s) < 1e-12
        assert np.allclose(after[1, j], r * (j - 1) * q / s, atol=1e-12)
        assert np.all(correlation(after)[0, j] < correlation(before)[0, j])


@app.function
def test_given_the_path_the_landmarks_are_independent():
    rng = np.random.default_rng(2)
    n, q, r = 6, 0.1, 0.3
    _, cov = batch_posterior(rng.normal(1.0, 0.5, n), rng.normal(0.0, 2.0, n), 0.5, q, r)
    path, lms = slice(0, n), slice(n, 2 * n)
    joint_map = cov[lms, lms]
    assert np.max(np.abs(joint_map - np.diag(np.diag(joint_map)))) > 0.05  # without the path: correlated
    given = joint_map - cov[lms, path] @ np.linalg.solve(cov[path, path], cov[path, lms])  # Schur complement
    readings = np.array([2] + [1] * (n - 1))  # landmark 1 is read twice: first sighting and closure
    assert np.allclose(given, np.diag(r / readings), atol=1e-10)


@app.function
def test_particle_maps_are_the_conditionals_of_the_joint_posterior():
    rng = np.random.default_rng(3)
    n, q, r, x0 = 5, 0.2, 0.25, -0.4
    u, z, z_close = rng.normal(1.0, 0.5, n), rng.normal(0.0, 2.0, n), float(rng.normal(0.0, 2.0))
    mean, cov = batch_posterior(u, z, z_close, q, r, x0=x0)
    path, lms = slice(0, n), slice(n, 2 * n)
    cond_cov = cov[lms, lms] - cov[lms, path] @ np.linalg.solve(cov[path, path], cov[path, lms])
    for _ in range(5):
        x = mean[path] + rng.normal(0.0, 1.0, n)  # any path x_1 .. x_L
        cond_mean = mean[lms] + cov[lms, path] @ np.linalg.solve(cov[path, path], x - mean[path])
        mu, var, _ = landmark_filters_given_path(np.concatenate([[x0], x]), z, z_close, r)
        assert np.allclose(mu[0], cond_mean, atol=1e-9)
        assert np.allclose(var[0], np.diag(cond_cov), atol=1e-10)


@app.function
def test_fastslam_mixture_equals_ekf_slam():
    # 200,000 weighted particles (n_eff about 136,000 here). Over 40 particle seeds, each covariance entry
    # had a standard error of at most 0.2 % of the largest variance; the largest error was 0.46 %.
    # The 3 % tolerance is about 15 standard errors: a correct filter fails with a probability far below
    # 1e-6, for all 49 entries together.
    n, q, r = 6, 0.1, 0.2
    world = loop_world(n, q, r, seed=5)
    u, z, z_close, x0 = world["u"][:, 0], world["z"][:, 0], world["z_close"][0], world["way"][0, 0]
    ekf = ekf_slam_loop_1d(u, z, z_close, q, r, x0=x0)
    fs = fastslam_loop_1d(u, z, z_close, q, r, np.random.default_rng(6).standard_normal((200_000, n)), x0=x0)
    mix = mixture_moments(np.column_stack([fs["paths"][:, -1], fs["mu"]]),
                          np.column_stack([np.zeros(200_000), fs["var"]]), fs["logw"])
    scale = float(np.max(np.diag(ekf["cov_after"])))
    assert mix["n_eff"] > 50_000
    assert np.max(np.abs(mix["total"] - ekf["cov_after"])) < 0.03 * scale
    assert np.max(np.abs(mix["mean"] - ekf["mean_after"])) < 0.03 * math.sqrt(scale)


@app.function
def test_effective_share_matches_the_gaussian_integrals():
    # 400,000 particles on one axis, for two mean innovations m. Over 20 particle seeds the estimate of
    # n_eff / N had a standard deviation of about 0.0005. The tolerance 0.006 is 12 standard deviations,
    # so a correct formula fails with a probability far below 1e-6.
    n, q, r = 6, 0.1, 0.2
    u, z = np.full(n, 0.5), np.linspace(1.0, 2.0, n)
    noise = np.random.default_rng(8).standard_normal((400_000, n))
    for m in (0.0, 0.6):
        w = normalized_weights(fastslam_loop_1d(u, z, z[0] - u.sum() + m, q, r, noise)["logw"])
        assert abs(1.0 / float(np.sum(w * w)) / len(w) - effective_share(n, q, r, offsets=(m,))) < 0.006
    assert abs(effective_share(n, q, r) - 4 * r * (n * q + r) / (n * q + 2 * r) ** 2) < 1e-12


@app.function
def test_the_plane_is_two_independent_axes():
    # Independent 2D computations: one least-squares solve over both axes with 2 x 2 noise blocks, the closure
    # weight as one 2D Gaussian density, and a Monte Carlo run of the 2D proposal. The plot wrappers stack two
    # 1D filters instead. Monte Carlo: 100,000 paths give each entry of Cov(x_L) a standard error of at most
    # 0.45 % of L q, and the mean a standard error of 0.32 % of sqrt(L q). The 3 % tolerances are about 7 and
    # 9 standard errors, so a correct filter fails with a probability far below 1e-6.
    q, r, n = 0.2, 0.1, 7
    world = loop_world(n, q, r)
    x0 = world["way"][0]
    rows, rhs, noise_vars = [], [], []
    for k in range(2 * n + 1):  # unknown j < n is x_{j+1}; unknown n + i is m_{i+1}
        block = np.zeros((2, 4 * n))
        if k < n:  # x_{k+1} - x_k = u_{k+1}
            terms, value, var = [(k, 1.0)] + ([(k - 1, -1.0)] if k else []), world["u"][k] + (x0 if k == 0 else 0.0), q
        elif k < 2 * n:  # m_{i+1} - x_i = z_{i+1}
            i = k - n
            terms, value, var = [(k, 1.0)] + ([(i - 1, -1.0)] if i else []), world["z"][i] + (x0 if i == 0 else 0.0), r
        else:  # the closure: m_1 - x_L = z_close
            terms, value, var = [(n, 1.0), (n - 1, -1.0)], world["z_close"], r
        for j, sign in terms:
            block[:, 2 * j:2 * j + 2] = sign * np.eye(2)
        rows.append(block)
        rhs.append(value)
        noise_vars.append(var * np.eye(2))
    a, b = np.vstack(rows), np.concatenate(rhs)
    info = np.zeros((2 * len(rows), 2 * len(rows)))
    for k, cov_k in enumerate(noise_vars):
        info[2 * k:2 * k + 2, 2 * k:2 * k + 2] = np.linalg.inv(cov_k)
    cov = np.linalg.inv(a.T @ info @ a)
    mean = cov @ a.T @ info @ b
    keep = 2 * np.array([n - 1] + list(range(n, 2 * n)))  # x_L, m_1 .. m_L
    ekf = ekf_slam_loop(world, q, r)
    for d in range(2):
        assert np.allclose(mean[keep + d], ekf["mean_after"][:, d], atol=1e-9)
        for e in range(2):
            assert np.allclose(cov[np.ix_(keep + d, keep + e)], ekf["cov_after"] if d == e else 0.0, atol=1e-10)
    fs = fastslam_loop(world, q, r, 50, seed=3)
    q_read = 2.0 * r * np.eye(2)  # Sigma_1 + r I after a first sighting with r I
    for k in range(50):
        mu1 = fs["paths"][k, 0] + world["z"][0]
        nu = world["z_close"] - (mu1 - fs["paths"][k, -1])
        logpdf = -0.5 * nu @ np.linalg.solve(q_read, nu) - 0.5 * math.log(np.linalg.det(2.0 * math.pi * q_read))
        assert abs(fs["logw"][k] - logpdf) < 1e-10
        assert np.allclose(fs["mu"][k, 0], mu1 + r * np.eye(2) @ np.linalg.solve(q_read, nu))
        assert np.allclose(fs["mu"][k, 1:], fs["paths"][k, 1:-1] + world["z"][1:])
    ends = fastslam_loop(world, q, r, 100_000, seed=4)["paths"][:, -1]  # each step adds N(0, q I)
    assert np.allclose(np.cov(ends.T), n * q * np.eye(2), atol=0.03 * n * q)
    assert np.allclose(ends.mean(axis=0), x0 + world["u"].sum(axis=0), atol=0.03 * math.sqrt(n * q))


@app.function
def test_correlation_matches_the_sample_correlation():
    # 200,000 draws: each sample correlation has a standard error below 0.0023. The tolerance 0.02 is
    # about 9 standard errors and fails a correct formula with a probability far below 1e-6 for all 15 pairs.
    cov = loop_covariances(5, 0.1, 0.2)["after"]
    x = np.random.default_rng(7).multivariate_normal(np.zeros(6), cov, size=200_000)
    assert np.allclose(np.corrcoef(x.T), correlation(cov), atol=0.02)


@app.function
def test_effective_sample_size_counts_equal_weights():
    for k, n in [(1, 10), (4, 10), (10, 10)]:
        logw = np.where(np.arange(n) < k, 0.0, -np.inf)
        mix = mixture_moments(np.zeros((n, 1)), np.zeros((n, 1)), logw)
        assert abs(mix["n_eff"] - k) < 1e-12


@app.function
def test_the_pair_is_always_two_landmarks():
    for n in range(3, 17):
        for a in range(1, 17):
            for b in range(1, 17):
                pa, pb = landmark_pair(a, b, n)
                assert pa != pb and 1 <= pa <= n and 1 <= pb <= n
                if a != b and max(a, b) <= n:
                    assert (pa, pb) == (a, b)


@app.function
def test_ellipse_points_lie_at_two_sigma():
    center, cov = np.array([1.0, -2.0]), np.array([[0.5, 0.3], [0.3, 0.4]])
    d = ellipse_points(center, cov, scale=2.0) - center
    assert np.allclose(np.einsum("ni,ij,nj->n", d, np.linalg.inv(cov), d), 4.0)


@app.function
def test_quiz_answers():
    # The numbers of quiz_cards(). Closed forms and seeded particles: deterministic, no false failure.
    sighting = first_sighting(np.array([[0.5]]), 0.2)  # Cov(x + w, x) and Var(x + w)
    assert abs(sighting[1, 0] - 0.5) < 1e-12 and abs(sighting[1, 1] - 0.7) < 1e-12
    blend = robot_variance_after_closure(8, 0.1, 0.2)  # dead reckoning 0.8 and landmark 1 with 2 r = 0.4
    assert abs(blend - 1.0 / 3.75) < 1e-12 and f"{blend:.2f}" == "0.27"
    mix = mixture_moments(np.zeros((4, 1)), np.zeros((4, 1)), np.array([0.0, 0.0, -np.inf, -np.inf]))
    assert abs(mix["n_eff"] - 2.0) < 1e-12
    cov = loop_covariances(8, 0.1, 0.2)
    assert cov["before"][5, 1] == 0.0 and abs(cov["before"][5, 0] - 0.4) < 1e-12 and abs(cov["gain"][5]) > 0.1
    assert int(np.argmax(variance_after_closure(8, 0.1, 0.2))) + 1 == 7
    assert int(np.argmax(bridge_variance(8, 0.1))) + 1 == 5
    _, mix = particle_mixture(loop_world(8, 0.1, 0.2), 0.1, 0.2, 500)
    assert mix["within"][3, 5] == 0.0 and mix["between"][3, 5] > 0.01
    assert abs(effective_share(8, 0.1, 0.2) - 0.556) < 5e-4 and abs(effective_share(8, 0.1, 0.01) - 0.048) < 5e-4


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
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    # A note on a fixed term gets a neutral gray, so that it does not look like a draggable number.
    NEUTRAL = {"light": "#444444", "dark": "#cccccc"}
    return MODEL, NEUTRAL, ObservablePlot, STATE, TangleLatex, UNCERTAINTY, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Landmark SLAM: correlations in EKF-SLAM and the Rao-Blackwellized factorization

    A robot maps landmarks while it finds its own position on that map.
    It sees every landmark from an uncertain pose, so the robot and the map share one error.
    EKF-SLAM keeps this shared error in one covariance; FastSLAM splits the problem with particles that guess the path.

    | Where this idea lives in the repository | File |
    |---|---|
    | FastSLAM 1.0 exercise, Freiburg sheet 09 | [`mobile_robotics/sheet09_fastslam/`](../../mobile_robotics/sheet09_fastslam/README.md) |
    | Deep lesson: FastSLAM against EKF-SLAM | [`fundamentals/landmark_slam/`](../../fundamentals/landmark_slam/README.md) |
    | EKF-SLAM: new landmark `_add_landmark`, update `_correct` | [`fundamentals/landmark_slam/ekf_slam.py`](../../fundamentals/landmark_slam/ekf_slam.py) |
    | FastSLAM 1.0: one EKF per landmark in each particle | [`fundamentals/landmark_slam/fastslam.py`](../../fundamentals/landmark_slam/fastslam.py) |

    Notation: $q$ is the motion noise variance of one step and $r$ the reading noise variance, per axis.
    $R$ marks the robot rows of $\Sigma$ and $M$ the map rows. $L$ is the number of landmarks.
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
    ## 1. One Gaussian for the robot and the map

    A robot needs the map to find itself, and its pose to place each landmark. Can two separate filters do this?
    The robot sees each landmark from an uncertain pose, so the two errors are linked.
    EKF-SLAM therefore puts the robot pose $x$ and all landmarks $m_1, \dots, m_L$ into one state with one covariance:

    $$\Sigma = \begin{bmatrix} \Sigma_{RR} & \Sigma_{RM} \\ \Sigma_{MR} & \Sigma_{MM} \end{bmatrix}.$$

    A new landmark is the pose plus a reading, so it inherits the pose error (T1, T2).
    The block $\Sigma_{RM}$ records this shared error. At a loop closure the robot reads an old landmark again.
    The Kalman update (T3) then corrects the robot and, through $\Sigma_{RM}$ and $\Sigma_{MM}$, every landmark on the loop.

    Our robot only translates, and it reads the offset $z_i = m_i - x_t + v_i$ of a landmark.
    So the EKF is an exact Kalman filter. The x and y axes are independent and have the same covariance.
    The start pose defines the map frame: $\Sigma_{RR} = 0$ at $t = 0$.
    Sources: Freiburg deck `13-slam` p22 (prediction), p26 (update) and p27 (new landmark).
    Thrun, Burgard and Fox, *Probabilistic Robotics* (2005), chapter 10.

    Drag the colored numbers sideways. Click a number to type a value.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, NEUTRAL, TangleLatex, UNCERTAINTY, mo):
    loop = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\Sigma &= \begin{bmatrix} \Sigma_{RR} & \note{nrm}{\Sigma_{RM}} \\ \Sigma_{MR} & \Sigma_{MM} \end{bmatrix},"
                r"\quad L = \note{nl}{\tangle{L}} \\"
                r"x_t &= x_{t-1} + u_t + w_t, \quad w_t \sim \mathcal{N}(0,\ \note{nq}{\tangle{q}}\, I) \\"
                r"z_i &= m_i - x_t + v_i, \quad v_i \sim \mathcal{N}(0,\ \note{nr}{\tangle{r}}\, I)"
                r"\end{aligned}"
            ),
            parameters={
                "L": {"value": 8, "min_value": 3, "max_value": 16, "step": 1, "digits": 0, "color": MODEL},
                "q": {"value": 0.1, "min_value": 0.01, "max_value": 1.0, "step": 0.01, "digits": 2, "color": UNCERTAINTY},
                "r": {"value": 0.2, "min_value": 0.01, "max_value": 1.0, "step": 0.01, "digits": 2, "color": UNCERTAINTY},
            },
            notes={
                "nrm": {"text": "error that robot and map share", "color": NEUTRAL},
                "nl": "landmarks around the loop",
                "nq": {"text": "motion noise variance per step", "side": "top"},
                "nr": "noise variance of one reading",
            },
            theme="light",
        )
    )
    return (loop,)


@app.cell(hide_code=True)
def _(ObservablePlot, loop, mo):
    _v, _v0 = loop.values, loop.committed_values
    _n, _q, _r = int(round(_v["L"])), _v["q"], _v["r"]
    world = loop_world(_n, _q, _r)
    ekf = ekf_slam_loop(world, _q, _r)
    _ekf0 = ekf_slam_loop(loop_world(int(round(_v0["L"])), _v0["q"], _v0["r"]), _v0["q"], _v0["r"])

    def _circles(means, cov):
        """Circles of radius sigma around each landmark mean (rows 1..L of the state)."""
        rows = []
        for i in range(1, means.shape[0]):
            for p in ellipse_points(means[i], np.eye(2) * cov[i, i], scale=1.0, n=48):
                rows.append({"x": float(p[0]), "y": float(p[1]), "id": i})
        return rows

    def _points(xy, **extra):
        return [{"x": float(p[0]), "y": float(p[1]), **extra} for p in np.atleast_2d(xy)]

    _before = _circles(ekf["mean_before"], ekf["cov_before"])
    _after = _circles(ekf["mean_after"], ekf["cov_after"])
    _drag = _circles(_ekf0["mean_after"], _ekf0["cov_after"])
    _robot0 = ekf["mean_before"][0]
    _reading = [{"x1": float(_robot0[0]), "y1": float(_robot0[1]),
                 "x2": float(_robot0[0] + world["z_close"][0]), "y2": float(_robot0[1] + world["z_close"][1])}]
    _truth = [{"x": float(p[0]), "y": float(p[1]), "i": str(i + 1)} for i, p in enumerate(world["landmarks"])]
    _all = np.array([[d["x"], d["y"]] for d in _before + _after + _points(world["path"])])
    _span = float(np.max(np.abs(_all))) + 0.4
    map_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 44, marginRight: 10, marginTop: 26, marginBottom: 40,
            x: { domain: [-span, span], label: "x [m]", grid: true },
            y: { domain: [-span, span], label: "y [m]", grid: true },
            marks: [
                Plot.line(path,{ x: "x", y: "y", stroke: "#444444", strokeWidth: 1.2 }),
                Plot.line(before, { x: "x", y: "y", z: "id", fill: "#b45b1b", fillOpacity: 0.13, stroke: "none" }),
                Plot.line(drag, { x: "x", y: "y", z: "id", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(after, { x: "x", y: "y", z: "id", stroke: "#b45b1b", strokeWidth: 1.8 }),
                Plot.link(reading, { x1: "x1", y1: "y1", x2: "x2", y2: "y2", stroke: "#147a68", strokeWidth: 2.5 }),
                Plot.dot(est, { x: "x", y: "y", fill: "#246bce", r: 3 }),
                Plot.dot(truth, { x: "x", y: "y", symbol: "plus", stroke: "#222222", strokeWidth: 2, r: 5 }),
                Plot.text(truth, { x: "x", y: "y", text: "i", dx: 11, dy: -9, fill: "#222222" }),
                Plot.dot(endTrue, { x: "x", y: "y", symbol: "triangle", stroke: "#444444", strokeWidth: 1.5, r: 6 }),
                Plot.dot(robot0, { x: "x", y: "y", symbol: "triangle", stroke: "#246bce", strokeWidth: 2, r: 6 }),
                Plot.dot(robot1, { x: "x", y: "y", symbol: "triangle", fill: "#246bce", r: 6 }),
            ],
        })
        """,
        variables={
            "span": _span, "path": _points(world["path"]), "before": _before, "after": _after, "drag": _drag,
            "reading": _reading, "est": _points(ekf["mean_after"][1:]), "truth": _truth,
            "endTrue": _points(world["path"][-1]), "robot0": _points(_robot0), "robot1": _points(ekf["mean_after"][0]),
        },
        width=430,
        height=442,
    )

    def _heat(cov):
        names = ["R"] + [str(i) for i in range(1, cov.shape[0])]
        rho = np.clip(correlation(cov), 0.0, 1.0)
        cells = [{"row": names[i], "col": names[j], "rho": float(rho[i, j])}
                 for i in range(len(names)) for j in range(len(names))]
        return ObservablePlot(
            """
            Plot.plot({
                width, height, marginLeft: 26, marginTop: 22, marginRight: 4, marginBottom: 4,
                style: { fontSize: "9px" },
                x: { domain: names, axis: "top", label: null, tickSize: 0,
                     tickFormat: (d) => (names.length > 10 && d !== "R" && (+d) % 2 === 0 ? "" : d) },
                y: { domain: names, label: null, tickSize: 0 },
                color: { type: "linear", domain: [0, 1], range: ["#ffffff", "#b45b1b"] },
                marks: [
                    Plot.cell(cells, { x: "col", y: "row", fill: "rho", inset: 0.5 }),
                    Plot.cell(cells.filter(d => d.row === "R" || d.col === "R"),
                              { x: "col", y: "row", fill: "none", stroke: "#246bce", strokeWidth: 1.2, inset: 0.5 }),
                ],
            })
            """,
            variables={"cells": cells, "names": names},
            width=240,
            height=240,
        )

    _sd_b, _sd_a = np.sqrt(np.diag(ekf["cov_before"])), np.sqrt(np.diag(ekf["cov_after"]))
    mo.vstack(
        [
            loop,
            mo.hstack(
                [
                    map_plot,
                    mo.vstack([mo.md("Correlation $\\rho$ before the closure"), _heat(ekf["cov_before"]),
                               mo.md("Correlation $\\rho$ after the closure"), _heat(ekf["cov_after"])], gap=0.3),
                ],
                justify="start",
                gap=1.5,
            ),
            mo.md(
                rf"""
                Per axis, the robot has $\sigma = {_sd_b[0]:.3f}$ m before the closure and ${_sd_a[0]:.3f}$ m after it.
                Landmark {_n} has ${_sd_b[-1]:.2f}$ m before and ${_sd_a[-1]:.2f}$ m after.
                Light orange disks: radius $\sigma$ before the closure. Orange circles: radius $\sigma$ after it.
                Dashed gray: the orange circles at the start of a drag. They show only while you hold a number.
                Gray line and open gray triangle: the true path and the true end pose. Crosses: true landmarks.
                Blue dots: landmark estimates after the closure. Blue triangles: robot estimate before (open) and after (filled) the closure.
                Teal: the closure reading, drawn from the open blue triangle.
                It misses the center of the light disk of landmark 1 by the innovation.
                Heat maps: white is $\rho = 0$, dark orange is $\rho = 1$.
                The blue frame marks the robot row and column: $\Sigma_{{RR}}$ and $\Sigma_{{RM}}$.
                """
            ),
        ],
        gap=0.6,
    )
    return ekf, world


@app.cell(hide_code=True)
def _(ekf, loop, mo):
    _n, _q, _r = int(round(loop.values["L"])), loop.values["q"], loop.values["r"]
    _sd_b, _sd_a = np.sqrt(np.diag(ekf["cov_before"])), np.sqrt(np.diag(ekf["cov_after"]))
    _worst = int(np.argmax(_sd_a[1:])) + 1
    _most = int(np.argmax(_sd_b[1:] - _sd_a[1:])) + 1
    _mid = _n // 2 + 1
    _P, _S, _K = ekf["cov_before"], ekf["s"], ekf["gain"]
    _top = _n / 2 + _r / _q  # i - 1 at the top of the parabola
    if _top > _n - 1:
        _shape = f"The top lies past landmark {_n}, so the last circle is the largest."
    else:
        _shape = "Near its top the parabola is flat, so the circles there look alike."
    _rho_b, _rho_a = correlation(ekf["cov_before"]), correlation(ekf["cov_after"])
    mo.md(rf"""
    **Analogy.** You walk through a dark room and touch the furniture. Each step adds doubt about where you stand.
    Every chair you put on your mental map inherits that doubt.
    Touch the first chair again, and you correct yourself and every chair on the way.

    **Do.** Predict first, then drag to check:

    1. Drag $r$ up to 1.0. Does the largest circle after the closure move to the last landmark?
    2. Drag $L$ from 8 to 16. Does the robot's $\sigma$ after the closure grow like $\sqrt{{L q}}$, as it does before?
    3. Drag $r$ down to 0.01. Which row of the heat maps changes most at the closure: $R$ or 1?

    **Observe.** The largest circle after the closure belongs to landmark {_worst} of {_n}, with $\sigma = {_sd_a[_worst]:.2f}$ m.
    After the closure, landmark $i \ge 2$ has the variance $(i-1)q + r - (i-1)^2 q^2/S$, with $S = Lq + 2r = {_S:.2f}$.
    This parabola in $i$ has its top at $i - 1 = L/2 + r/q = {_top:.2f}$. {_shape}
    Landmark {_most} shrinks most, from ${_sd_b[_most]:.2f}$ m to ${_sd_a[_most]:.2f}$ m. The closure ties the end of the loop to its start.
    Landmark {_mid} in the middle has $\sigma = {_sd_a[_mid]:.2f}$ m.
    For $r \to 0$ it tends to $\sqrt{{q\,(i-1)(L-i+1)/L}} = {math.sqrt(bridge_variance(_n, _q)[_mid - 1]):.2f}$ m, with $i = {_mid}$.

    The robot falls from $\sqrt{{L q}} = {_sd_b[0]:.3f}$ m to $\sigma_R' = {_sd_a[0]:.3f}$ m.
    Two estimates combine: dead reckoning with variance $L q$, and landmark 1 with variance $2r$.
    Information adds: $1/\sigma_R'^2 = 1/(Lq) + 1/(2r) = {1 / (_n * _q):.2f} + {1 / (2 * _r):.2f} = {1 / _sd_a[0] ** 2:.2f}\ \text{{m}}^{{-2}}$.
    So $\sigma_R'$ stays below both: $\sigma_R'/\sqrt{{Lq}} = {_sd_a[0] / _sd_b[0]:.3f}$ and $\sigma_R'/\sqrt{{2r}} = {_sd_a[0] / math.sqrt(2 * _r):.3f}$.

    The gain of landmark {_n} is $K_L = (\Sigma_{{L1}} - \Sigma_{{LR}})/S = ({_P[_n, 1]:.3f} - {_P[_n, 0]:.3f})/{_S:.3f} = {_K[_n]:.3f}$.
    Here $\Sigma_{{L1}}$ is zero: the robot saw landmark 1 from the exact start pose.
    So the whole correction of landmark {_n} flows through $\Sigma_{{RM}}$. Without it, the closure cannot move landmark {_n}.

    Heat maps: $\rho_{{RL}}$ falls from {_rho_b[0, _n]:.2f} to {_rho_a[0, _n]:.2f}, to {_rho_a[0, _n] / _rho_b[0, _n]:.3f} times its old value.
    $\rho_{{1L}}$ rises from {_rho_b[1, _n]:.2f} to {_rho_a[1, _n]:.2f}. Row 1 starts at zero for the same reason as $\Sigma_{{L1}}$.
    The closure ties landmark 1 to the whole loop, so row 1 turns positive. The rest of the robot row falls.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_ekf = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_ekf])
    return (check_ekf,)


@app.cell(hide_code=True)
def _(check_ekf, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_ekf.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Given the path, the landmarks are independent

    Section 1 keeps a covariance entry for every pair of landmarks. Can the map split into small pieces instead?
    Each reading links one pose and one landmark (T5). If you knew the whole path, each landmark would be a separate small problem.
    The correspondences $c$ say which landmark each reading sees. With known $c$, the chain rule (T4) gives the Rao-Blackwellized factorization:

    $$p(x_{1:t}, m \mid z, u, c) = p(x_{1:t} \mid z, u, c) \prod_{i=1}^{L} p(m_i \mid x_{1:t}, z, c).$$

    It needs the whole path $x_{1:t}$, not only the last pose: the robot saw each landmark from an earlier pose.
    FastSLAM samples the first factor with $N$ particles, one path each. Each particle keeps one small EKF per landmark, without cross terms.
    So FastSLAM is Rao-Blackwellized: it samples only the path and computes the landmarks of each path in closed form.
    At the closure, paths that agree with the reading get a larger weight $w^{[k]}$.
    The correlations of EKF-SLAM come back as the spread of the particles.
    $\mathbb{E}_k$ and $\operatorname{Cov}_k$ average over the particles $k$ with the weights $w^{[k]}$:

    $$\Sigma_{ab} = \mathbb{E}_k\big[\Sigma^{[k]}_{ab}\big] + \operatorname{Cov}_k\big(\mu^{[k]}_a,\ \mu^{[k]}_b\big).$$

    For two different landmarks $a \neq b$ the first term is zero. The plots use the loop of section 1, with its $L$, $q$ and $r$.
    If $a$ or $b$ is above $L$, the plots use landmark $L$. If $a$ and $b$ then name the same landmark, $b$ moves one landmark away.
    The effective sample size $n_{\text{eff}} = 1/\sum_k (w^{[k]})^2$ counts the particles that carry the weight.
    Sources: Freiburg deck `14-slam-landmark_fastslam` p12-20. Murphy, NIPS 1999; Montemerlo, Thrun, Koller and Wegbreit, AAAI 2002.
    Thrun, Burgard and Fox, *Probabilistic Robotics* (2005), chapter 13. $n_{\text{eff}}$: Kong, Liu and Wong, JASA 1994.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, STATE, TangleLatex, mo):
    rbpf = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"p(x_{1:t}, m \mid z, u, c) &= \note{npath}{p(x_{1:t} \mid z, u, c)} \prod_{i=1}^{L} \note{nlm}{p(m_i \mid x_{1:t}, z, c)} \\"
                r"\Sigma_{ab} &= \mathbb{E}_k\big[\Sigma^{[k]}_{ab}\big] + \operatorname{Cov}_k\big(\mu^{[k]}_a,\ \mu^{[k]}_b\big) \\"
                r"N &= \note{nn}{\tangle{N}}, \quad a = \note{na}{\tangle{a}}, \quad b = \note{nb}{\tangle{b}}"
                r"\end{aligned}"
            ),
            parameters={
                "N": {"value": 1000, "min_value": 20, "max_value": 2000, "step": 10, "digits": 0, "color": MODEL},
                "a": {"value": 5, "min_value": 1, "max_value": 16, "step": 1, "digits": 0, "color": MODEL},
                "b": {"value": 6, "min_value": 1, "max_value": 16, "step": 1, "digits": 0, "color": MODEL},
            },
            notes={
                "npath": {"text": "the path: N weighted particles", "color": STATE},
                "nlm": {"text": "one small EKF per landmark", "color": STATE},
                "nn": "number of particles",
                "na": "first landmark of the pair",
                "nb": "second landmark of the pair",
            },
            theme="light",
        )
    )
    return (rbpf,)


@app.cell(hide_code=True)
def _(ObservablePlot, ekf, loop, mo, rbpf, world):
    _q, _r = loop.values["q"], loop.values["r"]
    _n = len(world["u"])
    _N = int(round(rbpf.values["N"]))
    _ra, _rb = int(round(rbpf.values["a"])), int(round(rbpf.values["b"]))
    pair = landmark_pair(_ra, _rb, _n)
    _a, _b = pair
    fs, mix = particle_mixture(world, _q, _r, _N)
    _w = normalized_weights(fs["logw"])
    _opacity = 0.12 + 0.88 * _w / np.max(_w)
    _shown = np.arange(min(_N, 300))
    _heavy = np.argsort(_w)[::-1][:25]

    # Committed values for the dashed reference ellipse: the state at the start of a drag.
    _v0, _c0 = loop.committed_values, rbpf.committed_values
    _n0 = int(round(_v0["L"]))
    _ekf0 = ekf_slam_loop(loop_world(_n0, _v0["q"], _v0["r"]), _v0["q"], _v0["r"])
    _a0, _b0 = landmark_pair(_c0["a"], _c0["b"], _n0)

    def _block2(cov, i, j):
        return np.array([[cov[i, i], cov[i, j]], [cov[j, i], cov[j, j]]])

    def _points(xy, **extra):
        return [{"x": float(p[0]), "y": float(p[1]), **extra} for p in np.atleast_2d(xy)]

    # Left: the paths of the heaviest particles and their guesses of landmarks a and b.
    _paths = [{"x": float(fs["paths"][k, t, 0]), "y": float(fs["paths"][k, t, 1]), "k": int(k), "o": float(_opacity[k])}
              for k in _heavy for t in range(_n + 1)]
    _guesses = [{"x": float(fs["mu"][k, i - 1, 0]), "y": float(fs["mu"][k, i - 1, 1]), "o": float(_opacity[k])}
                for k in _shown for i in (_a, _b)]
    _circles = [{"x": float(p[0]), "y": float(p[1]), "id": i}
                for i in range(1, _n + 1)
                for p in ellipse_points(ekf["mean_after"][i], np.eye(2) * ekf["cov_after"][i, i], scale=1.0, n=40)]
    _truth = [{"x": float(p[0]), "y": float(p[1]), "i": str(i + 1)} for i, p in enumerate(world["landmarks"])]
    _all = np.array([[d["x"], d["y"]] for d in _paths + _circles + _truth])
    _span = float(np.max(np.abs(_all))) + 0.4
    particle_map = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 44, marginRight: 10, marginTop: 26, marginBottom: 40,
            x: { domain: [-span, span], label: "x [m]", grid: true },
            y: { domain: [-span, span], label: "y [m]", grid: true },
            marks: [
                Plot.line(circles,{ x: "x", y: "y", z: "id", stroke: "#444444", strokeWidth: 1 }),
                Plot.line(paths, { x: "x", y: "y", z: "k", stroke: "#246bce", strokeOpacity: "o", strokeWidth: 1 }),
                Plot.dot(guesses, { x: "x", y: "y", fill: "#246bce", fillOpacity: "o", r: 2 }),
                Plot.dot(truth, { x: "x", y: "y", symbol: "plus", stroke: "#222222", strokeWidth: 2, r: 5 }),
                Plot.text(truth, { x: "x", y: "y", text: "i", dx: 11, dy: -9, fill: "#222222" }),
            ],
        })
        """,
        variables={"span": _span, "paths": _paths, "guesses": _guesses, "circles": _circles, "truth": _truth},
        width=430,
        height=442,
    )

    # Right: x offsets of the particle guesses of landmarks a and b from the EKF-SLAM mean.
    _dx = fs["mu"][:, _a - 1, 0] - ekf["mean_after"][_a, 0]
    _dy = fs["mu"][:, _b - 1, 0] - ekf["mean_after"][_b, 0]
    _ekf_pair = _block2(ekf["cov_after"], _a, _b)
    _mix_pair = _block2(mix["total"], _a, _b)
    _top = int(np.argmax(_w))
    _own = np.diag([fs["var"][_top, _a - 1], fs["var"][_top, _b - 1]])  # no cross term inside a particle
    _mix_center = [mix["mean"][_a] - ekf["mean_after"][_a, 0], mix["mean"][_b] - ekf["mean_after"][_b, 0]]
    _pspan = 2.6 * math.sqrt(max(_ekf_pair[0, 0], _ekf_pair[1, 1]))
    pair_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 50, marginRight: 10, marginTop: 26, marginBottom: 40,
            x: { domain: [-span, span], label: xlabel, grid: true },
            y: { domain: [-span, span], label: ylabel, grid: true },
            marks: [
                Plot.dot(dots, { x: "x", y: "y", fill: "#246bce", fillOpacity: "o", r: 2.2, clip: true }),
                Plot.line(drag, { x: "x", y: "y", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(ekfE, { x: "x", y: "y", stroke: "#444444", strokeWidth: 2 }),
                Plot.line(mixE, { x: "x", y: "y", stroke: "#246bce", strokeWidth: 2 }),
                Plot.line(ownE, { x: "x", y: "y", stroke: "#b45b1b", strokeWidth: 2, clip: true }),
            ],
        })
        """,
        variables={
            "span": _pspan,
            "xlabel": f"landmark a = {_a}: x offset [m]",
            "ylabel": f"landmark b = {_b}: x offset [m]",
            "dots": [{"x": float(_dx[k]), "y": float(_dy[k]), "o": float(_opacity[k])} for k in _shown],
            "ekfE": _points(ellipse_points([0.0, 0.0], _ekf_pair)),
            "mixE": _points(ellipse_points(_mix_center, _mix_pair)),
            "ownE": _points(ellipse_points([_dx[_top], _dy[_top]], _own)),
            "drag": _points(ellipse_points([0.0, 0.0], _block2(_ekf0["cov_after"], _a0, _b0))),
        },
        width=410,
        height=416,
    )
    if (_a, _b) == (_ra, _rb):
        _why = ""
    elif max(_ra, _rb) <= _n:
        _why = f"The formula names landmark {_ra} twice, so $b$ moves one landmark away."
    else:
        _why = f"The formula asks for landmarks {_ra} and {_rb}, but this loop has only {_n} landmarks."
    mo.vstack(
        [
            rbpf,
            mo.hstack([particle_map, pair_plot], justify="start", gap=1.5),
            mo.md(
                rf"""
                The plots use landmarks $a = {_a}$ and $b = {_b}$. {_why}
                Left: the paths of the {len(_heavy)} heaviest of {_N} particles.
                Dots: the guesses of landmarks {_a} and {_b} in {len(_shown)} particles. A darker blue means a larger weight.
                Dark gray circles: EKF-SLAM after the closure, radius $\sigma$.
                Right: each dot is one particle, at its x offsets of landmarks {_a} and {_b} from the EKF-SLAM mean.
                The spread of the dots is the between term. Ellipses at $2\sigma$: dark gray for EKF-SLAM, orange for the heaviest particle alone.
                The blue ellipse adds the within term to the spread of the dots.
                Dashed gray: EKF-SLAM at the start of a drag. It shows only while you hold a number.
                """
            ),
        ],
        gap=0.6,
    )
    return fs, mix, pair


@app.cell(hide_code=True)
def _(ekf, loop, mix, mo, pair, rbpf, world):
    _q, _r = loop.values["q"], loop.values["r"]
    _n = len(world["u"])
    _N = int(round(rbpf.values["N"]))
    _a, _b = pair
    _P, _T, _W, _B = ekf["cov_after"], mix["total"], mix["within"], mix["between"]
    _ab = np.ix_([_a, _b], [_a, _b])
    _rho_ekf, _rho_pf = correlation(_P[_ab])[0, 1], correlation(_T[_ab])[0, 1]
    _rows = [0, _a, _b]
    _gap = relative_gap(_T, _P, _rows)
    _gaps = [relative_gap(particle_mixture(world, _q, _r, _N, seed=_s)[1]["total"], _P, _rows) for _s in range(11, 21)]
    _mean_gap = float(np.mean(_gaps))
    _limit = effective_share(_n, _q, _r, offsets=ekf["innovation"])
    # 10 %: about the sampling gap 1 / sqrt(n_eff) of 100 equally weighted particles.
    if _mean_gap <= 0.10:
        _verdict = "So the weighted spread of the particles carries the covariance of EKF-SLAM."
    else:
        _verdict = (rf"With $n_{{\text{{eff}}}} = {mix['n_eff']:.0f}$ of $N = {_N}$, too few paths carry the weight "
                    "for a reliable copy of EKF-SLAM.")
    mo.md(rf"""
    **Analogy.** Friends redraw one hiker's trail from the same step log and sign readings, each guessing a different drift.
    A friend who guesses an eastward drift puts all later signs too far east, so the sketches disagree together.
    Back at the first sign, the sketches that put it in the right place earn more trust.

    **Do.** Predict first, then drag to check:

    1. Drag $a$ and $b$ to other landmarks. Does the orange ellipse of one particle ever tilt?
    2. Drag $r$ of section 1 down to 0.01. How many particles keep a real weight after the closure?
    3. Keep $r = 0.01$ and drag $N$ from 20 up to 2000. When does the blue ellipse match the gray one?

    **Observe.** After the closure, the weights leave $n_{{\text{{eff}}}} = {mix["n_eff"]:.0f}$ of $N = {_N}$ particles.
    The end poses of the paths spread with the variance $Lq = {_n * _q:.2f}$ per axis.
    The closure weight falls off with the variance $2r = {2 * _r:.2f}$.
    For many particles, $n_{{\text{{eff}}}}/N$ tends to {_limit:.3g} here, and never above $4r(Lq + r)/(Lq + 2r)^2 = {effective_share(_n, _q, _r):.3g}$.

    For landmarks {_a} and {_b}, EKF-SLAM gives $\Sigma_{{ab}} = {_P[_a, _b]:.3f}$.
    The particles give ${_W[_a, _b]:.3f} + {_B[_a, _b]:.3f} = {_T[_a, _b]:.3f}$: within plus between.
    Inside one particle the pair is independent. The cloud has $\rho = {_rho_pf:.2f}$, and EKF-SLAM has $\rho = {_rho_ekf:.2f}$.
    For landmark {_b} alone: within ${_W[_b, _b]:.3f}$ plus between ${_B[_b, _b]:.3f}$ gives ${_T[_b, _b]:.3f}$, against ${_P[_b, _b]:.3f}$ in EKF-SLAM.
    Every particle holds the variance ${_W[_b, _b]:.3f}$ for landmark {_b}: $r$ divided by its number of readings.
    For the robot, the cloud gives $\operatorname{{Cov}}_k(x^{{[k]}}, \mu^{{[k]}}_b) = {_T[0, _b]:.3f}$, against $\Sigma_{{Rb}} = {_P[0, _b]:.3f}$ in EKF-SLAM.

    On the block of $x$, $m_a$ and $m_b$, the largest gap is {100 * _gap:.1f} % of the largest variance.
    Over {len(_gaps)} particle seeds this gap averages {100 * _mean_gap:.1f} %.
    It shrinks like $1/\sqrt{{n_{{\text{{eff}}}}}}$ on average, not at every drag. {_verdict}
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_fast = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_fast])
    return (check_fast,)


@app.cell(hide_code=True)
def _(check_fast, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_fast.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: a first sighting copies the robot row": mo.md(r"""
            Why a copy? The new landmark is the old pose plus a fresh reading, and covariance is linear (T2).
            The filter places a new landmark at $\hat m = \hat x + z$. Its error is $e_m = e_x + v$, and $v$ is independent of the state:

            $$\operatorname{Cov}(e_m, e_s) = \operatorname{Cov}(e_x, e_s), \qquad \operatorname{Var}(e_m) = \operatorname{Var}(e_x) + r.$$

            So the new row of $\Sigma$ copies the robot row, and its diagonal entry adds $r$ (T1).
            Deck `13-slam` p27 gives the general form for a new landmark $m_{\text{new}} = g(x, z)$.
            The Jacobians are $G_R = \partial g / \partial x$ and $G_z = \partial g / \partial z$. For each old block $s \in \lbrace R, m_1, \dots, m_L \rbrace$:

            $$\Sigma_{m_{\text{new}} m_{\text{new}}} = G_R \Sigma_{RR} G_R^\top + G_z\, (r I)\, G_z^\top, \qquad \Sigma_{m_{\text{new}} s} = G_R \Sigma_{R s}.$$

            The old blocks keep their values. Here $G_R = G_z = I$.
            The test `test_first_sighting_copies_the_robot_row` checks this with sampled errors.
            """),
            "Derivation: the loop closure reaches every landmark": mo.md(r"""
            Why can a far landmark move? The gain of each entry is its covariance with the innovation, over $S$ (T3).
            The closure reads $z = m_1 - x + v$, so $H = e_1 - e_R$ and

            $$S = \Sigma_{11} + \Sigma_{RR} - 2\,\Sigma_{R1} + r, \qquad K = \Sigma H^\top / S, \qquad K_j = (\Sigma_{j1} - \Sigma_{jR}) / S.$$

            The update subtracts $K_j^2 S = (\Sigma_{j1} - \Sigma_{jR})^2 / S$ from the variance of landmark $j$.
            So landmark $j$ shrinks only when its error correlates with the innovation, that is, when $\Sigma_{j1} \neq \Sigma_{jR}$.
            With zero cross-covariances, $K_j = 0$ for every landmark $j \ge 2$ (`test_closure_gain_is_zero_without_cross_covariances`).

            On our loop $\Sigma_{i1} = 0$ and $\Sigma_{iR} = (i-1)\,q$ for $i \ge 2$, and $S = Lq + 2r$.
            So landmark $i \ge 2$ ends with the variance $(i-1)q + r - (i-1)^2 q^2/S$.
            The slope of this parabola in $i - 1$ is zero at $i - 1 = S/(2q) = L/2 + r/q$.
            `test_variance_after_closure_is_a_parabola` checks the formula and the widest landmark against the filter.
            Row 1 becomes $\Sigma'_{1i} = r\,(i-1)\,q/S > 0$ and $\Sigma'_{1R} = Lqr/S > 0$; before the closure both were zero.
            `test_closure_fills_row_one_and_fades_the_robot_row` checks this, and that the rest of the robot row falls.

            Why does the robot end more certain than either estimate? Before the closure the robot has the variance $Lq$. Landmark 1 and the reading give a second estimate with the variance $2r$.
            The two estimates have independent errors, so their information adds, as in the Kalman update of `06_kalman_1d.py`:
            $1/\sigma_R'^2 = 1/(Lq) + 1/(2r)$ (`test_robot_after_closure_combines_two_estimates`).
            Source: Thrun, Burgard and Fox (2005), section 3.2.

            Why let $r$ go to zero? Then the closure reading is exact, and only the motion noise is left.
            For $r \to 0$ the closure fixes the sum $W_L$ of all motion noises. Let $W_k$ be the sum of the first $k$ of them.
            Then $\operatorname{Cov}(W_k, W_L) = kq$ and $\operatorname{Var}(W_L) = Lq$.
            Gaussian conditioning (Bishop, *Pattern Recognition and Machine Learning*, 2006, section 2.3.1) gives

            $$\operatorname{Var}(W_k \mid W_L) = kq - \frac{(kq)^2}{Lq} = \frac{q\,k\,(L-k)}{L}.$$

            This is the variance of a Brownian bridge. Landmark $i$ inherits $W_{i-1}$ (`test_closure_follows_the_brownian_bridge_for_tiny_r`).
            The filter also equals the least-squares solution of all readings at once (`test_ekf_slam_equals_batch_least_squares`).
            """),
            "Derivation: why the factorization holds": mo.md(r"""
            Why split the posterior? One small filter per landmark replaces one large covariance.
            FastSLAM assumes known correspondences $c$: it knows which landmark $c_t$ each reading $z_t$ sees.
            The chain rule (T4) gives $p(x_{1:t}, m \mid z, u, c) = p(x_{1:t} \mid z, u, c)\, p(m \mid x_{1:t}, z, u, c)$, with no assumption.
            Given the path, the controls $u$ tell nothing more about the map, so the second factor drops $u$.
            A reading $z_t$ depends only on $x_t$ and the landmark $c_t$ that it sees (T5).
            Bayes rule with independent landmark priors then gives one factor per landmark:

            $$p(m \mid x_{1:t}, z, c) \propto \prod_i \Big[ p(m_i) \prod_{t:\, c_t = i} p(z_t \mid x_t, m_i) \Big].$$

            Without known $c$, the map posterior mixes over all choices of $c$, and the product breaks.
            Sources: Montemerlo, Thrun, Koller and Wegbreit (2002); Thrun, Burgard and Fox (2005), section 13.2.
            `test_given_the_path_the_landmarks_are_independent` takes the joint least-squares posterior. Its map covariance, given the path, is diagonal.
            `test_particle_maps_are_the_conditionals_of_the_joint_posterior` shows that the small EKFs of one particle give exactly this conditional.
            """),
            "Derivation: the particles carry the correlation": mo.md(r"""
            Why can independent landmarks show a correlation? Each particle shifts all its landmarks with its own path.
            Write $\operatorname{Cov}(m_a, m_b) = \mathbb{E}[m_a m_b] - \mathbb{E}[m_a]\,\mathbb{E}[m_b]$.
            Insert $\mathbb{E}[m_a m_b \mid x_{1:t}] = \operatorname{Cov}(m_a, m_b \mid x_{1:t}) + \mathbb{E}[m_a \mid x_{1:t}]\,\mathbb{E}[m_b \mid x_{1:t}]$, and average over the path.
            This is the law of total covariance (Brillinger 1969). It splits each entry into a within term and a between term:

            $$\operatorname{Cov}(m_a, m_b) = \mathbb{E}\big[\operatorname{Cov}(m_a, m_b \mid x_{1:t})\big] + \operatorname{Cov}\big(\mathbb{E}[m_a \mid x_{1:t}],\ \mathbb{E}[m_b \mid x_{1:t}]\big).$$

            For $a \neq b$ the factorization makes the first term zero. FastSLAM estimates both terms with weighted particles.
            The proposal is the motion model. The closure weight is $w^{[k]} \propto \mathcal{N}\big(z;\ \mu^{[k]}_1 - x^{[k]}_L,\ \Sigma^{[k]}_1 + r\big)$, as in sheet 09 (b).
            `test_fastslam_mixture_equals_ekf_slam` compares the whole covariance of many particles with EKF-SLAM.
            """),
            "Derivation: how many particles keep a weight": mo.md(r"""
            Why count particles? Only particles with a real weight shape the estimate, and $n_{\text{eff}}$ counts them.
            Per axis, the end poses $x_L$ of the paths spread with the variance $A = Lq$.
            So the closure innovation $\nu$ spreads with $A$ around its mean $m$, the innovation of EKF-SLAM.
            The weight of one axis is $w = \mathcal{N}(\nu;\ 0,\ B)$, with $B = \Sigma_1 + r = 2r$.
            For many particles, $n_{\text{eff}}/N = \bar w^2 / \overline{w^2}$ tends to $\mathbb{E}[w]^2 / \mathbb{E}[w^2]$.
            Two Gaussian integrals give $\mathbb{E}[w] = \mathcal{N}(m;\ 0,\ A + B)$ and $\mathbb{E}[w^2] = \mathcal{N}(m;\ 0,\ A + B/2) / (2\sqrt{\pi B})$.
            So one axis gives

            $$\frac{\mathbb{E}[w]^2}{\mathbb{E}[w^2]} = \frac{\sqrt{B\,(2A + B)}}{A + B}\, \exp\Big(-\frac{m^2 A}{(A + B)(2A + B)}\Big).$$

            The two axes multiply. With $m = 0$ on both axes this gives the bound $4r(Lq + r)/(Lq + 2r)^2$.
            When $Lq$ is large against $2r$, the bound is about $4r/(Lq)$: few paths keep a real weight.
            `test_effective_share_matches_the_gaussian_integrals` checks the formula with 400,000 particles.
            The weighted cloud has about the sampling error of $n_{\text{eff}}$ equally weighted particles (Kong, Liu and Wong 1994).
            """),
        },
        multiple=True,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.vstack(
        [
            mo.md(r"""
            ## 3. Teach back

            **Teach back.** Your robot closes a loop. In EKF-SLAM, which numbers carry the correction from landmark 1 to landmark 5?
            In FastSLAM, which numbers do the same job? Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(r"""
            EKF-SLAM uses the entries $\Sigma_{51}$ and $\Sigma_{5R}$. They set the gain $K_5 = (\Sigma_{51} - \Sigma_{5R})/S$.
            On our loop $\Sigma_{51} = 0$, so $\Sigma_{5R}$ carries the whole correction.
            FastSLAM uses the particle weights. Paths that agree with the closure gain weight, so their guesses of landmark 5 count more.
            """)}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread the gain in section 1 and the weights in section 2.
            Then reread section 3.2 and stage 2 of the lesson [`fundamentals/landmark_slam/`](../../fundamentals/landmark_slam/README.md).
            Task (b) of [sheet 09](../../mobile_robotics/sheet09_fastslam/README.md) computes the same weights.
            The sources are deck `13-slam` p22-27 and deck `14-slam-landmark_fastslam` p12-20 of the Freiburg course (private copy).
            Thrun, Burgard and Fox (2005) treat both filters in chapters 10 and 13.
            """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.vstack(
        [
            mo.md("## 4. Recall\n\nAnswer each question from memory, then open it. The recall deck repeats these questions on later days."),
            mo.accordion({q: mo.md(a) for q, a in recall_cards()}),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
