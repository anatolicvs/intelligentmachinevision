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
def rot(theta_deg):
    """The rotation matrix R(theta) = [[cos, -sin], [sin, cos]] of an angle in degrees."""
    a = math.radians(theta_deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s], [s, c]])


@app.function
def angle_of(R):
    """The angle in degrees of a 2x2 matrix, read from its first column: atan2(R21, R11)."""
    return math.degrees(math.atan2(R[1, 0], R[0, 0]))


@app.function
def wrap_deg(a):
    """Angles in degrees, wrapped to [-180, 180)."""
    return (np.asarray(a, dtype=float) + 180.0) % 360.0 - 180.0


@app.function
def l_shape(n_long=10, n_short=6, spacing=1.0):
    """The L of sheet 10 (helpers.l_shape), one point per column, shape (2, N).

    A long leg of n_long points on the x axis, then a short leg of n_short points down from its end.
    """
    long_leg = np.stack([np.arange(n_long) * spacing, np.zeros(n_long)])
    end = (n_long - 1) * spacing
    short_leg = np.stack([np.full(n_short, end), -np.arange(1, n_short + 1) * spacing])
    return np.concatenate([long_leg, short_leg], axis=1)


@app.function
def scan_pair(theta_deg, tx, ty, sigma, seed=1):
    """Section 1: scan X = R(theta) P + t + noise and scan P, with known pairs (column i with column i).

    P is the L of sheet 10, moved so that the centre of its box sits on the origin. The noise is sigma
    times one fixed standard normal draw, so a drag of sigma scales the same draw. Returns (X, P).
    """
    L = l_shape()
    P = L - 0.5 * (L.max(axis=1, keepdims=True) + L.min(axis=1, keepdims=True))
    z = np.random.default_rng(seed).normal(size=P.shape)
    return rot(theta_deg) @ P + np.array([[tx], [ty]]) + sigma * z, P


@app.function
def svd_align(X, P, guard=True):
    """The rigid motion x_i ~ R p_i + t with the least squared error for paired columns (deck 18-icp p6-10).

    Works on one pair of sets (2, N) or on stacks (..., 2, N). The same steps as rigid_transform_svd of
    sheet 10: centroids mu_x and mu_p, W = sum_i x_i' p_i'^T = U Sigma V^T, d = det(U V^T),
    R = U diag(1, d) V^T and t = mu_x - R mu_p. guard=False gives R = U V^T, a mirror when d = -1.
    np.linalg.svd returns V^T as its third output. The key "S" holds the singular values sigma1, sigma2.
    """
    X, P = np.asarray(X, dtype=float), np.asarray(P, dtype=float)
    mu_x, mu_p = X.mean(axis=-1), P.mean(axis=-1)
    W = (X - mu_x[..., None]) @ np.swapaxes(P - mu_p[..., None], -1, -2)
    U, S, Vt = np.linalg.svd(W)
    d = np.where(np.linalg.det(U @ Vt) < 0.0, -1.0, 1.0)
    D = np.zeros(W.shape)
    D[..., 0, 0] = 1.0
    D[..., 1, 1] = d if guard else 1.0
    R = U @ D @ Vt
    t = mu_x - np.einsum("...ij,...j->...i", R, mu_p)
    return {"mu_x": mu_x, "mu_p": mu_p, "W": W, "U": U, "S": S, "Vt": Vt, "d": d, "R": R, "t": t}


@app.function
def mean_sq_error(X, P, R, t):
    """The mean squared error (1/N) sum_i |x_i - R p_i - t|^2 of the motion R, t on paired columns."""
    X, P = np.asarray(X, dtype=float), np.asarray(P, dtype=float)
    return float(np.mean(np.sum((X - R @ P - np.asarray(t, dtype=float)[:, None]) ** 2, axis=0)))


@app.function
def spread(P):
    """The spread S = sum_i p_i' p_i'^T of the centred points of P, and its eigenvalues, largest first."""
    Pc = P - P.mean(axis=1, keepdims=True)
    S = Pc @ Pc.T
    return S, np.linalg.eigvalsh(S)[::-1]


@app.function
def best_turns_2d(W):
    """In 2D: the best rotation and the best mirror for W from the trace alone, without an SVD.

    tr(R(phi) W^T) = (W11 + W22) cos phi + (W21 - W12) sin phi peaks at phi = atan2(W21 - W12, W11 + W22).
    A mirror M(phi) = R(phi) diag(1, -1) gives (W11 - W22) cos phi + (W12 + W21) sin phi.
    Returns (rotation angle in degrees, its peak trace, mirror angle in degrees, its peak trace).
    """
    a, b = W[0, 0] + W[1, 1], W[1, 0] - W[0, 1]
    c, e = W[0, 0] - W[1, 1], W[0, 1] + W[1, 0]
    return math.degrees(math.atan2(b, a)), math.hypot(a, b), math.degrees(math.atan2(e, c)), math.hypot(c, e)


@app.function
def least_errors(X, P):
    """The least mean squared errors over all rotations and over all mirrors, each with its best t.

    E = (sum |x'|^2 + sum |p'|^2 - 2 tr(R W^T)) / N. The best trace is sigma1 + d sigma2 for a rotation
    and sigma1 - d sigma2 for a mirror, with d = det(U V^T). Returns (E_rotation, E_mirror).
    """
    fit = svd_align(X, P)
    base = float(np.sum((X - fit["mu_x"][:, None]) ** 2) + np.sum((P - fit["mu_p"][:, None]) ** 2))
    s1, s2 = fit["S"]
    d = float(fit["d"])
    n = X.shape[1]
    return (base - 2.0 * (s1 + d * s2)) / n, (base - 2.0 * (s1 - d * s2)) / n


@app.function
def mirror_gain(S, n):
    """The gap 4 sigma2 / N between the least mean squared errors of the best rotation and the best mirror.

    The best traces are sigma1 + d sigma2 and sigma1 - d sigma2 (least_errors), so the gap is 4 sigma2 / N.
    """
    return 4.0 * float(S[1]) / n


@app.function
def wall_turn_deg():
    """The true turn between the two wall scans of section 2, in degrees."""
    return 30.0


@app.function
def sig(x, digits=3):
    """x with `digits` significant digits as LaTeX. Very small or large values get the form a \\times 10^{k}."""
    x = float(x)
    if x == 0.0:
        return "0"
    mantissa, exponent = f"{x:.{digits - 1}e}".split("e")
    k = int(exponent)
    if -3 <= k <= 3:
        return f"{x:.{max(0, digits - 1 - k)}f}"
    return rf"{mantissa} \times 10^{{{k}}}"


@app.function
def wall_scans(w, sigma, n_draws=200, n_points=12, length=4.0, seed=5):
    """Section 2: n_draws scan pairs of one straight wall, as stacks (X, P) of shape (n_draws, 2, n_points).

    P: points evenly along the wall from -length/2 to length/2, and w z_i across it (a rough wall).
    X = R(wall_turn_deg()) P + sigma eps. One seeded generator draws z and eps, so w and sigma scale
    fixed draws.
    """
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(n_draws, n_points))
    eps = rng.normal(size=(n_draws, 2, n_points))
    along = np.broadcast_to(np.linspace(-0.5 * length, 0.5 * length, n_points), z.shape)
    P = np.stack([along, w * z], axis=1)
    return np.einsum("ij,bjn->bin", rot(wall_turn_deg()), P) + sigma * eps, P


@app.function
def mirror_share(w, sigma, n_draws=200):
    """The share of the wall draws in which R = U V^T (no guard) is a mirror: det(U V^T) = -1."""
    X, P = wall_scans(w, sigma, n_draws)
    return float(np.mean(svd_align(X, P)["d"] < 0.0))


@app.function
def share_curve(w_max, sigma):
    """Plot rows of the mirror share for each roughness w = 0.01, 0.02, ... up to w_max, at the noise sigma."""
    ws = np.round(np.arange(0.01, w_max + 1e-9, 0.01), 2)
    return [{"w": float(w), "share": mirror_share(w, sigma)} for w in ws]


@app.function
def guarded_turn_errors(w, sigma):
    """The turn error in degrees of the guarded R in each wall draw, against the true turn."""
    X, P = wall_scans(w, sigma)
    R = svd_align(X, P)["R"]
    return np.abs(wrap_deg(np.degrees(np.arctan2(R[:, 1, 0], R[:, 0, 0])) - wall_turn_deg()))


@app.function
def wall_model():
    """Section 3: the two walls of the L of sheet 10 as segments (x1, y1, x2, y2), shape (2, 4).

    The walls run from the first point of the L to its corner and on to its last point.
    The origin sits on the centroid of the points of the L.
    """
    n_long = 10
    L = l_shape(n_long=n_long)
    c = L.mean(axis=1)
    first, corner, last = L[:, 0] - c, L[:, n_long - 1] - c, L[:, -1] - c
    return np.array([[*first, *corner], [*corner, *last]])


@app.function
def closest_wall_points(Q, walls):
    """The closest point on the wall segments for each point (column) of Q, shape (2, N) or (..., 2, N).

    Projects each point on each segment, clips it to the segment and keeps the nearer result.
    Returns (closest points, same shape as Q; squared distances, shape (..., N)).
    """
    Q = np.asarray(Q, dtype=float)
    best, best_d2 = None, None
    for x1, y1, x2, y2 in np.asarray(walls, dtype=float):
        a, ab = np.array([x1, y1]), np.array([x2 - x1, y2 - y1])
        u = np.clip(np.einsum("...in,i->...n", Q - a[:, None], ab) / float(ab @ ab), 0.0, 1.0)
        c = a[:, None] + ab[:, None] * u[..., None, :]
        d2 = np.sum((Q - c) ** 2, axis=-2)
        if best is None:
            best, best_d2 = c, d2
        else:
            nearer = d2 < best_d2
            best = np.where(nearer[..., None, :], c, best)
            best_d2 = np.where(nearer, d2, best_d2)
    return best, best_d2


@app.function
def start_scan(alpha_deg, d, sigma=0.05, seed=3):
    """Section 3: the points of the L with noise sigma, centroid on the origin, turned by alpha, shifted by (d, 0).

    The true correction is R(-alpha) with t = -R(-alpha) (d, 0).
    """
    L = l_shape()
    P = L - L.mean(axis=1, keepdims=True) + sigma * np.random.default_rng(seed).normal(size=L.shape)
    return rot(alpha_deg) @ P + np.array([[d], [0.0]])


@app.function
def icp_walls(P0, walls, n_iter):
    """ICP of the scan P0, shape (2, N) or a stack (B, 2, N), against wall segments (deck 18-icp p12-13).

    Each iteration pairs each scan point with its closest wall point, solves R, t with svd_align
    (with the guard) and moves the scan. Returns the accumulated R and t, the RMSE to the walls before
    each step and after the last one (last axis n_iter + 1), the turn of each step in degrees (last axis
    n_iter), the scans after each step and the last pairs.
    """
    Q = np.asarray(P0, dtype=float)
    R_acc = np.broadcast_to(np.eye(2), Q.shape[:-2] + (2, 2)).copy()
    t_acc = np.zeros(Q.shape[:-2] + (2,))
    scans, rmse, turns = [Q], [], [np.zeros(Q.shape[:-2] + (0,))]
    for k in range(n_iter + 1):
        pairs, d2 = closest_wall_points(Q, walls)
        rmse.append(np.sqrt(np.mean(d2, axis=-1)))
        if k == n_iter:
            break
        fit = svd_align(pairs, Q)
        Q = fit["R"] @ Q + fit["t"][..., None]
        R_acc = fit["R"] @ R_acc
        t_acc = np.einsum("...ij,...j->...i", fit["R"], t_acc) + fit["t"]
        turns.append(np.degrees(np.arctan2(fit["R"][..., 1, 0], fit["R"][..., 0, 0]))[..., None])
        scans.append(Q)
    return {"R": R_acc, "t": t_acc, "rmse": np.stack(rmse, axis=-1), "turns": np.concatenate(turns, axis=-1),
            "scans": scans, "pairs": pairs}


@app.function
def icp_errors(alpha_deg, d, R, t):
    """Angle error (degrees) and shift error (m) of ICP results against the true correction of the start.

    The start turned the scan by alpha and shifted it by (d, 0), so the truth is R(-alpha) and
    t = -R(-alpha) (d, 0). Works on one result or on stacks along the first axis.
    """
    alpha = np.asarray(alpha_deg, dtype=float)
    angle = np.degrees(np.arctan2(R[..., 1, 0], R[..., 0, 0]))
    back = np.radians(-alpha)
    t_true = -np.stack([np.cos(back) * d, np.sin(back) * d], axis=-1)
    return np.abs(wrap_deg(angle + alpha)), np.linalg.norm(t - t_true, axis=-1)


@app.function
def basin_iterations():
    """The fixed number of ICP iterations of the basin sweep and of the reference run in section 3.

    It does not depend on the slider n. test_basin_budget_lets_every_start_settle checks for five
    shifts d that every start of the sweep has stopped moving after this many iterations.
    """
    return 80


@app.function
def basin(d, n_iter=None, step_deg=5.0):
    """Section 3: ICP from the 72 distinct start angles -175, -170, ..., 180 degrees, all with the shift d.

    All starts run as one stack for n_iter iterations (default basin_iterations()).
    Returns the start angles, the final angle errors and the final shift errors.
    """
    alphas = np.arange(-180.0 + step_deg, 180.0 + 0.5 * step_deg, step_deg)
    n_iter = basin_iterations() if n_iter is None else n_iter
    run = icp_walls(np.stack([start_scan(a, d) for a in alphas]), wall_model(), n_iter)
    angle_error, shift_error = icp_errors(alphas, d, run["R"], run["t"])
    return alphas, angle_error, shift_error


@app.function
def converged_limit_deg():
    """A start converges if ICP ends with an angle error below this limit, in degrees."""
    return 1.0


@app.function
def basin_summary(alphas, angle_error, limit_deg=None):
    """The starts whose final angle error lies below limit_deg (default converged_limit_deg()): their count,
    and the run of such starts around 0 degrees as (lowest, highest) angle, or None if the start at 0 fails."""
    ok = angle_error < (converged_limit_deg() if limit_deg is None else limit_deg)
    i0 = int(np.argmin(np.abs(alphas)))
    if not ok[i0]:
        return int(ok.sum()), None
    lo = hi = i0
    while lo > 0 and ok[lo - 1]:
        lo -= 1
    while hi < len(alphas) - 1 and ok[hi + 1]:
        hi += 1
    return int(ok.sum()), (float(alphas[lo]), float(alphas[hi]))


@app.function
def basin_view(alphas, angle_error, half_width_deg):
    """The part of the sweep that the lower plot of section 3 shows: the starts with |alpha| <= half_width_deg.

    Returns (number of shown starts, number of them below converged_limit_deg(), the run of converged
    starts around 0 degrees within the shown ones, and True if a shown start on each side of the run
    misses the limit, so that both edges of the basin are in view).
    """
    shown = np.abs(alphas) <= half_width_deg + 1e-9
    a = alphas[shown]
    count, run = basin_summary(a, angle_error[shown])
    edges = run is not None and run[0] > a.min() and run[1] < a.max()
    return int(shown.sum()), count, run, bool(edges)


@app.function
def rmse_steps(rmse):
    """For one RMSE sequence of ICP: the largest rise from one iteration to the next, max(0, largest
    difference), which derivation 4 says is 0, and the drops of the first and of the last iteration."""
    steps = np.diff(np.asarray(rmse, dtype=float))
    return max(0.0, float(np.max(steps))), float(-steps[0]), float(-steps[-1])


@app.function
def settle_tol_m():
    """The RMSE of a run has settled when it lies within this distance, in metres, of the converged RMSE."""
    return 1e-3


@app.function
def settle_iteration(rmse, tol=None):
    """The first iteration k at which an RMSE sequence comes within tol (default settle_tol_m()) of its last value.

    Give it a run of basin_iterations() iterations: then its last value is the converged RMSE.
    """
    rmse = np.asarray(rmse, dtype=float)
    tol = settle_tol_m() if tol is None else tol
    return int(np.argmax(rmse <= rmse[-1] + tol))


@app.function
def icp_status(angle_error, n, settle, ref_angle_error):
    """The status of a section 3 run of n ICP iterations: "failed", "above", "settling" or "converged".

    "failed": the reference run of basin_iterations() iterations ends at or above converged_limit_deg().
    "above": the angle error after n iterations is not below the limit, but the reference run ends below it.
    "settling": the angle error lies below the limit, but n < settle, so the RMSE still falls by more than
    settle_tol_m(). "converged": the angle error lies below the limit and n >= settle, the settle iteration
    of the reference RMSE. The RMSE never rises, so it then lies within settle_tol_m() of the converged RMSE.
    """
    limit = converged_limit_deg()
    if ref_angle_error >= limit:
        return "failed"
    if angle_error >= limit:
        return "above"
    return "converged" if n >= settle else "settling"


@app.function
def iteration_ticks(n_max):
    """Integer ticks 0, s, 2s, ... up to n_max for an iteration axis. The step s is 1, 2, 5, 10, 20 or 50,
    the smallest that gives at most 10 intervals."""
    step = next((s for s in (1, 2, 5, 10, 20, 50) if n_max <= 10 * s), 100)
    return list(range(0, int(n_max) + 1, step))


@app.function
def teach_back_pairs():
    """The four pairs of the teach-back question, as (X, P): x_i = R(90 deg) p_i + (3, 0).

    mu_p = (1, 0) is not the origin, so the wrong shift mu_x - mu_p = (2, 1) differs from t = (3, 0).
    """
    P = np.array([[2.0, 0.0, 1.0, 1.0], [0.0, 0.0, 2.0, -2.0]])
    X = np.array([[3.0, 3.0, 1.0, 5.0], [2.0, 0.0, 1.0, 1.0]])
    return X, P


@app.function
def num(x, digits=2):
    """x with `digits` decimals, without a minus sign on a zero."""
    return f"{round(float(x), digits) + 0.0:.{digits}f}"


@app.function
def rows_of(points, **tags):
    """Rows {x, y, **tags} for Observable Plot from points as columns, shape (2, N)."""
    return [{"x": float(x), "y": float(y), **tags} for x, y in np.asarray(points, dtype=float).T]


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("Why do you subtract the centroids before you build W?",
         "For each R, the best t is $\\mu_{x}$ - R $\\mu_{p}$. With that t, each residual is $x_{i}$' - R $p_{i}$'. Only R remains."),
        ("What is W, and how does its SVD give the rotation?",
         "W = $\\sum_{i}$ $x_{i}$' $p_{i}$'${}^{\\top}$, the cross-covariance of the pairs. With W = U Sigma $V^{\\top}$, the best rotation is U $V^{\\top}$ if det(U $V^{\\top}$) = +1."),
        ("Why is t not equal to $\\mu_{x}$ - $\\mu_{p}$?",
         "R turns the whole plane about the origin, $\\mu_{p}$ too. So t starts from the turned centroid: t = $\\mu_{x}$ - R $\\mu_{p}$."),
        ("When does U $V^{\\top}$ mirror, and what does the guard do?",
         "When det W < 0, for example for points near one line with noise. The guard diag(1, det(U $V^{\\top}$)) then flips the second singular direction."),
        ("In 2D, how do you get the best rotation angle from W without an SVD?",
         "phi = atan2(W21 - W12, W11 + W22). It maximizes tr(R(phi) $W^{\\top}$) = (W11 + W22) cos phi + (W21 - W12) sin phi."),
        ("Why does the ICP error never rise, and why can ICP still fail?",
         "The SVD step and the new pairing each can only lower the error (Besl and McKay 1992). From a far start, ICP stops in a local minimum."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Rotation: orthogonal, determinant +1",
         r"An orthogonal $2 \times 2$ matrix keeps every length. With determinant $+1$ it is a rotation, "
         r"with determinant $-1$ a mirror."),
        ("T2", "The mean minimizes squared distances",
         "Of all points c, the mean of a point set has the least sum of squared distances to the points."),
        ("T3", "Every matrix has an SVD",
         r"Every real matrix factors as $W = U\,\Sigma\,V^\top$: $U$ and $V$ orthogonal, "
         r"$\Sigma$ diagonal with entries $\sigma_1 \ge \sigma_2 \ge 0$."),
        ("T4", "A minimum beats every candidate",
         "The least value of a function over a set is never above its value at any member of the set."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("C", "Centring removes the shift", ["T2"]),
        ("W", "Best turn maximizes the trace", ["T1", "C"]),
        ("S", "SVD of W gives the turn", ["W", "T3"]),
        ("G", "Guard keeps a rotation", ["S", "T1"]),
        ("I", "ICP error falls to local minimum", ["G", "T4"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "A 2x2 matrix has the SVD W = U Σ Vᵀ. What kind of matrices are U and V?",
         "Orthogonal: turns, perhaps with a mirror",
         ["Diagonal: stretches along the axes", "Triangular: from Gaussian elimination"],
         r"$U$ and $V$ are orthogonal, and $\Sigma$ holds the stretches. So the SVD reads: turn, stretch, turn. "
         r"The diagonal stretch matrix is $\Sigma$, not $U$ or $V$. Triangular factors come from LU elimination. "
         "If this was new, read [Matrices as maps](../foundations/01_linear_maps.py), section 3."),
        ("footing", "A rotation turns the point p = (3, 4). How long is the turned point?",
         "5", ["7", "25", "It depends on the angle"],
         r"A rotation keeps every length, and $\lVert p \rVert = \sqrt{9 + 16} = 5$. "
         "The answer 7 adds the coordinates; 25 forgets the square root. "
         "If this was new, read [Rotations and transforms](../foundations/02_rotations_transforms.py), section 1."),
        ("footing", "Which number c makes (1 - c)² + (2 - c)² + (6 - c)² smallest?",
         "3, the mean", ["2, the median", "3.5, the midrange"],
         r"Set the slope to zero: $-2\,(1 - c) - 2\,(2 - c) - 2\,(6 - c) = 0$ gives $3c = 9$, so $c = 3$. "
         "The median 2 is the trap: it makes the sum of absolute distances smallest, not the sum of squares. "
         "If this was new, read [Least squares](../foundations/07_least_squares.py), section 1."),
        (1, "You drag the true shift $t_{x}$. What happens to the entries of W?",
         "They stay the same", ["They grow with the shift", "They flip sign for a negative shift"],
         r"$W$ uses only centred points. A shift moves each $x_i$ and the centroid $\mu_x$ by the same amount, "
         r"so each $x_i'$ stays. The mean (T2) removed the shift before $W$ appears."),
        (1, "The best turn is 90 degrees. The centroid of P is (0, 2), the centroid of X is (1, 1). "
            "What is the best shift t?",
         "(3, 1)", ["(1, -1)", "(-1, 1)"],
         r"$R(90^\circ)$ turns $\mu_p = (0, 2)$ to $(-2, 0)$. So $\hat t = \mu_x - \hat R\,\mu_p = (1, 1) - (-2, 0) = (3, 1)$. "
         r"The answer $(1, -1)$ is $\mu_x - \mu_p$: it forgets that $\hat R$ turns $\mu_p$ too. "
         r"The answer $(-1, 1)$ turns $\mu_p$ the wrong way."),
        (2, "At the noise 0.1, the wall gets rougher: w goes from 0.02 to 0.5. What happens to the share of mirrors?",
         "It falls", ["It rises", "It stays the same"],
         r"A rougher wall spreads the points across the main line, so $\sigma_2$ grows. "
         r"A mirror wins only when the noise beats that spread (section 2). "
         r"At $\sigma_\varepsilon = 0.1$ the share falls from 25 % to 0 %."),
        (2, "In one wall draw, det W is negative. Which motion fits the centred pairs with the smaller error?",
         "The best mirror", ["The best rotation", "Both fit equally well"],
         r"The two peaks of the trace are $\sigma_1 \pm \sigma_2$, and the mirror wins exactly when $\det W < 0$ "
         r"(derivation 3). The guard still returns the best rotation: no robot can mirror its scan (T1). "
         "Do not mix up the motion that the guard returns with the motion that fits best."),
        (3, "ICP runs one more iteration. What can the RMSE to the walls do?",
         "Fall or stay the same", ["Rise a little, then fall", "Rise or fall, by chance"],
         "Each iteration takes two minima: the best motion for the pairs, then the closest wall point for each "
         "scan point. Doing nothing is a candidate of each, so the error cannot rise (T4, derivation 4). "
         "An overshoot as in gradient descent cannot happen: each step is an exact minimum."),
        (3, "ICP starts 180 degrees off, with d = 1 m, and runs 80 iterations. Where does the scan end?",
         "A wrong pose, about 120 degrees off",
         ["The true pose, below 1 degree off", "The start pose, still 180 degrees off"],
         "The scan moves, and its error falls, but it stops in a local minimum about 120 degrees off. "
         "The error never rises (T4), but that does not promise the global minimum. Drag the start angle to 180 to see it."),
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
def test_svd_rotation_beats_every_angle_of_a_fine_scan():
    # Brute force without an SVD: the centred error of 36,000 rotations (0.01 degree apart), then a
    # scan in steps of 0.0001 degree around the best one. Seeded data: the test is deterministic.
    sets = [(*scan_pair(40.0, 1.0, 1.0, 0.3), None), (*scan_pair(-150.0, -2.0, 0.5, 0.5), None)]
    X, P = wall_scans(0.02, 0.2)
    turn_errors = guarded_turn_errors(0.02, 0.2)
    mirrored = [k for k in range(len(X)) if svd_align(X[k], P[k])["d"] < 0.0]
    assert len(mirrored) >= 3                       # cases in which the guard acts
    sets += [(X[k], P[k], k) for k in mirrored[:3]]
    rng = np.random.default_rng(12)
    sets.append((rng.normal(size=(2, 9)), rng.normal(size=(2, 9)), None))
    for x, p, k in sets:
        xc, pc = x - x.mean(axis=1, keepdims=True), p - p.mean(axis=1, keepdims=True)

        def error(phi_deg):
            a = np.radians(phi_deg)[:, None]
            rx = xc[0] - (np.cos(a) * pc[0] - np.sin(a) * pc[1])
            ry = xc[1] - (np.sin(a) * pc[0] + np.cos(a) * pc[1])
            return np.sum(rx ** 2 + ry ** 2, axis=1)

        coarse = np.arange(-180.0, 180.0, 0.01)
        best = coarse[np.argmin(error(coarse))]
        fine = best + np.arange(-0.02, 0.02, 0.0001)
        best = fine[np.argmin(error(fine))]
        fit = svd_align(x, p)
        assert abs(float(wrap_deg(angle_of(fit["R"]) - best))) < 3e-4
        assert abs(np.linalg.det(fit["R"]) - 1.0) < 1e-12
        if k is not None:                           # the turn error of the guarded R in this wall draw
            assert abs(turn_errors[k] - abs(float(wrap_deg(best - wall_turn_deg())))) < 3e-4


@app.function
def test_translation_is_a_stationary_point_by_finite_differences():
    # Central differences of the full error E(theta, tx, ty) at the SVD answer: the slope is zero in
    # each direction, and each small step raises E. Seeded data: the test is deterministic.
    X, P = scan_pair(-75.0, 1.5, -0.7, 0.4)
    fit = svd_align(X, P)
    theta, t = angle_of(fit["R"]), fit["t"]

    def error(v):
        return mean_sq_error(X, P, rot(v[0]), v[1:])

    v0 = np.array([theta, t[0], t[1]])
    e0 = error(v0)
    for k in range(3):
        h = np.zeros(3)
        h[k] = 1e-4
        plus, minus = error(v0 + h), error(v0 - h)
        assert abs(plus - minus) / 2e-4 < 1e-6
        assert plus > e0 and minus > e0


@app.function
def test_noise_free_pairs_return_the_true_motion():
    # Textbook value: without noise x_i = R p_i + t holds exactly, so the fit returns R and t.
    # Then W = R S, and the singular values equal the eigenvalues of the spread S of P.
    rng = np.random.default_rng(13)
    for theta, tx, ty in zip(rng.uniform(-180.0, 180.0, 25), rng.uniform(-2.0, 2.0, 25), rng.uniform(-2.0, 2.0, 25)):
        X, P = scan_pair(theta, tx, ty, 0.0)
        fit = svd_align(X, P)
        assert np.allclose(fit["R"], rot(theta), atol=1e-12)
        assert np.allclose(fit["t"], [tx, ty], atol=1e-12)
        assert np.allclose(fit["S"], spread(P)[1], rtol=1e-12)


@app.function
def test_two_dimensional_closed_form_and_the_sign_rule():
    # The trace formula needs no SVD. It must give the angle of the guarded SVD rotation, the peak
    # traces sigma1 + d sigma2 (rotation) and sigma1 - d sigma2 (mirror), and d = sign(det W).
    X, P = wall_scans(0.03, 0.15)
    cases = [(X[k], P[k]) for k in range(40)] + [scan_pair(120.0, 0.0, 1.0, 0.2)]
    signs = set()
    for x, p in cases:
        fit = svd_align(x, p)
        phi_rot, tr_rot, _, tr_mir = best_turns_2d(fit["W"])
        d, (s1, s2) = float(fit["d"]), fit["S"]
        signs.add(d)
        assert d == math.copysign(1.0, fit["W"][0, 0] * fit["W"][1, 1] - fit["W"][0, 1] * fit["W"][1, 0])
        assert abs(float(wrap_deg(phi_rot - angle_of(fit["R"])))) < 1e-9
        assert abs(tr_rot - (s1 + d * s2)) < 1e-9 * s1 and abs(tr_mir - (s1 - d * s2)) < 1e-9 * s1
    assert signs == {-1.0, 1.0}                     # both cases occur


@app.function
def test_least_errors_match_a_scan_over_rotations_and_mirrors():
    # Brute force: the centred mean squared error of 36,000 rotations R(phi) and of 36,000 mirrors
    # R(phi) diag(1, -1). The 0.01 degree grid misses the minimum by less than 1e-7.
    X, P = wall_scans(0.02, 0.2)
    a = np.radians(np.arange(-180.0, 180.0, 0.01))[:, None]
    c, s = np.cos(a), np.sin(a)
    for k in range(12):
        x, p = X[k], P[k]
        xc, pc = x - x.mean(axis=1, keepdims=True), p - p.mean(axis=1, keepdims=True)
        rot_err = np.mean((xc[0] - c * pc[0] + s * pc[1]) ** 2 + (xc[1] - s * pc[0] - c * pc[1]) ** 2, axis=1)
        mir_err = np.mean((xc[0] - c * pc[0] - s * pc[1]) ** 2 + (xc[1] - s * pc[0] + c * pc[1]) ** 2, axis=1)
        e_rot, e_mir = least_errors(x, p)
        assert abs(rot_err.min() - e_rot) < 1e-7 and abs(mir_err.min() - e_mir) < 1e-7
        gap = mirror_gain(svd_align(x, p)["S"], x.shape[1])
        assert abs(abs(rot_err.min() - mir_err.min()) - gap) < 2e-7


@app.function
def test_mirror_share_counts_negative_determinants():
    # Independent count: det W < 0, a 2x2 determinant without an SVD, marks a mirror (derivation 3).
    # For a very thin wall about half of the draws mirror. 2000 draws give a standard error of 0.011,
    # so the band 0.5 +- 0.06 fails a correct helper with a probability below 1e-6 for a random seed.
    for w, sigma in [(0.02, 0.1), (0.05, 0.2), (0.3, 0.05)]:
        X, P = wall_scans(w, sigma)
        xc, pc = X - X.mean(axis=2, keepdims=True), P - P.mean(axis=2, keepdims=True)
        W = xc @ np.swapaxes(pc, 1, 2)
        det = W[:, 0, 0] * W[:, 1, 1] - W[:, 0, 1] * W[:, 1, 0]
        assert mirror_share(w, sigma) == float(np.mean(det < 0.0))
    assert abs(mirror_share(0.0005, 0.2, n_draws=2000) - 0.5) < 0.06
    assert mirror_share(1.0, 0.02, n_draws=2000) == 0.0


@app.function
def test_closest_wall_point_matches_a_dense_sampling():
    # Brute force: points every millimetre along both walls. The exact distance can undercut the
    # sampled one by at most half a millimetre. Seeded points: the test is deterministic.
    walls = wall_model()
    samples = np.concatenate(
        [np.array([[x1], [y1]]) + np.array([[x2 - x1], [y2 - y1]]) * np.linspace(0.0, 1.0, int(math.hypot(x2 - x1, y2 - y1) * 1000) + 1)
         for x1, y1, x2, y2 in walls], axis=1)
    Q = np.random.default_rng(14).uniform(-9.0, 9.0, size=(2, 300))
    closest, d2 = closest_wall_points(Q, walls)
    sampled = np.sqrt(np.min(np.sum((Q[:, :, None] - samples[:, None, :]) ** 2, axis=0), axis=1))
    exact = np.sqrt(d2)
    assert np.all(exact <= sampled + 1e-12) and np.all(sampled - exact <= 5e-4 + 1e-12)
    assert np.allclose(np.sqrt(np.sum((Q - closest) ** 2, axis=0)), exact, atol=1e-12)
    L = l_shape()
    assert np.max(closest_wall_points(L - L.mean(axis=1, keepdims=True), walls)[1]) < 1e-24   # the L lies on the walls


@app.function
def test_icp_error_never_rises():
    # Besl and McKay (1992): the SVD step and the new pairing each can only lower the mean squared
    # distance, so the RMSE sequence never rises. A small start error converges. Seeded starts.
    for alpha, d in [(30.0, 1.0), (-60.0, 0.0), (120.0, 2.0), (175.0, -1.5)]:
        rmse = icp_walls(start_scan(alpha, d), wall_model(), 30)["rmse"]
        assert np.all(np.diff(rmse) <= 1e-12)
        rise, first, last = rmse_steps(rmse)
        assert rise <= 1e-12 and first == rmse[0] - rmse[1] and last == rmse[-2] - rmse[-1]
        settled = settle_iteration(rmse)
        assert rmse[settled] <= rmse[-1] + 1e-3
        assert settled == 0 or rmse[settled - 1] > rmse[-1] + 1e-3
    run = icp_walls(start_scan(10.0, 0.5), wall_model(), 30)
    angle_error, shift_error = icp_errors(10.0, 0.5, run["R"], run["t"])
    assert angle_error < 1.0 and shift_error < 0.1


@app.function
def test_icp_errors_vanish_for_the_exact_correction():
    # The exact correction of a start is R(-alpha) with t = -R(-alpha) (d, 0): it moves the start scan
    # back onto the scan with alpha = 0 and d = 0. icp_errors must give (0, 0) for it. An extra turn
    # beta and an extra shift v on top of it must come back as |beta| and |v|.
    for alpha, d in [(30.0, 1.0), (-135.0, -2.0), (180.0, 0.5), (5.0, 0.0)]:
        R, t = rot(-alpha), -rot(-alpha) @ np.array([d, 0.0])
        assert np.allclose(R @ start_scan(alpha, d) + t[:, None], start_scan(0.0, 0.0), atol=1e-12)
        angle_error, shift_error = icp_errors(alpha, d, R, t)
        assert angle_error < 1e-9 and shift_error < 1e-12
        for beta, v in [(7.0, (0.3, -0.4)), (-170.0, (0.0, 2.0))]:
            angle_error, shift_error = icp_errors(alpha, d, rot(beta) @ R, t + np.array(v))
            assert abs(angle_error - abs(beta)) < 1e-9 and abs(shift_error - math.hypot(*v)) < 1e-12


@app.function
def test_basin_matches_an_independent_icp():
    # An independent ICP: its own projection on the two walls and the 2D closed form of derivation 3.
    # It uses no svd_align, closest_wall_points or icp_walls. Its angle errors must match the sweep.
    walls = wall_model()
    for d in (1.0, -2.0):
        alphas, angle_error, _ = basin(d)
        for i in range(0, len(alphas), 7):
            q, total = start_scan(alphas[i], d), 0.0
            for _ in range(basin_iterations()):
                near, near_d2 = None, None
                for x1, y1, x2, y2 in walls:
                    ex, ey = x2 - x1, y2 - y1
                    u = np.clip(((q[0] - x1) * ex + (q[1] - y1) * ey) / (ex * ex + ey * ey), 0.0, 1.0)
                    c = np.stack([x1 + u * ex, y1 + u * ey])
                    c_d2 = np.sum((q - c) ** 2, axis=0)
                    if near is None:
                        near, near_d2 = c, c_d2
                    else:
                        near, near_d2 = np.where(c_d2 < near_d2, c, near), np.minimum(c_d2, near_d2)
                qc, nc = q - q.mean(axis=1, keepdims=True), near - near.mean(axis=1, keepdims=True)
                phi = math.atan2(float(np.sum(nc[1] * qc[0] - nc[0] * qc[1])), float(np.sum(nc[0] * qc[0] + nc[1] * qc[1])))
                turned = np.stack([math.cos(phi) * q[0] - math.sin(phi) * q[1], math.sin(phi) * q[0] + math.cos(phi) * q[1]])
                q = turned + (near.mean(axis=1) - turned.mean(axis=1))[:, None]
                total += math.degrees(phi)
            assert abs(abs((total + alphas[i] + 180.0) % 360.0 - 180.0) - angle_error[i]) < 1e-6


@app.function
def test_basin_budget_lets_every_start_settle():
    # Reference: a run twice as long. After basin_iterations() the sweep already gives the same converged
    # starts, the same run around 0 degrees and the angle errors within 0.01 degree. The last iteration
    # turns each start by less than 0.001 degree, so a failed start sits still. Deterministic.
    walls = wall_model()
    limit, budget = converged_limit_deg(), basin_iterations()
    for d in (-2.0, -1.0, 0.0, 1.0, 2.0):
        alphas, angle_error, _ = basin(d)
        long_run = icp_walls(np.stack([start_scan(a, d) for a in alphas]), walls, 2 * budget)
        long_error, _ = icp_errors(alphas, d, long_run["R"], long_run["t"])
        assert np.array_equal(angle_error < limit, long_error < limit)
        assert basin_summary(alphas, angle_error) == basin_summary(alphas, long_error)
        assert np.max(np.abs(angle_error - long_error)) < 1e-2
        assert np.max(np.abs(long_run["turns"][:, budget - 1])) < 1e-3     # the turn of iteration `budget`
    assert len(alphas) == 72 and alphas.min() == -175.0 and alphas.max() == 180.0   # -180 is the start 180


@app.function
def test_basin_summary_and_view_of_a_known_sweep():
    # Textbook values: a sweep that converges from -40 to 25 degrees, and once more at 90 degrees.
    alphas = np.arange(-175.0, 180.1, 5.0)
    errors = np.where((alphas >= -40.0) & (alphas <= 25.0), 0.5, 120.0)
    errors[alphas == 90.0] = 0.2
    assert basin_summary(alphas, errors) == (15, (-40.0, 25.0))
    assert basin_view(alphas, errors, 30.0) == (13, 12, (-30.0, 25.0), False)
    assert basin_view(alphas, errors, 180.0) == (72, 15, (-40.0, 25.0), True)
    assert basin_view(alphas, errors, 0.0) == (1, 1, (0.0, 0.0), False)
    assert basin_summary(alphas, np.full(len(alphas), 5.0)) == (0, None)


@app.function
def test_converged_status_needs_a_settled_rmse():
    # A second route to the status of section 3: run ICP again for each n = 1, ..., 40 and take the gap between
    # the last RMSE of that run and the RMSE after basin_iterations(). "converged" must mean: angle error below
    # the limit, and a gap of at most settle_tol_m(). For each start that converges, the status must turn to
    # "converged" at the settle iteration of the Observe and stay there. Starts at d = 1 hold the path of Do 1.
    # Deterministic.
    walls, limit, tol = wall_model(), converged_limit_deg(), settle_tol_m()
    alphas = np.arange(-175.0, 180.1, 5.0)
    for d in (-2.0, 1.0, 2.0):
        starts = np.stack([start_scan(a, d) for a in alphas])
        ref = icp_walls(starts, walls, basin_iterations())
        ref_err = icp_errors(alphas, d, ref["R"], ref["t"])[0]
        settle = [settle_iteration(r) for r in ref["rmse"]]
        status = []
        for n in range(1, 41):
            run = icp_walls(starts, walls, n)
            err = icp_errors(alphas, d, run["R"], run["t"])[0]
            gap = run["rmse"][:, -1] - ref["rmse"][:, -1]
            row = [icp_status(err[i], n, settle[i], ref_err[i]) for i in range(len(alphas))]
            for i, s in enumerate(row):
                assert (s == "converged") == (ref_err[i] < limit and err[i] < limit and gap[i] <= tol)
                assert (s == "settling") == (ref_err[i] < limit and err[i] < limit and gap[i] > tol)
                assert (s == "failed") == (ref_err[i] >= limit)
                assert s != "failed" or err[i] >= limit      # no failing start passes below the limit
            status.append(row)
        for i in range(len(alphas)):
            if ref_err[i] < limit:
                assert settle[i] <= 40                       # the slider n reaches the settle iteration
                first = next(n for n in range(1, 41) if status[n - 1][i] == "converged")
                assert first == settle[i]
                assert all(status[n - 1][i] == "converged" for n in range(first, 41))


@app.function
def test_teach_back_numbers():
    # Hand computation: mu_p = (1, 0), mu_x = (3, 1), W = [[0, -8], [2, 0]], R = R(90 deg), t = (3, 0).
    # The wrong shift mu_x - mu_p = (2, 1) differs from t, because R also turns mu_p.
    X, P = teach_back_pairs()
    fit = svd_align(X, P)
    assert np.allclose(fit["mu_p"], [1.0, 0.0]) and np.allclose(fit["mu_x"], [3.0, 1.0])
    assert np.allclose(fit["W"], [[0.0, -8.0], [2.0, 0.0]], atol=1e-12)
    assert np.allclose(fit["S"], [8.0, 2.0]) and float(fit["d"]) == 1.0
    assert abs(angle_of(fit["R"]) - 90.0) < 1e-12 and abs(best_turns_2d(fit["W"])[0] - 90.0) < 1e-12
    assert np.allclose(fit["t"], [3.0, 0.0], atol=1e-12)
    assert np.allclose(fit["mu_x"] - fit["mu_p"], [2.0, 1.0])
    assert np.allclose(rot(90.0) @ P + np.array([[3.0], [0.0]]), X, atol=1e-12)


@app.function
def test_quiz_answers():
    # Footing: U and V of an SVD are orthogonal; a rotation keeps the length 5 of (3, 4); the mean 3 makes the
    # sum of squares smallest and the median 2 the sum of absolute distances (a grid of step 1e-4, deterministic).
    fit = svd_align(*scan_pair(40.0, 1.0, 1.0, 0.3))
    assert np.allclose(fit["U"] @ fit["U"].T, np.eye(2)) and np.allclose(fit["Vt"] @ fit["Vt"].T, np.eye(2))
    for theta in (-150.0, 30.0, 90.0, 171.0):
        assert abs(float(np.linalg.norm(rot(theta) @ np.array([3.0, 4.0]))) - 5.0) < 1e-12
    c, v = np.linspace(0.0, 7.0, 70_001), np.array([1.0, 2.0, 6.0])
    assert abs(c[np.argmin(np.sum((v[:, None] - c) ** 2, axis=0))] - 3.0) < 1e-9
    assert abs(c[np.argmin(np.sum(np.abs(v[:, None] - c), axis=0))] - 2.0) < 1e-9
    # Section 1: a shift leaves W unchanged; the best shift for R(90 deg), mu_p = (0, 2), mu_x = (1, 1) is (3, 1),
    # mu_x - mu_p is (1, -1), and the wrong turn R(-90 deg) gives (-1, 1).
    W0 = svd_align(*scan_pair(90.0, 0.0, 0.0, 0.05))["W"]
    assert np.allclose(svd_align(*scan_pair(90.0, 2.0, -1.5, 0.05))["W"], W0, atol=1e-12)
    mu_p, mu_x = np.array([0.0, 2.0]), np.array([1.0, 1.0])
    assert np.allclose(mu_x - rot(90.0) @ mu_p, [3.0, 1.0]) and np.allclose(mu_x - mu_p, [1.0, -1.0])
    assert np.allclose(mu_x - rot(-90.0) @ mu_p, [-1.0, 1.0])
    # Section 2: at sigma 0.1 the mirror share falls from 25 % (w = 0.02) to 0 % (w = 0.5). The mirror fits
    # better exactly in the draws with det W < 0. Deterministic draws.
    assert mirror_share(0.02, 0.1) == 0.25 and mirror_share(0.5, 0.1) == 0.0
    X, P = wall_scans(0.02, 0.2)
    for k in range(20):
        e_rot, e_mir = least_errors(X[k], P[k])
        assert (e_mir < e_rot) == (float(np.linalg.det(svd_align(X[k], P[k])["W"])) < 0.0)
    # Section 3: the RMSE never rises; the start 180 degrees off with d = 1 m ends about 120 degrees off.
    for alpha in (30.0, 120.0, 180.0):
        assert np.all(np.diff(icp_walls(start_scan(alpha, 1.0), wall_model(), 30)["rmse"]) <= 1e-12)
    alphas, angle_error, _ = basin(1.0)
    assert basin_iterations() == 80 and abs(float(angle_error[alphas == 180.0][0]) - 120.0) < 1.0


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
    return DATA, MODEL, ObservablePlot, STATE, TangleLatex, UNCERTAINTY, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # ICP and the SVD alignment

    A robot scans the same walls from two poses. It wants the motion between the two poses.
    With known pairs of points, one SVD gives the best rotation and translation.
    ICP guesses the pairs, applies that SVD step and repeats.

    | Where this idea lives in the repository | File |
    |---|---|
    | ICP lesson, Freiburg sheet 10 | [`mobile_robotics/sheet10_icp/`](../../mobile_robotics/sheet10_icp/README.md) |
    | `rigid_transform_svd`: $W$, its SVD, the guard and $t$. `scan_match`: 2D ICP with a KD-tree | [`sheet10_icp/solution.py`](../../mobile_robotics/sheet10_icp/solution.py) |
    | The same functions for you to fill in | [`sheet10_icp/exercise.py`](../../mobile_robotics/sheet10_icp/exercise.py) |
    | `l_shape`, the ICP loop `icp_sheet` and the SVD forms `svd_fit` | [`sheet10_icp/helpers.py`](../../mobile_robotics/sheet10_icp/helpers.py) |
    | `ex3_and_reflection`: the mirror study. `plot_basin`: the success rate over the start error. Quick run from the repository root: `pixi run --frozen -e pora python mobile_robotics/sheet10_icp/run.py --quick` | [`sheet10_icp/run.py`](../../mobile_robotics/sheet10_icp/run.py) |
    | Tests of the SVD step, the guard and the proof of Ex 3 | [`sheet10_icp/tests/test_sheet10.py`](../../mobile_robotics/sheet10_icp/tests/test_sheet10.py) |

    Notation: $p_i$ is point $i$ of the current scan $P$, and $x_i$ is its partner in the reference scan $X$.
    A prime marks a centred point: $x_i' = x_i - \mu_x$ and $p_i' = p_i - \mu_p$, with the centroids $\mu_x$ and $\mu_p$.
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
    ## 1. Known pairs: centre, correlate, decompose

    The robot knows which point of scan $P$ belongs to which point of scan $X$.
    Which turn $R$ and shift $t$ give the least error $\sum_i \lVert x_i - R\,p_i - t \rVert^2$?
    Three unknowns at once are hard, so fix $R$ first. Then the best $t$ is a mean (T2): $t = \mu_x - R\,\mu_p$.
    With that $t$, only the centred points remain, and only $R$ stays unknown.
    A rotation keeps lengths (T1), so the best $R$ makes the overlap $\operatorname{tr}(R\,W^\top)$ largest.
    The cross-covariance $W = \sum_i x_i'\,p_i'^\top$ collects how the centred points of $X$ follow those of $P$.
    Its SVD (T3) $W = U\,\Sigma\,V^\top$ gives the best rotation $\hat R = U\,V^\top$ when $\det(U V^\top) = +1$.
    Section 2 handles the case $-1$.
    Last, $\hat t = \mu_x - \hat R\,\mu_p$ moves the turned centroid of $P$ onto the centroid of $X$.

    Drag the colored numbers sideways. Click a number to type a value.
    """)
    return


@app.cell(hide_code=True)
def _(STATE, TangleLatex, UNCERTAINTY, mo):
    _shift = {"min_value": -2, "max_value": 2, "step": 0.1, "digits": 1, "color": STATE}
    motion = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"x_i &= R(\note{nth}{\tangle{theta}}^\circ)\,p_i"
                r" + \bigl(\note{ntx}{\tangle{tx}},\ \note{nty}{\tangle{ty}}\bigr)^\top + \varepsilon_i \\[8pt]"
                r"W &= \sum_i x_i'\,p_i'^\top = U\,\Sigma\,V^\top, \quad \sigma_\varepsilon = \note{nsig}{\tangle{sigma}}"
                r"\end{aligned}"
            ),
            parameters={
                "theta": {"value": 90, "min_value": -180, "max_value": 180, "step": 5, "digits": 0, "color": STATE},
                "tx": {"value": 1.0, **_shift},
                "ty": {"value": 1.0, **_shift},
                "sigma": {"value": 0.05, "min_value": 0, "max_value": 0.5, "step": 0.01, "digits": 2, "color": UNCERTAINTY},
            },
            notes={
                "nth": {"text": "true turn from scan $P$ to $X$", "side": "top"},
                "ntx": {"text": "true shift along $x$", "side": "top"},
                "nty": {"text": "true shift along $y$", "side": "top"},
                "nsig": {"text": "noise of $X$: standard deviation per coordinate", "side": "bottom"},
            },
            theme="light",
        )
    )
    return (motion,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, motion):
    _v, _v0 = motion.values, motion.committed_values
    scans_one = scan_pair(_v["theta"], _v["tx"], _v["ty"], _v["sigma"])
    fit_one = svd_align(*scans_one)
    _X, _P = scans_one
    _R, _t, _W, _S = fit_one["R"], fit_one["t"], fit_one["W"], fit_one["S"]
    theta_hat = angle_of(_R)
    rmse_one = mean_sq_error(_X, _P, _R, _t) ** 0.5
    _X0, _ = scan_pair(_v0["theta"], _v0["tx"], _v0["ty"], _v0["sigma"])
    _mu_p, _mu_x = fit_one["mu_p"], fit_one["mu_x"]
    _turned = _R @ _mu_p
    _arc = np.stack([rot(_u * theta_hat) @ _mu_p for _u in np.linspace(0.0, 1.0, 41)], axis=1)
    _links = [{"x1": float(a), "y1": float(b), "x2": float(c), "y2": float(d)}
              for a, b, c, d in zip(_P[0], _P[1], _X[0], _X[1])]
    _shift_arrow = []
    if np.hypot(*(_mu_x - _turned)) > 0.05:
        _shift_arrow = [{"x1": float(_turned[0]), "y1": float(_turned[1]), "x2": float(_mu_x[0]), "y2": float(_mu_x[1])}]
    _plot = ObservablePlot(
        """
        Plot.plot({
            width: 430,
            height: 430,
            x: { domain: [-10, 10], grid: true, label: null },
            y: { domain: [-10, 10], grid: true, label: null },
            marks: [
                Plot.ruleX([0], { stroke: "#bbbbbb" }),
                Plot.ruleY([0], { stroke: "#bbbbbb" }),
                Plot.link(links, { x1: "x1", y1: "y1", x2: "x2", y2: "y2", stroke: "#e4e4e4" }),
                Plot.line(before, { x: "x", y: "y", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.dot(p, { x: "x", y: "y", fill: "#999999", r: 3 }),
                Plot.dot(xs, { x: "x", y: "y", fill: "#147a68", r: 3 }),
                Plot.dot(moved, { x: "x", y: "y", stroke: "#246bce", strokeWidth: 1.5, r: 6 }),
                Plot.link(spokes, { x1: 0, y1: 0, x2: "x", y2: "y", stroke: "#246bce", strokeOpacity: 0.5, strokeDasharray: "2,3" }),
                Plot.line(arc, { x: "x", y: "y", stroke: "#246bce", strokeWidth: 2.5, strokeDasharray: "5,3" }),
                Plot.dot(mup, { x: "x", y: "y", fill: "#999999", r: 5, symbol: "diamond" }),
                Plot.dot(mux, { x: "x", y: "y", fill: "#147a68", r: 5, symbol: "diamond" }),
                Plot.arrow(shift, { x1: "x1", y1: "y1", x2: "x2", y2: "y2", stroke: "#246bce", strokeWidth: 3, headLength: 14, insetEnd: 6 }),
                Plot.text(mup, { x: "x", y: "y", text: () => "μp", fill: "#777777", dy: 15, fontSize: 14,
                                 fontWeight: "bold", stroke: "white", strokeWidth: 4, paintOrder: "stroke" }),
                Plot.text(mux, { x: "x", y: "y", text: () => "μx", fill: "#147a68", dy: -15, fontSize: 14,
                                 fontWeight: "bold", stroke: "white", strokeWidth: 4, paintOrder: "stroke" }),
            ],
        })
        """,
        variables={
            "links": _links,
            "before": rows_of(_X0),
            "p": rows_of(_P),
            "xs": rows_of(_X),
            "moved": rows_of(_R @ _P + _t[:, None]),
            "arc": rows_of(_arc),
            "spokes": rows_of(np.stack([_mu_p, _turned], axis=1)),
            "shift": _shift_arrow,
            "mup": rows_of(_mu_p[:, None]),
            "mux": rows_of(_mu_x[:, None]),
        },
        width=430,
        height=430,
    )
    if float(fit_one["d"]) > 0.0:
        _r_hat = rf"$\hat R = U\,V^\top = R({num(theta_hat, 1)}^\circ)$, because $\det(U V^\top) = +1$."
    else:
        _r_hat = rf"$\hat R = U \operatorname{{diag}}(1, -1)\,V^\top = R({num(theta_hat, 1)}^\circ)$, because $\det(U V^\top) = -1$."
    if _shift_arrow:
        _arrow = r"The solid blue arrow $\hat t$ then reaches $\mu_x$."
    else:
        _arrow = r"Here $\hat t$ is almost zero, so the plot draws no arrow."
    mo.vstack(
        [
            motion,
            mo.hstack(
                [
                    _plot,
                    mo.md(
                        rf"""
                        $W = \begin{{pmatrix}} {num(_W[0, 0], 1)} & {num(_W[0, 1], 1)} \\ {num(_W[1, 0], 1)} & {num(_W[1, 1], 1)} \end{{pmatrix}} = U\,\Sigma\,V^\top$
                        with $\sigma_1 = {_S[0]:.1f}$ and $\sigma_2 = {_S[1]:.1f}$.

                        {_r_hat} The true turn is ${_v["theta"]:.0f}^\circ$.

                        $\hat t = \mu_x - \hat R\,\mu_p = ({num(_t[0])}, {num(_t[1])})$. The true shift is $({_v["tx"]:.1f}, {_v["ty"]:.1f})$.
                        The moved points miss $X$ by ${rmse_one:.3f}$ m (RMSE).

                        Gray: scan $P$ and its centroid $\mu_p$. Teal: scan $X$ and $\mu_x$. Blue rings: $\hat R\,p_i + \hat t$.
                        The dashed blue arc turns $\mu_p$ about the origin by $\hat R$. {_arrow}
                        Faint lines join the known pairs. Dashed gray: scan $X$ before your last drag.
                        """
                    ),
                ],
                align="center",
                gap=1.5,
                widths=[1, 1.15],
            ),
        ],
        gap=0.6,
    )
    return fit_one, scans_one, theta_hat


@app.cell(hide_code=True)
def _(fit_one, mo, motion, scans_one, theta_hat):
    _v = motion.values
    _lam = spread(scans_one[1])[1]
    _naive = fit_one["mu_x"] - fit_one["mu_p"]
    _t = fit_one["t"]
    mo.md(rf"""
    **Analogy.** Two transparent sheets show the same L. Slide one sheet until the two centroids meet.
    Then only one turn about the centroids remains, and $W$ tells you which turn.

    **Do.** Predict first, then drag to check:

    1. Drag $t_x$ and $t_y$. Do the entries of $W$ change?
    2. Set the noise $\sigma_\varepsilon$ to $0$. Which $\hat\theta$ do you expect for each true turn?
    3. Set the shift to $(0, 0)$ and keep a large turn. Is $\hat t$ equal to $\mu_x - \mu_p$?

    **Observe.** Now $\hat\theta - \theta = {num(float(wrap_deg(theta_hat - _v["theta"])), 2)}^\circ$.
    Here $\mu_x - \mu_p = ({num(_naive[0])}, {num(_naive[1])})$, while $\hat t = ({num(_t[0])}, {num(_t[1])})$.
    The sheets of the analogy slide by $\mu_x - \mu_p$ and then turn about the centroid.
    The formula turns about the origin first, so its slide is $\hat t = \mu_x - \hat R\,\mu_p$.
    The two slides agree only when $\hat\theta = 0$. Noise moves $\hat\theta$ off $0$, also for a zero true turn.
    The spread $S = \sum_i p_i'\,p_i'^\top$ of scan $P$ has the eigenvalues ${_lam[0]:.1f}$ and ${_lam[1]:.1f}$.
    Without noise $W = R\,S$, so the singular values equal these eigenvalues. Now they are ${fit_one["S"][0]:.1f}$ and ${fit_one["S"][1]:.1f}$.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_pairs = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_pairs])
    return (check_pairs,)


@app.cell(hide_code=True)
def _(check_pairs, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_pairs.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. The guard: a rotation, never a mirror

    Section 1 searched over all orthogonal matrices, not only over rotations.
    So $U\,V^\top$ can come out as a mirror, with the determinant $-1$ (T1).
    No robot can mirror its scan, so a mirror is a wrong answer. When does it happen, and what is the best rotation then?
    The guard $\hat R = U \operatorname{diag}\big(1, \det(U V^\top)\big)\,V^\top$ flips the second singular direction when $U\,V^\top$ mirrors.
    So it gives the best rotation.
    For a true rigid motion, a mirror can win only if the noise beats the spread across the main line.
    A scan of one straight wall is the common case: its points lie almost on one line.

    Below, scan $P$ holds the points of one wall. Scan $X$ shows the same wall, turned and noisy.
    $s_i$ runs evenly along the wall. $z_i$ and $\varepsilon_i$ are standard normal draws.
    So the roughness $w$ is the standard deviation across the wall.
    $\sigma_\varepsilon$ is the standard deviation of the noise in each coordinate of $X$.
    The plots show the centred scans, because only $W$ decides the rotation.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, TangleLatex, UNCERTAINTY, mo):
    wall = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"p_i &= \bigl(s_i,\ \note{nw}{\tangle{w}}\,z_i\bigr) \\[6pt]"
                rf"x_i &= R({wall_turn_deg():.0f}^\circ)\,p_i + \sigma_\varepsilon\,\varepsilon_i, \quad "
                r"\sigma_\varepsilon = \note{ns}{\tangle{sigma}} \\[8pt]"
                r"\hat R &= U \operatorname{diag}\bigl(1, \det(U V^\top)\bigr)\,V^\top \quad \text{in draw } \note{nk}{\tangle{k}}"
                r"\end{aligned}"
            ),
            parameters={
                "w": {"value": 0.02, "min_value": 0.01, "max_value": 0.5, "step": 0.01, "digits": 2, "color": MODEL},
                "sigma": {"value": 0.1, "min_value": 0.01, "max_value": 0.3, "step": 0.01, "digits": 2, "color": UNCERTAINTY},
                "k": {"value": 1, "min_value": 0, "max_value": 199, "step": 1, "digits": 0, "color": DATA},
            },
            notes={
                "nw": {"text": "roughness: standard deviation across the wall", "side": "top"},
                "ns": {"text": "noise of $X$: standard deviation per coordinate", "side": "top"},
                "nk": {"text": "which random draw of the scans", "side": "bottom"},
            },
            theme="light",
        )
    )
    return (wall,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, wall):
    _v, _v0 = wall.values, wall.committed_values
    _X, _P = wall_scans(_v["w"], _v["sigma"])
    _k = int(_v["k"])
    wall_fit = svd_align(_X[_k], _P[_k])
    _plain = svd_align(_X[_k], _P[_k], guard=False)
    _xc = _X[_k] - wall_fit["mu_x"][:, None]
    _pc = _P[_k] - wall_fit["mu_p"][:, None]
    _det_w = float(np.linalg.det(wall_fit["W"]))
    _mirrors = float(wall_fit["d"]) < 0.0
    # The pink curve grows with the slider w, so the share at a large w stays hidden until you drag there.
    _curve = share_curve(_v["w"], _v["sigma"])
    _before = share_curve(_v0["w"], _v0["sigma"])
    wall_share = mirror_share(_v["w"], _v["sigma"])
    _length = 1.6
    _guarded = rows_of(_length * wall_fit["R"])
    _unguarded = rows_of(_length * _plain["R"])
    _tags_guarded = rows_of(1.3 * _length * wall_fit["R"][:, 1:], label="R̂ e₂")
    _tags_plain = rows_of(1.3 * _length * _plain["R"][:, 1:], label="UVᵀ e₂") if _mirrors else []
    _scene = ObservablePlot(
        """
        Plot.plot({
            width: 380,
            height: 380,
            x: { domain: [-3.2, 3.2], grid: true, label: null },
            y: { domain: [-3.2, 3.2], grid: true, label: null },
            marks: [
                Plot.ruleX([0], { stroke: "#bbbbbb" }),
                Plot.ruleY([0], { stroke: "#bbbbbb" }),
                Plot.dot(p, { x: "x", y: "y", fill: "#999999", r: 3 }),
                Plot.dot(xs, { x: "x", y: "y", fill: "#147a68", r: 3 }),
                Plot.dot(moved, { x: "x", y: "y", stroke: "#246bce", strokeWidth: 1.5, r: 5.5 }),
                Plot.arrow(unguarded, { x1: 0, y1: 0, x2: "x", y2: "y", stroke: "#b45b1b", strokeWidth: 2, strokeDasharray: "5,4" }),
                Plot.arrow(guarded, { x1: 0, y1: 0, x2: "x", y2: "y", stroke: "#246bce", strokeWidth: 2.5 }),
                Plot.text(tagsGuarded, { x: "x", y: "y", text: "label", fill: "#246bce", fontSize: 13, fontWeight: "bold",
                                         stroke: "white", strokeWidth: 4, paintOrder: "stroke" }),
                Plot.text(tagsPlain, { x: "x", y: "y", text: "label", fill: "#b45b1b", fontSize: 13, fontWeight: "bold",
                                       stroke: "white", strokeWidth: 4, paintOrder: "stroke" }),
            ],
        })
        """,
        variables={
            "p": rows_of(_pc),
            "xs": rows_of(_xc),
            "moved": rows_of(wall_fit["R"] @ _pc),
            "guarded": _guarded,
            "unguarded": _unguarded,
            "tagsGuarded": _tags_guarded,
            "tagsPlain": _tags_plain,
        },
        width=380,
        height=380,
    )
    _share_plot = ObservablePlot(
        """
        Plot.plot({
            width: 420,
            height: 300,
            marginLeft: 50,
            x: { type: "log", domain: [0.01, 0.5], ticks: [0.01, 0.02, 0.05, 0.1, 0.2, 0.5], tickFormat: "~g",
                 label: "roughness w (m), log scale" },
            y: { domain: [0, 0.6], grid: true, label: "share of draws in which U Vᵀ mirrors" },
            marks: [
                Plot.ruleY([0]),
                Plot.line(before, { x: "w", y: "share", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(curve, { x: "w", y: "share", stroke: "#a23b78", strokeWidth: 2 }),
                Plot.ruleX([now], { x: "w", stroke: "#6f5cbd", strokeWidth: 1.5 }),
                Plot.dot([now], { x: "w", y: "share", fill: "#a23b78", r: 5 }),
            ],
        })
        """,
        variables={"curve": _curve, "before": _before, "now": {"w": float(_v["w"]), "share": wall_share}},
        width=420,
        height=300,
    )
    if _mirrors:
        _verdict = (r"Here $U\,V^\top$ mirrors: its dashed frame has $e_2$ on the wrong side of $e_1$. "
                    r"The guard flips the second singular direction, and $\hat R$ stays a rotation.")
    else:
        _verdict = r"Here $U\,V^\top$ is already a rotation, so the guard changes nothing. The two frames coincide."
    mo.vstack(
        [
            wall,
            mo.hstack([_scene, _share_plot], justify="start", gap=1, align="center"),
            mo.md(
                rf"""
                In draw $k = {_k}$, $\det W = {sig(_det_w)}$ and $\det(U V^\top) = {float(wall_fit["d"]):+.0f}$. {_verdict}
                The guarded $\hat R$ turns by ${num(angle_of(wall_fit["R"]), 2)}^\circ$. The true turn is ${wall_turn_deg():.0f}^\circ$.
                Over all {len(_X)} draws, $U\,V^\top$ mirrors in ${100 * wall_share:.1f}$ % of them.

                Gray: scan $P$. Teal: scan $X$. Blue rings: $\hat R\,p_i'$. Blue arrows: the frame turned by $\hat R$.
                Dashed orange arrows: the frame under $U\,V^\top$, a wrong answer when it mirrors.
                Pink: the share of mirrors for each $w$ up to your $w$, at this $\sigma_\varepsilon$.
                Purple line: your $w$. Dashed gray: the pink curve before your last drag.
                """
            ),
        ],
        gap=0.6,
    )
    return wall_fit, wall_share


@app.cell(hide_code=True)
def _(mo, wall, wall_fit, wall_share):
    _v = wall.values
    _X, _P = wall_scans(_v["w"], _v["sigma"])
    _k = int(_v["k"])
    _e_rot, _e_mir = least_errors(_X[_k], _P[_k])
    _s1, _s2 = wall_fit["S"]
    _n = _X.shape[2]
    _gain = mirror_gain(wall_fit["S"], _n)
    _worst = float(np.max(guarded_turn_errors(_v["w"], _v["sigma"])))
    if _e_mir < _e_rot:
        _winner = (rf"Here the mirror fits better, by $4\sigma_2 / N = {sig(_gain)}$ m² with $N = {_n}$. "
                   rf"That is ${sig(100 * _gain / _e_rot)}$ % of the error of the rotation.")
    else:
        _winner = rf"Here the rotation fits better, by $4\sigma_2 / N = {sig(_gain)}$ m² with $N = {_n}$."
    mo.md(rf"""
    **Analogy.** A pencil and its mirror image look the same, because a thin line has no left and no right side.
    A scan of one thin wall is such a pencil.

    **Do.** Predict first, then drag to check:

    1. How often will $U\,V^\top$ mirror at $w = 0.5$? Then drag $w$ up to $0.5$ and watch the pink curve grow.
    2. Keep $w = 0.5$ and double $\sigma_\varepsilon$. Does the pink curve move to the left or to the right?
    3. Drag $k$ until $U\,V^\top$ mirrors. Which frame then keeps $e_2$ a quarter turn counterclockwise from $e_1$?

    **Observe.** In draw ${_k}$ the singular values are $\sigma_1 = {_s1:.2f}$ and $\sigma_2 = {sig(_s2)}$.
    The best rotation leaves the mean squared error ${sig(_e_rot, 4)}$ m², the best mirror ${sig(_e_mir, 4)}$ m².
    {_winner} A thin wall makes $\sigma_2$ small, so this gap shrinks.
    Over all draws, $U\,V^\top$ takes the mirror in ${100 * wall_share:.1f}$ % of them.
    With the guard, the largest turn error over all draws is ${_worst:.2f}^\circ$.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_guard = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_guard])
    return (check_guard,)


@app.cell(hide_code=True)
def _(check_guard, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_guard.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(rf"""
    ## 3. Unknown pairs: ICP guesses, aligns, repeats

    Sections 1 and 2 need known pairs, but real scans come without them. What if the robot guesses the pairs?
    ICP (iterative closest point) does that: each scan point takes the closest point of the reference.
    One SVD step from sections 1 and 2 then moves the scan, and ICP guesses again.
    Each half of an iteration takes a minimum, so no iteration raises the error (T4).
    But a far start can end in a wrong pose.

    Here the reference is a map of the two walls of the L. The scan holds the {l_shape().shape[1]} points of the L of sheet 10, with noise.
    Each scan point pairs with its closest wall point. Sheet 10 pairs points with points instead.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, STATE, TangleLatex, mo):
    loop = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"p_i^{(0)} &= R(\note{na}{\tangle{alpha}}^\circ)\,p_i + \bigl(\note{nd}{\tangle{d}},\ 0\bigr)^\top \\[6pt]"
                r"x_i &= \text{closest wall point to } p_i^{(k)} \\[6pt]"
                r"p_i^{(k+1)} &= \hat R_k\,p_i^{(k)} + \hat t_k, \quad k < \note{nn}{\tangle{n}}"
                r"\end{aligned}"
            ),
            parameters={
                "alpha": {"value": 30, "min_value": -180, "max_value": 180, "step": 5, "digits": 0, "color": STATE},
                "d": {"value": 1.0, "min_value": -2, "max_value": 2, "step": 0.1, "digits": 1, "color": STATE},
                "n": {"value": 10, "min_value": 1, "max_value": 40, "step": 1, "digits": 0, "color": MODEL},
            },
            notes={
                "na": {"text": "start error: turn of the scan", "side": "top"},
                "nd": {"text": "start error: shift along $x$", "side": "top"},
                "nn": {"text": "number of ICP iterations", "side": "bottom"},
            },
            theme="light",
        )
    )
    return (loop,)


@app.cell(hide_code=True)
def _(ObservablePlot, loop, mo):
    _v, _v0 = loop.values, loop.committed_values
    _walls = wall_model()
    _n, _n0 = int(_v["n"]), int(_v0["n"])
    _budget, _limit = basin_iterations(), converged_limit_deg()
    _start = start_scan(_v["alpha"], _v["d"])
    icp_run = icp_walls(_start, _walls, _n)
    # The reference run of the same start has the fixed budget of the basin sweep, so it does not depend on n.
    icp_ref = icp_walls(_start, _walls, _budget)
    icp_err = [float(e) for e in icp_errors(_v["alpha"], _v["d"], icp_run["R"], icp_run["t"])]
    ref_err = float(icp_errors(_v["alpha"], _v["d"], icp_ref["R"], icp_ref["t"])[0])
    sweep = basin(_v["d"])
    _sweep0 = sweep if _v0["d"] == _v["d"] else basin(_v0["d"])
    _same = _v0["d"] == _v["d"] and _n0 == _n and _v0["alpha"] == _v["alpha"]
    _run0 = icp_run if _same else icp_walls(start_scan(_v0["alpha"], _v0["d"]), _walls, _n0)
    # The lower plot grows with |alpha|: it shows only the starts from -|alpha| to |alpha|.
    _half = abs(float(_v["alpha"]))
    _shown = np.abs(sweep[0]) <= _half + 1e-9
    basin_now = basin_view(sweep[0], sweep[1], _half)
    _floor = 0.01
    _final = icp_run["scans"][-1]
    _path = np.stack([_q.mean(axis=1) for _q in icp_run["scans"]], axis=1)
    _pairs = [{"x1": float(a), "y1": float(b), "x2": float(c), "y2": float(d)}
              for a, b, c, d in zip(_final[0], _final[1], icp_run["pairs"][0], icp_run["pairs"][1])]
    _scene = ObservablePlot(
        """
        Plot.plot({
            width: 400,
            height: 400,
            x: { domain: [-9, 9], grid: true, label: null },
            y: { domain: [-9, 9], grid: true, label: null },
            marks: [
                Plot.link(walls, { x1: "x1", y1: "y1", x2: "x2", y2: "y2", stroke: "#444444", strokeWidth: 3 }),
                Plot.link(pairs, { x1: "x1", y1: "y1", x2: "x2", y2: "y2", stroke: "#147a68", strokeWidth: 1.2 }),
                Plot.dot(start, { x: "x", y: "y", fill: "#bbbbbb", r: 3 }),
                Plot.line(path, { x: "x", y: "y", stroke: "#246bce", strokeWidth: 1, strokeDasharray: "2,2" }),
                Plot.dot(path, { x: "x", y: "y", fill: "#246bce", r: 1.8 }),
                Plot.dot(end, { x: "x", y: "y", fill: "#246bce", r: 3.5 }),
            ],
        })
        """,
        variables={
            "walls": [{"x1": float(a), "y1": float(b), "x2": float(c), "y2": float(d)} for a, b, c, d in _walls],
            "pairs": _pairs,
            "start": rows_of(icp_run["scans"][0]),
            "path": rows_of(_path),
            "end": rows_of(_final),
        },
        width=400,
        height=400,
    )
    _rmse_plot = ObservablePlot(
        """
        Plot.plot({
            width: 440,
            height: 200,
            marginLeft: 50,
            x: { domain: [0, nmax], ticks: kticks, tickFormat: "d", label: "iteration k" },
            y: { type: "log", domain: [0.01, 10], ticks: [0.01, 0.1, 1, 10], tickFormat: "~g", grid: true,
                 label: "RMSE to the walls (m), log scale" },
            marks: [
                Plot.line(before, { x: "k", y: "e", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(now, { x: "k", y: "e", stroke: "#b45b1b", strokeWidth: 2 }),
                Plot.dot(now, { x: "k", y: "e", fill: "#b45b1b", r: 2.5 }),
            ],
        })
        """,
        variables={
            "nmax": max(_n, _n0),
            "kticks": iteration_ticks(max(_n, _n0)),
            "now": [{"k": _i, "e": max(float(_e), _floor)} for _i, _e in enumerate(icp_run["rmse"])],
            "before": [{"k": _i, "e": max(float(_e), _floor)} for _i, _e in enumerate(_run0["rmse"])],
        },
        width=440,
        height=200,
    )
    _basin_plot = ObservablePlot(
        """
        Plot.plot({
            width: 440,
            height: 200,
            marginLeft: 50,
            x: { domain: [-180, 180], label: "start angle α (deg)", ticks: [-180, -90, 0, 90, 180] },
            y: { type: "log", domain: [0.01, 200], ticks: [0.01, 0.1, 1, 10, 100], tickFormat: "~g", grid: true,
                 label: "final angle error (deg), log scale" },
            marks: [
                Plot.ruleY([limit], { stroke: "#888888", strokeDasharray: "2,3" }),
                Plot.line(before, { x: "a", y: "e", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(now, { x: "a", y: "e", stroke: "#b45b1b", strokeWidth: 1.5 }),
                Plot.dot(now, { x: "a", y: "e", fill: "#b45b1b", r: 2 }),
                Plot.ruleX([alpha], { stroke: "#246bce", strokeWidth: 2 }),
            ],
        })
        """,
        variables={
            "limit": _limit,
            "alpha": float(_v["alpha"]),
            "now": [{"a": float(_a), "e": max(float(_e), _floor)} for _a, _e in zip(sweep[0][_shown], sweep[1][_shown])],
            "before": [{"a": float(_a), "e": max(float(_e), _floor)} for _a, _e in zip(_sweep0[0][_shown], _sweep0[1][_shown])],
        },
        width=440,
        height=200,
    )
    _its = "iteration" if _n == 1 else "iterations"
    _tol = settle_tol_m()
    # One test of convergence for this status and for the Observe below: the settle iteration of the reference RMSE.
    icp_settle = settle_iteration(icp_ref["rmse"], tol=_tol)
    _rmse_n, _rmse_end = float(icp_run["rmse"][-1]), float(icp_ref["rmse"][-1])
    _state = icp_status(icp_err[0], _n, icp_settle, ref_err)
    if _state == "converged":
        _status = (rf"The angle error is below the ${_limit:g}^\circ$ limit, and the RMSE lies within ${1000.0 * _tol:g}$ mm "
                   r"of the converged RMSE. So this run has converged.")
    elif _state == "settling":
        _status = (rf"The angle error is below the ${_limit:g}^\circ$ limit, but the scan still moves. "
                   rf"Its RMSE lies ${sig(1000.0 * (_rmse_n - _rmse_end))}$ mm above the converged RMSE.")
    elif _state == "above":
        _status = (rf"The angle error is not below the ${_limit:g}^\circ$ limit. "
                   rf"After {_budget} iterations, the angle error falls to ${ref_err:.2f}^\circ$.")
    else:
        _status = rf"After {_budget} iterations, the angle error of this start is still ${ref_err:.1f}^\circ$."
    _first_shown, _last_shown = float(sweep[0][_shown].min()), float(sweep[0][_shown].max())
    if basin_now[0] == 1:
        _view = rf"The lower plot shows only the start at $0^\circ$ so far, after {_budget} iterations."
    else:
        _view = (rf"The lower plot shows the {basin_now[0]} start angles from ${_first_shown:.0f}^\circ$ to ${_last_shown:.0f}^\circ$, "
                 rf"each after {_budget} iterations. {basin_now[1]} of them end below ${_limit:g}^\circ$.")
    mo.vstack(
        [
            loop,
            mo.hstack([_scene, mo.vstack([_rmse_plot, _basin_plot], gap=0.4)], justify="start", gap=1, align="center"),
            mo.md(
                rf"""
                From $\alpha = {_v["alpha"]:.0f}^\circ$ and $d = {_v["d"]:.1f}$ m, ICP ends after $n = {_n}$ {_its}.
                The angle error is ${icp_err[0]:.2f}^\circ$, and the shift error is ${icp_err[1]:.3f}$ m.
                The RMSE to the walls fell from ${icp_run["rmse"][0]:.4f}$ m to ${_rmse_n:.4f}$ m.
                The converged RMSE, the RMSE after {_budget} iterations, is ${_rmse_end:.4f}$ m. {_status}
                {_view}

                Dark gray: the walls. Light gray: the start scan. Blue: the scan after $n$ iterations and the path of its centroid.
                Teal: the last pairs. Orange, top: the RMSE per iteration.
                Orange, bottom: the angle error of each shown start after {_budget} iterations, when every start has stopped moving.
                Blue line: your start angle. Dotted gray: the ${_limit:g}^\circ$ limit for a converged start.
                Dashed gray: the orange curves before your last drag.
                """
            ),
        ],
        gap=0.6,
    )
    return basin_now, icp_ref, icp_run, icp_settle, ref_err


@app.cell(hide_code=True)
def _(basin_now, icp_ref, icp_run, icp_settle, mo, ref_err):
    _budget, _limit = basin_iterations(), converged_limit_deg()
    _n = len(icp_run["rmse"]) - 1
    _rise, _first, _last = rmse_steps(icp_run["rmse"])
    _run, _edges = basin_now[2], basin_now[3]
    _last_turn = abs(float(icp_ref["turns"][-1]))
    if _n == 1:
        _drops = rf"The one iteration lowers it by ${num(1000.0 * _first, 3)}$ mm."
    else:
        _drops = (rf"Iteration $1$ lowers it by ${num(1000.0 * _first, 3)}$ mm. "
                  rf"Iteration $n = {_n}$ lowers it by ${num(1000.0 * _last, 3)}$ mm.")
    if _run is None:
        _basin = rf"At this shift, even the start at $0^\circ$ ends above ${_limit:g}^\circ$."
    elif basin_now[0] == 1:
        _basin = r"Drag $\alpha$ away from $0^\circ$, and the lower plot shows more starts."
    elif _edges:
        _basin = rf"Around $0^\circ$, the basin reaches from ${_run[0]:.0f}^\circ$ to ${_run[1]:.0f}^\circ$."
    else:
        _basin = (rf"Around $0^\circ$, the shown starts from ${_run[0]:.0f}^\circ$ to ${_run[1]:.0f}^\circ$ converge. "
                  r"Drag $\alpha$ further out to see where the basin ends.")
    if ref_err >= _limit and _last_turn < 1e-3:
        _end = (rf"This start ends in a local minimum. In iteration {_budget}, ICP turns it by only ${sig(_last_turn)}$ degrees, "
                rf"but its angle error stays ${ref_err:.1f}^\circ$. The wrong pose fits the walls locally.")
    elif ref_err >= _limit:
        _end = rf"In iteration {_budget}, ICP still turns this start by ${sig(_last_turn)}$ degrees."
    else:
        _end = ""
    mo.md(rf"""
    **Analogy.** A key that sits almost straight slides into its lock with small nudges.
    Turned too far, the same nudges seat it in the wrong groove.

    **Do.** Predict first, then drag to check:

    1. From $\alpha = 30^\circ$, how many iterations does ICP need? Drag $n$ up from $1$ and watch the RMSE.
    2. How far can the start turn to each side and still converge? Drag $\alpha$ outwards: the lower plot shows more starts.
    3. Drag $\alpha$ to $180^\circ$, so that the lower plot shows all start angles. Then drag $d$. Does the basin shrink, or does it only move?

    **Observe.** No iteration raises the RMSE: its largest rise is ${num(1000.0 * _rise, 3)}$ mm. {_drops}
    From this start, the RMSE comes within ${1000.0 * settle_tol_m():g}$ mm of the converged RMSE by iteration ${icp_settle}$.
    {_basin} {_end}
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_icp = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_icp])
    return (check_icp,)


@app.cell(hide_code=True)
def _(check_icp, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_icp.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation 1: the best translation for a fixed rotation": mo.md(r"""
            Why fix $R$ first? For a fixed $R$, the error is a sum of squared distances from the points $x_i - R\,p_i$ to $t$.
            The mean of these points is the best $t$ (T2). The gradient shows it.
            Fix $R$ and look at $E(t) = \sum_i \lVert x_i - R\,p_i - t \rVert^2$. Its gradient in $t$ is $-2\sum_i (x_i - R\,p_i - t)$.
            Set it to zero: $N\,t = \sum_i x_i - R \sum_i p_i$, so $t = \mu_x - R\,\mu_p$.
            Insert this $t$. Each residual becomes $x_i - R\,p_i - t = x_i' - R\,p_i'$, so only the centred points remain.
            Deck `18-icp` pages 6 to 10 of the Freiburg course (private copy) show this step and the next one.
            `test_translation_is_a_stationary_point_by_finite_differences` checks the slope in $\theta$, $t_x$ and $t_y$ with central differences.
            """),
            "Derivation 2: the rotation from the SVD, and the guard": mo.md(r"""
            Why expand the error? A rotation keeps lengths (T1): $\lVert R\,p_i' \rVert = \lVert p_i' \rVert$.
            So two of the three terms of the square do not depend on $R$. Expand the centred error:

            $$\sum_i \lVert x_i' - R\,p_i' \rVert^2 = \sum_i \big(\lVert x_i' \rVert^2 + \lVert p_i' \rVert^2\big) - 2\operatorname{tr}\big(R\,W^\top\big).$$

            So the best rotation makes $\operatorname{tr}(R\,W^\top)$ as large as possible.
            Why insert the SVD (T3)? It turns the trace into a weighted sum of two numbers that we can bound.
            Insert $W = U\,\Sigma\,V^\top$ and $Z = U^\top R\,V$:

            $$\operatorname{tr}(R\,W^\top) = \operatorname{tr}(R\,V\,\Sigma\,U^\top) = \operatorname{tr}(Z\,\Sigma) = \sigma_1 z_{11} + \sigma_2 z_{22}.$$

            $Z$ is orthogonal, so $z_{11} \le 1$ and $z_{22} \le 1$. The choice $Z = I$ reaches the bound and gives $R = U\,V^\top$.
            A rotation $R$ has $\det Z = \det(U V^\top)$. If that is $-1$, no rotation gives $Z = I$.
            Then the best $Z$ is $\operatorname{diag}(1, -1)$ with the trace $\sigma_1 - \sigma_2$.
            Both cases give $\hat R = U \operatorname{diag}\big(1, \det(U V^\top)\big)\,V^\top$ with the trace $\sigma_1 + \det(U V^\top)\,\sigma_2$.
            Without noise $W = R\,S$ with the symmetric spread $S = Q\,\Lambda\,Q^\top$. Then $U = R\,Q$ and $V = Q$, so $U\,V^\top = R$.
            Arun, Huang and Blostein (1987) published this SVD solution. Umeyama (1991) proved the guard for each dimension.
            `test_svd_rotation_beats_every_angle_of_a_fine_scan` compares $\hat R$ with a scan over 36,000 angles.
            `test_noise_free_pairs_return_the_true_motion` checks the noise-free case.
            """),
            "Derivation 3: in 2D, one angle and two curves": mo.md(r"""
            Why look for a form without the SVD? In 2D a rotation has one angle, so the trace is a function of one number.
            Write $R = R(\varphi)$. Then $\operatorname{tr}\big(R(\varphi)\,W^\top\big) = (W_{11} + W_{22})\cos\varphi + (W_{21} - W_{12})\sin\varphi$.
            This peaks at $\varphi^* = \operatorname{atan2}(W_{21} - W_{12},\ W_{11} + W_{22})$, without an SVD.
            Lu and Milios (1997) give this closed form for the 2D point-to-point step of scan matching.
            The peak is $\sqrt{\lVert W \rVert_F^2 + 2\det W}$. A mirror $R(\varphi)\operatorname{diag}(1, -1)$ peaks at $\sqrt{\lVert W \rVert_F^2 - 2\det W}$.
            With $\sigma_1^2 + \sigma_2^2 = \lVert W \rVert_F^2$ and $\sigma_1 \sigma_2 = |\det W|$, the two peaks are $\sigma_1 \pm \sigma_2$.
            So the mirror wins exactly when $\det W < 0$, and $\det(U V^\top)$ is the sign of $\det W$.
            The mirror then lowers the mean squared error by $4\sigma_2 / N$.
            The two peaks and this gap are a short derivation of this notebook, without an outside source.
            Their reference is `test_two_dimensional_closed_form_and_the_sign_rule` and `test_least_errors_match_a_scan_over_rotations_and_mirrors`.
            `test_mirror_share_counts_negative_determinants` counts the mirrors with $\det W$ alone.
            """),
            "Derivation 4: ICP never raises the error": mo.md(r"""
            Why can the error not rise? Each half of an iteration takes a minimum, and a minimum is never above a candidate (T4).
            Let $e_k$ be the mean squared distance from the scan points to their closest wall points after $k$ iterations.
            The SVD step gives the least error for these fixed pairs. Doing nothing is one candidate, so the error cannot rise.
            Then each point picks its closest wall point again. A closer partner can only lower the distance.
            So $e_{k+1} \le e_k$ (Besl and McKay, 1992). The error falls to a local minimum, not always to the global one.
            Deck `18-icp` pages 12 and 13 of the Freiburg course (private copy) show the loop.
            `test_icp_error_never_rises` checks this from several starts. `test_closest_wall_point_matches_a_dense_sampling` checks the pairing step.
            `test_basin_matches_an_independent_icp` repeats the basin starts with its own wall projection and the angle of derivation 3.
            `test_basin_budget_lets_every_start_settle` checks that the fixed budget of the basin sweep lets every start stop moving.
            `test_converged_status_needs_a_settled_rmse` checks that a run counts as converged only after its RMSE has settled.
            `test_icp_errors_vanish_for_the_exact_correction` checks the angle and shift errors against the exact correction.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _X, _P = teach_back_pairs()
    _fit = svd_align(_X, _P)
    _W = _fit["W"]
    _phi = best_turns_2d(_W)[0]
    _naive = _fit["mu_x"] - _fit["mu_p"]
    _p_list = ", ".join(f"({_a:g}, {_b:g})" for _a, _b in _P.T)
    _x_list = ", ".join(f"({_a:g}, {_b:g})" for _a, _b in _X.T)
    mo.vstack(
        [
            mo.md(rf"""
            ## 4. Teach back

            **Teach back.** Four pairs, in this order: $p_i \in \{{{_p_list}\}}$ and $x_i \in \{{{_x_list}\}}$.
            Compute $\mu_p$, $\mu_x$ and $W$. Which turn and which shift move $P$ onto $X$? Does the guard act?
            Answer aloud before you open the answer.
            """),
            mo.accordion(
                {
                    "Answer": mo.md(rf"""
                    1. The centroids are $\mu_p = ({num(_fit["mu_p"][0], 0)}, {num(_fit["mu_p"][1], 0)})$ and $\mu_x = ({num(_fit["mu_x"][0], 0)}, {num(_fit["mu_x"][1], 0)})$.
                    2. The cross-covariance is $W = \begin{{pmatrix}} {num(_W[0, 0], 0)} & {num(_W[0, 1], 0)} \\ {num(_W[1, 0], 0)} & {num(_W[1, 1], 0)} \end{{pmatrix}}$.
                    3. Derivation 3 gives $\varphi^* = \operatorname{{atan2}}\big({num(_W[1, 0], 0)} - ({num(_W[0, 1], 0)}),\ {num(_W[0, 0], 0)} + {num(_W[1, 1], 0)}\big) = {_phi:.0f}^\circ$.
                    4. The singular values are ${_fit["S"][0]:.0f}$ and ${_fit["S"][1]:.0f}$, and $\det W = {np.linalg.det(_W):.0f}$ is positive.
                       So $\det(U V^\top) = {float(_fit["d"]):+.0f}$, and the guard changes nothing.
                    5. The shift is $\hat t = \mu_x - \hat R\,\mu_p = ({num(_fit["t"][0], 0)}, {num(_fit["t"][1], 0)})$.
                       The difference $\mu_x - \mu_p = ({num(_naive[0], 0)}, {num(_naive[1], 0)})$ is not the shift, because $\hat R$ also turns $\mu_p$.

                    `test_teach_back_numbers` checks every number here.
                    """)
                }
            ),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread sections 1 and 2 and derivations 1 to 3.
            Then read deck `18-icp` pages 6 to 10 of the Freiburg course (private copy).
            Arun, Huang and Blostein (1987) give the same steps in 3D. Umeyama (1991) adds the guard.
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
