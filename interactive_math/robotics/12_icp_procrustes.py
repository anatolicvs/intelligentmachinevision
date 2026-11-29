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
    sheet 10: centroids mu_x and mu_p, W = sum_i x_i' p_i'^T = U S V^T, d = det(U V^T),
    R = U diag(1, d) V^T and t = mu_x - R mu_p. guard=False gives R = U V^T, a mirror when d = -1.
    np.linalg.svd returns V^T as its third output.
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
    each step and after the last one (last axis n_iter + 1), the scans after each step and the last pairs.
    """
    Q = np.asarray(P0, dtype=float)
    R_acc = np.broadcast_to(np.eye(2), Q.shape[:-2] + (2, 2)).copy()
    t_acc = np.zeros(Q.shape[:-2] + (2,))
    scans, rmse = [Q], []
    for k in range(n_iter + 1):
        pairs, d2 = closest_wall_points(Q, walls)
        rmse.append(np.sqrt(np.mean(d2, axis=-1)))
        if k == n_iter:
            break
        fit = svd_align(pairs, Q)
        Q = fit["R"] @ Q + fit["t"][..., None]
        R_acc = fit["R"] @ R_acc
        t_acc = np.einsum("...ij,...j->...i", fit["R"], t_acc) + fit["t"]
        scans.append(Q)
    return {"R": R_acc, "t": t_acc, "rmse": np.stack(rmse, axis=-1), "scans": scans, "pairs": pairs}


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
def basin(d, n_iter, step_deg=5.0):
    """Section 3: ICP from start angles -180 to 180 degrees, all with the shift d, as one stack.

    Returns the start angles, the final angle errors and the final shift errors.
    """
    alphas = np.arange(-180.0, 180.0 + 0.5 * step_deg, step_deg)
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
def rmse_summary(rmse, tol=1e-3):
    """For one RMSE sequence of ICP: the largest change from one iteration to the next (never above 0,
    derivation 4), and the first iteration that comes within tol of the final RMSE."""
    rmse = np.asarray(rmse, dtype=float)
    largest = float(np.max(np.diff(rmse))) if len(rmse) > 1 else 0.0
    return largest, int(np.argmax(rmse <= rmse[-1] + tol))


@app.function
def teach_back_pairs():
    """The four pairs of the teach-back question, as (X, P): x_i = R(90 deg) p_i + (3, 1)."""
    P = np.array([[1.0, -1.0, 0.0, 0.0], [0.0, 0.0, 2.0, -2.0]])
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
         "For each R, the best t is mu_x - R mu_p. With that t, each residual is x_i' - R p_i'. Only R remains."),
        ("What is W, and how does its SVD give the rotation?",
         "W = sum_i x_i' p_i'^T, the cross-covariance of the pairs. With W = U S V^T, the best rotation is U V^T if det(U V^T) = +1."),
        ("Why is t not simply mu_x - mu_p?",
         "R turns the whole plane about the origin, mu_p too. So t starts from the turned centroid: t = mu_x - R mu_p."),
        ("When does U V^T mirror, and what does the guard do?",
         "When det W < 0, for example for points near one line with noise. diag(1, det(U V^T)) flips the second singular direction."),
        ("In 2D, how do you get the best rotation angle from W without an SVD?",
         "phi = atan2(W21 - W12, W11 + W22). It maximizes tr(R(phi) W^T) = (W11 + W22) cos phi + (W21 - W12) sin phi."),
        ("Why does the ICP error never rise, and why can ICP still fail?",
         "The SVD step and the new pairing each can only lower the error (Besl and McKay 1992). From a far start, ICP stops in a local minimum."),
    ]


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
        run = icp_walls(start_scan(alpha, d), wall_model(), 30)
        assert np.all(np.diff(run["rmse"]) <= 1e-12)
        largest, settled = rmse_summary(run["rmse"])
        assert largest <= 1e-12 and run["rmse"][settled] <= run["rmse"][-1] + 1e-3
        assert settled == 0 or run["rmse"][settled - 1] > run["rmse"][-1] + 1e-3
        # The true correction of icp_errors undoes the start error exactly.
        undone = rot(-alpha) @ start_scan(alpha, d) - rot(-alpha) @ np.array([[d], [0.0]])
        assert np.allclose(undone, start_scan(0.0, 0.0), atol=1e-12)
    run = icp_walls(start_scan(10.0, 0.5), wall_model(), 30)
    angle_error, shift_error = icp_errors(10.0, 0.5, run["R"], run["t"])
    assert angle_error < 1.0 and shift_error < 0.1


@app.function
def test_batched_basin_matches_single_runs():
    # The basin runs all starts as one stack. Single runs of the same starts must agree.
    alphas, angle_error, shift_error = basin(1.0, 15)
    for i in [0, 18, 30, 36, 44, 60]:
        run = icp_walls(start_scan(alphas[i], 1.0), wall_model(), 15)
        a, s = icp_errors(alphas[i], 1.0, run["R"], run["t"])
        assert abs(a - angle_error[i]) < 1e-6 and abs(s - shift_error[i]) < 1e-6
    # The summary: the count of converged starts and the run of them around 0 degrees.
    limit = converged_limit_deg()
    count, (lo, hi) = basin_summary(alphas, angle_error)
    assert count == int(np.sum(angle_error < limit))
    inside = (alphas >= lo) & (alphas <= hi)
    assert np.all(angle_error[inside] < limit) and lo <= 0.0 <= hi
    assert angle_error[alphas == lo - 5.0][0] >= limit and angle_error[alphas == hi + 5.0][0] >= limit


@app.function
def test_teach_back_numbers():
    X, P = teach_back_pairs()
    fit = svd_align(X, P)
    assert np.allclose(fit["mu_p"], [0.0, 0.0]) and np.allclose(fit["mu_x"], [3.0, 1.0])
    assert np.allclose(fit["W"], [[0.0, -8.0], [2.0, 0.0]], atol=1e-12)
    assert np.allclose(fit["S"], [8.0, 2.0]) and float(fit["d"]) == 1.0
    assert abs(angle_of(fit["R"]) - 90.0) < 1e-12 and abs(best_turns_2d(fit["W"])[0] - 90.0) < 1e-12
    assert np.allclose(fit["t"], [3.0, 1.0], atol=1e-12)
    assert np.allclose(rot(90.0) @ P + np.array([[3.0], [1.0]]), X, atol=1e-12)


@app.cell
def _():
    import marimo as mo
    from wigglystuff import ObservablePlot, TangleLatex

    # Role palette of interactive_math/curriculum.json: one color for each role, in every notebook.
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
    | `rigid_transform_svd`: $W$, its SVD, the guard and $t$ | [`sheet10_icp/solution.py`](../../mobile_robotics/sheet10_icp/solution.py) |
    | The same functions for you to fill in | [`sheet10_icp/exercise.py`](../../mobile_robotics/sheet10_icp/exercise.py) |
    | `l_shape`, the ICP loop `icp_sheet` and the SVD forms `svd_fit` | [`sheet10_icp/helpers.py`](../../mobile_robotics/sheet10_icp/helpers.py) |
    | Tests of the SVD step, the guard and the proof of Ex 3 | [`sheet10_icp/tests/test_sheet10.py`](../../mobile_robotics/sheet10_icp/tests/test_sheet10.py) |

    Notation: $p_i$ is point $i$ of the current scan $P$, and $x_i$ is its partner in the reference scan $X$.
    A prime marks a centred point: $x_i' = x_i - \mu_x$ and $p_i' = p_i - \mu_p$, with the centroids $\mu_x$ and $\mu_p$.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Known pairs: centre, correlate, decompose

    Each point $p_i$ of scan $P$ has a known partner $x_i$ in scan $X$.
    The robot wants the rotation $R$ and the translation $t$ with the least error $\sum_i \lVert x_i - R\,p_i - t \rVert^2$.
    First it subtracts the centroids. The translation then drops out, and only $R$ remains.
    The cross-covariance $W = \sum_i x_i'\,p_i'^\top$ collects how the centred points of $X$ follow those of $P$.
    Its singular value decomposition $W = U\,\Sigma\,V^\top$ gives the best rotation $\hat R = U\,V^\top$.
    Last, $\hat t = \mu_x - \hat R\,\mu_p$ moves the turned centroid of $P$ onto the centroid of $X$.
    Deck `18-icp` pages 6 to 10 of the Freiburg course (private copy) show these steps.
    Arun, Huang and Blostein (1987) published the SVD solution.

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
                r" + \big(\note{ntx}{\tangle{tx}},\ \note{nty}{\tangle{ty}}\big)^\top + \varepsilon_i \\[8pt]"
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
                "nsig": {"text": "noise of each point of $X$", "side": "bottom"},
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
                Plot.arrow(shift, { x1: "x1", y1: "y1", x2: "x2", y2: "y2", stroke: "#246bce", strokeWidth: 3 }),
                Plot.dot(mup, { x: "x", y: "y", fill: "#999999", r: 6, symbol: "diamond" }),
                Plot.dot(mux, { x: "x", y: "y", fill: "#147a68", r: 6, symbol: "diamond" }),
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

                        $\hat R = U\,V^\top = R({num(theta_hat, 1)}^\circ)$. The true turn is ${_v["theta"]:.0f}^\circ$.

                        $\hat t = \mu_x - \hat R\,\mu_p = ({num(_t[0])}, {num(_t[1])})$. The true shift is $({_v["tx"]:.1f}, {_v["ty"]:.1f})$.
                        The moved points miss $X$ by ${rmse_one:.3f}$ m (RMSE).

                        Gray: scan $P$ and its centroid $\mu_p$. Teal: scan $X$ and $\mu_x$. Blue rings: $\hat R\,p_i + \hat t$.
                        The dashed blue arc turns $\mu_p$ about the origin by $\hat R$. The solid blue arrow $\hat t$ then reaches $\mu_x$.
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
    **Analogy.** Two transparent sheets show the same L. First lay the two centroids on top of each other.
    Then only one turn remains to find, and $W$ tells you which turn.

    **Do.** Predict first, then drag to check:

    1. Drag $t_x$ and $t_y$. Do the entries of $W$ change?
    2. Set the noise $\sigma_\varepsilon$ to $0$. Which $\hat\theta$ do you expect for each true turn?
    3. Set the shift to $(0, 0)$ and keep a large turn. Is $\hat t$ equal to $\mu_x - \mu_p$?

    **Observe.** Now $\hat\theta - \theta = {num(float(wrap_deg(theta_hat - _v["theta"])), 2)}^\circ$.
    Here $\mu_x - \mu_p = ({num(_naive[0])}, {num(_naive[1])})$, while $\hat t = ({num(_t[0])}, {num(_t[1])})$.
    The two agree only for a zero turn, because $\hat R$ also turns $\mu_p$.
    The spread $S = \sum_i p_i'\,p_i'^\top$ of scan $P$ has the eigenvalues ${_lam[0]:.1f}$ and ${_lam[1]:.1f}$.
    Without noise $W = R\,S$, so the singular values equal these eigenvalues. Now they are ${fit_one["S"][0]:.1f}$ and ${fit_one["S"][1]:.1f}$.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. The guard: a rotation, never a mirror

    $U\,V^\top$ is the best orthogonal matrix. Orthogonal matrices include mirrors with the determinant $-1$.
    No robot can mirror its scan, so a mirror is a wrong answer.
    The guard $\hat R = U \operatorname{diag}\big(1, \det(U V^\top)\big)\,V^\top$ flips the second singular direction when $U\,V^\top$ mirrors.
    Then $\hat R$ is the best rotation. Umeyama (1991) proved this for each dimension.
    For a true rigid motion, a mirror can win only if noise beats the spread across the main line.
    A scan of one straight wall is the common case: its points lie almost on one line.
    Here scan $P$ holds the points of one wall with the roughness $w$. Scan $X$ shows the same wall, turned and noisy.
    The plots show the centred scans, because only $W$ decides the rotation.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, TangleLatex, UNCERTAINTY, mo):
    wall = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"p_i &= \big(s_i,\ \note{nw}{\tangle{w}}\,z_i\big), \quad "
                rf"x_i = R({wall_turn_deg():.0f}^\circ)\,p_i + \note{{ns}}{{\tangle{{sigma}}}}\,\varepsilon_i \\[8pt]"
                r"\hat R &= U \operatorname{diag}\big(1, \det(U V^\top)\big)\,V^\top \quad \text{in draw } \note{nk}{\tangle{k}}"
                r"\end{aligned}"
            ),
            parameters={
                "w": {"value": 0.02, "min_value": 0.01, "max_value": 0.5, "step": 0.01, "digits": 2, "color": MODEL},
                "sigma": {"value": 0.1, "min_value": 0.01, "max_value": 0.3, "step": 0.01, "digits": 2, "color": UNCERTAINTY},
                "k": {"value": 0, "min_value": 0, "max_value": 199, "step": 1, "digits": 0, "color": DATA},
            },
            notes={
                "nw": {"text": "roughness of the wall across it", "side": "top"},
                "ns": {"text": "noise of each point of $X$", "side": "top"},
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
    _ws = np.round(np.arange(0.01, 0.5001, 0.01), 2)
    _curve = [{"w": float(_w), "share": mirror_share(_w, _v["sigma"])} for _w in _ws]
    _before = _curve if _v0["sigma"] == _v["sigma"] else [{"w": float(_w), "share": mirror_share(_w, _v0["sigma"])} for _w in _ws]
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
                Plot.arrow(unguarded, { x1: 0, y1: 0, x2: "x", y2: "y", stroke: "#222222", strokeWidth: 2, strokeDasharray: "5,4" }),
                Plot.arrow(guarded, { x1: 0, y1: 0, x2: "x", y2: "y", stroke: "#246bce", strokeWidth: 2.5 }),
                Plot.text(tagsGuarded, { x: "x", y: "y", text: "label", fill: "#246bce", fontSize: 13, fontWeight: "bold",
                                         stroke: "white", strokeWidth: 4, paintOrder: "stroke" }),
                Plot.text(tagsPlain, { x: "x", y: "y", text: "label", fill: "#222222", fontSize: 13, fontWeight: "bold",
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
                In draw $k = {_k}$, $\det W = {_det_w:.4f}$ and $\det(U V^\top) = {float(wall_fit["d"]):+.0f}$. {_verdict}
                The guarded $\hat R$ turns by ${num(angle_of(wall_fit["R"]), 2)}^\circ$. The true turn is ${wall_turn_deg():.0f}^\circ$.
                Over all {len(_X)} draws, $U\,V^\top$ mirrors in ${100 * wall_share:.1f}$ % of them.

                Gray: scan $P$. Teal: scan $X$. Blue rings: $\hat R\,p_i'$. Blue arrows: the frame turned by $\hat R$.
                Dashed black arrows: the frame under $U\,V^\top$. Pink: the share of mirrors for each $w$ at this $\sigma$.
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
        _winner = rf"Here the mirror fits better, but only by $4\sigma_2 / N = {_gain:.5f}$ m², with $N = {_n}$."
    else:
        _winner = rf"Here the rotation fits better, by $4\sigma_2 / N = {_gain:.5f}$ m², with $N = {_n}$."
    mo.md(rf"""
    **Analogy.** A pencil and its mirror image look the same, because a thin line has no left and no right side.
    A scan of one thin wall is such a pencil.

    **Do.** Predict first, then drag to check:

    1. Set $w = 0.5$. How often will $U\,V^\top$ mirror? Read the pink curve.
    2. Double $\sigma$. Does the pink curve move to the left or to the right?
    3. Drag $k$ through the draws. In a mirrored draw, which frame keeps $e_2$ a quarter turn counterclockwise from $e_1$?

    **Observe.** In draw ${_k}$ the singular values are $\sigma_1 = {_s1:.2f}$ and $\sigma_2 = {_s2:.4f}$.
    The best rotation leaves the mean squared error ${_e_rot:.5f}$ m², the best mirror ${_e_mir:.5f}$ m².
    {_winner} A thin wall makes $\sigma_2$ small, so this gap shrinks.
    Over all draws, $U\,V^\top$ takes the mirror in ${100 * wall_share:.1f}$ % of them.
    With the guard, the largest turn error over all draws is ${_worst:.2f}^\circ$.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(rf"""
    ## 3. Unknown pairs: ICP guesses, aligns, repeats

    Real scans come without pairs. ICP (iterative closest point) guesses them: each scan point takes the closest point of the reference.
    One SVD step from sections 1 and 2 then moves the scan, and ICP guesses again.
    Here the reference is a map of the two walls of the L. The scan holds the {l_shape().shape[1]} points of the L of sheet 10, with noise.
    Besl and McKay (1992) proved that no iteration raises the error. Still, a far start can end in a wrong pose.
    Deck `18-icp` pages 12 and 13 show the loop. Sheet 10 pairs points with points, and `scan_match` uses a KD-tree.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, STATE, TangleLatex, mo):
    loop = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"p_i^{(0)} &= R(\note{na}{\tangle{alpha}}^\circ)\,p_i + \big(\note{nd}{\tangle{d}},\ 0\big)^\top \\[6pt]"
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
    icp_run = icp_walls(start_scan(_v["alpha"], _v["d"]), _walls, _n)
    icp_err = [float(e) for e in icp_errors(_v["alpha"], _v["d"], icp_run["R"], icp_run["t"])]
    sweep = basin(_v["d"], _n)
    _same = _v0["d"] == _v["d"] and _n0 == _n
    _sweep0 = sweep if _same else basin(_v0["d"], _n0)
    _run0 = icp_run if (_same and _v0["alpha"] == _v["alpha"]) else icp_walls(start_scan(_v0["alpha"], _v0["d"]), _walls, _n0)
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
            x: { domain: [0, nmax], label: "iteration k" },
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
            "limit": converged_limit_deg(),
            "alpha": float(_v["alpha"]),
            "now": [{"a": float(_a), "e": max(float(_e), _floor)} for _a, _e in zip(sweep[0], sweep[1])],
            "before": [{"a": float(_a), "e": max(float(_e), _floor)} for _a, _e in zip(_sweep0[0], _sweep0[1])],
        },
        width=440,
        height=200,
    )
    _count, _run = basin_summary(sweep[0], sweep[1])
    if _run is None:
        _around = "The start at $0^\\circ$ itself fails at this shift."
    else:
        _around = rf"Around $0^\circ$, the basin reaches from ${_run[0]:.0f}^\circ$ to ${_run[1]:.0f}^\circ$."
    mo.vstack(
        [
            loop,
            mo.hstack([_scene, mo.vstack([_rmse_plot, _basin_plot], gap=0.4)], justify="start", gap=1, align="center"),
            mo.md(
                rf"""
                From $\alpha = {_v["alpha"]:.0f}^\circ$ and $d = {_v["d"]:.1f}$ m, ICP ends after $n = {_n}$ iterations.
                The angle error is ${icp_err[0]:.2f}^\circ$, and the shift error is ${icp_err[1]:.3f}$ m.
                The RMSE to the walls fell from ${icp_run["rmse"][0]:.3f}$ m to ${icp_run["rmse"][-1]:.3f}$ m.
                Of the {len(sweep[0])} start angles, {_count} end with an angle error below ${converged_limit_deg():g}^\circ$ after $n$ iterations. {_around}

                Dark gray: the walls. Light gray: the start scan. Blue: the scan after $n$ iterations and the path of its centroid.
                Teal: the last pairs. Orange: the RMSE per iteration (top) and the final angle error per start angle (bottom).
                Blue line: your start angle. Dashed gray: the orange curves before your last drag.
                """
            ),
        ],
        gap=0.6,
    )
    return (icp_run,)


@app.cell(hide_code=True)
def _(icp_run, mo):
    _tol = 1e-3
    _largest, _settled = rmse_summary(icp_run["rmse"], tol=_tol)
    mo.md(rf"""
    **Analogy.** A key that sits almost straight slides into its lock with small nudges.
    Turned the wrong way round, the same nudges only jam it.

    **Do.** Predict first, then drag to check:

    1. From $\alpha = 30^\circ$, how many iterations does ICP need? Drag $n$ up from $1$ and watch the RMSE.
    2. What is the largest start angle that still converges? Drag $\alpha$ and read the lower plot.
    3. Shift the start with $d$. Does the basin shrink, or does it only move?

    **Observe.** The RMSE never rises: its largest change from one iteration to the next is ${num(1000.0 * _largest, 3)}$ mm.
    It comes within ${1000.0 * _tol:g}$ mm of its final value after ${_settled}$ iterations.
    A failed start still ends with a falling RMSE. ICP then sits in a local minimum: the wrong pose fits the walls locally.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation 1: the best translation for a fixed rotation": mo.md(r"""
            Fix $R$ and look at $E(t) = \sum_i \lVert x_i - R\,p_i - t \rVert^2$. Its gradient in $t$ is $-2\sum_i (x_i - R\,p_i - t)$.
            Set it to zero: $N\,t = \sum_i x_i - R \sum_i p_i$, so $t = \mu_x - R\,\mu_p$.
            Insert this $t$. Each residual becomes $x_i - R\,p_i - t = x_i' - R\,p_i'$, so only the centred points remain.
            `test_translation_is_a_stationary_point_by_finite_differences` checks the slope in $\theta$, $t_x$ and $t_y$ with central differences.
            """),
            "Derivation 2: the rotation from the SVD, and the guard": mo.md(r"""
            A rotation keeps lengths: $\lVert R\,p_i' \rVert = \lVert p_i' \rVert$. Expand the centred error:

            $$\sum_i \lVert x_i' - R\,p_i' \rVert^2 = \sum_i \big(\lVert x_i' \rVert^2 + \lVert p_i' \rVert^2\big) - 2\operatorname{tr}\big(R\,W^\top\big).$$

            So the best rotation makes $\operatorname{tr}(R\,W^\top)$ as large as possible. Insert $W = U\,\Sigma\,V^\top$ and $Z = U^\top R\,V$:

            $$\operatorname{tr}(R\,W^\top) = \operatorname{tr}(R\,V\,\Sigma\,U^\top) = \operatorname{tr}(Z\,\Sigma) = \sigma_1 z_{11} + \sigma_2 z_{22}.$$

            $Z$ is orthogonal, so $z_{11} \le 1$ and $z_{22} \le 1$. The choice $Z = I$ reaches the bound and gives $R = U\,V^\top$.
            A rotation $R$ has $\det Z = \det(U V^\top)$. If that is $-1$, the choice $Z = I$ is not allowed.
            Then the best $Z$ is $\operatorname{diag}(1, -1)$ with the trace $\sigma_1 - \sigma_2$.
            Both cases give $\hat R = U \operatorname{diag}\big(1, \det(U V^\top)\big)\,V^\top$ with the trace $\sigma_1 + \det(U V^\top)\,\sigma_2$.
            Without noise $W = R\,S$ with the symmetric spread $S = Q\,\Lambda\,Q^\top$. Then $U = R\,Q$ and $V = Q$, so $U\,V^\top = R$.
            `test_svd_rotation_beats_every_angle_of_a_fine_scan` compares $\hat R$ with a scan over 36,000 angles.
            `test_noise_free_pairs_return_the_true_motion` checks the noise-free case.
            """),
            "Derivation 3: in 2D, one angle and two curves": mo.md(r"""
            Write $R = R(\varphi)$. Then $\operatorname{tr}\big(R(\varphi)\,W^\top\big) = (W_{11} + W_{22})\cos\varphi + (W_{21} - W_{12})\sin\varphi$.
            This peaks at $\varphi^* = \operatorname{atan2}(W_{21} - W_{12},\ W_{11} + W_{22})$, without an SVD.
            The peak is $\sqrt{\lVert W \rVert_F^2 + 2\det W}$. A mirror $R(\varphi)\operatorname{diag}(1, -1)$ peaks at $\sqrt{\lVert W \rVert_F^2 - 2\det W}$.
            With $\sigma_1^2 + \sigma_2^2 = \lVert W \rVert_F^2$ and $\sigma_1 \sigma_2 = |\det W|$, the two peaks are $\sigma_1 \pm \sigma_2$.
            So the mirror wins exactly when $\det W < 0$, and $\det(U V^\top)$ is the sign of $\det W$.
            The mirror then lowers the mean squared error by $4\sigma_2 / N$.
            `test_two_dimensional_closed_form_and_the_sign_rule` and `test_least_errors_match_a_scan_over_rotations_and_mirrors` check this.
            `test_mirror_share_counts_negative_determinants` counts the mirrors with $\det W$ alone.
            """),
            "Derivation 4: ICP never raises the error": mo.md(r"""
            Let $e_k$ be the mean squared distance from the scan points to their closest wall points after $k$ iterations.
            The SVD step gives the least error for these fixed pairs. Doing nothing is one candidate, so the error cannot rise.
            Then each point picks its closest wall point again. A closer partner can only lower the distance.
            So $e_{k+1} \le e_k$ (Besl and McKay, 1992). The error falls to a local minimum, not always to the global one.
            `test_icp_error_never_rises` checks this from several starts. `test_closest_wall_point_matches_a_dense_sampling` checks the pairing step.
            `test_batched_basin_matches_single_runs` checks that the basin plot runs the same loop.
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

                    `test_teach_back_numbers` checks every number here.
                    """)
                }
            ),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread section 1 and derivations 1 to 3.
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
