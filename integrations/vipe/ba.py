"""A small dense bundle adjustment in the form of ViPE.

Own implementation from the ViPE paper (Huang et al., arXiv 2508.10934, Section 3.2, Eq. 1, 2 and 4). No upstream code.
The unknowns are the same as in ViPE: one pose for each keyframe, one disparity for each grid pixel of each keyframe,
and one focal length for the video. The energy has two of the three terms of Eq. 1:

  e_dense: for each edge (i, j) and pixel u, w[u] * || Pi_f(T_j T_i^-1 Pi_f^-1(u, d_i[u])) - target_ij[u] ||^2
  e_depth: alpha * sum_u (d_i[u] - d_prior_i[u])^2, on disparity as in the code
           (third_party/vipe/vipe/slam/ba/terms.py:265-327).

The solver is Gauss-Newton with Levenberg-Marquardt damping. It removes the disparities with the Schur complement
before it solves for the poses and the focal length, as ViPE does (third_party/vipe/vipe/slam/ba/solver.py:168-186).
A pixel of a moving object gets weight 0, as in ViPE (third_party/vipe/vipe/slam/components/factor_graph.py:307).
The pose update moves rotation and translation separately: R <- exp(w) R, t <- t + v. ViPE uses the SE(3)
exponential (third_party/vipe/vipe/slam/maths/retractor.py:29-31). Both are valid updates for small steps.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from integrations.vipe import camera


@dataclass
class Problem:
    """Measurements of a bundle adjustment. Poses map world to camera."""

    uv: np.ndarray  # (P, 2) grid pixels of each keyframe
    edges: np.ndarray  # (E, 2)
    target: np.ndarray  # (E, P, 2) flow target in frame j
    weight: np.ndarray  # (E, P) confidence; 0 removes a pixel
    cx: float
    cy: float
    disp_prior: np.ndarray | None = None  # (N, P) disparity of the depth network, or None
    alpha: float = 0.0  # weight of the depth prior


@dataclass
class State:
    """The unknowns."""

    R: np.ndarray  # (N, 3, 3)
    t: np.ndarray  # (N, 3)
    disp: np.ndarray  # (N, P)
    f: float

    def copy(self) -> "State":
        return State(self.R.copy(), self.t.copy(), self.disp.copy(), float(self.f))


@dataclass
class Options:
    """Settings of one call of `solve`."""

    iters: int = 20
    free_frames: tuple[int, ...] | None = None  # frames whose pose moves; None: all but frame 0
    active_frames: tuple[int, ...] | None = None  # frames whose edges count; None: all
    optimize_focal: bool = False
    huber: float | None = None  # threshold in pixels; None: plain least squares, the ViPE default
    lam: float = 1e-4  # initial damping
    min_disp: float = 1e-3  # ViPE clamps disparity at 0.001 (buffer.py, bundle_adjustment)


@dataclass
class Report:
    """What `solve` did."""

    cost: list[float] = field(default_factory=list)
    focal: list[float] = field(default_factory=list)
    accepted: int = 0


def residuals(problem: Problem, state: State, edges_mask: np.ndarray | None = None):
    """Residuals of e_dense and the pieces of their Jacobians.

    Returns a dict with the residual r (E, P, 2), the camera points and the Jacobians
    Ji, Jj (E, P, 2, 6) for the pose of frame i and j ([v, w] order), Jd (E, P, 2) for the disparity
    and Jf (E, P, 2) for the focal length.
    """
    edges = problem.edges if edges_mask is None else problem.edges[edges_mask]
    target = problem.target if edges_mask is None else problem.target[edges_mask]
    i, j = edges[:, 0], edges[:, 1]
    f, cx, cy = state.f, problem.cx, problem.cy
    uv = problem.uv
    d = state.disp[i]  # (E, P)
    m = np.stack([(uv[:, 0] - cx) / f, (uv[:, 1] - cy) / f, np.ones(len(uv))], -1)  # (P, 3)
    X_i = m[None] / d[..., None]  # (E, P, 3)
    R_i, t_i, R_j, t_j = state.R[i], state.t[i], state.R[j], state.t[j]
    R_ji = np.einsum("eab,ecb->eac", R_j, R_i)  # R_j R_i^T
    b = X_i - t_i[:, None]  # X_i - t_i
    X_w = np.einsum("eba,epb->epa", R_i, b)  # R_i^T b
    X_j = np.einsum("eab,epb->epa", R_j, X_w) + t_j[:, None]
    x, y, z = X_j[..., 0], X_j[..., 1], X_j[..., 2]
    z_safe = np.where(np.abs(z) < 1e-6, 1e-6, z)
    proj = np.stack([f * x / z_safe + cx, f * y / z_safe + cy], -1)
    r = proj - target

    A = np.zeros(X_j.shape[:-1] + (2, 3))  # d proj / d X_j
    A[..., 0, 0] = f / z_safe
    A[..., 1, 1] = f / z_safe
    A[..., 0, 2] = -f * x / z_safe**2
    A[..., 1, 2] = -f * y / z_safe**2

    Jj = np.zeros(X_j.shape[:-1] + (2, 6))
    Jj[..., :3] = A  # d X_j / d v_j = I
    Jj[..., 3:] = -np.einsum("epab,epbc->epac", A, camera.hat(X_j - t_j[:, None]))  # -[R_j X_w]x
    AR = np.einsum("epab,ebc->epac", A, R_ji)  # A R_j R_i^T
    Ji = np.zeros_like(Jj)
    Ji[..., :3] = -AR  # d X_j / d v_i = -R_j R_i^T
    Ji[..., 3:] = np.einsum("epab,epbc->epac", AR, camera.hat(b))  # R_j R_i^T [X_i - t_i]x
    Jd = np.einsum("epab,epb->epa", AR, -X_i / d[..., None])  # d X_i / d d = -X_i / d
    dXi_df = np.stack([-(uv[:, 0] - cx) / f**2, -(uv[:, 1] - cy) / f**2, np.zeros(len(uv))], -1)
    Jf = np.stack([x / z_safe, y / z_safe], -1) + np.einsum("epab,epb->epa", AR, dXi_df[None] / d[..., None])
    valid = z > 1e-3
    return {"r": r, "Ji": Ji, "Jj": Jj, "Jd": Jd, "Jf": Jf, "valid": valid, "edges": edges}


def _weights(problem: Problem, res: dict, edges_mask: np.ndarray | None, huber: float | None) -> np.ndarray:
    w = problem.weight if edges_mask is None else problem.weight[edges_mask]
    w = w * res["valid"]
    if huber is not None:
        norm = np.linalg.norm(res["r"], axis=-1)
        w = w * np.where(norm <= huber, 1.0, huber / np.maximum(norm, 1e-12))
    return w


def cost(problem: Problem, state: State, opts: Options, edges_mask: np.ndarray | None = None) -> float:
    """Energy of Eq. 1 without the sparse term: 0.5 sum w ||r||^2 + 0.5 alpha sum (d - d_prior)^2."""
    res = residuals(problem, state, edges_mask)
    norm = np.linalg.norm(res["r"], axis=-1)
    w = (problem.weight if edges_mask is None else problem.weight[edges_mask]) * res["valid"]
    if opts.huber is None:
        rho = 0.5 * norm**2
    else:
        k = opts.huber
        rho = np.where(norm <= k, 0.5 * norm**2, k * norm - 0.5 * k**2)
    total = float(np.sum(w * rho))
    if problem.disp_prior is not None and problem.alpha > 0:
        frames = _active(opts, state)
        total += 0.5 * problem.alpha * float(np.sum((state.disp[frames] - problem.disp_prior[frames]) ** 2))
    return total


def _active(opts: Options, state: State) -> np.ndarray:
    n = len(state.R)
    return np.arange(n) if opts.active_frames is None else np.asarray(opts.active_frames)


def normal_equations(problem: Problem, state: State, opts: Options):
    """Build H and g of the Gauss-Newton step, split into a camera block c and a disparity block d.

    Camera block: 6 numbers for each free frame, then the focal length if it is free.
    Disparity block: one number for each pixel of each active frame. Its Hessian is diagonal, because each
    residual holds only one disparity. Returns H_cc, H_cd, h_dd (the diagonal), g_c, g_d and the index maps.
    """
    n, n_pix = state.disp.shape
    active = _active(opts, state)
    edges_mask = np.isin(problem.edges[:, 0], active) & np.isin(problem.edges[:, 1], active)
    free = [k for k in (opts.free_frames if opts.free_frames is not None else range(1, n)) if k in set(active)]
    slot = {k: s for s, k in enumerate(free)}
    n_c = 6 * len(free) + (1 if opts.optimize_focal else 0)
    d_slot = {k: s for s, k in enumerate(active)}
    n_d = len(active) * n_pix

    res = residuals(problem, state, edges_mask)
    w = _weights(problem, res, edges_mask, opts.huber)
    r, Ji, Jj, Jd, Jf = res["r"], res["Ji"], res["Jj"], res["Jd"], res["Jf"]
    edges = res["edges"]

    H_cc = np.zeros((n_c, n_c))
    H_cd = np.zeros((n_c, n_d))
    h_dd = np.zeros(n_d)
    g_c = np.zeros(n_c)
    g_d = np.zeros(n_d)

    for e, (i, j) in enumerate(edges):
        we = w[e]
        blocks = []  # (slice in the camera block, Jacobian (P, 2, k))
        if i in slot:
            blocks.append((slice(6 * slot[i], 6 * slot[i] + 6), Ji[e]))
        if j in slot:
            blocks.append((slice(6 * slot[j], 6 * slot[j] + 6), Jj[e]))
        if opts.optimize_focal:
            blocks.append((slice(n_c - 1, n_c), Jf[e][..., None]))
        dsl = slice(d_slot[i] * n_pix, d_slot[i] * n_pix + n_pix)
        jd = Jd[e]  # (P, 2)
        h_dd[dsl] += we * np.sum(jd * jd, axis=-1)
        g_d[dsl] += we * np.sum(jd * r[e], axis=-1)
        for sa, Ja in blocks:
            g_c[sa] += np.einsum("p,pak,pa->k", we, Ja, r[e])
            H_cd[sa, dsl] += np.einsum("p,pak,pa->kp", we, Ja, jd)
            for sb, Jb in blocks:
                H_cc[sa, sb] += np.einsum("p,pak,pal->kl", we, Ja, Jb)

    if problem.disp_prior is not None and problem.alpha > 0:
        for k in active:
            dsl = slice(d_slot[k] * n_pix, d_slot[k] * n_pix + n_pix)
            h_dd[dsl] += problem.alpha
            g_d[dsl] += problem.alpha * (state.disp[k] - problem.disp_prior[k])
    return H_cc, H_cd, h_dd, g_c, g_d, free, active


def schur_solve(H_cc, H_cd, h_dd, g_c, g_d):
    """Solve [[H_cc, H_cd], [H_dc, diag(h_dd)]] [dc, dd] = -[g_c, g_d] with the Schur complement.

    S = H_cc - H_cd diag(h_dd)^-1 H_dc;  S dc = -g_c + H_cd (g_d / h_dd);  dd = -(g_d + H_dc dc) / h_dd.
    """
    inv = 1.0 / h_dd
    S = H_cc - (H_cd * inv) @ H_cd.T
    rhs = -g_c + H_cd @ (g_d * inv)
    dc = np.linalg.solve(S, rhs) if len(rhs) else np.zeros(0)
    dd = -(g_d + H_cd.T @ dc) * inv
    return dc, dd


def _apply(state: State, dc, dd, free, active, optimize_focal: bool, min_disp: float) -> State:
    new = state.copy()
    for s, k in enumerate(free):
        v, w = dc[6 * s : 6 * s + 3], dc[6 * s + 3 : 6 * s + 6]
        new.R[k] = camera.so3_exp(w) @ state.R[k]
        new.t[k] = state.t[k] + v
    if optimize_focal:
        new.f = float(state.f + dc[-1])
    n_pix = state.disp.shape[1]
    for s, k in enumerate(active):
        new.disp[k] = np.maximum(state.disp[k] + dd[s * n_pix : (s + 1) * n_pix], min_disp)
    return new


def solve(problem: Problem, state: State, opts: Options | None = None, report: Report | None = None) -> State:
    """Levenberg-Marquardt on the energy of Eq. 1 (dense flow term and depth prior)."""
    opts = opts or Options()
    report = report if report is not None else Report()
    lam = opts.lam
    current = cost(problem, state, opts)
    report.cost.append(current)
    report.focal.append(state.f)
    for _ in range(opts.iters):
        H_cc, H_cd, h_dd, g_c, g_d, free, active = normal_equations(problem, state, opts)
        for _attempt in range(8):
            Hc = H_cc + lam * np.diag(np.diag(H_cc)) + 1e-9 * np.eye(len(H_cc))
            hd = h_dd * (1.0 + lam) + 1e-9
            dc, dd = schur_solve(Hc, H_cd, hd, g_c, g_d)
            candidate = _apply(state, dc, dd, free, active, opts.optimize_focal, opts.min_disp)
            new_cost = cost(problem, candidate, opts)
            if np.isfinite(new_cost) and new_cost < current:
                state, current = candidate, new_cost
                lam = max(lam / 3.0, 1e-9)
                report.accepted += 1
                break
            lam *= 10.0
        report.cost.append(current)
        report.focal.append(state.f)
    return state


# ------------------------------------------------------------------------------- ViPE-like driver


@dataclass
class RunResult:
    state: State
    focal_init: float
    focal_history: list[float]
    cost_history: list[float]


def constant_velocity(R_a, t_a, R_b, t_b) -> tuple[np.ndarray, np.ndarray]:
    """Guess of the next pose: half of the last step again, as the ViPE frontend does
    (third_party/vipe/vipe/slam/components/frontend.py:69-74)."""
    R_step = R_b @ R_a.T
    t_step = t_b - R_step @ t_a
    R_half = camera.so3_exp(0.5 * camera.so3_log(R_step))
    # Translation of the half step: solve R_half^2 = R_step; t_half (I + R_half) = t_step.
    t_half = np.linalg.solve(np.eye(3) + R_half, t_step)
    return R_half @ R_b, R_half @ t_b + t_half


def run(
    scene,
    focal_init: float,
    use_prior: bool = True,
    update_prior: bool = True,
    optimize_focal: bool = True,
    mask_dynamic: bool = False,
    huber: float | None = None,
    alpha: float = 50.0,
    frontend_iters: int = 6,
    backend_iters: int = 20,
    init_disp: float = 1.0,
) -> RunResult:
    """Frontend, then backend, as in ViPE (third_party/vipe/vipe/slam/system.py:262-297).

    Frontend: keyframes come in one by one; the focal length stays at its first guess.
    Backend: all keyframes; the focal length is free for the first half of the steps. Then the depth prior is
    computed again for the new focal length, and the second half runs with the focal length fixed
    (third_party/vipe/vipe/slam/components/backend.py:45-63).
    """
    n = scene.cfg.frames
    weight = scene.weight.copy()
    if mask_dynamic:
        i = scene.edges[:, 0]
        weight = weight * ~scene.dynamic[i]
    prior = scene.prior_disp(focal_init) if use_prior else None
    problem = Problem(scene.uv, scene.edges, scene.target, weight, scene.cx, scene.cy, prior, alpha if use_prior else 0.0)
    disp0 = prior.copy() if use_prior else np.full_like(scene.disp, init_disp)
    state = State(np.stack([np.eye(3)] * n), np.zeros((n, 3)), disp0, focal_init)
    report = Report()
    for k in range(1, n):
        if k >= 2:
            state.R[k], state.t[k] = constant_velocity(state.R[k - 2], state.t[k - 2], state.R[k - 1], state.t[k - 1])
        else:
            state.R[k], state.t[k] = state.R[0].copy(), state.t[0].copy()
        if not use_prior:
            state.disp[k] = state.disp[k - 1].mean()  # frontend.py:119-120
        opts = Options(iters=frontend_iters, active_frames=tuple(range(k + 1)), huber=huber)
        state = solve(problem, state, opts, report)
    half = backend_iters // 2
    state = solve(problem, state, Options(iters=half, optimize_focal=optimize_focal, huber=huber), report)
    if use_prior and update_prior and optimize_focal:
        problem.disp_prior = scene.prior_disp(state.f)
    state = solve(problem, state, Options(iters=backend_iters - half, huber=huber), report)
    return RunResult(state, focal_init, report.focal, report.cost)
