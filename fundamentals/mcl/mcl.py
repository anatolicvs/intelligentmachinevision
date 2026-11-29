"""Stage 6: Monte Carlo localization, the particle filter on a map (L09 p20-34, p65-66; L15 p31-36).

Plain words. Keep N guesses of the pose (particles). Each step:

    1. move    each particle with the odometry motion model (proposal, L09 p26)
    2. weight  each particle with the sensor model: w_i <- w_i * p(z | x_i, m)  (importance weight, L09 p22)
    3. resample when n_eff < N/2 (L15 p35), or every step (L09 p21)
    4. inject  random particles, so the filter can recover from a kidnap (L09 p66)

Global localization starts with particles all over the free map. Position tracking starts near the truth.
The kidnapped robot is moved to another place without notice (L09 p65).

Two injection rules (L09 p66):
    fixed      each step, each particle becomes a random pose with chance `inject_rate`
    augmented  that chance is max(0, 1 - w_fast / w_slow), where w_slow and w_fast are slow and fast
               moving averages of the measurement likelihood (Thrun, Burgard, Fox 2005, Table 8.3).
               A sudden fall of the likelihood means "the estimate is wrong", as L09 p66 says.

Ours, not in the course:
    - Injected particles get the weight 1/N. In expectation the belief becomes (1 - p) bel + p uniform.
    - The likelihood for w_slow, w_fast is the predictive likelihood sum_i w_i p(z | x_i), per beam
      (geometric mean over the beams). Without the per-beam root, 30 beams give numbers like 1e-40.
    - w_slow and w_fast start at the first likelihood, not at 0, so there is no warm-up.
    - map_consistent: particles in obstacles or outside the region get weight 0. This is the approximation
      p(x' | u, x, m) ~ eta p(x' | m) p(x' | u, x) of L06 p44-45 (the slide warns that it is not exact).
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field

import numpy as np
from scipy.special import logsumexp

from fundamentals.mcl import motion, resampling, sensor_models
from fundamentals.mcl import world as W


@dataclass(frozen=True)
class MCLConfig:
    n_particles: int = 1000
    sensor: str = "lf"  # "lf" (likelihood field) or "beam"
    resampler: str = "systematic"  # multinomial | stratified | systematic | residual
    gating: str = "neff"  # "always" or "neff"
    neff_threshold: float = 0.5  # resample when n_eff < threshold * N (L15 p35)
    injection: str = "none"  # "none" | "fixed" | "augmented"
    inject_rate: float = 0.01
    alpha_slow: float = 0.05
    alpha_fast: float = 0.5
    alpha: tuple = motion.ALPHA_SHEET06  # odometry noise of the filter (sheet 06 Ex 2a)
    n_beams: int = 30
    map_consistent: bool = True
    sensor_params: dict = field(default_factory=dict)


def circular_mean(theta, w) -> float:
    return float(np.arctan2(np.sum(w * np.sin(theta)), np.sum(w * np.cos(theta))))


def estimate(particles: np.ndarray, w: np.ndarray, radius: float = 1.0) -> np.ndarray:
    """Pose estimate: the weighted mean of the particles near the heaviest 1 m x 1 m bin.

    The plain weighted mean is wrong for a belief with two modes (it lies between them).
    """
    xy = particles[:, :2]
    key = np.floor(xy / radius).astype(np.int64)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.ravel()
    mass = np.bincount(inv, weights=w)
    best = inv == int(np.argmax(mass))
    center = np.average(xy[best], axis=0, weights=w[best] + 1e-300)
    near = np.linalg.norm(xy - center, axis=1) < radius
    ww = w[near] + 1e-300
    return np.array([*np.average(xy[near], axis=0, weights=ww), circular_mean(particles[near, 2], ww)])


class MCL:
    def __init__(self, cfg: MCLConfig, grid: W.Grid, scanner: W.Scanner, rng: np.random.Generator):
        self.cfg, self.grid, self.scanner, self.rng = cfg, grid, scanner, rng
        params = {"max_range": scanner.max_range, **cfg.sensor_params}
        self.model = sensor_models.SENSOR_MODELS[cfg.sensor](**params)
        b = scanner.n_beams
        self.beam_idx = np.unique(np.linspace(0, b, min(cfg.n_beams, b), endpoint=False).astype(int))
        self.angles = scanner.angles[self.beam_idx]
        self.resample_fn = resampling.RESAMPLERS[cfg.resampler]
        self.particles = np.zeros((cfg.n_particles, 3))
        self.w = np.full(cfg.n_particles, 1.0 / cfg.n_particles)
        self.w_slow = self.w_fast = None

    def init_global(self) -> None:
        self.particles = self.grid.random_free_poses(self.rng, self.cfg.n_particles)
        self.w[:] = 1.0 / self.cfg.n_particles

    def init_tracking(self, pose, std_xy: float = 0.2, std_theta: float = 0.1) -> None:
        n = self.cfg.n_particles
        noise = self.rng.standard_normal((n, 3)) * np.array([std_xy, std_xy, std_theta])
        self.particles = np.asarray(pose, float) + noise
        self.particles[:, 2] = motion.wrap_angle(self.particles[:, 2])
        self.w[:] = 1.0 / n

    def step(self, u, z) -> dict:
        cfg, n = self.cfg, self.cfg.n_particles
        t0 = time.perf_counter()
        # 1. move (proposal)
        self.particles = motion.sample_motion_model_odometry(self.rng, self.particles, u, cfg.alpha)
        t1 = time.perf_counter()
        # 2. weight
        loglik = self.model.log_likelihood(self.grid, self.particles, z[self.beam_idx], self.angles)
        reset = False
        if cfg.map_consistent:
            ok = self.grid.in_region(self.particles[:, 0], self.particles[:, 1])
            if not ok.any():  # ours: no particle fits the map, so the filter is lost. Start again globally.
                reset = True
                self.init_global()
                loglik = self.model.log_likelihood(self.grid, self.particles, z[self.beam_idx], self.angles)
            else:
                loglik = np.where(ok, loglik, -np.inf)
        t2 = time.perf_counter()
        logw = np.log(np.maximum(self.w, 1e-300)) + loglik
        log_pred = float(logsumexp(logw))  # log sum_i w_i p(z | x_i): predictive likelihood of z
        self.w = np.exp(logw - logw.max())
        self.w /= self.w.sum()
        est = estimate(self.particles, self.w)
        neff = resampling.n_eff(self.w)
        # 3. resample
        resampled, unique, var_counts = False, n, 0.0
        if cfg.gating == "always" or neff < cfg.neff_threshold * n:
            var_counts = float(resampling.count_variance(self.w, cfg.resampler).sum())
            idx = self.resample_fn(self.rng, self.w)
            unique = int(np.unique(idx).size)
            self.particles = self.particles[idx]
            self.w = np.full(n, 1.0 / n)
            resampled = True
        t3 = time.perf_counter()
        # 4. inject
        ell = np.exp(log_pred / len(self.beam_idx))
        p_inject = 0.0
        if cfg.injection == "fixed":
            p_inject = cfg.inject_rate
        elif cfg.injection == "augmented":
            if self.w_slow is None:
                self.w_slow = self.w_fast = ell
            self.w_slow += cfg.alpha_slow * (ell - self.w_slow)
            self.w_fast += cfg.alpha_fast * (ell - self.w_fast)
            p_inject = max(0.0, 1.0 - self.w_fast / self.w_slow)
        n_injected = 0
        if p_inject > 0.0:
            new = self.rng.random(n) < p_inject
            n_injected = int(new.sum())
            if n_injected:
                self.particles[new] = self.grid.random_free_poses(self.rng, n_injected)
                self.w[new] = 1.0 / n
                self.w /= self.w.sum()
        return {"estimate": est, "n_eff": neff, "resampled": resampled, "unique": unique, "var_counts": var_counts,
                "p_inject": p_inject, "n_injected": n_injected, "lik_per_beam": float(ell), "reset": reset,
                "t_motion": t1 - t0, "t_sensor": t2 - t1, "t_resample": t3 - t2}


# --- scenarios: world + ground truth + scans -----------------------------------------------------

@dataclass
class Scenario:
    grid_map: W.Grid  # what the filter knows
    grid_true: W.Grid  # where the scanner measures (may hold unmapped obstacles)
    scanner: W.Scanner
    true_poses: np.ndarray  # (T + 1, 3)
    odometry: np.ndarray  # (T, 3)
    scans: np.ndarray  # (T, n_beams): scan after step t
    kidnap_at: int | None = None
    people: np.ndarray | None = None
    redraws: int = 0


def make_scenario(seed: int, world: str = "office", n_steps: int = 150, n_people: int = 0,
                  kidnap_at: int | None = None, scanner: W.Scanner | None = None,
                  alpha_true=(0.05, 0.05, 0.05, 0.05), cone: bool = False) -> Scenario:
    """Draw a route, drive it, put unmapped people, measure scans. All randomness from `seed`."""
    rng = np.random.default_rng(seed)
    if world == "office":
        grid = W.office_world()
        scanner = scanner or W.Scanner()
        step_len = 0.2

        def route():
            return W.random_route(rng, n_nodes=60)
    elif world == "lime":
        grid = W.lime_room_world(include_cone=False)
        scanner = scanner or W.Scanner(n_beams=360, max_range=3.5, sigma=0.03, p_random=0.01)
        step_len = 0.1
        base = W.lime_route()

        def route():
            k = int(rng.integers(len(base)))
            r = base[k:] + base[:k]
            return r if rng.random() < 0.5 else r[::-1]
    else:
        raise ValueError(world)

    if kidnap_at is None:
        traj = W.follow_route(rng, grid, route(), alpha_true, n_steps, step_len)
        poses, odo, redraws = traj.true_poses, traj.odometry, traj.resampled_noise
    else:
        a = W.follow_route(rng, grid, route(), alpha_true, kidnap_at, step_len)
        while True:  # the second route must start far from the kidnap place
            r2 = route()
            if np.hypot(*(np.asarray(r2[0]) - a.true_poses[-1, :2])) > 3.0:
                break
        b = W.follow_route(rng, grid, r2, alpha_true, n_steps - kidnap_at - 1, step_len,
                           start_heading=float(rng.uniform(-np.pi, np.pi)))
        poses = np.vstack([a.true_poses, b.true_poses])
        odo = np.vstack([a.odometry, np.zeros((1, 3)), b.odometry])  # the kidnap step reports no motion
        redraws = a.resampled_noise + b.resampled_noise

    grid_true = grid
    people = np.zeros((0, 2))
    if n_people:
        people = W.place_people(rng, grid, n_people, poses[:, :2])
        grid_true = grid.with_obstacles(W.box_mask(grid, people, 0.4), name=grid.name + "+people")
    if cone:
        grid_true = W.lime_room_world(include_cone=True) if world == "lime" else grid_true
    scans = np.stack([scanner.measure(rng, grid_true, p) for p in poses[1:]])
    return Scenario(grid, grid_true, scanner, poses, odo, scans, kidnap_at, people, redraws)


def pose_errors(est: np.ndarray, truth: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pos = np.linalg.norm(est[:, :2] - truth[:, :2], axis=1)
    ang = np.abs(motion.wrap_angle(est[:, 2] - truth[:, 2]))
    return pos, ang


@dataclass(frozen=True)
class Thresholds:
    pos: float = 0.2  # m
    ang: float = np.deg2rad(10.0)  # rad
    final_window: int = 10  # success: the last 10 steps are all within the thresholds
    lost: float = 1.0  # m


def run_filter(cfg: MCLConfig, sc: Scenario, filter_seed: int, init: str = "global",
               thr: Thresholds = Thresholds(), keep_particles_at=()) -> dict:
    """Run the filter on a scenario. Returns per-step arrays and summary numbers."""
    rng = np.random.default_rng(filter_seed)
    f = MCL(cfg, sc.grid_map, sc.scanner, rng)
    if init == "global":
        f.init_global()
    else:
        f.init_tracking(sc.true_poses[0])
    T = len(sc.odometry)
    est = np.zeros((T, 3))
    logs = {k: np.zeros(T) for k in ("n_eff", "unique", "var_counts", "p_inject", "n_injected", "lik_per_beam",
                                     "reset", "t_motion", "t_sensor", "t_resample")}
    resampled = np.zeros(T, dtype=bool)
    snapshots = {-1: f.particles.copy()} if -1 in keep_particles_at else {}
    for t in range(T):
        info = f.step(sc.odometry[t], sc.scans[t])
        est[t] = info["estimate"]
        resampled[t] = info["resampled"]
        for k in logs:
            logs[k][t] = info[k]
        if t in keep_particles_at:
            snapshots[t] = f.particles.copy()
    pos, ang = pose_errors(est, sc.true_poses[1:])
    ok = (pos < thr.pos) & (ang < thr.ang)
    # first step from which the filter stays within the thresholds until the end
    bad = np.nonzero(~ok)[0]
    t_conv = 0 if bad.size == 0 else (int(bad[-1]) + 1 if bad[-1] + 1 < T else None)
    start = 0 if sc.kidnap_at is None else sc.kidnap_at
    return {
        "est": est, "pos_err": pos, "ang_err": ang, "ok": ok, "resampled": resampled, "snapshots": snapshots, **logs,
        "success": bool(ok[-thr.final_window:].all()),
        "t_converge": None if t_conv is None else max(0, t_conv - start),
        "lost_end": bool(pos[-thr.final_window:].max() > thr.lost),
        "config": asdict(cfg),
    }
