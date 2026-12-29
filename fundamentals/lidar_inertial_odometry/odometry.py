"""One odometry cycle after GenZ-LIO: IMU, deskew, voxelize, match, update, map.

    odo = Odometry(Config())
    for each scan: out = odo.register_scan(points, offsets, t_begin, t_end, imu_rows)

Written from the equations of arXiv 2603.16273v3. `Config.metric` and `Config.weighting`
select the baselines that the lesson compares.
"""

# Upstream pointers (cocel-postech/genz-lio at commit 51527d0, folder cpp/genz_lio/core/).
# They help the reader to find the same step there. They are not the origin of this code.
#   GenZLIO.cpp:197-291              one cycle (registerScan)
#   ImuProcessor.cpp:78-122          start at rest: gravity and gyro bias
#   ImuProcessor.cpp:186-212         deskew

import time
from dataclasses import dataclass, field

import numpy as np

from . import eskf, residuals, so3
from .voxel_map import LayeredMap
from .voxelize import ScaleAwareVoxelizer, VoxelizerConfig


@dataclass(frozen=True)
class Config:
    voxelizer: VoxelizerConfig = field(default_factory=VoxelizerConfig)
    metric: str = "hybrid"          # "hybrid": planes and points. "plane": planes only (the PV-LIO baseline)
    weighting: str = "covariance"   # "covariance" (GenZ-LIO), "uniform" (one fixed variance) or "alpha" (GenZ-ICP)
    lambda_po: float = 0.05         # scale of the point variance (paper, Section VI-A)
    use_disc: bool = True           # False removes R_disc
    sigma_uniform: float = 0.05     # m, the one standard deviation of "uniform" and "alpha"
    root: float = 0.5               # m, d_root (paper, Section VI-A)
    levels: int = 2                 # voxel levels: 0.5 and 0.25 m (ours; the upstream octree has up to 4)
    max_points: tuple = (32, 16)   # points that one voxel of each level keeps (ours)
    sigma_num: float = 3.0          # gate of the plane match
    tau_closest: float = 0.5        # m, gate of the point match (the paper gives no number; ours)
    eps_po: float = 1.0e-6          # m, a shorter point residual has no direction and is left out
    max_iterations: int = 4         # upstream Config.hpp:29
    range_sigma: float = 0.04       # m, upstream Config.hpp noise model
    angle_sigma_deg: float = 0.1    # deg, upstream Config.hpp noise model
    init_time: float = 0.5          # s that the sensor must stand still at the start
    imu: eskf.ImuModel = field(default_factory=eskf.ImuModel)


class Odometry:
    def __init__(self, cfg=Config()):
        self.cfg = cfg
        self.voxelizer = ScaleAwareVoxelizer(cfg.voxelizer)
        self.map = LayeredMap(root=cfg.root, levels=cfg.levels, max_points=cfg.max_points)
        self.x = eskf.State()
        self.P = np.diag([1e-6] * 3 + [1e-4] * 3 + [1e-4] * 3 + [1e-6] * 3 + [1e-3] * 3 + [1e-3] * 3)
        self.initialized = False
        self._init_rows = []
        self._last_imu = None
        self._time = None
        self._last_scan_end = None

    # ------------------------------------------------------------------ IMU

    def _initialize(self, imu, t_end):
        """The sensor stands still: the mean gyro value is its bias, the mean force shows gravity."""
        self._init_rows.append(imu)
        rows = np.vstack(self._init_rows)
        if rows[-1, 0] - rows[0, 0] < self.cfg.init_time:
            return False
        mean_force = rows[:, 1:4].mean(axis=0)
        self.x.g = -mean_force / np.linalg.norm(mean_force) * np.linalg.norm(self.x.g)
        self.x.bg = rows[:, 4:7].mean(axis=0)
        self._last_imu = rows[-1]
        self._time = t_end
        self.initialized = True
        return True

    def _propagate(self, imu, t_end):
        """Moves the state to t_end. Returns the poses at the IMU times, for the deskew."""
        track = []
        for row in list(imu) + [None]:
            t_next = t_end if row is None else min(row[0], t_end)
            dt = t_next - self._time
            sample = self._last_imu if row is None else 0.5 * (self._last_imu + row)
            if dt > 0:
                gyro, accel = sample[4:7], sample[1:4]
                track.append((self._time, self.x.R.copy(), self.x.p.copy(), self.x.v.copy(), gyro - self.x.bg,
                              self.x.R @ (accel - self.x.ba) + self.x.g))
                self.x, self.P = eskf.propagate(self.x, self.P, gyro, accel, dt, self.cfg.imu)
                self._time = t_next
            if row is not None:
                self._last_imu = row
        return track

    def _deskew(self, points, times, track):
        """Moves each point to the sensor frame at the end of the scan.

        The sensor moved while it measured. The pose at the time of each point comes from
        the IMU poses, with constant rotation rate and acceleration inside one IMU step.
        """
        if not track:
            return points
        t0 = np.array([s[0] for s in track])
        k = np.clip(np.searchsorted(t0, times, side="right") - 1, 0, len(track) - 1)
        dt = times - t0[k]
        R0 = np.array([s[1] for s in track])[k]
        p0 = np.array([s[2] for s in track])[k]
        v0 = np.array([s[3] for s in track])[k]
        w = np.array([s[4] for s in track])[k] * dt[:, None]
        a = np.array([s[5] for s in track])[k]
        W = so3.hat(w)
        local = points + np.einsum("nij,nj->ni", W, points) + 0.5 * np.einsum("nij,njk,nk->ni", W, W, points)
        world = np.einsum("nij,nj->ni", R0, local) + p0 + v0 * dt[:, None] + 0.5 * a * dt[:, None] ** 2
        return (world - self.x.p) @ self.x.R

    # ------------------------------------------------------------------ LiDAR update

    def _measure(self, x, points, cov_body, stats):
        cfg = self.cfg
        pw = points @ x.R.T + x.p
        cov_w = np.einsum("ij,njk,lk->nil", x.R, cov_body, x.R)
        m = self.map.match(pw, cov_w, cfg.sigma_num, cfg.tau_closest, use_points=cfg.metric == "hybrid")
        pl = np.flatnonzero(m.plane)
        z_pl, H_pl = residuals.plane_residual(x.R, x.p, points[pl], m.normal[pl], m.center[pl])
        var_pl = residuals.plane_variance(x.R, x.p, points[pl], cov_body[pl], m.normal[pl], m.center[pl],
                                          m.plane_cov[pl])
        po = np.flatnonzero(m.point)
        z_po, H_po, u = residuals.point_residual(x.R, x.p, points[po], m.target[po])
        keep = z_po >= cfg.eps_po
        po, z_po, H_po, u = po[keep], z_po[keep], H_po[keep], u[keep]
        var_po = residuals.point_variance(x.R, cov_body[po], m.target_cov[po].astype(float), u,
                                          m.voxels_accessed[po], m.points_evaluated[po], cfg.root,
                                          cfg.lambda_po, cfg.use_disc)
        if cfg.weighting == "uniform":
            var_pl = np.full(len(pl), cfg.sigma_uniform**2)
            var_po = np.full(len(po), cfg.sigma_uniform**2)
        elif cfg.weighting == "alpha":
            alpha = len(pl) / max(len(pl) + len(po), 1)   # the adaptive weight of GenZ-ICP, arXiv 2411.06766
            var_pl = np.full(len(pl), cfg.sigma_uniform**2 / max(alpha, 1e-9))
            var_po = np.full(len(po), cfg.sigma_uniform**2 / max(1.0 - alpha, 1e-9))
        z = np.concatenate([z_pl, z_po])
        H = np.concatenate([H_pl, H_po])
        weights = 1.0 / np.concatenate([var_pl, var_po])
        rest = np.flatnonzero(~m.plane)
        stats.update(plane_matches=len(pl), point_matches=len(po), H=H, weights=weights,
                     point_queries=len(rest),
                     voxels_accessed=int(m.voxels_accessed[rest].sum()),
                     points_evaluated=int(m.points_evaluated[rest].sum()),
                     mean_var_plane=float(var_pl.mean()) if len(pl) else float("nan"),
                     mean_var_point=float(var_po.mean()) if len(po) else float("nan"))
        return z, H, weights

    def _insert(self, cloud):
        """Adds the fine cloud to the map, the most certain points first."""
        R, p = self.x.R, self.x.p
        cov_body = residuals.body_covariance(cloud, self.cfg.range_sigma, np.deg2rad(self.cfg.angle_sigma_deg))
        lever = -R @ so3.hat(cloud)                     # (N, 3, 3): d p_w / d theta
        cov_w = (np.einsum("ij,njk,lk->nil", R, cov_body, R)
                 + np.einsum("nij,jk,nlk->nil", lever, self.P[eskf.TH, eskf.TH], lever)
                 + self.P[eskf.P_, eskf.P_])
        order = np.argsort(np.trace(cov_w, axis1=1, axis2=2), kind="stable")
        self.map.insert((cloud @ R.T + p)[order], cov_w[order], p)

    def register_scan(self, points, offsets, t_begin, t_end, imu):
        """One scan with the IMU rows up to its end. Returns a dict with the pose and the diagnostics.

        points (N, 3) in the sensor frame at the time of each point, offsets (N,) s after t_begin,
        imu (M, 7) rows [t, ax, ay, az, gx, gy, gz] with last_scan_end < t <= t_end.
        """
        cfg = self.cfg
        out = {"valid": False, "t": t_end}
        if not self.initialized:
            if not self._initialize(imu, t_end):
                return out
            self._last_scan_end = t_end
            step = self.voxelizer.step(points, t_end - t_begin)
            self._insert(step.mapping)
            out.update(valid=True, R=self.x.R.copy(), p=self.x.p.copy(), leaf=step.leaf, points=len(step.estimation),
                       setpoint=step.setpoint, scale=step.scale, seeded=True)
            return out
        clock = time.perf_counter()
        track = self._propagate(imu, t_end)
        deskewed = self._deskew(points, t_begin + offsets, track)
        step = self.voxelizer.step(deskewed, t_end - self._last_scan_end)
        self._last_scan_end = t_end
        t_voxel = time.perf_counter()
        cov_body = residuals.body_covariance(step.estimation, cfg.range_sigma, np.deg2rad(cfg.angle_sigma_deg))
        stats = {}
        self.x, self.P, passes = eskf.iterated_update(
            self.x, self.P, lambda x: self._measure(x, step.estimation, cov_body, stats), cfg.max_iterations)
        t_update = time.perf_counter()
        self._insert(step.mapping)
        t_map = time.perf_counter()
        H = stats.pop("H")
        weights = stats.pop("weights")
        cond_t, cond_r = residuals.condition_numbers(H) if len(H) >= 6 else (float("inf"), float("inf"))
        info = H[:, :3].T @ (weights[:, None] * H[:, :3]) if len(H) else np.zeros((3, 3))
        out.update(valid=True, R=self.x.R.copy(), p=self.x.p.copy(), v=self.x.v.copy(), leaf=step.leaf,
                   points=len(step.estimation), map_points=len(step.mapping), probe=step.probe_count,
                   setpoint=step.setpoint, scale=step.scale, passes=passes, cond_t=cond_t, cond_r=cond_r,
                   info_diag=np.diag(info).tolist(), ms_voxelize=(t_voxel - clock) * 1e3,
                   ms_update=(t_update - t_voxel) * 1e3, ms_map=(t_map - t_update) * 1e3, **stats)
        return out


def run(sequence, cfg=Config(), progress=None):
    """Runs the odometry over a recorded sequence. Returns the list of the per-scan dicts."""
    from .scene import imu_between

    odo = Odometry(cfg)
    outs, last = [], -1.0
    for i, (points, offsets) in enumerate(zip(sequence.scans, sequence.offsets)):
        t0, t1 = sequence.t_begin[i], sequence.t_end[i]
        out = odo.register_scan(points, offsets, t0, t1, imu_between(sequence.imu, last, t1))
        last = t1
        out["scan"] = i
        outs.append(out)
        if progress and i % progress == 0:
            print(f"  scan {i}/{len(sequence.scans)}", flush=True)
    return outs
