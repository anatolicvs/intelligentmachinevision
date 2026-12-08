"""Scale-aware adaptive voxelization: a controller that sets the voxel size of each scan.

A voxel grid keeps one point (the mean) for each occupied cube of side d, the leaf size.
A small d keeps many points, a large d keeps few. GenZ-LIO does not fix d. It measures how
many points the scan keeps and moves d so that the count follows a target that depends on
the size of the scene. Equations: Lee et al., "GenZ-LIO", arXiv 2603.16273v3, Section IV.
The code below is written from these equations, not from the upstream program.
"""

# Upstream pointers (cocel-postech/genz-lio at commit 51527d0, folder cpp/genz_lio/core/).
# They help the reader to find the same step there. They are not the origin of this code.
#   ScaleAwareVoxelizer.cpp:30-53    scale indicator: median range of the probe, mean over the window
#   ScaleAwareVoxelizer.cpp:55-65    setpoint
#   ScaleAwareVoxelizer.cpp:67-89    gains and the step of the leaf size
#   ScaleAwareVoxelizer.cpp:91-128   probe, then the map cloud and the update cloud
#   Downsample.cpp:20-48             voxel grid, mean of each cell

from collections import deque
from dataclasses import dataclass

import numpy as np

_OFFSET = 1 << 20  # voxel indices from -2^20 to 2^20 - 1 fit in 21 bits


def pack_keys(ijk):
    """One int64 key for each integer voxel index (N, 3)."""
    ijk = ijk.astype(np.int64) + _OFFSET
    return (ijk[:, 0] << 42) | (ijk[:, 1] << 21) | ijk[:, 2]


def voxel_downsample(points, leaf):
    """The mean point of each occupied voxel of side `leaf`. The voxel index is floor(p / leaf)."""
    if len(points) == 0:
        return points.reshape(0, 3)
    keys = pack_keys(np.floor(points / leaf))
    _, inverse, counts = np.unique(keys, return_inverse=True, return_counts=True)
    out = np.empty((len(counts), 3))
    for axis in range(3):
        out[:, axis] = np.bincount(inverse, weights=points[:, axis], minlength=len(counts)) / counts
    return out


def median_range(points):
    """The median distance of the points from the sensor (the upper middle value for an even count)."""
    r = np.linalg.norm(points, axis=1)
    return float(np.partition(r, len(r) // 2)[len(r) // 2])


@dataclass(frozen=True)
class VoxelizerConfig:
    """The numbers of the paper (arXiv 2603.16273v3, Section VI-A, system configurations)."""

    window: int = 5                 # N_w, scans in the moving average of the scale indicator
    n_min: int = 1000               # N_min, points wanted in the most confined scene
    n_max: int = 4000               # N_max, points wanted in an open scene
    exponent: float = 2.0           # p, shape of the setpoint curve
    scale_threshold: float = 30.0   # tau_m in m, the scale at which the setpoint is N_max
    lambda_p: float = 0.1           # error at which the P gain reaches its maximum, as a part of the setpoint
    lambda_d: float = 0.2           # the same for the error rate and the D gain
    d_min: float = 0.02             # m
    d_max: float = 1.0              # m
    kp: tuple = (5.0e-6, 5.0e-5)    # K_p,min and K_p,max
    kd: tuple = (5.0e-8, 5.0e-7)    # K_d,min and K_d,max
    d_init: float = 0.25            # m, the first leaf size (the upstream default, Config.hpp:30)
    schedule: str = "full"          # "full", "no_scale", "no_error", "fixed_min" or "fixed_max"
    adaptive: bool = True           # False: the leaf size stays at d_init


def setpoint(scale, cfg):
    """N_desired: few points for a small scene, many for a large one (paper, Section IV-C)."""
    ratio = min(scale, cfg.scale_threshold) / cfg.scale_threshold
    rho = 1.0 - (1.0 - ratio) ** cfg.exponent
    return cfg.n_min + (cfg.n_max - cfg.n_min) * rho


def gains(scale, error, error_rate, n_desired, dt, cfg):
    """K_p and K_d from the scale and from the size of the error (paper, Section IV-E)."""
    if cfg.schedule == "fixed_min":
        return cfg.kp[0], cfg.kd[0]
    if cfg.schedule == "fixed_max":
        return cfg.kp[1], cfg.kd[1]
    phi = min(scale, cfg.scale_threshold) / cfg.scale_threshold
    psi_p = min(abs(error), cfg.lambda_p * n_desired) / (cfg.lambda_p * n_desired)
    rate_cap = cfg.lambda_d * n_desired / dt
    psi_d = min(abs(error_rate), rate_cap) / rate_cap
    if cfg.schedule == "no_scale":
        gamma_p, gamma_d = psi_p, psi_d
    elif cfg.schedule == "no_error":
        gamma_p = gamma_d = phi
    else:
        gamma_p, gamma_d = np.sqrt(phi * psi_p), np.sqrt(phi * psi_d)  # geometric mean
    return (cfg.kp[0] + (cfg.kp[1] - cfg.kp[0]) * gamma_p,
            cfg.kd[0] + (cfg.kd[1] - cfg.kd[0]) * gamma_d)


@dataclass
class VoxelizerStep:
    estimation: np.ndarray   # V, the points for the state update (leaf d)
    mapping: np.ndarray      # V_merge, the points for the map (leaf d / 2)
    leaf: float              # d_t, after the control step
    probe_count: int         # N_temp, the count with the previous leaf
    setpoint: float          # N_desired
    scale: float             # the smoothed median range
    median: float            # the median range of this scan
    error: float             # e_t = N_desired - N_temp
    k_p: float
    k_d: float


class ScaleAwareVoxelizer:
    """One control step for each scan: measure, compare with the setpoint, move the leaf size."""

    def __init__(self, cfg=VoxelizerConfig()):
        self.cfg = cfg
        self.leaf = float(np.clip(cfg.d_init, cfg.d_min, cfg.d_max))
        self._medians = deque(maxlen=cfg.window)
        self._last_error = None

    def step(self, scan, dt):
        """scan: (N, 3) points in the sensor frame. dt: s since the last scan."""
        cfg = self.cfg
        # The probe: the scan with the leaf size of the last scan. Its size is the measured
        # count, and its median range is the scale of the scene (paper, Section IV-A).
        probe = voxel_downsample(scan, self.leaf)
        median = median_range(probe)
        self._medians.append(median)
        scale = float(np.mean(self._medians))
        n_desired = setpoint(scale, cfg)
        if not cfg.adaptive:
            return VoxelizerStep(probe, probe, self.leaf, len(probe), n_desired, scale, median,
                                 n_desired - len(probe), 0.0, 0.0)
        probe_count = len(probe)
        error = n_desired - probe_count
        error_rate = 0.0 if self._last_error is None else (error - self._last_error) / dt
        k_p, k_d = gains(scale, error, error_rate, n_desired, dt, cfg)
        # Too few points gives a positive error and a smaller leaf (paper, Section IV-E).
        self.leaf = float(np.clip(self.leaf - k_p * error - k_d * error_rate, cfg.d_min, cfg.d_max))
        self._last_error = error
        mapping = voxel_downsample(scan, self.leaf / 2.0)      # the fine level, for the map
        estimation = voxel_downsample(mapping, self.leaf)      # the coarse level, for the update
        return VoxelizerStep(estimation, mapping, self.leaf, probe_count, n_desired, scale, median,
                             error, k_p, k_d)


def tracking_metrics(counts, setpoints, dt):
    """IAE and overshoot of a run, as the paper defines them (Section VI-D).

    IAE = sum |N_t - N_desired,t| * dt.  Overshoot = max(0, max_t (N_t - N_desired,t) / N_desired,t).
    """
    counts, setpoints = np.asarray(counts, float), np.asarray(setpoints, float)
    return {"iae": float(np.sum(np.abs(counts - setpoints)) * dt),
            "overshoot": float(max(0.0, np.max((counts - setpoints) / setpoints)))}
