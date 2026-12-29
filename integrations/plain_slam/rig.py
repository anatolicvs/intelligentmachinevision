"""Pure functions of the simulated sensor rig: path, IMU, LiDAR pattern, PointCloud2 bytes.

NumPy only. No MuJoCo and no ROS import: each function has a test in tests/test_rig.py.
Frames: W = world (z up), B = body = IMU frame (x forward, y left, z up), L = LiDAR frame.
A pose T_WB maps a point of B into W:  p_W = R_WB p_B + t_WB.

The node under test (third_party/plain_slam_ros2) reads these conventions:
  * accelerometer = specific force:  a_meas = R_WB^T (a_W + g e_z)   (src/imu_preintegrator.cpp:69)
  * gravity magnitude 9.79 m/s^2, a constant of the node          (include/plain_slam/types.hpp:73)
  * cloud fields x, y, z, intensity (float32) and timestamp (float64, seconds)  (src/ros_utils.cpp:131-158)
  * first and last point of a cloud give the IMU window of the scan (src/lio_3d_interface.cpp:158-159)
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np

G_NODE = 9.79  # m/s^2, include/plain_slam/types.hpp:73

# Layout of one point in the PointCloud2 message. It is the layout that the node itself
# publishes (src/ros_utils.cpp:380-408): 4 float32 and 1 float64, 24 bytes, no padding.
POINT_DTYPE = np.dtype(
    {
        "names": ["x", "y", "z", "intensity", "timestamp"],
        "formats": ["<f4", "<f4", "<f4", "<f4", "<f8"],
        "offsets": [0, 4, 8, 12, 16],
        "itemsize": 24,
    }
)


# --------------------------------------------------------------------------------------
# Rotations
# --------------------------------------------------------------------------------------
def rot_x(a):
    a = np.asarray(a, dtype=np.float64)
    c, s, o, z = np.cos(a), np.sin(a), np.ones_like(a), np.zeros_like(a)
    return np.stack([np.stack([o, z, z], -1), np.stack([z, c, -s], -1), np.stack([z, s, c], -1)], -2)


def rot_y(a):
    a = np.asarray(a, dtype=np.float64)
    c, s, o, z = np.cos(a), np.sin(a), np.ones_like(a), np.zeros_like(a)
    return np.stack([np.stack([c, z, s], -1), np.stack([z, o, z], -1), np.stack([-s, z, c], -1)], -2)


def rot_z(a):
    a = np.asarray(a, dtype=np.float64)
    c, s, o, z = np.cos(a), np.sin(a), np.ones_like(a), np.zeros_like(a)
    return np.stack([np.stack([c, -s, z], -1), np.stack([s, c, z], -1), np.stack([z, z, o], -1)], -2)


def hat(v):
    v = np.asarray(v, dtype=np.float64)
    z = np.zeros_like(v[..., 0])
    return np.stack(
        [
            np.stack([z, -v[..., 2], v[..., 1]], -1),
            np.stack([v[..., 2], z, -v[..., 0]], -1),
            np.stack([-v[..., 1], v[..., 0], z], -1),
        ],
        -2,
    )


def so3_exp(phi):
    """Rotation matrix of the rotation vector phi (Rodrigues). Shape (..., 3) -> (..., 3, 3)."""
    phi = np.asarray(phi, dtype=np.float64)
    theta = np.linalg.norm(phi, axis=-1)[..., None, None]
    k = hat(phi)
    small = theta < 1e-8
    safe = np.where(small, 1.0, theta)
    a = np.where(small, 1.0 - theta**2 / 6.0, np.sin(safe) / safe)
    b = np.where(small, 0.5 - theta**2 / 24.0, (1.0 - np.cos(safe)) / safe**2)
    return np.eye(3) + a * k + b * (k @ k)


def so3_log(rot):
    """Rotation vector of a rotation matrix. Shape (..., 3, 3) -> (..., 3). Valid below pi."""
    rot = np.asarray(rot, dtype=np.float64)
    cos = np.clip((np.trace(rot, axis1=-2, axis2=-1) - 1.0) / 2.0, -1.0, 1.0)
    theta = np.arccos(cos)
    w = np.stack(
        [rot[..., 2, 1] - rot[..., 1, 2], rot[..., 0, 2] - rot[..., 2, 0], rot[..., 1, 0] - rot[..., 0, 1]], -1
    )
    small = theta < 1e-8
    scale = np.where(small, 0.5 + theta**2 / 12.0, theta / (2.0 * np.sin(np.where(small, 1.0, theta))))
    return scale[..., None] * w


def quat_from_rot(rot):
    """Quaternion (x, y, z, w) of a rotation matrix, w >= 0. Shape (..., 3, 3) -> (..., 4)."""
    rot = np.asarray(rot, dtype=np.float64)
    m = rot.reshape(-1, 3, 3)
    out = np.empty((m.shape[0], 4))
    for i, r in enumerate(m):
        tr = r[0, 0] + r[1, 1] + r[2, 2]
        if tr > 0.0:
            s = math.sqrt(tr + 1.0) * 2.0
            q = [(r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s, 0.25 * s]
        elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
            s = math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2.0
            q = [0.25 * s, (r[0, 1] + r[1, 0]) / s, (r[0, 2] + r[2, 0]) / s, (r[2, 1] - r[1, 2]) / s]
        elif r[1, 1] > r[2, 2]:
            s = math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2.0
            q = [(r[0, 1] + r[1, 0]) / s, 0.25 * s, (r[1, 2] + r[2, 1]) / s, (r[0, 2] - r[2, 0]) / s]
        else:
            s = math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2.0
            q = [(r[0, 2] + r[2, 0]) / s, (r[1, 2] + r[2, 1]) / s, 0.25 * s, (r[1, 0] - r[0, 1]) / s]
        q = np.asarray(q)
        out[i] = q if q[3] >= 0.0 else -q
    return out.reshape(rot.shape[:-2] + (4,))


def rot_from_quat(quat):
    """Rotation matrix of a quaternion (x, y, z, w). Shape (..., 4) -> (..., 3, 3)."""
    q = np.asarray(quat, dtype=np.float64)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack(
        [
            np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
            np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
            np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1),
        ],
        -2,
    )


# --------------------------------------------------------------------------------------
# Path of the rig: a closed rounded rectangle, driven two times, with smooth start and stop
# --------------------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class PathConfig:
    """The true motion. All values are ours; no value comes from plain_slam_ros2."""

    half_x: float = 14.0        # m, scale of the loop along x. The extent is 8/9 of it.
    half_y: float = 7.3         # m, scale of the loop along y
    laps: float = 2.0           # times around the loop
    shrink_per_lap: float = 0.05  # lap 2 runs 5 % nearer to the center: a revisit, not a copy
    theta_rate: float = 0.12    # rad/s at cruise. Top speed = 4/3 * half_x * theta_rate = 2.24 m/s
    t_rest: float = 3.0         # s of standstill at the start. The node averages 1 s for gravity.
    t_ramp: float = 4.0         # s to reach the cruise rate, and to stop
    t_tail: float = 1.0         # s of standstill at the end
    z0: float = 1.0             # m, mean height of the IMU
    z_amp: float = 0.10         # m
    z_cycles: float = 5.3       # height cycles for each lap
    roll_amp: float = math.radians(3.0)
    roll_cycles: float = 6.7
    roll0: float = math.radians(2.0)    # tilt at rest: the gravity alignment of the node must find it
    pitch_amp: float = math.radians(2.0)
    pitch_cycles: float = 4.3
    pitch0: float = math.radians(-1.5)

    @property
    def t_move(self) -> float:
        """Time between the start of the ramp-up and the start of the ramp-down."""
        return 2.0 * math.pi * self.laps / self.theta_rate

    @property
    def duration(self) -> float:
        return self.t_rest + self.t_move + self.t_ramp + self.t_tail


def _ramp_integral(x):
    """Integral of the smootherstep 6x^5 - 15x^4 + 10x^3 from 0 to x. 0 below 0, x - 0.5 above 1."""
    x = np.asarray(x, dtype=np.float64)
    xc = np.clip(x, 0.0, 1.0)
    inner = xc**6 - 3.0 * xc**5 + 2.5 * xc**4
    return np.where(x >= 1.0, x - 0.5, inner)


def path_angle(cfg: PathConfig, t):
    """Loop angle theta(t). Constant at rest, linear at cruise, three times differentiable."""
    t = np.asarray(t, dtype=np.float64)
    a = (t - cfg.t_rest) / cfg.t_ramp
    b = (t - cfg.t_rest - cfg.t_move) / cfg.t_ramp
    return cfg.theta_rate * cfg.t_ramp * (_ramp_integral(a) - _ramp_integral(b))


def pose_at(cfg: PathConfig, t):
    """True pose of the body at time t. Returns (t_WB with shape (..., 3), R_WB with shape (..., 3, 3)).

    The loop is x = a (cos th - cos 3th / 9), y = b (sin th + sin 3th / 9): a rectangle with round
    corners and flat sides. The body x axis points along the path. Height, roll and pitch swing
    with the loop angle; thus the rig is still when the angle is constant.
    """
    th = path_angle(cfg, t)
    lap = th / (2.0 * math.pi)
    scale = 1.0 - cfg.shrink_per_lap * lap
    cx = np.cos(th) - np.cos(3.0 * th) / 9.0
    sy = np.sin(th) + np.sin(3.0 * th) / 9.0
    x = cfg.half_x * scale * cx
    y = cfg.half_y * scale * sy
    z = cfg.z0 + cfg.z_amp * np.sin(cfg.z_cycles * th)
    # Tangent of the loop with respect to the angle (it is never zero).
    dscale = -cfg.shrink_per_lap / (2.0 * math.pi)
    dx = cfg.half_x * (dscale * cx + scale * (-np.sin(th) + np.sin(3.0 * th) / 3.0))
    dy = cfg.half_y * (dscale * sy + scale * (np.cos(th) + np.cos(3.0 * th) / 3.0))
    yaw = np.arctan2(dy, dx)
    roll = cfg.roll0 + cfg.roll_amp * np.sin(cfg.roll_cycles * th)
    pitch = cfg.pitch0 + cfg.pitch_amp * np.sin(cfg.pitch_cycles * th)
    rot = rot_z(yaw) @ rot_y(pitch) @ rot_x(roll)
    return np.stack([x, y, z], -1), rot


def path_length(cfg: PathConfig, n: int = 200001) -> float:
    """Length of the true path in metres (sum of chords at n times)."""
    t = np.linspace(0.0, cfg.duration, n)
    p, _ = pose_at(cfg, t)
    return float(np.sum(np.linalg.norm(np.diff(p, axis=0), axis=1)))


def true_kinematics(cfg: PathConfig, t, h: float = 1e-3):
    """Velocity, acceleration (world frame) and angular rate (body frame) by central differences.

    The step h is 1 ms. The error is of order h^2 times the fourth derivative of the path:
    below 1e-5 m/s^2 here (test_imu_integration_returns_the_true_path checks the result).
    Returns (p, R, v_W, a_W, omega_B).
    """
    t = np.asarray(t, dtype=np.float64)
    p0, r0 = pose_at(cfg, t)
    pm, rm = pose_at(cfg, t - h)
    pp, rp = pose_at(cfg, t + h)
    vel = (pp - pm) / (2.0 * h)
    acc = (pp - 2.0 * p0 + pm) / (h * h)
    omega = so3_log(np.swapaxes(rm, -1, -2) @ rp) / (2.0 * h)
    return p0, r0, vel, acc, omega


def ideal_imu(cfg: PathConfig, t, gravity: float = G_NODE):
    """Noise-free IMU reading at time t: (gyro_B in rad/s, accel_B in m/s^2 as specific force)."""
    _, rot, _, acc, omega = true_kinematics(cfg, t)
    g_vec = np.array([0.0, 0.0, gravity])
    spec = np.einsum("...ji,...j->...i", rot, acc + g_vec)  # R^T (a + g e_z)
    return omega, spec


# --------------------------------------------------------------------------------------
# IMU errors
# --------------------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class ImuNoise:
    """Error model of one IMU at scale 1. Values of the order of a consumer MEMS IMU (ours).

    White noise is the standard deviation of one sample at the IMU rate.
    A bias is one constant draw for each axis, plus a random walk.
    """

    gyro_white: float = 3.5e-3      # rad/s for each sample (about 0.014 deg/s/sqrt(Hz) at 200 Hz)
    accel_white: float = 2.5e-2     # m/s^2 for each sample (about 180 micro-g/sqrt(Hz) at 200 Hz)
    gyro_bias: float = 5.0e-3       # rad/s, standard deviation of the constant part (0.29 deg/s)
    accel_bias: float = 5.0e-2      # m/s^2, standard deviation of the constant part (5 milli-g)
    gyro_walk: float = 2.0e-5       # rad/s for each sqrt(s)
    accel_walk: float = 5.0e-4      # m/s^2 for each sqrt(s)


def add_imu_errors(gyro, accel, dt: float, noise: ImuNoise, scale: float, rng: np.random.Generator):
    """Add white noise, a constant bias and a bias random walk. scale 0 returns the input.

    Returns (gyro, accel, gyro_bias, accel_bias); each bias has one row for each sample.
    """
    gyro = np.asarray(gyro, dtype=np.float64)
    accel = np.asarray(accel, dtype=np.float64)
    n = gyro.shape[0]
    if scale == 0.0:
        return gyro.copy(), accel.copy(), np.zeros((n, 3)), np.zeros((n, 3))
    bg0 = rng.normal(0.0, noise.gyro_bias * scale, 3)
    ba0 = rng.normal(0.0, noise.accel_bias * scale, 3)
    bg = bg0 + np.cumsum(rng.normal(0.0, noise.gyro_walk * scale * math.sqrt(dt), (n, 3)), axis=0)
    ba = ba0 + np.cumsum(rng.normal(0.0, noise.accel_walk * scale * math.sqrt(dt), (n, 3)), axis=0)
    gyro_out = gyro + bg + rng.normal(0.0, noise.gyro_white * scale, (n, 3))
    accel_out = accel + ba + rng.normal(0.0, noise.accel_white * scale, (n, 3))
    return gyro_out, accel_out, bg, ba


def integrate_imu(gyro, accel, dt: float, p0, r0, v0, gravity: float = G_NODE):
    """Dead reckoning with the update of the node (src/imu_preintegrator.cpp:59-78).

    One sample moves the state by one step: R <- R exp(gyro dt); a_W = R acc - g e_z;
    p <- p + v dt + a_W dt^2 / 2; v <- v + a_W dt. Returns positions (n + 1, 3) and the last R, v.
    The rule is of first order: half the step gives half the error (test_rig.py measures it).
    """
    g_vec = np.array([0.0, 0.0, gravity])
    p = np.array(p0, dtype=np.float64)
    r = np.array(r0, dtype=np.float64)
    v = np.array(v0, dtype=np.float64)
    out = [p.copy()]
    for w, a in zip(np.asarray(gyro), np.asarray(accel)):
        r = r @ so3_exp(w * dt)
        a_w = r @ a - g_vec
        p = p + v * dt + 0.5 * a_w * dt * dt
        v = v + a_w * dt
        out.append(p.copy())
    return np.asarray(out), r, v


# --------------------------------------------------------------------------------------
# LiDAR pattern
# --------------------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class LidarConfig:
    """A spinning LiDAR. Values are ours: 32 rings like an Ouster OS1-32 in the mode 512 x 10."""

    rings: int = 32
    columns: int = 512              # azimuth steps for each turn
    fov_up: float = math.radians(22.5)
    fov_down: float = math.radians(-22.5)
    rate: float = 10.0              # turns per second
    min_range: float = 0.3          # m
    max_range: float = 40.0         # m
    # p_B = R_BL p_L + t_BL. The node calls this transform "imu_to_lidar" (lio_3d_interface.cpp:76-87).
    t_bl: tuple = (0.10, 0.0, 0.15)
    rpy_bl: tuple = (0.0, 0.0, 0.0)

    @property
    def period(self) -> float:
        return 1.0 / self.rate

    @property
    def r_bl(self) -> np.ndarray:
        return rot_z(self.rpy_bl[2]) @ rot_y(self.rpy_bl[1]) @ rot_x(self.rpy_bl[0])


def ring_elevations(cfg: LidarConfig) -> np.ndarray:
    if cfg.rings == 1:
        return np.array([0.5 * (cfg.fov_up + cfg.fov_down)])
    return np.linspace(cfg.fov_down, cfg.fov_up, cfg.rings)


def column_directions(cfg: LidarConfig) -> np.ndarray:
    """Unit ray directions in the LiDAR frame. Shape (columns, rings, 3). Column j has azimuth 2 pi j / columns."""
    az = 2.0 * math.pi * np.arange(cfg.columns) / cfg.columns
    el = ring_elevations(cfg)
    ca, sa = np.cos(az)[:, None], np.sin(az)[:, None]
    ce, se = np.cos(el)[None, :], np.sin(el)[None, :]
    return np.stack([ca * ce, sa * ce, np.broadcast_to(se, (cfg.columns, cfg.rings))], -1)


def column_times(cfg: LidarConfig, scan_start) -> np.ndarray:
    """Time of each column of a scan that starts at scan_start. All rings of a column fire together."""
    return np.asarray(scan_start, dtype=np.float64)[..., None] + cfg.period * np.arange(cfg.columns) / cfg.columns


def scan_starts(duration: float, lidar: LidarConfig, imu_rate: float) -> np.ndarray:
    """Start times of the full scans in [0, duration). Each start is half an IMU period after an IMU sample.

    With this phase the first and the last point time of a scan are no IMU times. The node then finds
    rate * period IMU samples inside each scan (20 for 10 Hz and 200 Hz), with no doubt at the two ends.
    """
    phase = 0.5 / imu_rate
    n = int(math.floor((duration - phase) / lidar.period))
    return phase + lidar.period * np.arange(n)


def lidar_poses(cfg: PathConfig, lidar: LidarConfig, t):
    """True pose of the LiDAR frame in the world at time t: (t_WL, R_WL)."""
    p, r = pose_at(cfg, t)
    return p + r @ np.asarray(lidar.t_bl), r @ lidar.r_bl


def points_from_ranges(lidar: LidarConfig, ranges, cos_incidence, scan_start: float, range_sigma: float, rng):
    """Turn the true ranges of one scan into the point array of the message.

    ranges, cos_incidence: shape (columns, rings). A range below 0 means no return.
    Each point stays in the LiDAR frame of its own firing time: the cloud is skewed, as on a real
    spinning LiDAR. The points are in time order; the node needs that (lio_3d_interface.cpp:158-159).
    Intensity is 100 |cos(incidence angle)|: a stand-in, the LIO does not read it.
    """
    ranges = np.asarray(ranges, dtype=np.float64)
    noisy = ranges + (rng.normal(0.0, range_sigma, ranges.shape) if range_sigma > 0.0 else 0.0)
    valid = (ranges >= 0.0) & (noisy >= lidar.min_range) & (noisy <= lidar.max_range)
    xyz = column_directions(lidar) * noisy[..., None]
    stamps = np.broadcast_to(column_times(lidar, scan_start)[:, None], ranges.shape)
    out = np.zeros(int(valid.sum()), dtype=POINT_DTYPE)
    out["x"] = xyz[..., 0][valid]
    out["y"] = xyz[..., 1][valid]
    out["z"] = xyz[..., 2][valid]
    out["intensity"] = 100.0 * np.abs(np.asarray(cos_incidence, dtype=np.float64))[valid]
    out["timestamp"] = stamps[valid]
    return out


def stamp_to_ns(t: float) -> int:
    return int(round(float(t) * 1e9))


def ns_to_sec_nsec(ns: int) -> tuple:
    return int(ns // 1_000_000_000), int(ns % 1_000_000_000)
