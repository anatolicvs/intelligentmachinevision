"""Synthetic worlds, a spinning LiDAR and an IMU, all with known truth.

A world is one hollow box (the outer shell) and a list of solid boxes inside it.
All boxes are axis-aligned, so one ray needs only divisions and comparisons.
The numbers of the worlds are ours. Three worlds:

corridor     long, with flat walls only, plus optional clusters of small cubes ("rubble").
             The far ends are out of sensor range, so flat surfaces say nothing about
             the position along the corridor.
narrow_wide  a small room, a narrow passage and a large hall on one straight line.
room         one closed room, for tests.
"""

from dataclasses import dataclass, field

import numpy as np

from . import so3

GRAVITY = 9.81  # m/s^2, the value that the upstream filter uses (ImuProcessor.hpp:20)


@dataclass(frozen=True)
class Scene:
    """One hollow box and solid boxes inside it. Arrays hold the low and high corners."""

    shell_lo: np.ndarray
    shell_hi: np.ndarray
    lo: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    hi: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    group: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=int))  # -1 or the pile of a box


def _slab(lo, hi, origins, inv):
    """Entry distance of each ray into each box, inf for a miss. lo, hi (B, 3); rays (N, 3) -> (B, N)."""
    t1 = (lo[:, None, :] - origins[None]) * inv[None]
    t2 = (hi[:, None, :] - origins[None]) * inv[None]
    t_in = np.minimum(t1, t2).max(axis=2)
    t_out = np.maximum(t1, t2).min(axis=2)
    return np.where((t_out >= t_in) & (t_in > 1e-9), t_in, np.inf)


def cast(scene, origins, directions, max_range):
    """Range of the first hit for each ray. inf when the hit is farther than max_range.

    origins, directions: (N, 3). The directions have length 1. Boxes with the same group
    number are tested only for the rays that hit the bounding box of the group.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = 1.0 / directions
    inv = np.where(np.abs(directions) < 1e-12, 1e300, inv)
    # The shell: the ray starts inside, so it leaves through the nearest far face.
    t_far = np.where(directions > 0, (scene.shell_hi - origins) * inv, (scene.shell_lo - origins) * inv)
    best = np.where(np.abs(directions) < 1e-12, np.inf, t_far).min(axis=1)
    if len(scene.lo):
        group = scene.group if len(scene.group) else np.full(len(scene.lo), -1)
        single = np.flatnonzero(group < 0)
        if len(single):
            best = np.minimum(best, _slab(scene.lo[single], scene.hi[single], origins, inv).min(axis=0))
        center = origins.mean(axis=0)
        for g in np.unique(group[group >= 0]):
            members = np.flatnonzero(group == g)
            lo, hi = scene.lo[members].min(axis=0), scene.hi[members].max(axis=0)
            if np.linalg.norm(np.maximum(np.maximum(lo - center, center - hi), 0.0)) > max_range + 1.0:
                continue
            rows = np.flatnonzero(_slab(lo[None], hi[None], origins, inv)[0] < best)
            if len(rows):
                best[rows] = np.minimum(best[rows], _slab(scene.lo[members], scene.hi[members],
                                                          origins[rows], inv[rows]).min(axis=0))
    return np.where(best <= max_range, best, np.inf)


# ------------------------------------------------------------------------------------- worlds


def room_scene(size=(8.0, 6.0, 3.0)):
    """One closed room with the origin on the floor in its middle."""
    half = np.array([size[0] / 2, size[1] / 2, 0.0])
    return Scene(-half, np.array([size[0] / 2, size[1] / 2, size[2]]))


def rubble(rng, center, extent, cubes, edge=(0.04, 0.10)):
    """Small cubes at random places in a volume: a surface that no plane describes."""
    centers = np.asarray(center) + (rng.random((cubes, 3)) - 0.5) * np.asarray(extent)
    half = rng.uniform(edge[0], edge[1], (cubes, 1)) / 2.0
    return centers - half, centers + half


def corridor_scene(rng=None, clusters=10, cubes=40, spacing=5.0, width=2.4, height=2.6, edge=(0.04, 0.10),
                   extent=(0.7, 0.5, 1.5), closed=False):
    """A long corridor along x. `clusters` piles of small cubes stand along the walls, one each `spacing` m.

    clusters=0 gives flat surfaces only: floor, ceiling and two walls. The end walls are out
    of the range of the sensor, so nothing flat tells the position along x. closed=True puts
    the end walls at x = -5 m and x = 30 m, in range.
    """
    shell_lo = np.array([-5.0 if closed else -60.0, -width / 2, 0.0])
    shell_hi = np.array([30.0 if closed else 160.0, width / 2, height])
    los, his, groups = [], [], []
    for k in range(clusters):
        side = 1.0 if k % 2 == 0 else -1.0
        center = (2.0 + spacing * k, side * (width / 2 - extent[1] / 2 - 0.05), extent[2] / 2)
        lo, hi = rubble(rng, center, extent, cubes, edge)
        los.append(lo)
        his.append(hi)
        groups.append(np.full(cubes, k))
    if not los:
        return Scene(shell_lo, shell_hi)
    return Scene(shell_lo, shell_hi, np.vstack(los), np.vstack(his), np.concatenate(groups))


def narrow_wide_scene():
    """A room (4 m wide), a passage (1.2 m wide, 10 m long) and a hall (80 m by 50 m, 8 m high)."""
    shell_lo, shell_hi = np.array([0.0, -25.0, 0.0]), np.array([94.0, 25.0, 8.0])
    boxes = [
        # Solid blocks left and right of the room, and the block above its ceiling.
        ((0.0, -25.0, 0.0), (4.0, -2.0, 8.0)), ((0.0, 2.0, 0.0), (4.0, 25.0, 8.0)),
        ((0.0, -2.0, 2.5), (4.0, 2.0, 8.0)),
        # The same for the passage.
        ((4.0, -25.0, 0.0), (14.0, -0.6, 8.0)), ((4.0, 0.6, 0.0), (14.0, 25.0, 8.0)),
        ((4.0, -0.6, 2.5), (14.0, 0.6, 8.0)),
    ]
    # Pillars and crates in the hall, so that the hall is not an empty box.
    for x in (24.0, 39.0, 54.0, 69.0, 84.0):
        for y in (-14.0, 14.0):
            boxes.append(((x - 0.4, y - 0.4, 0.0), (x + 0.4, y + 0.4, 8.0)))
    for x, y, s in ((20.0, 5.0, 1.2), (31.0, -6.0, 1.6), (46.0, 7.0, 1.0), (58.0, -4.0, 2.0), (72.0, 6.0, 1.4)):
        boxes.append(((x - s / 2, y - s / 2, 0.0), (x + s / 2, y + s / 2, s)))
    lo = np.array([b[0] for b in boxes])
    hi = np.array([b[1] for b in boxes])
    return Scene(shell_lo, shell_hi, lo, hi)


# ------------------------------------------------------------------------------------- motion


def smooth_step(u):
    """0 for u <= 0, 1 for u >= 1, with zero slope and zero curvature at both ends."""
    u = np.clip(u, 0.0, 1.0)
    return u**3 * (10.0 - 15.0 * u + 6.0 * u**2)


@dataclass(frozen=True)
class Motion:
    """A sensor path along x. The sensor stands still for `rest` s, then it moves.

    distance  m, the travel along x
    speed     m/s, the cruise speed
    back      True: the sensor returns to the start with the same heading
    sway      scales the small side motion and the small rotations of a hand-held sensor
    """

    start: tuple = (0.0, 0.0, 1.2)
    distance: float = 40.0
    speed: float = 1.5
    rest: float = 1.0
    back: bool = False
    sway: float = 1.0

    @property
    def leg(self):
        return self.distance / self.speed * 1.5  # the mean speed of the profile is speed / 1.5

    @property
    def duration(self):
        return self.rest + self.leg * (2 if self.back else 1) + 0.5

    def travel(self, t):
        u = (np.asarray(t, dtype=float) - self.rest) / self.leg
        if self.back:
            return self.distance * (smooth_step(u) - smooth_step(u - 1.0))
        return self.distance * smooth_step(u)

    def position(self, t):
        t = np.asarray(t, dtype=float)
        s = self.travel(t)
        on = smooth_step((t - self.rest) / 2.0) * self.sway
        x = self.start[0] + s
        y = self.start[1] + on * 0.10 * np.sin(0.9 * (t - self.rest))
        z = self.start[2] + on * 0.04 * np.sin(1.7 * (t - self.rest))
        return np.stack([x, y, z], axis=-1)

    def rotation(self, t):
        t = np.asarray(t, dtype=float)
        on = smooth_step((t - self.rest) / 2.0) * self.sway
        tau = t - self.rest
        return so3.euler_zyx(on * 0.12 * np.sin(0.5 * tau), on * 0.04 * np.sin(1.1 * tau),
                             on * 0.04 * np.sin(1.3 * tau))

    def kinematics(self, t, h=1e-3):
        """Velocity and acceleration in the world, angular velocity in the body: (N, 3) each."""
        t = np.asarray(t, dtype=float)
        p0, pm, pp = self.position(t), self.position(t - h), self.position(t + h)
        v = (pp - pm) / (2 * h)
        a = (pp - 2 * p0 + pm) / h**2
        Rm, Rp = self.rotation(t - h), self.rotation(t + h)
        rel = np.swapaxes(Rm, -1, -2) @ Rp
        w = np.array([so3.log(r) for r in rel.reshape(-1, 3, 3)]).reshape(t.shape + (3,)) / (2 * h)
        return v, a, w


@dataclass(frozen=True)
class ImuNoise:
    """Errors of the simulated IMU as continuous-time densities.

    The defaults are the calibration of the ADIS16448 in the EuRoC MAV dataset, as the
    OpenVINS project ships it (config/euroc_mav/kalibr_imu_chain.yaml). The start biases are ours.
    """

    gyro_density: float = 1.6968e-4      # rad/s/sqrt(Hz), white noise
    accel_density: float = 2.0e-3        # m/s^2/sqrt(Hz), white noise
    gyro_bias_walk: float = 1.9393e-5    # rad/s^2/sqrt(Hz), the bias moves as a random walk
    accel_bias_walk: float = 3.0e-3      # m/s^3/sqrt(Hz)
    gyro_bias: tuple = (0.002, -0.001, 0.0015)  # rad/s at the start
    accel_bias: tuple = (0.03, -0.02, 0.02)     # m/s^2 at the start


def imu_samples(motion, rate, noise, rng):
    """IMU rows [t, ax, ay, az, gx, gy, gz] from t=0 to the end of the motion.

    The accelerometer measures the specific force in the body: R^T (a - g), g = (0, 0, -GRAVITY).
    """
    t = np.arange(0.0, motion.duration + 0.5 / rate, 1.0 / rate)
    _, a, w = motion.kinematics(t)
    R = motion.rotation(t)
    g = np.array([0.0, 0.0, -GRAVITY])
    force = np.einsum("nji,nj->ni", R, a - g)
    step = np.sqrt(1.0 / rate)
    accel_bias = np.asarray(noise.accel_bias) + np.cumsum(noise.accel_bias_walk * step * rng.standard_normal(force.shape), axis=0)
    gyro_bias = np.asarray(noise.gyro_bias) + np.cumsum(noise.gyro_bias_walk * step * rng.standard_normal(w.shape), axis=0)
    accel = force + accel_bias + noise.accel_density * np.sqrt(rate) * rng.standard_normal(force.shape)
    gyro = w + gyro_bias + noise.gyro_density * np.sqrt(rate) * rng.standard_normal(w.shape)
    return np.column_stack([t, accel, gyro])


# ------------------------------------------------------------------------------------- LiDAR


@dataclass(frozen=True)
class Lidar:
    """A spinning LiDAR: `rings` beams, `columns` directions for each turn, one turn each `period` s.

    The defaults are a wide-angle sensor (32 beams over 90 degrees), so that the sensor sees
    the floor and the ceiling of a narrow corridor. The numbers are ours.
    """

    rings: int = 32
    columns: int = 360
    fov_deg: tuple = (-45.0, 45.0)
    min_range: float = 0.5
    max_range: float = 15.0
    period: float = 0.1
    range_sigma: float = 0.02  # m

    def directions(self):
        """Unit directions (rings * columns, 3) in the sensor frame and the column index of each."""
        el = np.deg2rad(np.linspace(self.fov_deg[0], self.fov_deg[1], self.rings))
        az = np.linspace(0.0, 2 * np.pi, self.columns, endpoint=False)
        E, A = np.meshgrid(el, az, indexing="ij")
        d = np.stack([np.cos(E) * np.cos(A), np.cos(E) * np.sin(A), np.sin(E)], axis=-1).reshape(-1, 3)
        column = np.tile(np.arange(self.columns), self.rings)
        return d, column


def scan(scene, motion, lidar, t_begin, rng, skew=True):
    """One turn of the LiDAR that starts at t_begin. Returns (points, offsets).

    points   (N, 3) in the sensor frame at the moment of each measurement
    offsets  (N,) s after t_begin
    skew=False measures all points at the end of the turn: a scan without motion distortion.
    """
    d, column = lidar.directions()
    offsets = column / lidar.columns * lidar.period
    if skew:
        column_times = t_begin + np.arange(lidar.columns) / lidar.columns * lidar.period
        R = motion.rotation(column_times)[column]
        p = motion.position(column_times)[column]
    else:
        R = np.broadcast_to(motion.rotation(t_begin + lidar.period), (len(d), 3, 3))
        p = np.broadcast_to(motion.position(t_begin + lidar.period), (len(d), 3))
        offsets = np.full(len(d), lidar.period)
    world_dir = np.einsum("nij,nj->ni", R, d)
    r = cast(scene, p, world_dir, lidar.max_range)
    r = r + lidar.range_sigma * rng.standard_normal(len(r))
    keep = np.isfinite(r) & (r >= lidar.min_range)
    return d[keep] * r[keep, None], offsets[keep]


@dataclass
class Sequence:
    """A recorded run: scans with their times, IMU rows and the true poses at the scan ends."""

    scans: list
    offsets: list
    t_begin: np.ndarray
    t_end: np.ndarray
    imu: np.ndarray
    true_R: np.ndarray
    true_p: np.ndarray
    lidar: Lidar
    motion: Motion


def record(scene, motion, lidar, seed, imu_rate=200.0, imu_noise=ImuNoise(), skew=True):
    """Simulates the whole run with one random generator seeded by `seed`."""
    rng = np.random.default_rng(seed)
    imu = imu_samples(motion, imu_rate, imu_noise, rng)
    count = int(np.floor(motion.duration / lidar.period + 1e-9))
    t_begin = np.arange(count) * lidar.period
    t_end = t_begin + lidar.period
    scans, offsets = [], []
    for tb in t_begin:
        pts, off = scan(scene, motion, lidar, tb, rng, skew=skew)
        scans.append(pts)
        offsets.append(off)
    return Sequence(scans, offsets, t_begin, t_end, imu, motion.rotation(t_end), motion.position(t_end),
                    lidar, motion)


def imu_between(imu, t0, t1):
    """The IMU rows with t0 < t <= t1 (with 1 microsecond of tolerance at t1)."""
    return imu[(imu[:, 0] > t0 + 1e-9) & (imu[:, 0] <= t1 + 1e-6)]


# ------------------------------------------------------------------------------------- the worlds of the lesson

CORRIDOR_WORLDS = {
    # flat surfaces only: nothing tells the position along the corridor
    "flat": dict(clusters=0),
    # piles of cubes with 4 to 10 cm edges, one pile each 5 m
    "piles": dict(clusters=10, cubes=40),
    # dense piles of cubes with 2 to 4 cm edges, as a stand-in for plants, one pile each 3 m
    "foliage": dict(clusters=14, cubes=150, spacing=3.0, edge=(0.02, 0.04), extent=(1.0, 0.5, 1.8)),
    # few large blocks with 20 to 40 cm edges: flat faces across the corridor
    "blocks": dict(clusters=14, cubes=12, spacing=3.0, edge=(0.2, 0.4), extent=(1.0, 0.5, 1.8)),
    # flat, but with end walls at -5 m and 30 m; the sensor range is 15 m
    "closed": dict(clusters=0, closed=True),
}


def corridor_sequence(world, seed, distance=20.0):
    """A walk of `distance` m along one of the corridor worlds. The seed sets the piles and the noise."""
    scene = corridor_scene(np.random.default_rng(1000 + seed), **CORRIDOR_WORLDS[world])
    return record(scene, Motion(distance=distance, speed=1.5), Lidar(), seed=seed)


def narrow_wide_sequence(seed, back=False, distance=40.0, speed=1.5):
    """From the small room through the passage into the hall (and back with back=True)."""
    motion = Motion(start=(1.0, 0.0, 1.2), distance=distance, speed=speed, back=back)
    return record(narrow_wide_scene(), motion, Lidar(max_range=100.0), seed=seed)


def position_errors(outs, sequence):
    """Position error of each valid scan after the first one, start-anchored, without alignment."""
    rows = [o for o in outs if o["valid"] and not o.get("seeded")]
    scans = np.array([o["scan"] for o in rows])
    error = np.array([o["p"] for o in rows]) - (sequence.true_p[scans] - sequence.true_p[0])
    return scans, error
