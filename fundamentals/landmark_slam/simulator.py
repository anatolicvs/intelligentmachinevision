"""A world like the sheet 09 data, but with ground truth (ours; the course has no simulator).

What the course data shows (measured from sensor_data.dat, see README "Course data"):
331 steps of 0.1 m, readings at 0.05 to 5.1 m in all directions, 2 to 7 readings per step, 9 landmarks in [0, 10]^2.

Generative model (the model that both filters assume):
1. A waypoint controller picks the odometry command u_t from the true pose.
2. The true motion is u_t plus noise: x_t = f(x_{t-1}, u_t + e), e ~ N(0, diag(odometry_std(u_t)^2)) (L06 p24).
3. The robot reports u_t as its odometry.
4. Each landmark closer than `max_range` gives z = h(x_t, m) + d, d ~ N(0, meas_cov) (L07 p34).
The controller reads the true pose, as in the EKF-SLAM consistency study of Bailey et al. (IROS 2006).
This keeps the robot on its path for any noise level.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ._repo import wrap_angle
from .course_data import Step, write_ground_truth, write_sensor_data, write_world
from .models import ALPHA_SHEET09, motion, observe, odometry_std

#: A path like the one of the course data (dead reckoning of sensor_data.dat; our waypoints, 32 m).
COURSE_LIKE_WAYPOINTS = np.array(
    [[1.0, 1.5], [1.0, 7.5], [2.5, 9.2], [6.0, 9.8], [9.0, 8.4], [9.8, 6.0],
     [9.9, 2.0], [8.6, 1.1], [5.0, 1.3], [5.0, 5.0]]
)
#: Two laps around the center: the robot sees the start area again (loop closure).
LOOP_WAYPOINTS = np.array([[8.5, 1.5], [8.5, 8.5], [1.5, 8.5], [1.5, 1.5]] * 2 + [[5.0, 1.5]])

#: Default measurement noise of the simulator: standard deviations 0.1 m and 0.05 rad (ours, see README).
MEAS_COV_SIM = np.diag([0.1**2, 0.05**2])


def lawnmower_waypoints(lane_spacing: float, lo: float = 0.3, hi: float = 9.7) -> np.ndarray:
    """Back-and-forth lanes that cover the square: the robot meets every landmark once."""
    xs = np.arange(lo, hi + 1e-9, lane_spacing)
    pts = []
    for i, x in enumerate(xs):
        pts += [[x, lo], [x, hi]] if i % 2 == 0 else [[x, hi], [x, lo]]
    return np.array(pts)


@dataclass
class SimConfig:
    n_landmarks: int = 9
    world_size: float = 10.0
    min_separation: float | None = None  # default 0.5 * world_size / sqrt(M)
    waypoints: np.ndarray = field(default_factory=lambda: COURSE_LIKE_WAYPOINTS.copy())
    start_pose: tuple = (0.0, 0.0, 0.0)
    step_length: float = 0.1
    max_turn: float = 0.25  # rad per step
    waypoint_radius: float = 0.15
    max_steps: int = 5000
    alpha: tuple = ALPHA_SHEET09
    meas_cov: np.ndarray = field(default_factory=lambda: MEAS_COV_SIM.copy())
    max_range: float = 5.0
    landmarks: np.ndarray | None = None  # fixed landmarks instead of random ones
    controller: str = "closed"  # "open": commands of a noise-free run, replayed with noise (exogenous controls)


@dataclass
class SimRun:
    landmarks: np.ndarray  # (M, 2), id = row index
    poses: np.ndarray  # (T + 1, 3) true poses, poses[0] = start
    steps: list[Step]  # odometry and readings, ids 0-based
    config: SimConfig

    @property
    def T(self) -> int:
        return len(self.steps)

    def write(self, directory: str | Path) -> None:
        """Write world.dat and sensor_data.dat (course format, ids 1-based) and ground_truth.dat (ours)."""
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        write_world(d / "world.dat", self.landmarks)
        write_sensor_data(d / "sensor_data.dat", [Step(s.odometry, s.ids + 1, s.z) for s in self.steps])
        write_ground_truth(d / "ground_truth.dat", self.poses)


def random_landmarks(n: int, size: float, min_sep: float, rng: np.random.Generator) -> np.ndarray:
    """Uniform points in [0, size]^2 with a minimum distance (rejection sampling; relaxes if it gets stuck)."""
    pts: list[np.ndarray] = []
    tries = 0
    while len(pts) < n:
        p = rng.uniform(0.0, size, 2)
        if all(np.hypot(*(p - q)) >= min_sep for q in pts):
            pts.append(p)
        tries += 1
        if tries > 2000 * n:
            min_sep *= 0.9
            tries = 0
    return np.array(pts)


def _commands_of_noise_free_run(c: SimConfig) -> list[np.ndarray]:
    x = np.asarray(c.start_pose, dtype=float)
    out, wp = [], 0
    for _ in range(c.max_steps):
        u, wp = _command(c, x, wp)
        if u is None:
            break
        x = motion(x, u)
        out.append(u)
    return out


def _command(c: SimConfig, x: np.ndarray, wp: int):
    """Waypoint controller: turn toward the next waypoint (at most `max_turn`), then drive one step."""
    while wp < len(c.waypoints) and np.hypot(*(c.waypoints[wp] - x[:2])) < c.waypoint_radius:
        wp += 1
    if wp == len(c.waypoints):
        return None, wp
    target = c.waypoints[wp]
    turn = float(wrap_angle(np.arctan2(target[1] - x[1], target[0] - x[0]) - x[2]))
    return np.array([float(np.clip(turn, -c.max_turn, c.max_turn)), c.step_length, 0.0]), wp


def simulate(config: SimConfig, seed: int) -> SimRun:
    rng = np.random.default_rng(seed)
    c = config
    if c.landmarks is not None:
        lms = np.asarray(c.landmarks, dtype=float)
    else:
        sep = c.min_separation if c.min_separation is not None else 0.5 * c.world_size / np.sqrt(c.n_landmarks)
        lms = random_landmarks(c.n_landmarks, c.world_size, sep, rng)
    if c.controller not in ("closed", "open"):
        raise ValueError(c.controller)
    plan = _commands_of_noise_free_run(c) if c.controller == "open" else None
    x = np.asarray(c.start_pose, dtype=float)
    poses, steps = [x.copy()], []
    wp = 0
    for k in range(c.max_steps):
        if plan is not None:
            if k == len(plan):
                break
            u = plan[k]
        else:
            u, wp = _command(c, x, wp)
            if u is None:
                break
        x = motion(x, u + rng.standard_normal(3) * odometry_std(u, c.alpha))
        z_true = observe(x[None, :], lms)
        ids = np.flatnonzero(z_true[:, 0] < c.max_range)
        noise = rng.multivariate_normal(np.zeros(2), c.meas_cov, size=ids.size)
        z = z_true[ids] + noise
        z[:, 1] = wrap_angle(z[:, 1])
        poses.append(x.copy())
        steps.append(Step(u, ids, z))
    return SimRun(lms, np.array(poses), steps, c)
