"""The world around the car: the lane, the obstacles and a simple sensor.

Source of the idea: upstream cvxpy_mpc/utils.py, `update_path_obstacles` (line 213)
and `detect_obstacle_camera` (line 306), and cvxpy_mpc.py, `_set_corridor` (line 439).
"""

import numpy as np

from .path import sample

# Upstream config/simulation.yaml: the track, the start, the sensor and three obstacles.
WAYPOINTS_X = (0, 3, 4, 6, 10, 11, 12, 6, 1, 0)
WAYPOINTS_Y = (0, 0, 2, 4, 3, 3, -1, -6, -2, -2)
PATH_STEP = 0.05
START = (0.0, 0.3, 0.0, 0.0)  # x, y, v, heading
TARGET_SPEED = 1.0
GOAL_THRESHOLD = 0.2
SENSOR_RANGE = 4.0
SENSOR_FOV_DEG = 90.0
OBSTACLES = (
    {"distance": 3.0, "speed": 0.10, "radius": 0.4, "lateral_offset": 0.30},
    {"distance": 5.5, "speed": 0.25, "radius": 0.3, "lateral_offset": -0.25},
    {"distance": 8.5, "speed": 0.20, "radius": 0.5, "lateral_offset": 0.35},
)


def slalom_waypoints(amplitude=0.5, wavelength=4.0, waves=2, lead=3.0, spacing=0.25):
    """Waypoints of a harder track: a straight, `waves` bumps to the left, a straight.

    The bumps follow y = amplitude * (1 - cos(2 pi x / wavelength)). Their sharpest
    turn has the curvature amplitude * (2 pi / wavelength)^2: 1.23 per meter for the
    defaults. The car can turn with at most 1.35 per meter.
    """
    x = np.arange(0.0, 2 * lead + waves * wavelength + 1e-9, spacing)
    inside = (x >= lead) & (x <= lead + waves * wavelength)
    y = np.where(inside, amplitude * (1.0 - np.cos(2.0 * np.pi * (x - lead) / wavelength)), 0.0)
    return x, y


def obstacle_states(obstacles, path, t):
    """Where each obstacle is at the time `t`: a list of (x, y, radius, vx, vy).

    An obstacle moves along the path with a constant speed. `distance` is its path
    distance at t = 0. `lateral_offset` moves it to the left of the path.
    """
    out = []
    for obs in obstacles:
        s = (obs["distance"] + obs["speed"] * t) % path.length
        x, y, heading = sample(path, s)
        tx, ty = np.cos(heading), np.sin(heading)
        lateral = obs.get("lateral_offset", 0.0)
        out.append((float(x - ty * lateral), float(y + tx * lateral), obs["radius"],
                    float(tx * obs["speed"]), float(ty * obs["speed"])))
    return out


def detect(obstacles, state, max_range=SENSOR_RANGE, fov_deg=SENSOR_FOV_DEG):
    """The nearest obstacle that the sensor sees, or None.

    The sensor sees an obstacle when its nearest edge is inside the range and inside
    the field of view. The field of view is a wedge in front of the car.
    """
    best, best_gap = None, np.inf
    for obs in obstacles:
        dx, dy = obs[0] - state[0], obs[1] - state[1]
        dist = np.hypot(dx, dy)
        gap = max(0.0, dist - obs[2])
        if gap > max_range:
            continue
        if dist > obs[2]:
            bearing = abs((np.arctan2(dy, dx) - state[3] + np.pi) % (2.0 * np.pi) - np.pi)
            if bearing - np.arcsin(obs[2] / dist) > np.radians(fov_deg) / 2.0:
                continue
        if gap < best_gap:
            best, best_gap = obs, gap
    return best


def corridor_bounds(ref, obstacle, dt, clearance, track_inner):
    """The allowed side distance from the path at each step: arrays lower and upper, (N+1,).

    Without an obstacle the corridor is the lane: -track_inner to +track_inner.
    The obstacle (x, y, radius, vx, vy) moves with a constant velocity. At each step k
    the function looks at the obstacle from the reference point k. When the obstacle
    is beside that point, it closes one side of the lane. An obstacle on the right of
    the path, or on the path, makes the car pass on the left. `ref` and `obstacle`
    must use the same frame.
    """
    count = ref.shape[1]
    lower = np.full(count, -float(track_inner))
    upper = np.full(count, float(track_inner))
    if obstacle is None:
        return lower, upper
    ox, oy, radius, vx, vy = obstacle
    t = np.arange(count) * dt
    dx, dy = ox + vx * t - ref[0], oy + vy * t - ref[1]
    c, s = np.cos(ref[3]), np.sin(ref[3])
    along = c * dx + s * dy  # the obstacle is this far ahead of reference point k
    side = -s * dx + c * dy  # and this far to the left of it
    gap = radius + clearance
    beside = np.abs(along) < gap
    if beside.any():
        if side[beside].mean() <= 0.0:
            lower[beside] = np.maximum(lower[beside], side[beside] + gap)
        else:
            upper[beside] = np.minimum(upper[beside], side[beside] - gap)
    return lower, upper
