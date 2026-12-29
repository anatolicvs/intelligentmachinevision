"""The path, the reference of one horizon, and the change of frame.

A path is a list of points with a heading. The controller does not follow the path
itself. Each cycle it gets a reference: N + 1 points on the path, one for each
time step of the horizon. Source of the idea: upstream cvxpy_mpc/utils.py,
`compute_path_from_wp` (line 6) and `get_ref_trajectory` (line 79).
"""

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import splev, splprep


@dataclass(frozen=True)
class Path:
    """Points with the same distance between neighbors."""

    xy: np.ndarray  # (2, M) positions, m
    heading: np.ndarray  # (M,) direction of travel, rad, without jumps of 2 pi
    s: np.ndarray  # (M,) distance from the start along the path, m
    curvature: np.ndarray  # (M,) 1 / turn radius, 1/m; positive is a left turn

    @property
    def length(self):
        return float(self.s[-1])

    @property
    def end(self):
        return self.xy[:, -1]


def spline_path(waypoints_x, waypoints_y, step=0.05):
    """A smooth curve through the waypoints, sampled every `step` meters.

    The curve is a cubic B-spline that passes through each waypoint. The heading and
    the curvature come from the derivatives of the spline.
    """
    tck, _ = splprep([waypoints_x, waypoints_y], s=0.0)
    u_fine = np.linspace(0.0, 1.0, 4000)
    x_fine, y_fine = splev(u_fine, tck)
    s_fine = np.concatenate(([0.0], np.cumsum(np.hypot(np.diff(x_fine), np.diff(y_fine)))))
    count = int(s_fine[-1] / step)
    u = np.interp(np.linspace(0.0, s_fine[-1], count), s_fine, u_fine)
    x, y = splev(u, tck)
    dx, dy = splev(u, tck, der=1)
    ddx, ddy = splev(u, tck, der=2)
    s = np.concatenate(([0.0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))))
    return Path(
        xy=np.vstack((x, y)),
        heading=np.unwrap(np.arctan2(dy, dx)),
        s=s,
        curvature=(dx * ddy - dy * ddx) / (dx**2 + dy**2) ** 1.5,
    )


def project(path, position, s_hint=None, window=(1.0, 3.0)):
    """The point of the path that is nearest to `position`.

    Returns (s, offset). `s` is the distance of that point from the start of the path.
    `offset` is the signed side distance: positive when `position` is left of the path.
    With `s_hint` the search covers only s_hint - window[0] to s_hint + window[1].
    """
    a, b = path.xy[:, :-1], path.xy[:, 1:]
    lo, hi = 0, a.shape[1]
    if s_hint is not None:
        lo = int(np.searchsorted(path.s, s_hint - window[0]))
        hi = int(np.searchsorted(path.s, s_hint + window[1]))
        lo, hi = max(0, min(lo, a.shape[1] - 1)), max(1, min(hi, a.shape[1]))
        if hi <= lo:
            hi = lo + 1
    a, b = a[:, lo:hi], b[:, lo:hi]
    seg = b - a
    seg_len2 = np.maximum((seg**2).sum(axis=0), 1e-12)
    rel = np.asarray(position, dtype=float)[:2, None] - a
    t = np.clip((rel * seg).sum(axis=0) / seg_len2, 0.0, 1.0)
    gap = rel - t * seg
    i = int(np.argmin((gap**2).sum(axis=0)))
    seg_len = np.sqrt(seg_len2[i])
    s = path.s[lo + i] + t[i] * seg_len
    offset = (seg[0, i] * rel[1, i] - seg[1, i] * rel[0, i]) / seg_len
    return float(s), float(offset)


def sample(path, s):
    """Position and heading of the path at the distances `s`. Returns (x, y, heading)."""
    s = np.clip(s, 0.0, path.length)
    return (
        np.interp(s, path.s, path.xy[0]),
        np.interp(s, path.s, path.xy[1]),
        np.interp(s, path.s, path.heading),
    )


def reference(path, state, target_speed, horizon, dt, s_hint=None):
    """The reference of one horizon in the world frame: (4, N+1), rows x, y, v, heading.

    Point k lies k * dt * target_speed meters ahead of the nearest path point.
    Points at the end of the path get the speed 0, so the car stops there.
    Returns (reference, s0), where s0 is the path distance of the nearest point.
    """
    s0, _ = project(path, state[:2], s_hint)
    s = s0 + np.arange(horizon + 1) * dt * target_speed
    x, y, heading = sample(path, s)
    v = np.where(s >= path.length, 0.0, target_speed)
    return np.vstack((x, y, v, heading)), s0


def wrap_angle(angle):
    """Maps an angle to the range -pi to pi."""
    return (np.asarray(angle) + np.pi) % (2.0 * np.pi) - np.pi


def to_ego(state, ref):
    """Moves a world-frame reference into the frame of the car.

    In the ego frame the car is at the origin and its heading is 0. The x axis points
    forward and the y axis points left. The first reference heading lands in -pi to pi.
    """
    x, y, _, theta = state
    c, s = np.cos(theta), np.sin(theta)
    dx, dy = ref[0] - x, ref[1] - y
    out = np.array(ref, dtype=float)
    out[0] = c * dx + s * dy
    out[1] = -s * dx + c * dy
    out[3] = wrap_angle(ref[3, 0] - theta) + (ref[3] - ref[3, 0])
    return out


def ego_to_world(state, points):
    """Moves ego-frame points (2, K) back into the world frame."""
    x, y, _, theta = state
    c, s = np.cos(theta), np.sin(theta)
    return np.vstack((x + c * points[0] - s * points[1], y + s * points[0] + c * points[1]))


def obstacle_to_ego(state, obstacle):
    """Moves an obstacle (x, y, radius, vx, vy) into the frame of the car."""
    ox, oy, radius, vx, vy = obstacle
    x, y, _, theta = state
    c, s = np.cos(theta), np.sin(theta)
    dx, dy = ox - x, oy - y
    return (c * dx + s * dy, -s * dx + c * dy, radius, c * vx + s * vy, -s * vx + c * vy)


def tracking_errors(path, state, s_hint=None):
    """Cross-track error (m, positive left of the path) and heading error (rad)."""
    s, offset = project(path, state[:2], s_hint)
    _, _, heading = sample(path, s)
    return offset, float(wrap_angle(state[3] - heading))
