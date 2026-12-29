"""Sheet 01, transforms and a laser scan: code that is not a task (ours).

exercise.py and solution.py load this module with course.sibling(__file__, "helpers").
Contents: the numbers of the sheet, a reader for the private scan, a 2D ray caster for synthetic scans,
two synthetic worlds (an opaque room, and a room with a fence of square posts), distances to walls, plots.

The ray caster and the worlds are independent of the tasks: they use trigonometry only, no homogeneous matrices.
So the tests can check your matrices against them.
"""

from __future__ import annotations

import math
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

_REPO = pathlib.Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))
from mobile_robotics import course  # noqa: E402

# ---------------------------------------------------------------- numbers of the sheet (sheet01.pdf p1-2)
ROBOT_POSE = (1.0, 0.5, math.pi / 4)   # Ex 2: robot pose in the world frame (x [m], y [m], theta [rad])
LASER_MOUNT = (0.2, 0.0, math.pi)      # Ex 2: laser pose in the robot frame: 0.2 m ahead, turned by pi
FOV = math.pi                          # Ex 2: first beam at -pi/2, last beam at +pi/2 (laser frame)

# ---------------------------------------------------------------- our example for Ex 1 (the sheet gives symbols only)
EXAMPLE_X1 = (2.0, 1.0, math.pi / 2)   # pose x1 in the global frame
EXAMPLE_X2 = (4.0, 2.0, math.pi)       # pose x2 in the global frame
EXAMPLE_L = (1.0, 0.0)                 # landmark in the frame of x1: 1 m straight ahead

# ---------------------------------------------------------------- deck 04 p9 (sonar)
SONAR_OPENING_DEG = 15.0
SONAR_MAX_RANGE = 10.0                 # m
SPEED_OF_SOUND = 330.0                 # m/s, the value of the slide

# ---------------------------------------------------------------- see-through detector (our defaults, README Ex 2b)
JUMP = 1.0                             # m: a far beam ends at least this much behind both neighbours
MAX_GAP = 0.3                          # m: the two near end points that frame the far beam are closer than this


def wrap(theta):
    """Angle(s) in radians mapped to [-pi, pi)."""
    return (np.asarray(theta, dtype=float) + math.pi) % (2.0 * math.pi) - math.pi


def load_scan() -> np.ndarray:
    """The 361 ranges [m] of laserscan.dat from the private copy (sheet01.pdf p1). The file holds one line."""
    return np.loadtxt(course.laserscan_file())


# ---------------------------------------------------------------- 2D ray casting
def raycast(segments: np.ndarray, origin, directions, max_range: float = 30.0) -> tuple[np.ndarray, np.ndarray]:
    """Cast rays from `origin` along the world angles `directions` [rad] against wall segments.

    segments: (m, 4) rows (x0, y0, x1, y1). Returns (ranges, hit): ranges (n,) in metres, capped at max_range;
    hit (n,) the index of the first segment that each ray hits, or -1 for no hit.
    """
    segments = np.asarray(segments, dtype=float)
    o = np.asarray(origin, dtype=float)
    d = np.c_[np.cos(directions), np.sin(directions)]                       # (n, 2)
    p, e = segments[:, :2], segments[:, 2:] - segments[:, :2]                # (m, 2) start and edge
    w = p[None, :, :] - o[None, None, :]                                     # (1, m, 2)
    # Solve o + t d = p + u e for (t, u). Cramer's rule with det = d_y e_x - d_x e_y.
    det = d[:, None, 1] * e[None, :, 0] - d[:, None, 0] * e[None, :, 1]     # (n, m)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (w[..., 1] * e[None, :, 0] - w[..., 0] * e[None, :, 1]) / det
        u = (d[:, None, 0] * w[..., 1] - d[:, None, 1] * w[..., 0]) / det
    valid = (np.abs(det) > 1e-12) & (t > 1e-9) & (u >= 0.0) & (u <= 1.0)
    t = np.where(valid, t, np.inf)
    hit = np.argmin(t, axis=1)
    ranges = t[np.arange(len(d)), hit]
    hit = np.where(np.isfinite(ranges), hit, -1)
    return np.minimum(ranges, max_range), hit


def distance_to_segments(points, segments) -> np.ndarray:
    """Shortest distance [m] from each point (n, 2) to the set of segments (m, 4)."""
    pts = np.atleast_2d(np.asarray(points, dtype=float))
    segments = np.asarray(segments, dtype=float)
    p, e = segments[:, :2], segments[:, 2:] - segments[:, :2]
    rel = pts[:, None, :] - p[None, :, :]                                     # (n, m, 2)
    s = np.clip(np.einsum("nmk,mk->nm", rel, e) / np.einsum("mk,mk->m", e, e), 0.0, 1.0)
    closest = p[None] + s[..., None] * e[None]
    return np.min(np.linalg.norm(pts[:, None, :] - closest, axis=2), axis=1)


# ---------------------------------------------------------------- synthetic worlds
def box_segments(cx: float, cy: float, half: float) -> np.ndarray:
    """The 4 sides of a square post with centre (cx, cy) and side 2 * half."""
    c = [(cx - half, cy - half), (cx + half, cy - half), (cx + half, cy + half), (cx - half, cy + half)]
    return np.array([[*c[i], *c[(i + 1) % 4]] for i in range(4)])


def opaque_room() -> np.ndarray:
    """A 10 m x 6 m room in the frame of a sensor at the origin, with a 0.9 m wide doorway in the wall y = -3."""
    return np.array([
        [-2.0, -3.0, 3.0, -3.0], [3.9, -3.0, 8.0, -3.0],     # wall y = -3 with a doorway from x = 3.0 to 3.9
        [8.0, -3.0, 8.0, 3.0], [8.0, 3.0, -2.0, 3.0], [-2.0, 3.0, -2.0, -3.0],
    ])


FENCE_Y, FENCE_X0, FENCE_X1 = 1.0, -1.0, 7.0   # the fence line of fenced_room(): y = 1 m from x = -1 m to 7 m


def fenced_room(post: float = 0.05, spacing: float = 0.15) -> tuple[np.ndarray, int]:
    """opaque_room() plus a fence of square posts (side `post`, centre distance `spacing`) on the line y = 1 m.

    Returns (segments, n_room): the first n_room rows are the room walls, the other rows the posts.
    """
    room = opaque_room()
    xs = np.arange(FENCE_X0, FENCE_X1 + 1e-9, spacing)
    posts = np.vstack([box_segments(x, FENCE_Y, post / 2.0) for x in xs])
    return np.vstack([room, posts]), len(room)


def fence_open_fraction(phi, post: float = 0.05, spacing: float = 0.15) -> np.ndarray:
    """Fraction of beams at angle phi [rad] to the fence line that pass a fence of square posts (README Ex 2b).

    A post of side a shades a + a cot(phi) of the line, so the open fraction is max(0, 1 - a/s - (a/s) cot(phi)).
    """
    phi = np.asarray(phi, dtype=float)
    with np.errstate(divide="ignore"):
        cot = np.cos(phi) / np.sin(phi)
    return np.clip(1.0 - post / spacing - (post / spacing) * cot, 0.0, 1.0)


def passed_fence(ranges, angles, hit, n_room: int) -> np.ndarray:
    """Ground truth of the fence world (sensor at the origin, heading 0): beams that crossed the fence line between
    two posts and ended on a room wall."""
    ranges, angles = np.asarray(ranges, dtype=float), np.asarray(angles, dtype=float)
    up = np.sin(angles) > 1e-9
    with np.errstate(divide="ignore", invalid="ignore"):
        x_cross = np.where(up, FENCE_Y * np.cos(angles) / np.sin(angles), np.inf)
    crosses = up & (x_cross >= FENCE_X0) & (x_cross <= FENCE_X1) & (ranges * np.sin(angles) > FENCE_Y)
    return crosses & (hit >= 0) & (hit < n_room)


def synthetic_scan(segments, laser_pose_world, n_beams: int = 361, fov: float = FOV,
                   max_range: float = 30.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A noise-free scan of `segments` from a laser at laser_pose_world = (x, y, theta).

    Returns (ranges, angles in the laser frame, hit index). Beam k points at theta + angle_k in the world.
    """
    x, y, theta = laser_pose_world
    angles = np.linspace(-fov / 2.0, fov / 2.0, n_beams)
    ranges, hit = raycast(segments, (x, y), theta + angles, max_range)
    return ranges, angles, hit


def laser_pose_trig(robot_pose=ROBOT_POSE, mount=LASER_MOUNT) -> tuple[float, float, float]:
    """The laser pose in the world from trigonometry only (no matrices). The tests compare your matrices with it."""
    xr, yr, tr = robot_pose
    xm, ym, tm = mount
    return (xr + math.cos(tr) * xm - math.sin(tr) * ym, yr + math.sin(tr) * xm + math.cos(tr) * ym,
            float(wrap(tr + tm)))


def world_around_robot() -> np.ndarray:
    """A synthetic world in the global frame around ROBOT_POSE: an L-shaped room and one pillar."""
    return np.vstack([
        np.array([[-6.0, -6.0, 6.0, -6.0], [6.0, -6.0, 6.0, 4.0], [6.0, 4.0, -6.0, 4.0], [-6.0, 4.0, -6.0, -6.0],
                  [-6.0, -2.0, -2.0, -2.0]]),
        box_segments(-1.0, -1.5, 0.3),
    ])


# ---------------------------------------------------------------- analysis of the real scan
def line_hits(points: np.ndarray, coord: int, value: float, tol: float = 0.25) -> np.ndarray:
    """Mask of end points with |points[:, coord] - value| < tol, for example the points on the line y = 7 m."""
    return np.abs(np.asarray(points)[:, coord] - value) < tol


# ---------------------------------------------------------------- plots
def plot_scan_laser(points: np.ndarray, flags: np.ndarray, path, title: str) -> None:
    """End points in the laser frame; flagged (see-through) beams in red with their rays."""
    fig, ax = plt.subplots(figsize=(5.6, 5.6))
    for p in points[flags]:
        ax.plot([0.0, p[0]], [0.0, p[1]], color="tab:red", lw=0.4, alpha=0.5)
    ax.plot(points[~flags, 0], points[~flags, 1], ".", color="k", ms=3, label="end point")
    ax.plot(points[flags, 0], points[flags, 1], ".", color="tab:red", ms=5, label="see-through beam")
    ax.plot(0.0, 0.0, "^", color="tab:orange", ms=9, label="laser")
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x in the laser frame [m]")
    ax.set_ylabel("y in the laser frame [m]")
    ax.set_title(title, fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _arrow(ax, x, y, theta, color, label, length=0.8):
    ax.annotate("", xy=(x + length * math.cos(theta), y + length * math.sin(theta)), xytext=(x, y),
                arrowprops=dict(arrowstyle="->", color=color, lw=2))
    ax.plot(x, y, "o", color=color, ms=6, label=label)


def plot_scan_world(points_world: np.ndarray, flags: np.ndarray, robot_pose, laser_pose, path, title: str,
                    walls: np.ndarray | None = None) -> None:
    """End points, robot centre and laser centre in the world frame. Arrows show the headings."""
    fig, ax = plt.subplots(figsize=(6.2, 5.6))
    if walls is not None:
        for s in walls:
            ax.plot([s[0], s[2]], [s[1], s[3]], color="0.75", lw=2)
    ax.plot(points_world[~flags, 0], points_world[~flags, 1], ".", color="k", ms=3, label="end point")
    if flags.any():
        ax.plot(points_world[flags, 0], points_world[flags, 1], ".", color="tab:red", ms=5, label="see-through beam")
    _arrow(ax, *robot_pose, "tab:blue", "robot centre and heading")
    _arrow(ax, *laser_pose, "tab:orange", "laser centre and heading")
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x in the world frame [m]")
    ax.set_ylabel("y in the world frame [m]")
    ax.set_title(title, fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_see_through_by_angle(bins_deg, real_fraction, fence_fraction, theory_deg, theory_fraction, path) -> None:
    """Fraction of see-through beams per bin of beam angle: the real scan, the synthetic fence, the fence formula."""
    centres = 0.5 * (np.asarray(bins_deg[:-1]) + np.asarray(bins_deg[1:]))
    width = 0.4 * (bins_deg[1] - bins_deg[0])
    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    if real_fraction is not None:
        ax.bar(centres - width / 2, real_fraction, width=width, color="tab:red", label="laserscan.dat: flagged beams")
    ax.bar(centres + width / 2, fence_fraction, width=width, color="tab:green",
           label="synthetic fence: beams that pass")
    ax.plot(theory_deg, theory_fraction, color="k", lw=1.5, label="fence formula (square posts)")
    ax.set_xlabel("beam angle in the laser frame [deg]")
    ax.set_ylabel("fraction of beams")
    ax.set_xlim(bins_deg[0], bins_deg[-1])
    ax.set_ylim(0.0, 1.0)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="upper left")
    ax.set_title("See-through beams by beam angle", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
