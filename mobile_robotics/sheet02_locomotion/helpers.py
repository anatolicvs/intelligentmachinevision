"""Sheet 02, differential drive and control paradigms: code that is not a task (ours).

exercise.py and solution.py load this module with course.sibling(__file__, "helpers").
Contents: the numbers of the sheet, a reference integrator of the motion equations (SciPy), a midpoint integrator
for the error study, the geometry of the potential-field map, and plots.
Functions that need your diffdrive take it as an argument, so this module never calls a task by itself.
"""

from __future__ import annotations

import math
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.integrate import solve_ivp  # noqa: E402

_REPO = pathlib.Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

# ---------------------------------------------------------------- numbers of the sheet (sheet02.pdf p1-2)
START = (1.0, 2.0, math.pi / 2)        # Ex 1: start pose (x [m], y [m], theta [rad])
GOAL = (1.5, 2.0, math.pi / 2)         # Ex 1: goal pose
D = 0.5                                # Ex 1: distance between start and goal [m]
L_SHEET = 0.5                          # Ex 2b: distance between the wheels [m]
V_MAX = 0.2                            # Ex 1c: the sheet keeps the wheel speed limit v as a symbol. Our value [m/s].
SEQUENCE_START = (1.5, 2.0, math.pi / 2)                       # Ex 2b
COMMANDS = [(0.3, 0.3, 3.0), (0.1, -0.1, 1.0), (0.2, 0.0, 2.0)]  # Ex 2b: c1, c2, c3 as (v_l [m/s], v_r [m/s], t [s])
OFFICIAL_POSES = [(1.5, 2.9, 1.570796), (1.5, 2.9, 1.170796), (1.639676, 3.035655, 0.370796)]  # solution 02 p4
EULER_STEPS = (0.5, 0.2, 0.1, 0.05, 0.01, 0.001)              # step sizes [s] of the Euler study
PORA_DT = 0.01                         # Euler step of PoRA ch01: third_party/pora-exercises/ch01/exercises/dynamics.py:6

# ---------------------------------------------------------------- potential-field map (ours, after 02-paradigms p19)
CUP = np.array([[3.5, 6.5, 6.0, 6.5],   # top wall
                [6.0, 6.5, 6.0, 3.5],   # back wall, between the cup and the goal
                [6.0, 3.5, 3.5, 3.5]])  # bottom wall. The cup is open to the left.
PF_GOAL = (8.5, 5.0)
PF_START_PASS = (1.0, 1.5)             # starts below the cup
PF_START_TRAP = (1.0, 5.0)             # starts in front of the open side of the cup
K_ATT, K_REP, D0 = 1.0, 1.0, 1.0       # gains and influence distance [m] of the field
MAX_STEP, GAIN, MAX_STEPS, TOL = 0.05, 0.05, 5000, 0.05


def wrap(theta):
    """Angle(s) in radians mapped to [-pi, pi)."""
    return (np.asarray(theta, dtype=float) + math.pi) % (2.0 * math.pi) - math.pi


def pose_error(a, b) -> tuple[float, float]:
    """(position error [m], absolute wrapped heading error [rad]) between two poses."""
    return float(math.hypot(a[0] - b[0], a[1] - b[1])), float(abs(wrap(a[2] - b[2])))


# ---------------------------------------------------------------- reference integrators of the motion equations
def ode_reference(x, y, theta, v_l, v_r, t, l) -> tuple[float, float, float]:
    """Integrate x' = v cos(theta), y' = v sin(theta), theta' = omega (03-locomotion p5-6) with SciPy.

    v = (v_r + v_l) / 2, omega = (v_r - v_l) / l (03-locomotion p4).
    Tolerances 1e-12: an independent check of diffdrive.
    """
    v, w = 0.5 * (v_r + v_l), (v_r - v_l) / l
    sol = solve_ivp(lambda _, s: [v * math.cos(s[2]), v * math.sin(s[2]), w], (0.0, t), [x, y, theta],
                    method="DOP853", rtol=1e-12, atol=1e-13)
    return tuple(float(s) for s in sol.y[:, -1])


def icc_form_exact_equality(x, y, theta, v_l, v_r, t, l) -> tuple[float, float, float]:
    """The ICC rotation of 03-locomotion p4-5, with an exact v_l == v_r test for the straight line.

    For the comparison in README Ex 2a only: near v_l == v_r it divides by a tiny v_r - v_l and loses digits.
    """
    if v_l == v_r:
        return x + v_l * t * math.cos(theta), y + v_l * t * math.sin(theta), theta
    R = 0.5 * l * (v_l + v_r) / (v_r - v_l)
    icc_x, icc_y = x - R * math.sin(theta), y + R * math.cos(theta)
    dth = (v_r - v_l) / l * t
    c, s = math.cos(dth), math.sin(dth)
    return (c * (x - icc_x) - s * (y - icc_y) + icc_x, s * (x - icc_x) + c * (y - icc_y) + icc_y, theta + dth)


def midpoint_diffdrive(x, y, theta, v_l, v_r, t, l, dt) -> tuple[float, float, float]:
    """The midpoint rule: each step moves along the heading at the middle of the step. Second order in dt."""
    v, w = 0.5 * (v_r + v_l), (v_r - v_l) / l
    n = max(1, int(round(t / dt)))
    h = t / n
    for _ in range(n):
        mid = theta + 0.5 * w * h
        x, y, theta = x + v * math.cos(mid) * h, y + v * math.sin(mid) * h, theta + w * h
    return x, y, theta


def trace(diffdrive, pose, commands, l, n: int = 60) -> np.ndarray:
    """Intermediate poses (k, 3) along a command sequence: diffdrive applied to parts of each driving time."""
    out = [np.asarray(pose, dtype=float)]
    for v_l, v_r, t in commands:
        x0, y0, th0 = out[-1]
        for s in np.linspace(t / n, t, n):
            out.append(np.asarray(diffdrive(x0, y0, th0, v_l, v_r, s, l), dtype=float))
    return np.array(out)


# ---------------------------------------------------------------- potential-field geometry
def closest_point(p, segment) -> tuple[np.ndarray, float]:
    """The closest point of one segment (x0, y0, x1, y1) to p, and its distance."""
    p = np.asarray(p, dtype=float)
    a, b = np.asarray(segment[:2], dtype=float), np.asarray(segment[2:], dtype=float)
    e = b - a
    s = float(np.clip(np.dot(p - a, e) / np.dot(e, e), 0.0, 1.0))
    c = a + s * e
    return c, float(np.linalg.norm(p - c))


def clearance(path, segments) -> float:
    """The smallest distance [m] between any point of the path and any wall."""
    return min(closest_point(q, s)[1] for q in np.atleast_2d(path) for s in segments)


def ring_is_higher(potential, p, radius: float = 0.05, n: int = 16) -> bool:
    """True if the potential is higher at all n points of a small ring around p: p is a local minimum."""
    u0 = potential(np.asarray(p, dtype=float))
    ring = [np.asarray(p) + radius * np.array([math.cos(a), math.sin(a)]) for a in np.linspace(0, 2 * math.pi, n,
                                                                                                endpoint=False)]
    return all(potential(q) > u0 for q in ring)


# ---------------------------------------------------------------- plots
def _pose_arrows(ax, poses, color, length=0.06):
    for x, y, th in poses:
        ax.annotate("", xy=(x + length * math.cos(th), y + length * math.sin(th)), xytext=(x, y),
                    arrowprops=dict(arrowstyle="->", color=color, lw=1.6))


def plot_plans(paths: dict, path) -> None:
    """Ex 1: the paths of several command plans from START to GOAL. Arrows show the start and goal headings."""
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    colors = plt.cm.viridis(np.linspace(0.0, 0.85, len(paths)))
    for (label, trace_xy), color in zip(paths.items(), colors):
        ax.plot(trace_xy[:, 0], trace_xy[:, 1], color=color, lw=2, label=label)
    _pose_arrows(ax, [START, GOAL], "k", 0.12)
    ax.plot([START[0], GOAL[0]], [START[1], GOAL[1]], "k.", ms=8)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    ax.set_title("Ex 1: plans from (1, 2, pi/2) to (1.5, 2, pi/2)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_length_vs_u(u, lengths, path) -> None:
    """Ex 1b: path length of the two-half-circle plan against the first chord u."""
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    ax.plot(u, lengths, color="tab:blue", lw=2, label="two half circles, chords u and d - u")
    ax.axhline(math.pi * D / 2, color="tab:red", ls="--", lw=1, label="pi d / 2 = pi / 4")
    ax.axhline(D, color="tab:green", ls=":", lw=1.5, label="turn, drive, turn: d = 0.5 m")
    ax.axvspan(0.0, D, color="0.9")
    ax.set_xlabel("first chord u [m]")
    ax.set_ylabel("path length [m]")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    ax.set_title("Ex 1b: every u in [0, d] gives the shortest two-command path", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_sequence(trace_xy: np.ndarray, poses: np.ndarray, path) -> None:
    """Ex 2b: the path of c1, c2, c3 with the pose after each command."""
    fig, ax = plt.subplots(figsize=(4.6, 4.6))
    ax.plot(trace_xy[:, 0], trace_xy[:, 1], color="tab:blue", lw=2, label="path of the robot centre")
    _pose_arrows(ax, poses, "tab:red", 0.12)
    labels: list[list] = []                           # poses at the same position share one label, e.g. "p1, p2"
    for k, (x, y, _) in enumerate(poses):
        if labels and math.hypot(x - labels[-1][0], y - labels[-1][1]) < 1e-9:
            labels[-1][2] += f", p{k}"
        else:
            labels.append([x, y, f"p{k}"])
    for x, y, text in labels:
        ax.annotate(text, (x, y), textcoords="offset points", xytext=(8, -12), fontsize=9)
    ax.set_xlim(1.2, 2.0)
    ax.set_ylim(1.9, 3.3)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="upper left")
    ax.set_title("Ex 2b: c1, c2, c3 from p0 = (1.5, 2, pi/2)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_euler(steps, euler_err, midpoint_err, path) -> None:
    """Extension: final position error against the step size, log-log."""
    fig, ax = plt.subplots(figsize=(5.4, 3.8))
    ax.loglog(steps, euler_err, "o-", color="tab:red", label="Euler (your euler_diffdrive)")
    ax.loglog(steps, midpoint_err, "s-", color="tab:green", label="midpoint rule")
    ax.axvline(PORA_DT, color="0.5", ls=":", lw=1.5, label="PoRA ch01 step, 0.01 s")
    ax.set_xlabel("step size dt [s]")
    ax.set_ylabel("position error after c1, c2, c3 [m]")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    ax.set_title("Euler error is proportional to dt", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_field(potential_fn, paths: dict, path, starts=None, reached=None) -> None:
    """Extension: the potential (log colour scale), the walls, the goal and the paths of the robot.

    starts, reached: an optional grid of start points and their outcome (small green dot: reaches the goal; red: stuck).
    """
    xs = ys = np.arange(0.03125, 10.0, 0.0625)   # cell centres: no grid point lies on a wall (U is infinite there)
    U = np.array([[potential_fn(np.array([x, y])) for x in xs] for y in ys])
    fig, ax = plt.subplots(figsize=(6.0, 5.2))
    cs = ax.contourf(xs, ys, np.log10(U + 1e-3), levels=30, cmap="Greys")
    fig.colorbar(cs, ax=ax, label="log10 of the potential U")
    if starts is not None:
        starts, reached = np.asarray(starts), np.asarray(reached, dtype=bool)
        ax.plot(starts[reached, 0], starts[reached, 1], ".", color="tab:green", ms=4, alpha=0.8)
        ax.plot(starts[~reached, 0], starts[~reached, 1], ".", color="tab:red", ms=4, alpha=0.8)
    for s in CUP:
        ax.plot([s[0], s[2]], [s[1], s[3]], color="k", lw=4)
    for (label, (trace_xy, color)) in paths.items():
        ax.plot(trace_xy[:, 0], trace_xy[:, 1], color=color, lw=2, label=label)
        ax.plot(*trace_xy[0], "o", color=color, ms=7)
        ax.plot(*trace_xy[-1], "x", color=color, ms=10, mew=2)
    ax.plot(*PF_GOAL, "*", color="gold", ms=18, mec="k", label="goal")
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.legend(fontsize=8, loc="upper left")
    ax.set_title("Potential field: one start passes, one start ends in the cup", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
