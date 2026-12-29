"""Sheet 04: code that is not a task (ours): exact moments, the slide p36 formula, machine name, plots.

exercise.py and solution.py load this module with course.sibling(__file__, "helpers").
"""

from __future__ import annotations

import math
import pathlib
import platform
import socket

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402

#: The noise parameters in the code of the official solution (solution 04 p6), used for its figure (p8).
#: The sheet asks for (0.1, 0.1, 0.01, 0.01) (sheet04.pdf p2). See README, "Course pitfall" of Ex 2.
ALPHA_OFFICIAL = (0.05, 0.05, 0.01, 0.01)


def machine() -> dict[str, str]:
    """Host name and CPU model, for the timing table."""
    cpu = platform.processor() or "unknown"
    try:
        for line in pathlib.Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    return {"host": socket.gethostname(), "cpu": cpu, "python": platform.python_version(), "numpy": np.__version__}


def motion_std(u, alpha) -> np.ndarray:
    """Standard deviations of (rot1, trans, rot2) for u = (rot1, rot2, trans), the sheet order (L06 p24 lines 2-4)."""
    rot1, rot2, trans = (abs(float(v)) for v in u)
    a1, a2, a3, a4 = alpha
    return np.array([a1 * rot1 + a2 * trans, a3 * trans + a4 * (rot1 + rot2), a1 * rot2 + a2 * trans])


def banana_moments(x, u, alpha) -> dict[str, np.ndarray]:
    """Ours: exact mean and standard deviation of (x', y') under the odometry model.

    x' = x + t cos(a), y' = y + t sin(a), a = theta + rot1_hat ~ N(theta + rot1, s1^2), t = trans_hat ~ N(trans, st^2).
    For a normal a: E cos(a) = cos(m) e^{-s^2/2} and E cos(2a) = cos(2m) e^{-2 s^2}. t and a are independent.
    """
    s1, st, _ = motion_std(u, alpha)
    m = float(x[2]) + float(u[0])
    t = float(u[2])
    e1, e2 = math.exp(-0.5 * s1 * s1), math.exp(-2.0 * s1 * s1)
    t2 = t * t + st * st
    mean = np.array([float(x[0]) + t * math.cos(m) * e1, float(x[1]) + t * math.sin(m) * e1])
    var_x = t2 * 0.5 * (1.0 + math.cos(2 * m) * e2) - (t * math.cos(m) * e1) ** 2
    var_y = t2 * 0.5 * (1.0 - math.cos(2 * m) * e2) - (t * math.sin(m) * e1) ** 2
    return {"mean": mean, "std": np.sqrt([var_x, var_y])}


def arc_end_pose(x, v: float, w: float, dt: float) -> np.ndarray:
    """Exact pose after dt with constant (v, w), from the integral of x' = v cos(th), y' = v sin(th), th' = w."""
    px, py, th = (float(a) for a in x)
    th2 = th + w * dt
    if abs(w) < 1e-12:
        return np.array([px + v * dt * math.cos(th), py + v * dt * math.sin(th), th2])
    r = v / w
    return np.array([px + r * (math.sin(th2) - math.sin(th)), py - r * (math.cos(th2) - math.cos(th)), th2])


def slide36_velocities(x, x_next, dt: float, center) -> tuple[float, float]:
    """(v, w) from two poses, as printed on L06 p36: r* = |p - c|, dth = atan2(..) - atan2(..), v = dth/dt r*.

    The slide takes r* >= 0 and does not wrap dth. A test shows the two effects (README, Ex 3).
    """
    cx, cy = float(center[0]), float(center[1])
    r = math.hypot(x[0] - cx, x[1] - cy)
    dth = math.atan2(x_next[1] - cy, x_next[0] - cx) - math.atan2(x[1] - cy, x[0] - cx)
    return dth / dt * r, dth / dt


def velocities_from_poses(x, x_next, dt: float, center) -> tuple[float, float]:
    """Ours: the slide p36 formula with dth wrapped to [-pi, pi) and the SIGNED radius lambda = v / w of Ex 3a.

    From Ex 3a: center - (x, y) = lambda (-sin th, cos th), so lambda = (c - p) . (-sin th, cos th).
    Valid for |w dt| < pi: two poses cannot tell a longer arc apart.
    """
    cx, cy = float(center[0]), float(center[1])
    lam = (cx - x[0]) * -math.sin(x[2]) + (cy - x[1]) * math.cos(x[2])
    dth = math.atan2(x_next[1] - cy, x_next[0] - cx) - math.atan2(x[1] - cy, x[0] - cx)
    dth = (dth + math.pi) % (2.0 * math.pi) - math.pi
    w = dth / dt
    return w * lam, w


# --- plots ----------------------------------------------------------------------------------------

def plot_samplers(samples: dict[str, np.ndarray], tails: dict[str, np.ndarray], path) -> None:
    """Three histograms (density) against N(0, 1). The last panel shows the tails of the larger `tails` draws."""
    names = list(samples)
    fig, axes = plt.subplots(1, len(names) + 1, figsize=(4.0 * (len(names) + 1), 3.4))
    grid = np.linspace(-7.0, 7.0, 701)
    pdf = np.exp(-0.5 * grid ** 2) / math.sqrt(2.0 * math.pi)
    for ax, name in zip(axes, names):
        ax.hist(samples[name], bins=120, range=(-6, 6), density=True, color="tab:blue", alpha=0.6, label="samples")
        ax.plot(grid, pdf, color="tab:red", lw=1.5, label="N(0, 1)")
        ax.set_title(name.replace("_", " "))
        ax.set_xlim(-6, 6)
        ax.set_xlabel("x")
        ax.legend(fontsize=7)
    ax = axes[-1]
    edges = np.linspace(-7.0, 7.0, 57)
    mid = 0.5 * (edges[1:] + edges[:-1])
    for name in names:
        h, _ = np.histogram(tails[name], bins=edges, density=True)
        ax.semilogy(mid[h > 0], h[h > 0], ".-", lw=1, label=name.replace("_", " "))
    ax.semilogy(grid, pdf, color="k", lw=1, label="N(0, 1)")
    ax.set_ylim(1e-7, 1)
    ax.set_title(f"tails, log scale ({len(next(iter(tails.values()))):,} samples)")
    ax.set_xlabel("x")
    ax.legend(fontsize=7)
    axes[0].set_ylabel("density")
    fig.suptitle("Sheet 04, Ex 1: normal samples from uniform samples")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_timing(timings: dict[str, dict[str, float]], cpu: str, repeat: int, path) -> None:
    """Two bar charts on a log scale: microseconds per call (1 sample) and nanoseconds per sample (vectorized)."""
    names = list(timings)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, key, label in [(axes[0], "per_call_us", "microseconds per call (1 sample)"),
                           (axes[1], "vectorized_ns_per_sample", "nanoseconds per sample (vectorized)")]:
        vals = [timings[n][key] for n in names]
        ax.barh(range(len(names)), vals, color=["tab:blue"] * 3 + ["tab:gray"] * (len(names) - 3))
        ax.set_yticks(range(len(names)), [n.replace("_", " ") for n in names], fontsize=8)
        ax.set_xscale("log")
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlim(min(vals) / 3, max(vals) * 3)
        ax.set_xlabel(label)
        for i, v in enumerate(vals):
            ax.text(v, i, f" {v:.3g}", va="center", fontsize=7)
        ax.invert_yaxis()
    fig.suptitle(f"Sheet 04, Ex 1: time, minimum of {repeat} timeit runs ({cpu})", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_motion_samples(panels: list[tuple[str, np.ndarray]], x0, x_free, path) -> None:
    """One scatter panel per noise setting, same axes: start pose, noise-free end pose, samples (x', y')."""
    fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 4.4), sharex=True, sharey=True)
    for ax, (title, s) in zip(np.atleast_1d(axes), panels):
        ax.plot(s[:, 0], s[:, 1], ".", ms=1.5, color="tab:red", alpha=0.5, label=f"{len(s)} samples")
        ax.plot(x0[0], x0[1], "o", color="tab:blue", label="start (2, 4)")
        ax.plot(x_free[0], x_free[1], "x", color="k", ms=8, label="no noise (2, 5)")
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("x [m]")
        ax.set_aspect("equal")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, loc="lower left")
    np.atleast_1d(axes)[0].set_ylabel("y [m]")
    np.atleast_1d(axes)[0].set_xlim(1.0, 3.0)
    np.atleast_1d(axes)[0].set_ylim(3.8, 5.2)
    fig.suptitle("Sheet 04, Ex 2c: the odometry motion model, u = (pi/2, 0, 1)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_circle(x, x_next, center_v, center_p, path) -> None:
    """Ex 3: the arc, the chord, its perpendicular bisector, and the two centers."""
    x, x_next = np.asarray(x, float), np.asarray(x_next, float)
    c = np.asarray(center_v, float)
    r = math.hypot(*(x[:2] - c))
    a0 = math.atan2(x[1] - c[1], x[0] - c[0])
    a1 = math.atan2(x_next[1] - c[1], x_next[0] - c[0])
    da = (a1 - a0 + math.pi) % (2 * math.pi) - math.pi
    t = np.linspace(0.0, 1.0, 100)
    fig, ax = plt.subplots(figsize=(5.0, 5.0))
    full = np.linspace(0, 2 * math.pi, 300)
    ax.plot(c[0] + r * np.cos(full), c[1] + r * np.sin(full), color="0.85", lw=1)
    ax.plot(c[0] + r * np.cos(a0 + da * t), c[1] + r * np.sin(a0 + da * t), color="tab:blue", lw=2, label="arc")
    ax.plot([x[0], x_next[0]], [x[1], x_next[1]], "k--", lw=1, label="chord")
    mid = 0.5 * (x[:2] + x_next[:2])
    d = np.array([x[1] - x_next[1], x_next[0] - x[0]])
    ax.plot([mid[0] - 2 * d[0], mid[0] + 2 * d[0]], [mid[1] - 2 * d[1], mid[1] + 2 * d[1]], color="tab:green",
            lw=1, label="mid + mu (y - y', x' - x)")
    for p, name in [(x, "start"), (x_next, "end")]:
        ax.arrow(p[0], p[1], 0.4 * math.cos(p[2]), 0.4 * math.sin(p[2]), head_width=0.08, color="k")
        ax.annotate(name, p[:2], textcoords="offset points", xytext=(6, -12), fontsize=8)
    ax.plot(*center_v, "o", ms=10, mfc="none", color="tab:red", label="center from (v, w), Ex 3a")
    ax.plot(*center_p, "+", ms=12, color="tab:purple", label="center from the poses, Ex 3b-c")
    ax.set_aspect("equal")
    ax.set_xlim(c[0] - 1.3 * r, c[0] + 1.3 * r)
    ax.set_ylim(c[1] - 1.3 * r, c[1] + 1.3 * r)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc="upper left")
    ax.set_title("Sheet 04, Ex 3: the circle of the velocity model", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
