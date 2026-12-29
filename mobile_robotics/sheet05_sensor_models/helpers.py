"""Sheet 05: code that is not a task (ours): the normal density, a sampler of readings, checks and plots.

exercise.py and solution.py load this module with course.sibling(__file__, "helpers").
"""

from __future__ import annotations

import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def normal_pdf(e, var):
    """Density of N(0, var) at e. `var` is a VARIANCE (sheet05.pdf p1 gives variances)."""
    e = np.asarray(e, dtype=float)
    return np.exp(-0.5 * e * e / var) / np.sqrt(2.0 * math.pi * var)


def wrap(a):
    """Angles to [-pi, pi)."""
    return (np.asarray(a, dtype=float) + math.pi) % (2.0 * math.pi) - math.pi


def wrapped_normal_pdf(e, var, k: int = 4):
    """Ours: the exact density of an angle wrap(b + noise) with noise ~ N(0, var): sum_k N(e + 2 pi k; 0, var)."""
    e = np.asarray(e, dtype=float)
    return sum(normal_pdf(e + 2.0 * math.pi * j, var) for j in range(-k, k + 1))


def observe(x, landmark) -> np.ndarray:
    """Independent reference for (r_hat, b_hat): the range-bearing model of fundamentals/landmark_slam/models.py
    (L07 p34 lines 2-3), written again here so that the tests do not depend on your expected_measurement."""
    x, lm = np.asarray(x, float), np.asarray(landmark, float)
    dx, dy = lm[..., 0] - x[..., 0], lm[..., 1] - x[..., 1]
    return np.stack([np.hypot(dx, dy), wrap(np.arctan2(dy, dx) - x[..., 2])], axis=-1)


def sample_range_bearing(rng: np.random.Generator, x, landmark, var_r: float, var_b: float, n: int) -> np.ndarray:
    """The generative model of Ex 2: z_r = r_hat + e_r, z_b = wrap(b_hat + e_b), e ~ N(0, var). Shape (n, 2)."""
    h = observe(x, landmark)
    z = np.empty((n, 2))
    z[:, 0] = h[0] + math.sqrt(var_r) * rng.standard_normal(n)
    z[:, 1] = wrap(h[1] + math.sqrt(var_b) * rng.standard_normal(n))
    return z


def circle_intersections(c0, r0: float, c1, r1: float) -> np.ndarray:
    """The two points at distance r0 from c0 and r1 from c1 (the places that explain both towers exactly)."""
    c0, c1 = np.asarray(c0, float), np.asarray(c1, float)
    d = float(np.hypot(*(c1 - c0)))
    a = (r0 * r0 - r1 * r1 + d * d) / (2.0 * d)
    h = math.sqrt(max(r0 * r0 - a * a, 0.0))
    u = (c1 - c0) / d
    p = c0 + a * u
    perp = np.array([-u[1], u[0]])
    return np.array([p + h * perp, p - h * perp])


def integrate_2d(f, xs, ys) -> float:
    """Riemann sum of f(points of shape (ny, nx, 2)) on the regular grid xs x ys (cell area dx dy)."""
    X, Y = np.meshgrid(xs, ys)
    vals = f(np.stack([X, Y], axis=-1))
    return float(vals.sum() * (xs[1] - xs[0]) * (ys[1] - ys[0]))


# --- plots ----------------------------------------------------------------------------------------

def plot_likelihood(xs, ys, Z, marks: dict[str, tuple], towers, distances, path) -> None:
    """Left: the likelihood surface in 3D (sheet05.pdf p1, Ex 1b). Right: the same as a map from above."""
    X, Y = np.meshgrid(xs, ys)
    fig = plt.figure(figsize=(12, 5.4))
    ax = fig.add_subplot(1, 2, 1, projection="3d")
    ax.plot_surface(X, Y, Z, cmap="viridis", rstride=4, cstride=4, linewidth=0, alpha=0.8)
    styles = {"university m0": ("o", "tab:green"), "home m1": ("o", "tab:red"),
              "tower x0": ("^", "tab:green"), "tower x1": ("^", "tab:red")}
    for name, (p, z) in marks.items():
        mk, col = styles.get(name, ("s", "k"))
        ax.scatter([p[0]], [p[1]], [z], marker=mk, color=col, s=60, depthshade=False, label=f"{name} ({z:.4f})")
    ax.set_xlabel("m_x")
    ax.set_ylabel("m_y")
    ax.set_zlabel("p(z | m)")
    ax.legend(fontsize=7, loc="upper left")
    ax.set_title("likelihood p(z | m) over the places m", fontsize=9)
    ax2 = fig.add_subplot(1, 2, 2)
    im = ax2.imshow(Z, origin="lower", extent=(xs[0], xs[-1], ys[0], ys[-1]), cmap="viridis", aspect="equal")
    t = np.linspace(0, 2 * math.pi, 300)
    for (cx, cy), r in zip(towers, distances):
        ax2.plot(cx + r * np.cos(t), cy + r * np.sin(t), "w--", lw=0.8)
    for name, (p, _) in marks.items():
        mk, col = styles.get(name, ("s", "k"))
        ax2.plot(p[0], p[1], mk, color=col, ms=9, mec="w", label=name)
    fig.colorbar(im, ax=ax2, label="p(z | m)")
    ax2.legend(fontsize=7, loc="lower right")
    ax2.set_xlabel("m_x")
    ax2.set_ylabel("m_y")
    ax2.set_title("from above; dashed: circles of radius d_i around the towers", fontsize=9)
    fig.suptitle("Sheet 05, Ex 1b: a likelihood, not a density over m")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_range_bearing(cases: list[dict], path) -> None:
    """For each noise case: histogram of the sampled bearing error against the slide density and the wrapped one."""
    fig, axes = plt.subplots(1, len(cases) + 1, figsize=(4.2 * (len(cases) + 1), 3.5))
    ax = axes[0]
    c = cases[0]
    ax.hist(c["z_r"], bins=80, density=True, color="tab:blue", alpha=0.6, label="samples")
    g = np.linspace(c["z_r"].min(), c["z_r"].max(), 400)
    ax.plot(g, normal_pdf(g - c["r_hat"], c["var_r"]), "r", lw=1.5, label="N(r_hat, sigma_r^2)")
    ax.set_title(f"range, sigma_r = {math.sqrt(c['var_r']):.2f} m", fontsize=9)
    ax.set_xlabel("z_r [m]")
    ax.legend(fontsize=7)
    e = np.linspace(-math.pi, math.pi, 721)
    for ax, c in zip(axes[1:], cases):
        ax.hist(c["e_b"], bins=90, range=(-math.pi, math.pi), density=True, color="tab:blue", alpha=0.6, label="samples")
        ax.plot(e, normal_pdf(e, c["var_b"]), "r", lw=1.5, label="N(e; 0, sigma_b^2), wrapped error")
        ax.plot(e, wrapped_normal_pdf(e, c["var_b"]), "k--", lw=1, label="wrapped normal (exact)")
        ax.set_title(f"bearing error, sigma_b = {math.sqrt(c['var_b']):.2f} rad", fontsize=9)
        ax.set_xlabel("wrap(z_b - b_hat) [rad]")
        ax.set_xlim(-math.pi, math.pi)
        ax.legend(fontsize=6, loc="upper left")
    axes[0].set_ylabel("density")
    fig.suptitle("Sheet 05, Ex 2: sampled readings against the derived density p(z | x, l)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
