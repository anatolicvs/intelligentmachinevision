"""Sheet 06: code that is not a task (ours): data readers, a simulator with ground truth, the filter loop, plots.

run.py and the tests load this module with course.sibling(__file__, "helpers").
The loop follows the course framework (pf_framework/code/particle_filter.py, private): uniform start in the map
limits, then for each step: sample the motion model, weight, resample. The framework's estimate is the mean pose.
"""

from __future__ import annotations

import pathlib
import tempfile
import time
from dataclasses import dataclass

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from fundamentals.landmark_slam import course_data as ls_data  # noqa: E402
from fundamentals.landmark_slam import simulator as ls_sim  # noqa: E402
from fundamentals.mcl.motion import apply_odometry, wrap_angle  # noqa: E402
from mobile_robotics import course  # noqa: E402

MAP_LIMITS = (-1.0, 12.0, 0.0, 10.0)  # x_min, x_max, y_min, y_max of the uniform start (particle_filter.py:172)
PLOT_LIMITS = (-2.0, 13.0, -2.5, 11.0)  # a margin around MAP_LIMITS: a lost filter can leave the start area
N_PARTICLES = 1000  # particle_filter.py:173
Step = ls_data.Step  # odometry (r1, t, r2), ids (k,), z (k, 2) = (range, bearing)


@dataclass
class Data:
    landmarks: dict[int, np.ndarray]  # id -> (x, y), ids as in world.dat (1-based)
    steps: list  # list of Step, ids 1-based
    truth: np.ndarray | None = None  # (T + 1, 3) true poses; None for the course data


def have_course_data() -> bool:
    return course.data_file("pf_framework", "world.dat").is_file() and \
        course.data_file("pf_framework", "sensor_data.dat").is_file()


def load_course() -> Data:
    """The course data (private copy): 9 landmarks, 331 steps, no ground truth."""
    return Data(ls_data.read_world(course.data_file("pf_framework", "world.dat")),
                ls_data.read_sensor_data(course.data_file("pf_framework", "sensor_data.dat")))


def simulate(seed: int, directory: str | pathlib.Path | None = None) -> Data:
    """A run like the course data, with ground truth: fundamentals/landmark_slam/simulator.py (defaults:
    9 random landmarks, the course-like path of 0.1 m steps, motion noise alpha of the sheet, readings within 5 m,
    noise 0.1 m and 0.05 rad). We write it in the course format and read it back with the course reader."""
    run = ls_sim.simulate(ls_sim.SimConfig(), seed)
    with tempfile.TemporaryDirectory() as tmp:
        d = pathlib.Path(directory) if directory is not None else pathlib.Path(tmp)
        run.write(d)
        return Data(ls_data.read_world(d / "world.dat"), ls_data.read_sensor_data(d / "sensor_data.dat"),
                    ls_data.read_ground_truth(d / "ground_truth.dat"))


def initial_particles(rng: np.random.Generator, n: int, limits=MAP_LIMITS) -> np.ndarray:
    """Uniform in the map limits, heading uniform in [-pi, pi) (as initialize_particles of the framework)."""
    return np.column_stack([rng.uniform(limits[0], limits[1], n), rng.uniform(limits[2], limits[3], n),
                            rng.uniform(-np.pi, np.pi, n)])


def mean_pose(particles: np.ndarray) -> np.ndarray:
    """Mean x and y; the heading is the angle of the mean unit vector (the framework does the same)."""
    p = np.asarray(particles, float)
    return np.array([p[:, 0].mean(), p[:, 1].mean(), np.arctan2(np.sin(p[:, 2]).mean(), np.cos(p[:, 2]).mean())])


def run_particle_filter(m, data: Data, n_particles: int = N_PARTICLES, seed: int = 0, limits=MAP_LIMITS,
                        snapshot_steps=(), start_pose=None) -> dict:
    """The loop of the framework with the task functions of module m (exercise or solution).

    start_pose None: global start, uniform in the map limits (the framework). Else all particles start at
    start_pose ("tracking"; ours). Returns the mean pose after each step (row 0: the start), n_eff before each
    resampling, particle snapshots (after the resampling of the listed steps) and the wall time.
    """
    rng = np.random.default_rng(seed)
    if start_pose is None:
        p = initial_particles(rng, n_particles, limits)
    else:
        p = np.tile(np.asarray(start_pose, float), (n_particles, 1))
    est, neff, snaps = [mean_pose(p)], [], {}
    if 0 in snapshot_steps:
        snaps[0] = p.copy()
    t0 = time.perf_counter()
    for k, s in enumerate(data.steps, start=1):
        p = m.sample_motion_model(rng, s.odometry, p, m.ALPHA)
        w = m.eval_sensor_model(s.ids, s.z[:, 0], p, data.landmarks, m.SIGMA_R)
        neff.append(1.0 / float(np.sum(w * w)))
        p = m.resample_particles(rng, p, w)
        est.append(mean_pose(p))
        if k in snapshot_steps:
            snaps[k] = p.copy()
    return {"estimates": np.array(est), "n_eff": np.array(neff), "snapshots": snaps,
            "seconds": time.perf_counter() - t0}


def errors(estimates: np.ndarray, truth: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Position error [m] and absolute heading error [rad] at each step."""
    pos = np.hypot(estimates[:, 0] - truth[:, 0], estimates[:, 1] - truth[:, 1])
    return pos, np.abs(wrap_angle(estimates[:, 2] - truth[:, 2]))


def converged_at(pos_err: np.ndarray, limit: float = 0.5) -> int | None:
    """The first step from which the position error stays below `limit` until the end (None: never)."""
    bad = np.nonzero(pos_err >= limit)[0]
    k = 0 if bad.size == 0 else int(bad[-1]) + 1
    return None if k >= pos_err.size else k


def residuals(estimates: np.ndarray, data: Data, first_step: int = 50) -> tuple[np.ndarray, np.ndarray]:
    """Range and bearing residuals z - h(estimate) of all readings from step `first_step` on.

    The filter uses only the ranges. The bearings are held out: their residuals test the estimated heading.
    """
    rr, rb = [], []
    for k, s in enumerate(data.steps, start=1):
        if k < first_step or s.ids.size == 0:
            continue
        x = estimates[k]
        lm = np.array([data.landmarks[int(i)] for i in s.ids])
        dx, dy = lm[:, 0] - x[0], lm[:, 1] - x[1]
        rr.append(s.z[:, 0] - np.hypot(dx, dy))
        rb.append(wrap_angle(s.z[:, 1] - (np.arctan2(dy, dx) - x[2])))
    return np.concatenate(rr), np.concatenate(rb)


def dead_reckoning(steps, start=(0.0, 0.0, 0.0)) -> np.ndarray:
    """Poses from the odometry alone, without noise, from `start`."""
    poses = [np.asarray(start, float)]
    for s in steps:
        poses.append(apply_odometry(poses[-1][None, :], s.odometry)[0])
    return np.array(poses)


# --- plots ----------------------------------------------------------------------------------------

def plot_discrete(beliefs: np.ndarray, commands, path) -> None:
    """Left: every belief as one row. Right: the final belief, with the beliefs after 9 and after 11 commands."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0), gridspec_kw={"width_ratios": [1.0, 1.3]})
    ax = axes[0]
    im = ax.imshow(beliefs, aspect="auto", cmap="magma", origin="upper", vmin=0, vmax=1)
    labels = ["start"] + [f"{k}: {'fwd' if u > 0 else 'back'}" for k, u in enumerate(commands, start=1)]
    ax.set_yticks(range(len(labels)), labels, fontsize=7)
    ax.set_xticks(range(0, beliefs.shape[1], 2))
    ax.set_xlabel("cell index (0-based; the start is the 10th cell, index 9)")
    fig.colorbar(im, ax=ax, label="belief")
    ax.set_title("belief after each command", fontsize=9)
    ax = axes[1]
    cells = np.arange(beliefs.shape[1])
    ax.bar(cells, beliefs[-1], width=0.8, color="tab:blue", label=f"after all {len(commands)} commands")
    ax.step(cells, beliefs[9], where="mid", color="tab:orange", lw=1.2, label="after 9 forward")
    ax.step(cells, beliefs[-2], where="mid", color="tab:gray", lw=1.0, ls="--",
            label=f"after {len(commands) - 1} commands (the last plot of solution 06 p3)")
    ax.set_xlabel("cell index")
    ax.set_ylabel("belief")
    ax.set_xticks(cells[::2])
    ax.legend(fontsize=7)
    ax.set_title("final belief", fontsize=9)
    fig.suptitle("Sheet 06, Ex 1: discrete Bayes filter, 20 cells, 9 forward and 3 backward commands")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_pf_course(data: Data, rows: list[tuple[str, dict]], dead: np.ndarray, path) -> None:
    """One row per run: particle clouds at some steps, then the estimated path against dead reckoning."""
    lm = np.array(list(data.landmarks.values()))
    snaps = sorted(rows[0][1]["snapshots"])
    fig, axes = plt.subplots(len(rows), len(snaps) + 1, figsize=(3.3 * (len(snaps) + 1), 3.2 * len(rows)),
                             squeeze=False)
    for r, (title, run) in enumerate(rows):
        for ax, k in zip(axes[r], snaps):
            p = run["snapshots"][k]
            ax.plot(p[:, 0], p[:, 1], ".", ms=1, color="tab:red", alpha=0.5)
            ax.plot(lm[:, 0], lm[:, 1], "o", color="tab:blue", ms=5)
            e = run["estimates"][k]
            ax.arrow(e[0], e[1], 0.6 * np.cos(e[2]), 0.6 * np.sin(e[2]), head_width=0.25, color="k")
            ax.set_title(("start" if k == 0 else f"after step {k}") + (f"\n{title}" if k == snaps[0] else ""),
                         fontsize=8)
            ax.set_xlim(PLOT_LIMITS[0], PLOT_LIMITS[1])
            ax.set_ylim(PLOT_LIMITS[2], PLOT_LIMITS[3])
            ax.set_aspect("equal")
        ax = axes[r][-1]
        est = run["estimates"]
        ax.plot(est[1:, 0], est[1:, 1], color="tab:red", lw=1.2, label="filter (mean pose)")
        ax.plot(dead[:, 0], dead[:, 1], color="k", lw=1, ls="--", label="odometry from (0, 0, 0)")
        ax.plot(lm[:, 0], lm[:, 1], "o", color="tab:blue", ms=5, label="landmarks")
        ax.set_xlim(PLOT_LIMITS[0], PLOT_LIMITS[1])
        ax.set_ylim(PLOT_LIMITS[2], PLOT_LIMITS[3])
        ax.set_aspect("equal")
        ax.legend(fontsize=6, loc="upper right")
        ax.set_title("paths", fontsize=8)
    fig.suptitle("Sheet 06, Ex 2: particle filter on the course data (global start, resampling at every step)")
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def plot_pf_synthetic(curves: dict[int, np.ndarray], example: tuple[Data, np.ndarray], title: str, path) -> None:
    """Left: position error over the steps, median and 10-90 % band over seeds, per particle count.
    Right: one simulated run, the true path against the estimate."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0))
    ax = axes[0]
    for n, c in sorted(curves.items()):
        k = np.arange(c.shape[1])
        med, lo, hi = np.median(c, axis=0), np.percentile(c, 10, axis=0), np.percentile(c, 90, axis=0)
        line, = ax.semilogy(k, med, lw=1.2, label=f"{n} particles, median")
        ax.fill_between(k, np.maximum(lo, 1e-3), hi, color=line.get_color(), alpha=0.15)
    ax.set_xlabel("step")
    ax.set_ylabel("position error [m]")
    ax.set_ylim(5e-3, 20)
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=7)
    ax.set_title(f"simulated runs with ground truth ({next(iter(curves.values())).shape[0]} seeds each)", fontsize=9)
    ax = axes[1]
    data, est = example
    lm = np.array(list(data.landmarks.values()))
    ax.plot(data.truth[:, 0], data.truth[:, 1], color="k", lw=1.2, label="true path")
    ax.plot(est[1:, 0], est[1:, 1], color="tab:red", lw=1, ls="--", label="particle filter")
    ax.plot(lm[:, 0], lm[:, 1], "o", color="tab:blue", ms=6, label="landmarks")
    ax.set_aspect("equal")
    ax.set_xlim(PLOT_LIMITS[0], PLOT_LIMITS[1])
    ax.set_ylim(PLOT_LIMITS[2], PLOT_LIMITS[3])
    ax.legend(fontsize=7, loc="upper right")
    ax.set_title(title, fontsize=9)
    fig.suptitle("Sheet 06, Ex 2: the same filter on simulated data in the course format")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
