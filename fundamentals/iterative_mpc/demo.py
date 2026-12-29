"""Demo of the iterative MPC lesson: one lap with moving obstacles, about 15 seconds.

Run from the repository root:

    pixi run --frozen -e pora python -m fundamentals.iterative_mpc.demo
    pixi run --frozen -e pora python -m fundamentals.iterative_mpc.demo --plant mujoco
    pixi run --frozen -e pora python -m fundamentals.iterative_mpc.demo --gif

It saves figures/00_demo.png: the lap, the tracking error, the inputs and the time of
each cycle. With --gif it also saves figures/00_demo.gif, an animation of the
dashboard in the style of the upstream demo mpc_demo_nosim.py.
"""

import argparse
from pathlib import Path as FilePath

import numpy as np

from . import mujoco_car, scene, viz
from .controller import IterativeMpc, MpcConfig
from .path import spline_path
from .simulate import run_kinematic

FIGURES = FilePath(__file__).resolve().parent / "figures"


def overview(plt, run, track, mpc, obstacles, title):
    """One figure for the whole run: where the car went and what the controller did."""
    fig = plt.figure(figsize=(11.5, 5.6))
    grid = plt.GridSpec(4, 2, figure=fig, width_ratios=[1.15, 1.0])
    ax = fig.add_subplot(grid[:, 0])
    viz.draw_map(ax, track, mpc.track_inner, scene.obstacle_states(obstacles, track, 0.0), run.states)
    ax.set_title(title)
    ax.legend(fontsize=7, loc="center")
    car = mpc.vehicle
    rows = (
        (run.cte, "cross-track\nerror (m)", None),
        (run.inputs[0], "a (m/s$^2$)", car.max_acc),
        (np.degrees(run.inputs[1]), "steering (deg)", np.degrees(car.max_steer)),
    )
    for row, (values, label, limit) in enumerate(rows):
        axis = fig.add_subplot(grid[row, 1])
        axis.plot(run.t, values, color=viz.COLORS["trail"], lw=1.0)
        if limit is not None:
            for sign in (1.0, -1.0):
                axis.axhline(sign * limit, color="gray", ls="--", lw=0.8)
        axis.set_ylabel(label, fontsize=8)
        axis.tick_params(labelbottom=False)
    axis = fig.add_subplot(grid[3, 1])
    axis.semilogy(run.t, run.solve_time * 1e3, color=viz.COLORS["plan"], lw=1.0, label="one cycle")
    axis.axhline(run.dt * 1e3, color="k", ls="--", lw=0.8, label="control period")
    axis.set_ylabel("time (ms)", fontsize=8)
    axis.set_xlabel("time of the run (s)")
    axis.legend(fontsize=7, loc="center right")
    fig.tight_layout()
    return fig


def dashboard_frame(plt, run, k, track, mpc, obstacles):
    """One image of the animation: the map around the car at cycle k, and the signals up to it."""
    fig = plt.figure(figsize=(7.2, 4.0), dpi=90)
    grid = plt.GridSpec(3, 3, figure=fig)
    ax = fig.add_subplot(grid[:, :2])
    state = run.states[:, k]
    viz.draw_map(ax, track, mpc.track_inner, scene.obstacle_states(obstacles, track, run.t[k]),
                 run.states[:, : k + 1], run.plans[k], run.corridors[k], state,
                 (scene.SENSOR_RANGE, scene.SENSOR_FOV_DEG))
    ax.set_xlim(state[0] - 3.0, state[0] + 3.0)
    ax.set_ylim(state[1] - 2.4, state[1] + 2.4)
    ax.set_xlabel("")
    ax.set_ylabel("")
    seen = "yes" if run.seen[k] is not None else "no"
    ax.set_title(f"t = {run.t[k]:4.1f} s   v = {state[2]:.2f} m/s   error = {run.cte[k] * 100:+5.1f} cm   "
                 f"obstacle seen: {seen}", fontsize=8)
    car = mpc.vehicle
    rows = (
        (run.inputs[0], "a", car.max_acc),
        (np.degrees(run.inputs[1]), "steer (deg)", np.degrees(car.max_steer)),
        (run.states[2, 1:], "v", car.max_speed),
    )
    for row, (values, label, limit) in enumerate(rows):
        axis = fig.add_subplot(grid[row, 2])
        axis.plot(run.t[: k + 1], values[: k + 1], color=viz.COLORS["trail"], lw=1.0)
        axis.set_xlim(run.t[0], run.t[-1])
        axis.set_ylim(-1.15 * limit, 1.15 * limit)
        for sign in (1.0, -1.0):
            axis.axhline(sign * limit, color="gray", ls="--", lw=0.7)
        axis.set_ylabel(label, fontsize=7)
        axis.tick_params(labelsize=6)
    fig.tight_layout()
    fig.canvas.draw()
    image = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return image


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--plant", choices=("model", "mujoco"), default="model",
                        help="what the controller drives: the bicycle model itself, or the MuJoCo car")
    parser.add_argument("--speed", type=float, default=scene.TARGET_SPEED, help="target speed, m/s")
    parser.add_argument("--no-obstacles", action="store_true")
    parser.add_argument("--max-iter", type=int, default=1, help="largest number of QPs in one cycle")
    parser.add_argument("--mode", choices=("trajectory", "current"), default="trajectory",
                        help="where the linear models come from")
    parser.add_argument("--gif", action="store_true", help="also save the animated dashboard")
    parser.add_argument("--name", default="00_demo", help="file name of the figure, without the ending")
    parser.add_argument("--out", help="folder for the figures; default: figures/ of the lesson")
    args = parser.parse_args(argv)
    figures = FilePath(args.out) if args.out else FIGURES

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3})
    track = spline_path(scene.WAYPOINTS_X, scene.WAYPOINTS_Y, scene.PATH_STEP)
    obstacles = () if args.no_obstacles else scene.OBSTACLES
    options = dict(target_speed=args.speed, obstacles=obstacles, keep_plans=True,
                   max_iter=args.max_iter, mode=args.mode)
    if args.plant == "mujoco":
        if not mujoco_car.available():
            raise SystemExit("the car model is missing: run `git submodule update --init third_party/mpc_python`")
        mpc = IterativeMpc(config=MpcConfig(**mujoco_car.UPSTREAM_MUJOCO_CONFIG))
        run = mujoco_car.run_mujoco(mpc, track, point="rear", **options)
    else:
        mpc = IterativeMpc()
        run = run_kinematic(mpc, track, **options)

    summary = run.summary()
    print(f"plant: {args.plant}   QP: {mpc.horizon} steps of {mpc.dt} s, "
          f"{sum(v.size for v in mpc.problem.variables())} variables")
    for key in ("reached", "time_s", "cte_rmse_m", "cte_max_m", "solver_failures", "qp_per_cycle",
                "solve_ms_first", "solve_ms_median", "solve_ms_max", "plan_gap_median_m", "min_clearance_m"):
        value = summary[key]
        print(f"  {key:20s} {value:.4g}" if isinstance(value, float) else f"  {key:20s} {value}")

    figures.mkdir(parents=True, exist_ok=True)
    plant = "the bicycle model" if args.plant == "model" else "the MuJoCo car"
    fig = overview(plt, run, track, mpc, obstacles,
                   f"One lap with {plant}: error RMS {summary['cte_rmse_m'] * 100:.1f} cm")
    fig.savefig(figures / f"{args.name}.png", dpi=120)
    plt.close(fig)
    print(f"saved {figures / (args.name + '.png')}")

    if args.gif:
        recorder = viz.Recorder()
        last = min(len(run.t), 110)  # the first 22 seconds: the start and two obstacles
        recorder.frames = [dashboard_frame(plt, run, k, track, mpc, obstacles) for k in range(0, last, 2)]
        recorder.save_gif(figures / f"{args.name}.gif", fps=8, colors=32)
        print(f"saved {figures / (args.name + '.gif')} ({len(recorder.frames)} images)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
