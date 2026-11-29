"""Demo of the ergodic-control lesson: one seed, five stages, about one minute. Saves figures/00_demo.png.

Run from the repository root:
    /data/dust/group/it/crystalsfirst/aytac/ergodic/venv/bin/python -m fundamentals.ergodic_control.demo
    pixi run --frozen -e pora python -m fundamentals.ergodic_control.demo      # the same, with the repo environment
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from fundamentals.ergodic_control import hedac, maps, metric, search, smc, systems, trajopt  # noqa: E402

FIG = Path(__file__).resolve().parent / "figures"


def show(ax, ws, density, path, title, color):
    extent = [ws.grid.lower[0], ws.grid.upper[0], ws.grid.lower[1], ws.grid.upper[1]]
    ax.imshow(np.where(ws.occupied, np.nan, density), origin="lower", extent=extent, cmap="Greys")
    if ws.occupied.any():
        ax.imshow(np.where(ws.occupied, 1.0, np.nan), origin="lower", extent=extent, cmap="copper", vmin=0, vmax=2)
    ax.plot(path[:, 0], path[:, 1], color=color, linewidth=0.9)
    ax.plot(path[0, 0], path[0, 1], "o", color=color, markersize=4)
    ax.set_title(title, fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--seconds", type=float, default=180.0)
    parser.add_argument("--num-k", type=int, default=10, help="Fourier indices for each dimension (stage 1)")
    parser.add_argument("--damping", type=float, default=0.1, help="weight c of (4.76), double integrator (stage 2)")
    parser.add_argument("--diffusion", type=float, default=0.3, help="HEDAC coefficient k of (4.87) in m^2 (stage 4)")
    parser.add_argument("--sensor-rate", type=float, default=float("inf"), help="detections per second (stage 5)")
    args = parser.parse_args(argv)
    dt, steps = 0.2, int(round(args.seconds / 0.2))
    start_time = time.time()

    # Stage 1: the metric. A target density, its coefficients, and two reference numbers.
    ws = maps.empty_room()
    basis = metric.FourierBasis(ws.grid.lower, ws.grid.upper, num_k=args.num_k)
    mixture = maps.random_mixture(np.random.default_rng(args.seed), ws.grid.lower, ws.grid.upper)
    density = maps.density_on_grid(ws, mixture.pdf)
    points = ws.grid.centers().reshape(-1, 2)
    c = basis.coefficients_from_values(points, density.ravel(), ws.grid.cell_area)
    still = basis.trajectory_metric(np.zeros((steps, 2)), c, normalized=True)
    reference = float(basis.iid_expected_metric(points, density.ravel(), ws.grid.cell_area, steps, normalized=True))
    print(f"Stage 1  metric of a robot that stands still: {still:.3f}")
    print(f"         metric of {steps} independent samples of the target (theory): {reference:.5f}")

    # Stage 2: SMC, the closed-form controller, on three robot models.
    paths = {}
    for name in ("single_integrator", "double_integrator", "lime_diff_drive"):
        system = systems.make_system(name)
        x0 = system.initial_state((0.0, 0.0), 0.0)
        rollout = systems.simulate(system, smc.SmcController(basis, c, system, dt, damping=args.damping), x0, steps, dt,
                                   lower=ws.grid.lower, upper=ws.grid.upper)
        value = basis.trajectory_metric(rollout.positions, c, normalized=True)
        paths[name] = (rollout.states[:, :2], value)
        print(f"Stage 2  SMC   {name:18s} metric {value:.5f}  path {rollout.path_length:5.1f} m  "
              f"{1000 * rollout.compute_seconds / steps:.3f} ms per step")

    # Stage 3: iLQR, trajectory optimization, single integrator. The limit weight grows in three stages.
    system = systems.SingleIntegrator()
    x0 = system.initial_state((0.0, 0.0))
    controls = trajopt.initial_controls(system, x0, steps, dt, target=0.5 * (ws.grid.lower + ws.grid.upper))
    tic, iterations, first_metric = time.time(), 0, None
    for weight in (1.0, 10.0, 100.0):
        cost = trajopt.ErgodicCost(basis, c, system, dt, w_limit=weight)
        plan = trajopt.ergodic_ilqr(cost, x0, controls, max_iters=40)
        controls, iterations = plan.controls, iterations + plan.iterations
        first_metric = plan.metrics[0] if first_metric is None else first_metric
    length = float(np.sum(np.linalg.norm(np.diff(plan.states[:, :2], axis=0), axis=1)))
    print(f"Stage 3  iLQR  single_integrator  metric {first_metric:.3f} -> {plan.metrics[-1]:.5f} in {iterations} "
          f"iterations, {time.time() - tic:.1f} s, path {length:.1f} m")

    # Stage 4: HEDAC in the Lime room, with the occupancy grid as obstacle map.
    room = maps.lime_room()
    lower, upper = room.free_bounds()
    room_basis = metric.FourierBasis(lower, upper, num_k=args.num_k)
    room_mixture = maps.random_mixture(np.random.default_rng(args.seed), lower, upper)
    room_density = maps.density_on_grid(room, room_mixture.pdf, uniform_share=0.05)
    room_c = room_basis.coefficients_from_values(room.grid.centers().reshape(-1, 2), room_density.ravel(),
                                                 room.grid.cell_area)
    lime = systems.LimeDiffDrive()
    lime_x0 = lime.initial_state((0.0, 0.0), 0.0)
    field = hedac.Hedac(room, room_density, diffusion=args.diffusion, agent_sigma=0.15)
    with_map = systems.simulate(lime, hedac.HedacController(field, lime, dt), lime_x0, steps, dt, workspace=room)
    blind = systems.simulate(lime, smc.SmcController(room_basis, room_c, lime, dt), lime_x0, steps, dt, workspace=room,
                             lower=lower, upper=upper)
    for label, rollout in (("HEDAC", with_map), ("SMC  ", blind)):
        print(f"Stage 4  {label} Lime room with obstacles  metric "
              f"{room_basis.trajectory_metric(rollout.positions, room_c, normalized=True):.5f}  "
              f"blocked steps {rollout.blocked_steps}/{steps}")

    # Stage 5: the Lime searches the room for one object.
    belief, _ = search.random_belief(np.random.default_rng(args.seed), room)
    found = {}
    for method in ("hedac_exp", "lawnmower"):
        found[method] = search.run_search(method, room, belief, search.Sensor(0.4, args.sensor_rate), (0.0, 0.0),
                                          2 * args.seconds, dt, np.random.default_rng(args.seed),
                                          diffusion=args.diffusion)
        print(f"Stage 5  search {method:10s} mean time to detect {found[method]['expected_time']:6.1f} s  "
              f"P(found after {2 * args.seconds:.0f} s) {found[method]['p_detect_end']:.3f}")

    fig, axes = plt.subplots(1, 4, figsize=(14.0, 3.4))
    show(axes[0], ws, density, paths["lime_diff_drive"][0],
         f"Stage 2: SMC, Lime, metric {paths['lime_diff_drive'][1]:.4f}", "#0072B2")
    show(axes[1], ws, density, plan.states[:, :2], f"Stage 3: iLQR, metric {plan.metrics[-1]:.4f}", "#D55E00")
    show(axes[2], room, room_density, with_map.states[:, :2], "Stage 4: HEDAC, Lime room with obstacles", "#009E73")
    show(axes[3], room, belief, found["hedac_exp"]["states"][:, :2],
         f"Stage 5: search, {found['hedac_exp']['expected_time']:.0f} s (lawnmower {found['lawnmower']['expected_time']:.0f} s)",
         "#56B4E9")
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / "00_demo.png", dpi=130, bbox_inches="tight")
    print(f"Saved {FIG / '00_demo.png'} ({time.time() - start_time:.0f} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
