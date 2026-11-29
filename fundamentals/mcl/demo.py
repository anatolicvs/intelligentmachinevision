"""One MCL run with knobs to turn. Prints the error every 10 steps and a summary. About 2-30 s on one core.

Run from the repository root:
    pixi run --frozen -e pora python -m fundamentals.mcl.demo
    pixi run --frozen -e pora python -m fundamentals.mcl.demo --sensor beam --particles 1000 --init tracking
    pixi run --frozen -e pora python -m fundamentals.mcl.demo --kidnap-at 60 --init tracking --injection augmented
    pixi run --frozen -e pora python -m fundamentals.mcl.demo --plot /tmp/mcl_demo.png
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from fundamentals.mcl import mcl


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=2, help="world seed: route, noise, scans")
    ap.add_argument("--filter-seed", type=int, default=0)
    ap.add_argument("--world", choices=["office", "lime"], default="office")
    ap.add_argument("--init", choices=["global", "tracking"], default="global")
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--particles", type=int, default=5000)
    ap.add_argument("--sensor", choices=["lf", "beam"], default="lf")
    ap.add_argument("--beams", type=int, default=30)
    ap.add_argument("--sigma-hit", type=float, default=None, help="sensor-model sigma_hit in meters")
    ap.add_argument("--resampler", choices=["multinomial", "stratified", "systematic", "residual"], default="systematic")
    ap.add_argument("--gating", choices=["always", "neff"], default="neff")
    ap.add_argument("--injection", choices=["none", "fixed", "augmented"], default="none")
    ap.add_argument("--inject-rate", type=float, default=0.01)
    ap.add_argument("--kidnap-at", type=int, default=None)
    ap.add_argument("--people", type=int, default=0, help="unmapped 0.4 m boxes in the true world")
    ap.add_argument("--no-map-consistency", action="store_true")
    ap.add_argument("--plot", default=None, help="save a figure of the map, the path and the estimate")
    a = ap.parse_args()

    sp = {} if a.sigma_hit is None else {"sigma_hit": a.sigma_hit}
    cfg = mcl.MCLConfig(n_particles=a.particles, sensor=a.sensor, n_beams=a.beams, resampler=a.resampler,
                        gating=a.gating, injection=a.injection, inject_rate=a.inject_rate,
                        map_consistent=not a.no_map_consistency, sensor_params=sp)
    sc = mcl.make_scenario(a.seed, world=a.world, n_steps=a.steps, n_people=a.people, kidnap_at=a.kidnap_at)
    t0 = time.perf_counter()
    r = mcl.run_filter(cfg, sc, a.filter_seed, a.init)
    dt = time.perf_counter() - t0
    print(f"world {sc.grid_map.name}, {len(sc.odometry)} steps, {a.particles} particles, {a.sensor}, {a.init} start")
    print(" step  pos_err[m]  ang_err[deg]  n_eff/N  resampled  injected")
    for t in range(0, len(r["pos_err"]), 10):
        print(f"{t + 1:5d}  {r['pos_err'][t]:10.3f}  {np.rad2deg(r['ang_err'][t]):12.1f}  "
              f"{r['n_eff'][t] / a.particles:7.3f}  {str(bool(r['resampled'][t])):>9s}  {int(r['n_injected'][t]):8d}")
    print(f"success {r['success']}  steps to converge {r['t_converge']}  final error {r['pos_err'][-1]:.3f} m  "
          f"resampled {r['resampled'].mean():.0%} of steps  {1e3 * dt / len(r['pos_err']):.1f} ms per step")
    if a.plot:
        import matplotlib  # noqa: PLC0415

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # noqa: PLC0415

        g = sc.grid_map
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.imshow(g.occ, origin="lower", extent=g.extent, cmap="Greys", vmax=1.5)
        if sc.people is not None and len(sc.people):
            ax.plot(sc.people[:, 0], sc.people[:, 1], "s", color="#f2a600", ms=5, label="unmapped people")
        ax.plot(*sc.true_poses[:, :2].T, color="#f47230", lw=1.5, label="truth")
        ax.plot(*r["est"][:, :2].T, ".", color="#257de0", ms=3, label="estimate")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(a.plot, dpi=120)
        print(f"saved {a.plot}")


if __name__ == "__main__":
    main()
