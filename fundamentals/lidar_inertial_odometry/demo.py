"""Demo of the LiDAR-inertial odometry lesson: one corridor walk, planes only against the hybrid metric.

Run from the repository root (about one minute):

    pixi run --frozen -e pora python -m fundamentals.lidar_inertial_odometry.demo
    pixi run --frozen -e pora python -m fundamentals.lidar_inertial_odometry.demo --world flat

It saves figures/00_demo.png: the corridor from above with the map points, the error
along the corridor for both filters, and the condition number of the translation block.
"""

import argparse
from pathlib import Path

import numpy as np

from . import odometry, scene

FIGURES = Path(__file__).resolve().parent / "figures"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--world", choices=tuple(scene.CORRIDOR_WORLDS), default="foliage")
    parser.add_argument("--distance", type=float, default=12.0, help="length of the walk, m")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", help="folder for the figure; default: figures/ of the lesson")
    args = parser.parse_args(argv)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sequence = scene.corridor_sequence(args.world, args.seed, args.distance)
    print(f"world: {args.world}, {len(sequence.scans)} scans, {len(sequence.scans[0])} points in the first scan")
    runs = {}
    for name, metric in (("planes only", "plane"), ("hybrid metric", "hybrid")):
        outs = odometry.run(sequence, odometry.Config(metric=metric))
        scans, error = scene.position_errors(outs, sequence)
        rows = [o for o in outs if o["valid"] and not o.get("seeded")]
        runs[name] = (scans, error, rows)
        print(f"  {name:14s} ATE {np.sqrt((error**2).sum(axis=1).mean()):6.3f} m   error along the corridor at the end "
              f"{error[-1, 0]:+7.3f} m   plane matches {np.median([o['plane_matches'] for o in rows]):.0f}   "
              f"point matches {np.median([o['point_matches'] for o in rows]):.0f}   "
              f"condition number {np.median([o['cond_t'] for o in rows]):.0f}")

    fig, axes = plt.subplots(3, 1, figsize=(9.0, 7.5), gridspec_kw={"height_ratios": [1.0, 1.2, 1.0]})
    middle = len(sequence.scans) // 2
    cloud = sequence.scans[middle] @ sequence.true_R[middle].T + sequence.true_p[middle]
    axes[0].scatter(cloud[:, 0], cloud[:, 1], s=0.3, c=cloud[:, 2], cmap="viridis")
    axes[0].plot(sequence.true_p[:, 0], sequence.true_p[:, 1], "k-", lw=1.0, label="true path")
    axes[0].set_aspect("equal")
    axes[0].set_xlabel("x (m)")
    axes[0].set_ylabel("y (m)")
    axes[0].set_title(f"One scan of the world '{args.world}' from above (color: height)", fontsize=9)
    axes[0].legend(fontsize=7, loc="upper right")
    for name, (scans, error, rows) in runs.items():
        axes[1].plot(sequence.t_end[scans], error[:, 0], label=name)
        axes[2].semilogy(sequence.t_end[scans], [o["cond_t"] for o in rows], lw=0.8, label=name)
    axes[1].axhline(0.0, color="gray", lw=0.6)
    axes[1].set_ylabel("error along the corridor (m)")
    axes[1].legend(fontsize=8)
    axes[2].set_ylabel("condition number,\ntranslation block")
    axes[2].set_xlabel("time (s)")
    for axis in axes[1:]:
        axis.grid(alpha=0.3)
    fig.tight_layout()
    figures = Path(args.out) if args.out else FIGURES
    figures.mkdir(parents=True, exist_ok=True)
    fig.savefig(figures / "00_demo.png", dpi=120)
    print(f"saved {figures / '00_demo.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
