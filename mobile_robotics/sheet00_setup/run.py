"""Sheet 00: run all tasks and write the figures and figures/results.json (ours).

Usage (from the repository root):
  pixi run --frozen -e pora python mobile_robotics/sheet00_setup/run.py                     # our solution
  pixi run --frozen -e pora python mobile_robotics/sheet00_setup/run.py --target exercise   # your exercise.py
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from mobile_robotics import course  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--target", choices=course.TARGETS, default=None, help="default: MR_TARGET or solution")
    parser.add_argument("--n", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()
    m = course.load(HERE, args.target)
    out = course.figures_dir(HERE)
    suffix = "" if course.target_name(args.target) == "solution" else "_exercise"

    x, y = m.plot_f(out / f"sheet00_f{suffix}.png")
    normal, uniform = m.draw_samples(args.n, args.seed)
    m.plot_histograms(normal, uniform, out / f"sheet00_histograms{suffix}.png")
    (nm, ns), (um, us) = m.sample_stats(normal), m.sample_stats(uniform)
    true_uniform_std = (m.UNIFORM_HIGH - m.UNIFORM_LOW) / 12 ** 0.5
    results = {
        "target": course.target_name(args.target), "n": args.n, "seed": args.seed,
        "f": {"x_min": float(x.min()), "x_max": float(x.max()), "y_min": float(y.min()), "y_max": float(y.max())},
        "normal": {"mean": nm, "std": ns, "true_mean": m.NORMAL_MEAN, "true_std": m.NORMAL_STD,
                   "standard_error_of_mean": m.NORMAL_STD / args.n ** 0.5},
        "uniform": {"mean": um, "std": us, "true_mean": (m.UNIFORM_LOW + m.UNIFORM_HIGH) / 2, "true_std": true_uniform_std,
                    "standard_error_of_mean": true_uniform_std / args.n ** 0.5},
    }
    (out / f"results{suffix}.json").write_text(json.dumps(results, indent=1) + "\n")
    print(f"normal:  mean {nm:.4f} (true 5, standard error {results['normal']['standard_error_of_mean']:.4f}), std {ns:.4f} (true 2)")
    print(f"uniform: mean {um:.4f} (true 5, standard error {results['uniform']['standard_error_of_mean']:.4f}), "
          f"std {us:.4f} (true {true_uniform_std:.4f})")
    print(f"f on [-2 pi, 2 pi]: min {y.min():.2f}, max {y.max():.2f}. Files in {out.relative_to(HERE.parents[1])}/")


if __name__ == "__main__":
    main()
