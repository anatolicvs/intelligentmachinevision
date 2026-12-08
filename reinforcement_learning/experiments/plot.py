"""Plot learning curves from progress.txt files, averaged over seeds.

    python -m experiments.plot LOGDIR [LOGDIR ...] [--value COL ...] [--xaxis COL]
        [--legend NAME ...] [--count] [--smooth S] [--select TEXT ...]
        [--exclude TEXT ...] [--last N] [--out FILE.png] [--summary FILE.csv]

The flags copy `spinup/utils/plot.py` (page "Plotting Results"):
- LOGDIR is a directory, or a prefix of directory names: "logs/experiments/ppo"
  finds ppo_a/ and ppo_b/. A path that ends in "/" is used as it is.
- Runs with the same exp_name (config.json) form one curve: the mean over the
  seeds, with a band of plus and minus one standard deviation.
- --count draws each seed as its own line.
- --value Performance means AverageTestEpRet when a run has it, else AverageEpRet.
Ours: --last, --summary, and the interpolation onto a common x grid.
"""

import argparse
import csv
import json
import os
import sys
import warnings
from collections import OrderedDict
from pathlib import Path

import numpy as np

from .logx import read_progress

# Slots 1 to 8 of the validated reference palette (dataviz skill). Fixed order.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e5e5e5"


def expand_logdirs(logdirs):
    """Prefix autocomplete of the Spinning Up plotter."""
    out = []
    for logdir in logdirs:
        if os.path.isdir(logdir) and logdir.endswith(os.sep):
            out.append(logdir)
            continue
        basedir, prefix = os.path.split(os.path.normpath(logdir))
        basedir = basedir or "."
        if not os.path.isdir(basedir):
            continue
        out += sorted(os.path.join(basedir, x) for x in os.listdir(basedir)
                      if x.startswith(prefix) and os.path.isdir(os.path.join(basedir, x)))
    return out


def find_runs(logdirs, select=None, exclude=None):
    """Return [(run_dir, exp_name)] for each progress.txt below LOGDIRS."""
    runs = []
    for logdir in expand_logdirs(logdirs):
        for root, _, files in os.walk(logdir):
            if "progress.txt" not in files:
                continue
            if select and not all(s in root for s in select):
                continue
            if exclude and any(e in root for e in exclude):
                continue
            config = Path(root) / "config.json"
            name = Path(root).parent.name
            if config.is_file():
                name = json.loads(config.read_text()).get("exp_name", name)
            runs.append((root, name))
    return sorted(set(runs))


def smooth(y, window):
    """Symmetric moving average, as in spinup/utils/plot.py. Window 1 = no smoothing."""
    if window <= 1:
        return np.asarray(y, dtype=float)
    y = np.asarray(y, dtype=float)
    valid = ~np.isnan(y)
    kernel = np.ones(window)
    num = np.convolve(np.where(valid, y, 0.0), kernel, "same")
    den = np.convolve(valid.astype(float), kernel, "same")
    with np.errstate(invalid="ignore", divide="ignore"):
        return num / den


def seed_average(curves):
    """CURVES: list of (x, y), one per seed. Return x, mean, std, number of seeds.

    Equal x arrays are stacked directly. Else each curve is interpolated onto the
    x of the first curve, cut to the range that all curves cover.
    """
    xs = [np.asarray(x, dtype=float) for x, _ in curves]
    ys = [np.asarray(y, dtype=float) for _, y in curves]
    if all(len(x) == len(xs[0]) and np.allclose(x, xs[0]) for x in xs):
        grid, stack = xs[0], np.vstack(ys)
    else:
        lo, hi = max(x.min() for x in xs), min(x.max() for x in xs)
        grid = xs[0][(xs[0] >= lo) & (xs[0] <= hi)]
        stack = np.vstack([np.interp(grid, x, y) for x, y in zip(xs, ys)])
    with warnings.catch_warnings():  # an all-NaN column gives NaN, not a warning
        warnings.simplefilter("ignore", RuntimeWarning)
        return grid, np.nanmean(stack, axis=0), np.nanstd(stack, axis=0), len(curves)


def resolve_value(value, data):
    if value != "Performance":
        return value
    return "AverageTestEpRet" if "AverageTestEpRet" in data else "AverageEpRet"


def group_curves(runs, value, xaxis):
    """Return {exp_name: [(x, y), ...]} (raw rows) for one column, and the column names used."""
    groups, cols = OrderedDict(), set()
    for run_dir, name in runs:
        data = read_progress(Path(run_dir) / "progress.txt")
        col = resolve_value(value, data)
        if col not in data or xaxis not in data:
            print(f"[plot] {run_dir} has no column {col} or {xaxis}", file=sys.stderr)
            continue
        groups.setdefault(name, []).append((data[xaxis], data[col]))
        cols.add(col)
    return groups, "/".join(sorted(cols)) or value


def final_values(curves, last):
    """Per seed: the mean of the last LAST rows."""
    return [float(np.nanmean(np.asarray(y, dtype=float)[-last:])) for _, y in curves]


def plot(runs, values, xaxis="TotalEnvInteracts", legend=None, count=False, smooth_window=1,
         out=None, last=10, title=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(values), figsize=(6.2 * len(values), 4.2), squeeze=False)
    summary = []
    for ax, value in zip(axes[0], values):
        groups, col = group_curves(runs, value, xaxis)
        names = list(groups)
        labels = legend if legend and len(legend) == len(names) else names
        for i, (name, label) in enumerate(zip(names, labels)):
            color = SERIES[i % len(SERIES)]
            curves = groups[name]
            shown = [(x, smooth(y, smooth_window)) for x, y in curves]  # the summary uses raw rows
            if count:
                for j, (x, y) in enumerate(shown):
                    ax.plot(x, y, color=color, lw=1.2, alpha=0.8, label=label if j == 0 else None)
            else:
                x, mean, std, n = seed_average(shown)
                ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.18, lw=0)
                ax.plot(x, mean, color=color, lw=2, solid_capstyle="round", label=f"{label} (n={n})")
            finals = final_values(curves, last)
            summary.append(dict(value=col, exp_name=name, n_seeds=len(finals),
                                final_mean=float(np.mean(finals)), final_std=float(np.std(finals)),
                                per_seed=" ".join(f"{v:.4g}" for v in finals)))
        ax.set_xlabel(xaxis, color=TEXT_2)
        ax.set_ylabel(col, color=TEXT_2)
        ax.grid(True, color=GRID, lw=1)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        ax.tick_params(colors=TEXT_2)
        ax.legend(frameon=False, labelcolor=TEXT, fontsize=9)
        ax.set_title(f"{col}: mean ± 1 std over seeds" if not count else f"{col}: one line per seed",
                     color=TEXT, fontsize=11, loc="left")
    if title:
        fig.suptitle(title, color=TEXT, fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150, facecolor="white")
        print(f"[plot] wrote {out}")
    plt.close(fig)
    return summary


def write_summary(summary, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    print(f"[plot] wrote {path}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m experiments.plot", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("logdir", nargs="+")
    p.add_argument("--legend", "-l", nargs="*")
    p.add_argument("--xaxis", "-x", default="TotalEnvInteracts")
    p.add_argument("--value", "-y", nargs="*", default=["Performance"])
    p.add_argument("--count", action="store_true")
    p.add_argument("--smooth", "-s", type=int, default=1)
    p.add_argument("--select", nargs="*")
    p.add_argument("--exclude", nargs="*")
    p.add_argument("--last", type=int, default=10, help="rows per seed for the final value")
    p.add_argument("--out", "-o", default="progress.png")
    p.add_argument("--summary", help="write the final values to this CSV file")
    p.add_argument("--title")
    args = p.parse_args(argv)

    runs = find_runs(args.logdir, args.select, args.exclude)
    if not runs:
        print("[plot] no progress.txt found", file=sys.stderr)
        return 1
    print(f"[plot] {len(runs)} runs in {len({n for _, n in runs})} experiments")
    summary = plot(runs, args.value, args.xaxis, args.legend, args.count, args.smooth,
                   args.out, args.last, args.title)
    print(f"{'value':<22} {'exp_name':<40} {'n':>2} {'final mean':>11} {'std':>9}")
    for row in summary:
        print(f"{row['value']:<22} {row['exp_name']:<40} {row['n_seeds']:>2} "
              f"{row['final_mean']:>11.4g} {row['final_std']:>9.3g}")
    if args.summary:
        write_summary(summary, args.summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
