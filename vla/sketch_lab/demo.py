"""Three experiments on a sketch as the step between language and action. No model is called.

Run from the repository root:

    pixi run --frozen -e pora python -m vla.sketch_lab.demo

It writes results.json and figures/01_sketch_to_action.png in this folder. All seeds are fixed.
"""

import json
from pathlib import Path

import numpy as np

from . import sketch as sk

HERE = Path(__file__).resolve().parent
SIZE = 512.0          # the image is 512 x 512 pixels
M_PER_PX = 0.001      # 1 pixel is 1 mm on the table
SPEED, DT, HORIZON = 0.10, 0.05, 16   # m/s, s (20 Hz), steps in one chunk (ActionChunkingVLA default)
COLS = (10, 13, 26, 50, 100, 1000)    # 1000: the coordinate range of the mode without a grid
SHIFTS = 200          # random positions of the path against the grid


def true_path(shift=(0.0, 0.0), n=2000):
    """The path that the robot must follow: an S curve across the image, in pixels."""
    u = np.linspace(0.0, 1.0, n)
    return np.stack([60.0 + 380.0 * u + shift[0], 70.0 + 360.0 * u + 90.0 * np.sin(2.0 * np.pi * u) + shift[1]], axis=1)


def grid_experiment(rng):
    """E1: the error of the sketch against the size of a cell."""
    rows = []
    for cols in COLS:
        grid = sk.Grid(SIZE, SIZE, cols, cols)
        point_sq, path_mean, end_err = [], [], []
        for _ in range(SHIFTS):
            truth = true_path(rng.uniform(0.0, grid.cell, size=2))
            strokes, _ = sk.parse_strokes(sk.ideal_sketch(truth, grid))
            asked = sk.resample(truth, n=10)                       # the 10 points that the sketch names
            named = np.concatenate([grid.center(strokes[0]["points"])] + [grid.center(s["points"])[1:] for s in strokes[1:]])
            point_sq.append(np.mean(np.sum((named - asked) ** 2, axis=1)))
            drawn = sk.strokes_to_path(strokes, grid)
            path_mean.append(sk.path_distance(drawn, truth)[0])
            chunks, mask, way = sk.path_to_chunks(drawn, M_PER_PX, SPEED, DT, HORIZON)
            end_err.append(np.linalg.norm(sk.rollout(way[0], chunks, mask)[-1] / M_PER_PX - truth[-1]))
        rows.append({"cols": cols, "cell_px": SIZE / cols, "floor_rms_px": grid.floor_rms(),
                     "point_rms_px": float(np.sqrt(np.mean(point_sq))), "path_error_mean_px": float(np.mean(path_mean)),
                     "end_error_mean_px": float(np.mean(end_err))})
    return rows


def fit_experiment():
    """E2: one cubic curve, the split rule, or strokes of 4 points. No grid: the points are exact."""
    truth = true_path()
    rows = []
    for n in (4, 7, 10, 13):
        points = sk.resample(truth, n=n)
        length = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
        t = length / length[-1]
        s = np.linspace(0.0, 1.0, 64)
        one = sk.bezier_eval(sk.bezier_fit(points, t), s)
        split = np.concatenate([sk.bezier_eval(c, s) for c in sk.bezier_fit_split(points, t)])
        four = np.concatenate([sk.bezier_eval(sk.bezier_fit(points[k: k + 4], (t[k: k + 4] - t[k]) / (t[k + 3] - t[k])), s)
                               for k in range(0, n - 1, 3)])
        rows.append({"points": n, "one_cubic_px": sk.path_distance(one, truth)[0],
                     "split_rule_px": sk.path_distance(split, truth)[0], "strokes_of_4_px": sk.path_distance(four, truth)[0]})
    return rows


def action_experiment():
    """E3: one sketch on a 50 x 50 grid becomes action chunks; a point robot executes them."""
    grid, truth = sk.Grid(SIZE, SIZE, 50, 50), true_path()
    text = sk.ideal_sketch(truth, grid)
    strokes, _ = sk.parse_strokes(text)
    drawn = sk.strokes_to_path(strokes, grid)
    chunks, mask, way = sk.path_to_chunks(drawn, M_PER_PX, SPEED, DT, HORIZON)
    driven = sk.rollout(way[0], chunks, mask)
    numbers_sketch = int(sum(2 * len(s["points"]) + len(s["t"]) for s in strokes))
    return {"sketch_text": text, "sketch_characters": len(text), "sketch_numbers": numbers_sketch,
            "control_steps": int(mask.sum()), "chunks": int(len(chunks)), "action_numbers": int(2 * mask.sum()),
            "numbers_ratio": float(2 * mask.sum() / numbers_sketch), "motion_seconds": float(mask.sum() * DT),
            "path_length_m": float(np.sum(np.linalg.norm(np.diff(way, axis=0), axis=1))),
            "driven_error_mean_mm": sk.path_distance(driven / M_PER_PX, truth)[0],
            "driven_error_max_mm": float(np.linalg.norm(driven[:, None] / M_PER_PX - truth[None], axis=2).min(axis=1).max()),
            "end_error_mm": float(np.linalg.norm(driven[-1] / M_PER_PX - truth[-1]))}, (grid, truth, strokes, drawn, driven)


def figure(results, parts, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    grid, truth, strokes, drawn, driven = parts
    fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.4))
    edges = np.linspace(0.0, SIZE, grid.cols + 1)
    ax[0].vlines(edges, 0, SIZE, color="0.88", lw=0.4)
    ax[0].hlines(edges, 0, SIZE, color="0.88", lw=0.4)
    ax[0].plot(*truth.T, color="k", lw=1.2, label="true path")
    ax[0].plot(*drawn.T, color="tab:red", lw=1.4, ls="--", label="sketch (3 strokes)")
    ax[0].plot(*(driven / M_PER_PX).T, color="tab:blue", lw=0, marker=".", ms=2.5, label="robot, one dot per step")
    for stroke in strokes:
        ax[0].plot(*grid.center(stroke["points"]).T, "s", color="tab:red", ms=5, mfc="none")
    ax[0].set(xlim=(0, SIZE), ylim=(SIZE, 0), aspect="equal", title="50 x 50 grid: tokens, sketch, robot", xlabel="x (px = mm)")
    ax[0].legend(fontsize=7, loc="upper right")
    rows = [r for r in results["grid"] if r["cols"] <= 100]
    cell = [r["cell_px"] for r in rows]
    ax[1].loglog(cell, [r["floor_rms_px"] for r in rows], "k--", label="cell / sqrt(6)")
    ax[1].loglog(cell, [r["point_rms_px"] for r in rows], "o", color="tab:red", label="named points, RMS")
    ax[1].loglog(cell, [r["path_error_mean_px"] for r in rows], "s-", color="tab:blue", label="sketch path, mean distance")
    ax[1].set(xlabel="cell size (px)", ylabel="error (px)", title="E1: a coarse grid costs accuracy")
    ax[1].set_xticks(cell, [f"{c:.1f}" for c in cell], minor=False)
    ax[1].set_xticks([], minor=True)
    ax[1].set_yticks([1, 2, 5, 10, 20], ["1", "2", "5", "10", "20"], minor=False)
    ax[1].set_yticks([], minor=True)
    ax[1].legend(fontsize=7)
    n = [r["points"] for r in results["fit"]]
    for key, label in (("one_cubic_px", "one cubic curve"), ("split_rule_px", "split rule of upstream"), ("strokes_of_4_px", "strokes of 4 points")):
        ax[2].semilogy(n, [r[key] for r in results["fit"]], "o-", label=label)
    ax[2].set(xlabel="points on the path", ylabel="mean distance to the true path (px)", title="E2: split a long stroke")
    ax[2].legend(fontsize=7)
    for a in ax[1:]:
        a.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def run():
    actions, parts = action_experiment()
    results = {"settings": {"image_px": SIZE, "m_per_px": M_PER_PX, "speed_m_s": SPEED, "dt_s": DT, "horizon": HORIZON,
                            "shifts": SHIFTS, "seed": 0},
               "grid": grid_experiment(np.random.default_rng(0)), "fit": fit_experiment(), "actions": actions}
    return results, parts


def main():
    results, parts = run()
    (HERE / "results.json").write_text(json.dumps(results, indent=1) + "\n")
    figure(results, parts, HERE / "figures" / "01_sketch_to_action.png")
    for row in results["grid"]:
        print("E1 cols {cols:5d}  cell {cell_px:7.3f} px  floor {floor_rms_px:6.3f}  points {point_rms_px:6.3f}  "
              "path {path_error_mean_px:6.3f}  end {end_error_mean_px:6.3f}".format(**row))
    for row in results["fit"]:
        print("E2 points {points:2d}  one cubic {one_cubic_px:7.3f}  split {split_rule_px:7.3f}  strokes of 4 {strokes_of_4_px:7.3f}".format(**row))
    print("E3", {k: v for k, v in results["actions"].items() if k != "sketch_text"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
