"""The collapse claim of the GDPO paper, counted exhaustively (ours; pixi environment pora).

Writes results/collapse_counts.json and figures/collapse_counts.png:
  1. the toy of Figure 2 (2 rollouts, 2 binary rewards): every group with its GRPO, GRPO w/o std and GDPO advantages
  2. the two panels of Figure 3: distinct advantage groups over the rollouts (2 rewards) and over the rewards
     (4 rollouts), ours next to the values of the paper's figure
  3. refinement: does GDPO ever merge two groups that GRPO keeps apart?
  4. the example of Section 3.1 (3 rollouts, total reward (1, 1, 1)) and the constant-sum case

The values of the paper's Figure 3 have no table. PAPER_FIGURE3 holds the y-values of the plotted line vertices,
decoded from the vector figure figs/distinct_group_combined_horizontal.pdf of the arXiv source of 2601.05242v1
(`decode_figure3`): y = (y_pdf - y_grid0) / (points per unit), with the grid lines of each panel as the scale.
Every decoded value is an integer to 3 decimals.

  cd reinforcement_learning && python -m gdpo.collapse
  python -m gdpo.collapse --decode PATH/TO/distinct_group_combined_horizontal.pdf   # check PAPER_FIGURE3
"""

from __future__ import annotations

import argparse
import json
import os
import re
import zlib

import numpy as np

from . import advantages as A

HERE = os.path.dirname(os.path.abspath(__file__))

PAPER_FIGURE3 = {
    "by_rollouts": {  # 2 binary rewards, G = 2..16 (GDPO: G = 2..11)
        "grpo": [2, 4, 7, 11, 16, 22, 29, 37, 46, 56, 67, 79, 92, 106, 121],
        "grpo_no_std": [3, 6, 10, 15, 21, 28, 36, 45, 55, 66, 78, 91, 105, 120, 136],
        "gdpo": [3, 6, 14, 26, 38, 59, 81, 109, 145, 186],
    },
    "by_rewards": {  # 4 rollouts, n = 2..8 binary rewards (GDPO: n = 2..6)
        "grpo": [7, 14, 23, 41, 56, 89, 119],
        "grpo_no_std": [10, 20, 35, 56, 84, 120, 165],
        "gdpo": [14, 45, 127, 318, 722],
    },
}


def decode_figure3(pdf_path: str) -> dict:
    """Read the line vertices of the two panels from the matplotlib PDF of Figure 3."""
    data = open(pdf_path, "rb").read()
    streams = []
    for m in re.finditer(rb"stream\r?\n", data):
        end = data.find(b"endstream", m.end())
        try:
            streams.append(zlib.decompress(data[m.end() : end]).decode("latin1"))
        except zlib.error:
            pass
    c = max(streams, key=len)
    polys, cur = [], None
    for ln in c.split("\n"):
        t = ln.split()
        if len(t) == 3 and t[2] == "m":
            cur = [(float(t[0]), float(t[1]))]
        elif len(t) == 3 and t[2] == "l" and cur is not None:
            cur.append((float(t[0]), float(t[1])))
        else:
            if cur and len(cur) >= 4:
                polys.append(cur)
            cur = None
    out = {}
    for panel, (x0, x1, step, lengths) in {
        "by_rollouts": ("54.47", "426.6", 25.0, (15, 10)),
        "by_rewards": ("481.07", "853.2", 100.0, (7, 5)),
    }.items():
        pat = re.escape(x0) + r" ([\d.]+) m\n" + re.escape(x1) + r" ([\d.]+) l"
        grid = sorted({float(a) for a, b in re.findall(pat, c) if a == b})[1:-1]  # drop the frame of the axes
        y0, scale = grid[0], (grid[-1] - grid[0]) / ((len(grid) - 1) * step)
        lines = [p for p in polys if len(p) in lengths and abs(p[0][0] - float(x0)) < 30]
        out[panel] = {m: [round((y - y0) / scale, 3) for _, y in p] for m, p in zip(("grpo", "grpo_no_std", "gdpo"), lines)}
    return out


def toy_table() -> list[dict]:
    """Figure 2: all groups of 2 rollouts with 2 binary rewards, rollout order ignored."""
    rows = []
    for g in A.binary_reward_groups(2, 2):
        rows.append({
            "r1": g[:, 0].tolist(), "r2": g[:, 1].tolist(), "total": g.sum(-1).tolist(),
            "grpo": np.round(A.grpo_advantages(g[None], eps=0.0)[0], 4).tolist(),
            "grpo_no_std": np.round(A.grpo_advantages(g[None], eps=0.0, scale=False)[0], 4).tolist(),
            "gdpo_before_eq6": np.round(A.gdpo_advantages(g[None], eps=0.0, batch_norm=False)[0], 4).tolist(),
        })
    return rows


def section31_example() -> dict:
    """Section 3.1: '(1,1,1) may arise from ... r1 = (1,1,0) or r2 = (0,0,1), for which GDPO would yield non-zero
    advantages'. Two binary rewards with a constant total give r2 = c - r1, so A_2 = -A_1 and the sum is 0."""
    two = np.stack([[1.0, 1.0, 0.0], [0.0, 0.0, 1.0]], -1)[None]
    three = np.array([[1, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float)[None]  # 4 rollouts, totals (1, 1, 1, 1)
    return {
        "paper_example_r1_110_r2_001": {
            "gdpo_before_eq6": np.round(A.gdpo_advantages(two, eps=0.0, batch_norm=False)[0], 12).tolist(),
            "grpo": A.grpo_advantages(two, eps=0.0)[0].tolist(),
        },
        "three_rewards_four_rollouts_total_1111": {
            "rewards": three[0].tolist(),
            "gdpo_before_eq6": np.round(A.gdpo_advantages(three, eps=0.0, batch_norm=False)[0], 6).tolist(),
            "grpo": A.grpo_advantages(three, eps=0.0)[0].tolist(),
        },
        "two_binary_rewards_constant_total_nonzero_gdpo_groups": {
            str(g): int(sum(
                np.abs(A.gdpo_advantages(grp[None], eps=0.0, batch_norm=False)).max() > 1e-9
                for grp in A.binary_reward_groups(g, 2) if np.ptp(grp.sum(-1)) == 0
            )) for g in range(2, 9)
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--decode", help="Figure 3 PDF of the arXiv source: print the decoded values and compare")
    ap.add_argument("--out", default=os.path.join(HERE, "results", "collapse_counts.json"))
    ap.add_argument("--fig", default=os.path.join(HERE, "figures", "collapse_counts.png"))
    args = ap.parse_args()
    if args.decode:
        dec = decode_figure3(args.decode)
        print(json.dumps(dec))
        same = all(dec[p][m] == [float(v) for v in PAPER_FIGURE3[p][m]] for p in dec for m in dec[p])
        print("equal to PAPER_FIGURE3:", same)
        return
    ours = A.collapse_table(methods=("grpo", "grpo_no_std"), rollouts=range(2, 17), rewards=range(2, 9))
    gd = A.collapse_table(methods=("gdpo",), rollouts=range(2, 12), rewards=range(2, 7))
    for p in ours:
        ours[p].update(gd[p])
    xs = {"by_rollouts": list(range(2, 17)), "by_rewards": list(range(2, 9))}
    compare = {p: {m: {"x": xs[p][: len(v)], "paper": v, "ours": [ours[p][m][x] for x in xs[p][: len(v)]]}
                   for m, v in PAPER_FIGURE3[p].items()} for p in PAPER_FIGURE3}
    equal = sum(a == b for p in compare for m in compare[p] for a, b in zip(compare[p][m]["paper"], compare[p][m]["ours"]))
    total = sum(len(compare[p][m]["paper"]) for p in compare for m in compare[p])
    refine = {f"G{g}_n{n}": A.gdpo_refines_grpo(g, n) for g, n in [(2, 2), (3, 2), (4, 2), (6, 2), (8, 2), (11, 2),
                                                                     (3, 3), (4, 3), (4, 4), (4, 5)]}
    beyond = {"by_rollouts_gdpo": {g: A.distinct_advantage_groups("gdpo", g, 2) for g in range(12, 17)}}
    result = {
        "source": "Liu et al., arXiv 2601.05242v1, Figure 2 (toy) and Figure 3 (counts); our code: advantages.py",
        "rule": "a group = a multiset of per-rollout binary reward tuples; two groups count as one when their "
                "sorted advantage vectors agree to 6 decimals; GDPO before Eq. 6; no epsilon",
        "toy_figure2": toy_table(),
        "figure3": compare,
        "figure3_points_equal": equal,
        "figure3_points_total": total,
        "gdpo_beyond_paper": beyond,
        "refinement": refine,
        "section31": section31_example(),
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=1)
    print(f"Figure 3: {equal} of {total} points equal; refinement merges:",
          {k: v["gdpo_classes_merging_grpo_classes"] for k, v in refine.items()})
    draw(compare, ours, args.fig)


def draw(compare: dict, ours: dict, path: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker

    colors = {"grpo": "#257de0", "grpo_no_std": "#00b894", "gdpo": "#f47230"}
    names = {"grpo": "GRPO", "grpo_no_std": "GRPO w/o std", "gdpo": "GDPO"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), constrained_layout=True)
    for ax, panel, xlabel in [(axes[0], "by_rollouts", "rollouts G (2 binary rewards)"),
                              (axes[1], "by_rewards", "binary rewards n (4 rollouts)")]:
        for m in ("grpo", "grpo_no_std", "gdpo"):
            xs = sorted(ours[panel][m])
            ax.plot(xs, [ours[panel][m][x] for x in xs], color=colors[m], lw=2, label=f"{names[m]} (ours)")
            c = compare[panel][m]
            ax.plot(c["x"], c["paper"], ls="none", marker="o", ms=8, mfc="none", mec=colors[m], mew=1.5)
            dy = {"grpo": -6, "grpo_no_std": 6, "gdpo": 0}[m]  # keep the two close end labels apart
            ax.annotate(f"{names[m]} {ours[panel][m][xs[-1]]}", (xs[-1], ours[panel][m][xs[-1]]), xytext=(6, dy),
                        textcoords="offset points", fontsize=8, color="#191919", va="center")
        x_all = sorted(ours[panel]["grpo"])
        ax.set_xlim(x_all[0] - 0.5, x_all[-1] + 0.3 * (x_all[-1] - x_all[0]))
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        ax.set_yscale("log")
        ax.set_xlabel(xlabel, color="#666666")
        ax.grid(True, color="#e5e5e5", lw=1)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("distinct advantage groups", color="#666666")
    axes[0].plot([], [], ls="none", marker="o", mfc="none", mec="#666666", label="paper, Figure 3")
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Distinct advantage groups over all binary reward groups: lines ours, circles the paper", fontsize=10)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=130)


if __name__ == "__main__":
    main()
