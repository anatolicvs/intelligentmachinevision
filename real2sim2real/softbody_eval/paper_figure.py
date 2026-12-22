"""Read the success counts of Figure 4 of the paper (arXiv 2511.04665 v1, exp-curve.pdf) from its vector graphics.

The figure plots, for six task-policy pairs, the simulated (blue circles) and real (orange squares) success rate of
each checkpoint. Each marker centre is mapped through the dashed grid lines of its panel (0, 25, 50, 75, 100 %) to a
rate, then to a count k of n episodes (n = 20, 27, 16 for toy packing, rope routing, T-block pushing; Section IV-A).
The script prints the largest gap between a decoded rate and k / n: 0.0 points means every count is exact.

    curl -sL -o src.tar.gz https://arxiv.org/e-print/2511.04665 && mkdir src && tar -xzf src.tar.gz -C src
    pixi exec --spec pymupdf --spec python=3.12 python -I real2sim2real/softbody_eval/paper_figure.py \
        src/figures/exp-curve.pdf real2sim2real/softbody_eval/results/paper_figure4.json
"""

import json
import sys

import pymupdf

SIM, REAL = (0.3, 0.45, 0.69), (0.87, 0.52, 0.32)
# Panel rows: y of the 100 % and the 0 % grid line, read from the horizontal grid lines of the figure.
ROWS = {"top": (58.42, 188.1), "mid": (235.43, 365.11), "bot": (412.44, 542.12)}
# (row, column): task, policy, x tick labels of the panel (training iterations), episodes.
PANELS = {
    ("top", 0): ("toy_packing", "DP", [1000, 3000, 5000, 7000, 16000], 20),
    ("top", 1): ("toy_packing", "SmolVLA", [1000, 3000, 5000, 10000, 20000], 20),
    ("mid", 0): ("rope_routing", "ACT", [300, 500, 700, 1000, 4000, 7000], 27),
    ("mid", 1): ("rope_routing", "Pi-0", [10000, 20000, 29999], 27),
    ("bot", 0): ("t_block_pushing", "DP", [1000, 3000, 5000, 7000], 16),
    ("bot", 1): ("t_block_pushing", "Pi-0", [10000, 20000, 29999], 16),
}


def decode(pdf: str) -> list[dict]:
    page = pymupdf.open(pdf)[0]
    marks = []
    for x in page.get_drawings():
        fill = tuple(round(c, 2) for c in (x.get("fill") or (0, 0, 0)))
        if x["type"] == "fs" and fill in (SIM, REAL):
            r = x["rect"]
            marks.append(("sim" if fill == SIM else "real", (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2))
    out = []
    for (row, col), (task, policy, iters, n) in PANELS.items():
        y100, y0 = ROWS[row]
        for kind in ("sim", "real"):
            pts = sorted((x, y) for k, x, y in marks if k == kind and y100 - 5 < y < y0 + 5 and (x < 280) == (col == 0))
            assert len(pts) == len(iters), (task, policy, kind, len(pts))
            for it, (_, y) in zip(iters, pts):
                rate = (y0 - y) / (y0 - y100)
                k = round(rate * n)
                out.append({"task": task, "policy": policy, "iteration": it, "domain": kind, "episodes": n,
                            "successes": k, "gap_points": round(100 * (rate - k / n), 3)})
    return out


if __name__ == "__main__":
    rows = decode(sys.argv[1])
    print("largest gap to k/n:", max(abs(r["gap_points"]) for r in rows), "percentage points")
    with open(sys.argv[2], "w") as f:
        json.dump({"source": "arXiv 2511.04665 v1, Figure 4 (figures/exp-curve.pdf), decoded by paper_figure.py",
                   "points": rows}, f, indent=1)
