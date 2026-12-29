"""Merge the per-run results of the splat lesson into the result files of the repository.

  gsplat      runs/*/result.json (train_splat.py) -> results/gsplat_scenes_TAG.json, for comparison with AnySplat
  util        an nvidia-smi log of a job -> mean utilization and peak memory of each GPU
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


def gpu_util(path: Path) -> dict:
    """Mean utilization (%) and peak memory (MiB) of each GPU from an nvidia-smi CSV log."""
    util, mem = defaultdict(list), defaultdict(list)
    if not path or not Path(path).exists():
        return {}
    with open(path) as f:
        for row in csv.reader(f):
            if len(row) < 4 or not row[1].strip().isdigit():
                continue
            util[int(row[1])].append(float(row[2].strip().split()[0]))
            mem[int(row[1])].append(float(row[3].strip().split()[0]))
    return {g: {"mean_util_pct": sum(u) / len(u), "peak_mem_mib": max(mem[g]), "samples": len(u)}
            for g, u in sorted(util.items())}


def gsplat(runs: Path, job: str, util: Path, out: Path) -> None:
    rows = []
    for r in sorted(Path(runs).glob("*/result.json")):
        d = json.loads(r.read_text())
        d.pop("test_psnr_per_view", None)
        d["run"] = r.parent.name
        d["log"] = d.get("log", [])[-1:]
        rows.append(d)
    payload = {"what": "gsplat 1.5.3 per-scene training (train_splat.py), Mip-NeRF 360 images_4, test = every 8th view",
               "job": job, "gpu_util": gpu_util(util), "rows": rows}
    out.write_text(json.dumps(payload, indent=1))
    for d in rows:
        print(f"{d['run']:12s} {d['train_s']:7.0f} s  {d['n_gaussians']:9d} Gaussians  PSNR {d['test_psnr']:.2f}  "
              f"SSIM {d['test_ssim']:.3f}  {d['gpu']}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["gsplat", "util"])
    ap.add_argument("--runs", type=Path)
    ap.add_argument("--job", default="")
    ap.add_argument("--util", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.what == "gsplat":
        gsplat(a.runs, a.job, a.util, a.out)
    else:
        u = gpu_util(a.util)
        a.out.write_text(json.dumps({"job": a.job, "gpu_util": u}, indent=1))
        print(json.dumps(u))


if __name__ == "__main__":
    main()
