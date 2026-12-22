"""Summary tables of finished real2sim2real runs, computed from the results files only (ours).

Two tables:

  artifixer  For each benchmark scene, model size and method (ArtiFixer, ArtiFixer3D, ArtiFixer3D+): the mean over
             the seeds of PSNR, SSIM and LPIPS, and the paired difference to the 3DGUT base. The difference is taken
             frame by frame on the same test frames, averaged over the seeds; its 95 % interval is a bootstrap over
             the frames (2,000 resamples, seed 0).
  pi05       For each robot and scene tag: successes of each LoRA seed, the pooled success with a Wilson 95 %
             interval, the mean of the seed rates with a t interval over the seeds, and the pi0.5 DROID zero-shot run.
             The pooled interval treats all episodes as independent; the t interval also holds the spread between
             training seeds.

Run from the repository root:

    python3 -m real2sim2real.experiments.r2s_report            # writes real2sim2real/results/r2s_summary.json
"""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parents[1] / "results"
FAMILIES = ("artifixer", "artifixer3d", "artifixer3d_plus")
# Two-sided 97.5 % quantiles of Student's t for 1 to 10 degrees of freedom (any statistics table).
T975 = {1: 12.706205, 2: 4.302653, 3: 3.182446, 4: 2.776445, 5: 2.570582, 6: 2.446912, 7: 2.364624, 8: 2.306004,
        9: 2.262157, 10: 2.228139}


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    """Wilson score interval of a success rate k / n (the same formula as policy/rollout.py)."""
    if n == 0:
        return [float("nan"), float("nan")]
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [c - h, c + h]


def t_interval(x: list[float]) -> list[float]:
    """Mean +- t * sd / sqrt(n) over a few values (n from 2 to 11)."""
    a = np.asarray(x, float)
    h = T975[len(a) - 1] * a.std(ddof=1) / math.sqrt(len(a))
    return [float(a.mean() - h), float(a.mean() + h)]


def paired_bootstrap(diff: np.ndarray, resamples: int = 2000, seed: int = 0) -> list[float]:
    """95 % bootstrap interval of the mean of per-frame differences."""
    rng = np.random.default_rng(seed)
    boots = diff[rng.integers(0, len(diff), (resamples, len(diff)))].mean(1)
    return [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))]


def frame_values(method: dict, metric: str) -> dict[str, float]:
    return {r["frame"]: float(r[metric]) for r in method["rows"]}


def artifixer_table(path: Path) -> dict:
    d = json.loads(path.read_text())
    m = d["methods"]
    base = m["base_3dgut"]
    out = {"file": f"real2sim2real/results/{path.name}", "test_frames": base["n"],
           "base_3dgut": {k: base[k]["mean"] for k in ("psnr", "ssim", "lpips")}, "methods": {}}
    for fam in FAMILIES:
        for size in ("14b", "1p3b"):
            runs = sorted(k for k in m if re.fullmatch(rf"{fam}_{size}_seed\d+", k))
            if not runs:
                continue
            row = {"seeds": [int(k.rsplit("seed", 1)[1]) for k in runs]}
            for metric in ("psnr", "ssim", "lpips"):
                b = frame_values(base, metric)
                per_seed = [frame_values(m[k], metric) for k in runs]
                frames = sorted(set(b).intersection(*per_seed))
                diff = np.array([np.mean([s[f] for s in per_seed]) - b[f] for f in frames])
                row[metric] = float(np.mean([m[k][metric]["mean"] for k in runs]))
                row[f"{metric}_minus_base"] = float(diff.mean())
                row[f"{metric}_minus_base_ci95"] = paired_bootstrap(diff)
            out["methods"][f"{fam}_{size}"] = row
    return out


def pi05_table(results: Path = RESULTS) -> dict:
    groups: dict[tuple[str, str], dict] = {}
    for f in sorted(results.glob("pi05_*_seed*.json")):
        mt = re.fullmatch(r"pi05_(tidybot|g1)_(\w+?)_seed(\d+)\.json", f.name)
        if not mt:
            continue
        d = json.loads(f.read_text())
        g = groups.setdefault((mt[1], mt[2]), {"seeds": {}})
        g["seeds"][int(mt[3])] = {"successes": d["successes"], "episodes": d["episodes"]}
    out = {}
    for (robot, tag), g in sorted(groups.items()):
        k = sum(s["successes"] for s in g["seeds"].values())
        n = sum(s["episodes"] for s in g["seeds"].values())
        rates = [s["successes"] / s["episodes"] for s in g["seeds"].values()]
        row = {"seeds": g["seeds"], "pooled": [k, n], "pooled_rate": k / n, "pooled_wilson95": wilson(k, n),
               "seed_mean": float(np.mean(rates)),
               "seed_t95": t_interval(rates) if len(rates) > 1 else None}
        droid = results / f"pi05_droid_{robot}_{tag}.json"
        if droid.exists():
            dd = json.loads(droid.read_text())
            row["droid_zero_shot"] = [dd["successes"], dd["episodes"]]
        out[f"{robot}_{tag}"] = row
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", type=Path, default=RESULTS)
    ap.add_argument("--out", type=Path, default=RESULTS / "r2s_summary.json")
    a = ap.parse_args(argv)
    summary = {"source": "real2sim2real/experiments/r2s_report.py; inputs: the results files named in each block",
               "artifixer": {p.stem.replace("artifixer_bench_", ""): artifixer_table(p)
                             for p in sorted(a.results.glob("artifixer_bench_*.json"))},
               "pi05": pi05_table(a.results)}
    a.out.write_text(json.dumps(summary, indent=1) + "\n")
    for scene, t in summary["artifixer"].items():
        print(f"{scene}: base PSNR {t['base_3dgut']['psnr']:.2f}")
        for name, r in t["methods"].items():
            lo, hi = r["psnr_minus_base_ci95"]
            print(f"  {name:24s} PSNR {r['psnr']:.2f} ({r['psnr_minus_base']:+.2f} [{lo:+.2f}, {hi:+.2f}]) "
                  f"LPIPS {r['lpips']:.3f} ({r['lpips_minus_base']:+.3f})")
    for key, r in summary["pi05"].items():
        seeds = " ".join(f"{s['successes']}" for _, s in sorted(r["seeds"].items()))
        print(f"{key:20s} seeds {seeds}  pooled {r['pooled'][0]}/{r['pooled'][1]} "
              f"[{r['pooled_wilson95'][0]:.3f}, {r['pooled_wilson95'][1]:.3f}]  droid {r.get('droid_zero_shot')}")
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
