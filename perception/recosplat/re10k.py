"""The RealEstate10K rows of the paper with the unchanged upstream evaluation, split over several GPUs.

Two commands:

* `shard` links the chunk files of one shard into its own data folder, so that each process reads its own part:
      python3 -m perception.recosplat.re10k shard --data DIR --out DIR --shard 0 --num-shards 16
  The upstream script then runs on that folder: `scripts/evaluate.py dataset=re10k eval=re10k_64 input_mode=...`.
* `merge` joins the per-scene files of all shards and compares the means with the upstream CSV files:
      python3 -m perception.recosplat.re10k merge --runs DIR --expected SRC/results --out re10k.json

`same_scenes` compares two runs scene by scene, for example the same rows on two GPU types.

The pose AUC takes one number for each scene (upstream `pose_err_deg`): the mean over the views of
max(rotation error, translation-direction error), both relative to the first view. `auc` is the area under the curve
"share of scenes below the threshold", with linear pieces between the sorted errors.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

TOLERANCE = {"psnr": 0.10, "ssim": 0.005, "lpips": 0.005}  # limits that the upstream verifier allows
POSE_TOLERANCE = 0.005


def shard_files(files: list[Path], shard: int, num_shards: int) -> list[Path]:
    return sorted(files)[shard::num_shards]


def auc(errors: list[float], threshold: float) -> float:
    """Area under the recall curve from 0 to the threshold, divided by the threshold (trapezoids).

    An undefined error (NaN) counts as a failed scene, as in the upstream code. It occurs when a camera stands at the
    place of the first camera: the direction between the two has no meaning then."""
    e = sorted(x if math.isfinite(x) else math.inf for x in errors)
    area, x0, y0 = 0.0, 0.0, 0.0
    for i, x in enumerate(e):
        if x >= threshold:
            break
        y = (i + 1) / len(e)
        area += (x - x0) * (y0 + y) / 2
        x0, y0 = x, y
    return (area + (threshold - x0) * y0) / threshold


def per_scene(runs: Path) -> dict[tuple[str, str], dict[str, dict]]:
    """(protocol, mode) -> scene -> row. Reads runs/shard_*/recosplat/MODE/PROTOCOL/per_scene.json."""
    scenes: dict[tuple[str, str], dict[str, dict]] = defaultdict(dict)
    for f in sorted(runs.glob("shard_*/recosplat/*/*/per_scene.json")):
        key = (f.parent.name, f.parent.parent.name)
        for row in json.loads(f.read_text()):
            if row["scene"] in scenes[key]:
                raise ValueError(f"scene {row['scene']} appears twice in {key}")
            scenes[key][row["scene"]] = row
    return scenes


def merge(runs: Path) -> dict[tuple[str, str], dict]:
    """(protocol, mode) -> means over all scenes.

    The pose AUC comes for each mode: the camera head also predicts poses when the poses are given."""
    out = {}
    for key, by_scene in per_scene(runs).items():
        rows = list(by_scene.values())
        n = len(rows)
        r = {"num_scenes": n}
        for m in ("psnr", "ssim", "lpips"):
            x = [row[m] for row in rows]
            mean = sum(x) / n
            r[m] = mean
            r[f"{m}_se"] = math.sqrt(sum((v - mean) ** 2 for v in x) / (n - 1) / n) if n > 1 else float("nan")
        if all("pose_err_deg" in row for row in rows):
            err = [row["pose_err_deg"] for row in rows]
            r |= {f"pose_auc@{t}": auc(err, t) for t in (5, 10, 20)}
            r["undefined_pose_errors"] = sum(not math.isfinite(x) for x in err)
        out[key] = r
    return out


def _distance(a: dict[str, dict], b: dict[str, dict], metric: str) -> dict:
    """How far two sets of per-scene rows are apart in one metric, over the scenes that both hold.

    Two undefined values (NaN) count as equal. A scene with one undefined value counts in `one_undefined` only."""
    common = sorted(set(a) & set(b))
    finite = [(a[s][metric], b[s][metric]) for s in common]
    both_nan = sum(not math.isfinite(x) and not math.isfinite(y) for x, y in finite)
    d = [abs(x - y) for x, y in finite if math.isfinite(x) and math.isfinite(y)] + [0.0] * both_nan
    return {"scenes": len(common), "one_undefined": len(common) - len(d),
            "mean_abs": sum(d) / len(d) if d else float("nan"), "largest": max(d, default=float("nan")),
            "equal_share": sum(x == 0 for x in d) / len(d) if d else float("nan")}


def same_scenes(a: Path, b: Path) -> list[dict]:
    """Two runs of the same protocol and mode, scene by scene: PSNR and pose error of each scene, and both AUCs."""
    rows_a, rows_b = per_scene(a), per_scene(b)
    means_a, means_b = merge(a), merge(b)
    out = []
    for key in sorted(set(rows_a) & set(rows_b)):
        out.append({"protocol": key[0], "mode": key[1],
                    "psnr_db": _distance(rows_a[key], rows_b[key], "psnr"),
                    "pose_err_deg": _distance(rows_a[key], rows_b[key], "pose_err_deg"),
                    "means": [{k: m[key][k] for k in ("num_scenes", "psnr", "ssim", "lpips", "pose_auc@5", "pose_auc@10",
                                                      "pose_auc@20") if k in m[key]} for m in (means_a, means_b)]})
    return out


def modes_share_poses(runs: Path) -> list[dict]:
    """Per protocol: do the two calibrated modes give the same pose error in each scene?"""
    rows = per_scene(runs)
    out = []
    for protocol in sorted({p for p, _ in rows}):
        posed, unposed = rows.get((protocol, "posed_calibrated")), rows.get((protocol, "unposed_calibrated"))
        if posed and unposed:
            out.append({"protocol": protocol, "pose_err_deg": _distance(posed, unposed, "pose_err_deg")})
    return out


def compare(measured: dict, expected: Path) -> list[dict]:
    """One record for each published number that has a measured partner."""
    records = []
    for name, metrics in (("expected_quality.csv", ("psnr", "ssim", "lpips")),
                          ("expected_pose.csv", ("pose_auc@5", "pose_auc@10", "pose_auc@20"))):
        with open(expected / name) as f:
            for row in csv.DictReader(f):
                got = measured.get((row["protocol"], row["input_mode"]))
                if got is None:
                    continue
                for m in metrics:
                    limit = TOLERANCE.get(m, POSE_TOLERANCE)
                    d = got[m] - float(row[m])
                    records.append({"protocol": row["protocol"], "mode": row["input_mode"], "metric": m,
                                    "published": float(row[m]), "measured": got[m], "difference": d,
                                    "scenes": got["num_scenes"], "published_scenes": int(row["num_scenes"]),
                                    "inside_upstream_limit": abs(d) <= limit})
    return records


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="what", required=True)
    s = sub.add_parser("shard")
    s.add_argument("--data", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--shard", type=int, required=True)
    s.add_argument("--num-shards", type=int, required=True)
    m = sub.add_parser("merge")
    m.add_argument("--runs", type=Path, required=True)
    m.add_argument("--expected", type=Path, required=True)
    m.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.what == "shard":
        (a.out / "test").mkdir(parents=True, exist_ok=True)
        for f in shard_files(list((a.data / "test").glob("*.torch")), a.shard, a.num_shards):
            link = a.out / "test" / f.name
            if not link.is_symlink():
                link.symlink_to(f.resolve())
        return
    measured = merge(a.runs)
    records = compare(measured, a.expected)
    a.out.write_text(json.dumps({"rows": [{"protocol": p, "mode": i, **v} for (p, i), v in sorted(measured.items())],
                                 "comparison": records}, indent=1) + "\n")
    for r in records:
        print(f"{r['protocol']:>10} {r['mode']:<20} {r['metric']:<12} published {r['published']:.3f} measured "
              f"{r['measured']:.3f} ({r['difference']:+.3f}) scenes {r['scenes']}/{r['published_scenes']} "
              f"{'inside' if r['inside_upstream_limit'] else 'OUTSIDE'}")


if __name__ == "__main__":
    main()
