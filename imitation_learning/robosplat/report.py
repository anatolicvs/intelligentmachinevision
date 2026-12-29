"""Results of the RoboSplat lesson (ours): success rates with Wilson intervals, the gap, the data facts.

  python -m imitation_learning.robosplat.report          # writes results/results.json and results/results.md

The episodes of the training seeds of one source pool into one rate; the 95 % Wilson interval is on the pooled
episodes, and the table also gives the range of the per-seed rates.
"""

from __future__ import annotations

import json
import math

from . import pins


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """95 % Wilson score interval of k successes in n trials."""
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def collect_runs() -> dict:
    """{(source, n): {axis: [per-seed (success, episodes, lifted)]}}"""
    out = {}
    for run in sorted(pins.path("runs").glob("*_n*_s*")):
        meta = json.loads((run / "train.json").read_text())
        key = (meta["source"], meta["n"] if meta["source"] != "one_2d" else 1)
        for ax in pins.AXES:
            f = run / f"eval_{ax}.json"
            if f.exists():
                e = json.loads(f.read_text())
                out.setdefault(key, {}).setdefault(ax, []).append(
                    {"seed": meta["seed"], "success": e["success"], "episodes": e["episodes"], "lifted": e["lifted"],
                     "train_s": meta["seconds"], "samples_per_s": meta["samples_per_s"],
                     "max_mem_gib": meta["max_mem_gib"]})
    return out


def cell(rows: list[dict]) -> dict:
    k = sum(r["success"] for r in rows)
    n = sum(r["episodes"] for r in rows)
    lo, hi = wilson(k, n)
    per = [r["success"] / r["episodes"] for r in rows]
    return {"rate": k / n, "k": k, "n": n, "lo": lo, "hi": hi, "seeds": len(rows), "seed_min": min(per),
            "seed_max": max(per), "lifted": sum(r["lifted"] for r in rows) / n}


def fmt(c: dict | None) -> str:
    if not c:
        return "–"
    return (f"{100 * c['rate']:.0f} [{100 * c['lo']:.0f}, {100 * c['hi']:.0f}] "
            f"({100 * c['seed_min']:.0f}–{100 * c['seed_max']:.0f})")


def main() -> int:
    runs = collect_runs()
    res = {"main": {}, "scaling": {}, "expert": {}, "protocol": {
        "episodes_per_seed_and_axis": pins.EVAL_EPISODES, "eval_steps": pins.EVAL_STEPS,
        "success_radius_m": pins.SUCCESS_RADIUS, "train_seeds": list(pins.TRAIN_SEEDS), "eval_seed": pins.EVAL_SEED}}
    for (src, n), axes in runs.items():
        cells = {ax: cell(rows) for ax, rows in axes.items()}
        if n in (1, pins.N_DEMOS):
            res["main"][src] = cells
        if src in ("gen_full", "real") and "pose" in cells:
            res["scaling"][f"{src}_n{n}"] = {"pose": cells["pose"]}
    for ax in ("pose", "shape"):
        f = pins.path("results_expert", f"eval_{ax}.json")
        if f.exists():
            e = json.loads(f.read_text())
            lo, hi = wilson(e["success"], e["episodes"])
            res["expert"][ax] = {"rate": e["success"] / e["episodes"], "k": e["success"], "n": e["episodes"],
                                 "lo": lo, "hi": hi}
    for name, f in (("gap", pins.path("results", "gap.json")),
                    ("gap_headlight_on", pins.path("ablation_headlight", "results", "gap.json")),
                    ("splat_scene", pins.path("splat", "scene.json")), ("splat_cube", pins.path("splat", "cube.json")),
                    ("upstream", pins.HERE / "results" / "upstream_check.json")):
        if f.exists():
            res[name] = json.loads(f.read_text())
    for name, rel in (("gen_plan", ("data", "gen_plan", "summary.json")), ("real", ("data", "real", "summary.json"))):
        f = pins.path(*rel)
        if f.exists():
            s = json.loads(f.read_text())
            s.pop("episodes", None)
            s.pop("kept", None)
            res[name] = s
    out = pins.HERE / "results"
    out.mkdir(exist_ok=True)
    (out / "results.json").write_text(json.dumps(res, indent=1) + "\n")
    lines = ["| Source | " + " | ".join(pins.AXES) + " |", "|---|" + "---|" * len(pins.AXES)]
    for src in pins.SOURCES:
        if src in res["main"]:
            lines.append(f"| `{src}` | " + " | ".join(fmt(res["main"][src].get(ax)) for ax in pins.AXES) + " |")
    lines += ["", "| Source | demos | pose |", "|---|---|---|"]
    for key in sorted(res["scaling"], key=lambda k: (k.split("_n")[0], int(k.split("_n")[1]))):
        src, n = key.split("_n")
        lines.append(f"| `{src}` | {n} | {fmt(res['scaling'][key].get('pose'))} |")
    (out / "results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
