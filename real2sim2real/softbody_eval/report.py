"""Collect the summaries of a soft-body evaluation job and compare them with Figure 4 of the paper.

    python -m real2sim2real.softbody_eval.report --runs $R2SE/runs/<job> --job <job>

Writes real2sim2real/softbody_eval/results/softbody_eval.json: for each checkpoint our simulated count with
Wilson and Clopper-Pearson intervals, the simulated and real counts of the paper, and for each task the Pearson r and
MMRV of our simulation against the paper's real robot and against the paper's simulation, with a bootstrap interval.
Paths in the file are relative to $R2SE, so it names no machine.
"""

from __future__ import annotations

import argparse
import json
import pathlib

from real2sim2real.softbody_eval import metrics

HERE = pathlib.Path(__file__).resolve().parent
TASK_NAME = {"rope": ("rope_routing", "ACT"), "pusht": ("t_block_pushing", "DP")}


def paper_counts() -> dict:
    pts = json.loads((HERE / "results" / "paper_figure4.json").read_text())["points"]
    return {(p["task"], p["policy"], p["iteration"], p["domain"]): (p["successes"], p["episodes"]) for p in pts}


def compare(rows: list[dict]) -> dict:
    """Agreement of our simulated rates with the paper's real and simulated rates over the checkpoints of one task."""
    ours = [r["ours"]["rate"] for r in rows]
    out = {}
    for ref in ("paper_real", "paper_sim"):
        theirs = [r[ref]["rate"] for r in rows]
        out[f"ours_vs_{ref}"] = {
            "pearson": metrics.pearson(ours, theirs), "mmrv": metrics.mmrv(ours, theirs),
            "pearson_bootstrap95": metrics.bootstrap_pearson(
                [r["ours"]["successes"] for r in rows], [r["ours"]["episodes"] for r in rows],
                [r[ref]["successes"] for r in rows], [r[ref]["episodes"] for r in rows]),
        }
    ps, pr = [r["paper_sim"]["rate"] for r in rows], [r["paper_real"]["rate"] for r in rows]
    out["paper_sim_vs_paper_real"] = {"pearson": metrics.pearson(ps, pr), "mmrv": metrics.mmrv(ps, pr)}
    return out


def build(runs: pathlib.Path, job: str) -> dict:
    ref = paper_counts()
    result = {"job": job, "source_paper": "arXiv 2511.04665 v1, Figure 4 (results/paper_figure4.json)", "tasks": {}}
    for task, (paper_task, paper_policy) in TASK_NAME.items():
        rows = []
        for summ in sorted((runs / task).glob("*/summary.json")):
            s = json.loads(summ.read_text())
            it = s["iteration"]
            ks, ns = ref[(paper_task, paper_policy, it, "sim")]
            kr, nr = ref[(paper_task, paper_policy, it, "real")]
            rows.append({
                "iteration": it, "policy": s["policy"],
                "ours": {"successes": s["successes"], "episodes": s["episodes"], "rate": s["rate"],
                         "wilson95": s["wilson95"], "clopper_pearson95": s["clopper_pearson95"],
                         "seconds_per_episode": round(s["mean_seconds"], 1), "per_episode": s["per_episode"]},
                "paper_sim": {"successes": ks, "episodes": ns, "rate": ks / ns,
                              "clopper_pearson95": metrics.clopper_pearson(ks, ns)},
                "paper_real": {"successes": kr, "episodes": nr, "rate": kr / nr},
            })
        if not rows:
            continue
        rows.sort(key=lambda r: r["iteration"])
        result["tasks"][task] = {"paper_task": paper_task, "policy": paper_policy, "checkpoints": rows,
                                 "agreement": compare(rows) if len(rows) > 2 else None}
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", type=pathlib.Path, required=True)
    ap.add_argument("--job", required=True)
    ap.add_argument("--out", type=pathlib.Path, default=HERE / "results" / "softbody_eval.json")
    args = ap.parse_args()
    res = build(args.runs, args.job)
    args.out.write_text(json.dumps(res, indent=1))
    for task, t in res["tasks"].items():
        for r in t["checkpoints"]:
            print(f"{task} {r['iteration']:>6}: ours {r['ours']['successes']}/{r['ours']['episodes']}  "
                  f"paper sim {r['paper_sim']['successes']}/{r['paper_sim']['episodes']}  "
                  f"paper real {r['paper_real']['successes']}/{r['paper_real']['episodes']}")
        if t["agreement"]:
            a = t["agreement"]
            print(f"{task}: r(ours, real) = {a['ours_vs_paper_real']['pearson']:.3f}, "
                  f"r(ours, paper sim) = {a['ours_vs_paper_sim']['pearson']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
