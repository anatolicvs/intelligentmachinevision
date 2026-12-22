# SPDX-License-Identifier: Apache-2.0
"""Fill the tables of README.md from results/*.json.

    python3 integrations/pipeline_k8s/report.py            # write the tables
    python3 integrations/pipeline_k8s/report.py --check    # exit 1 when a table is not current
"""
from __future__ import annotations

import json
import pathlib
import re
import statistics
import sys

HERE = pathlib.Path(__file__).resolve().parent


def load(name: str) -> dict:
    return json.loads((HERE / "results" / f"{name}.json").read_text())


def spread(values: list[float], unit: str = " s") -> str:
    m = statistics.mean(values)
    return f"{m:.1f}{unit}" if len(values) == 1 else f"{m:.1f}{unit} ({min(values):.1f} to {max(values):.1f})"


def table(head: list[str], rows: list[list[str]]) -> str:
    return "\n".join(["| " + " | ".join(r) + " |" for r in (head, ["---"] * len(head), *rows)])


def scale() -> str:
    d, bare = load("scale"), load("sif")["runs"]
    rows = []
    for s in d["summary"]:
        p = s["parallelism"]
        k8s = [r["wall_s"] for r in d["runs"] if r["parallelism"] == p]
        plain = [r["wall_s"] for r in bare if r["parallelism"] == p]
        rows.append([str(p), str(len(k8s)), spread(k8s), f"{s['speed_up']:.1f}", spread(plain) if plain else "not run"])
    return table(["Pods at a time", "Runs", "Kubernetes, mean (range)", "Speed-up", "Same shards from the SIF, no Kubernetes"], rows)


NAMES = {"none": "None", "end_container": "SIGKILL to the program of one pod", "delete_pod": "`kubectl delete pod`",
         "lose_node": "One of four nodes lost, with its pods"}


def faults() -> str:
    d = load("faults")["runs"] | {"lose_node": load("node_loss")["runs"]}
    rows = []
    for key, runs in d.items():
        event = "event" in runs[0]
        rows.append([NAMES[key], str(len(runs)),
                     ", ".join(str(len(r["retried_indexes"])) for r in runs) if event else "0",
                     spread([r["first_new_pod_after_s"] for r in runs]) if event else "",
                     spread([r.get("shards_done_s", r["wall_s"]) for r in runs]),
                     f"{min(r['succeeded'] for r in runs)} of 50"])
    return table(["Fault", "Runs", "Shards started again", "First new pod after", "Last shard done", "Shards done"], rows)


def same() -> str:
    s, f, bare, arr = load("scale"), load("faults"), load("sif"), load("slurm_array")
    f = {"runs": f["runs"] | {"lose_node": load("node_loss")["runs"]}}
    groups = [("Kubernetes, no fault", s["runs"] + f["runs"]["none"]),
              ("Kubernetes, with a fault", [r for k, v in f["runs"].items() if k != "none" for r in v]),
              ("SIF on the same machine", bare["runs"]), ("SIF in a Slurm array on several machines", [arr])]
    rows = []
    for name, runs in groups:
        a = [r["against_reference"] for r in runs]
        n = sum(x["episodes"] for x in a)
        rows.append([name, str(len(runs)), f"{sum(x['same_outcome'] for x in a)} of {n}", f"{sum(x['identical_rows'] for x in a)} of {n}",
                     f"{1e6 * max(x['lift_difference_max_m'] for x in a):.0f} µm"])
    return table(["Path", "Runs", "Same outcome", "Every digit equal", "Largest difference of the lift height"], rows)


def main(argv: list[str]) -> int:
    path = HERE / "README.md"
    old = new = path.read_text()
    for name, make in (("scale", scale), ("faults", faults), ("same", same)):
        new, n = re.subn(rf"(<!-- table:{name} -->\n).*?(<!-- end:{name} -->)", lambda m: m[1] + make() + "\n" + m[2], new, flags=re.S)
        assert n == 1, name
    if "--check" in argv:
        print("current" if old == new else "README.md is not current: run report.py")
        return int(old != new)
    path.write_text(new)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
