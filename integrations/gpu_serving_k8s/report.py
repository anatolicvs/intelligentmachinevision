# SPDX-License-Identifier: Apache-2.0
"""Fill the tables of README.md from results/*.json.

    python3 integrations/gpu_serving_k8s/report.py            # write the tables
    python3 integrations/gpu_serving_k8s/report.py --check    # exit 1 when a table is not current
"""
import json
import math
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
FORMS = {"pytorch": "PyTorch, 32 bit", "pytorch16": "PyTorch, 16 bit", "tensorrt": "TensorRT, 16 bit"}


def load(name: str):
    return json.loads((HERE / "results" / f"{name}.json").read_text())


def table(head: list[str], rows: list[list]) -> str:
    return "\n".join("| " + " | ".join(map(str, r)) + " |" for r in (head, ["---"] * len(head), *rows))


def share(won: int, games: int) -> str:
    """Percent with the 95 % interval of Wilson."""
    p, z = won / games, 1.96
    middle, half = p + z * z / (2 * games), z * math.sqrt(p * (1 - p) / games + z * z / (4 * games * games))
    low, high = ((middle + s * half) / (1 + z * z / games) for s in (-1, 1))
    return f"{100 * p:.1f} % ({100 * low:.1f} to {100 * high:.1f})"


def engines() -> str:
    return table(["Network", "Passes", "Answer for 1 robot", "Answer for 64 robots", "Answers/s of one GPU"],
                 [[FORMS[d["engine"]], d["passes"], f"{d['rows'][0]['answer_ms']:.0f} ms", f"{d['rows'][-1]['answer_ms']:.0f} ms",
                   f"{d['rows'][-1]['answers_per_s']:,.0f}"] for d in load("engines")])


def profile() -> str:
    rows = []
    for engine in ("pytorch", "tensorrt"):
        d = load(f"profile-{engine}")
        first = d["kernels"][0]
        rows.append([FORMS[engine], f"{1000 * d['seconds'] / d['ranges']:.0f} ms", f"{100 * d['busy']:.0f} %",
                     f"`{first['name'][:24]}`", f"{100 * first['share_of_busy']:.0f} %"])
    return table(["Network", "One answer", "GPU busy", "Kernel with the most time", "Its share of the busy time"], rows)


def passes() -> str:
    return table(["Passes for one answer", "Games", "Won"],
                 [[s["passes"], s["games"], share(s["won"], s["games"])] for s in load("passes")["settings"]])


def gather() -> str:
    return table(["Passes", "The server waits", "Median answer", "95 % faster than", "Answers/s"],
                 [[r["passes"], f"{r['gather_ms']} ms", f"{r['median_s']:.2f} s", f"{r['p95_s']:.2f} s", r["answers_per_s"]] for r in load("gather")["rows"]])


def scale() -> str:
    d, rows = load("scale"), []
    for n, engine, servers in dict.fromkeys((x["passes"], x["engine"], x["servers"]) for x in d["levels"]):
        here = [x for x in d["levels"] if (x["passes"], x["engine"], x["servers"]) == (n, engine, servers)]
        good = [x for x in here if x["p95_s"] <= d["in_time_s"] and not x["failed"]]
        if not good:
            rows.append([FORMS[engine], n, servers, f"none, already late with {here[0]['robots']}", f"{here[0]['answers_per_s']:,.0f}", f"{here[0]['p95_s']:.2f} s"])
            continue
        best = good[-1]
        more = " or more" if best is here[-1] else ""        # the robots ran out before the servers did
        rows.append([FORMS[engine], n, servers, f"{best['robots']:,}{more}", f"{best['answers_per_s']:,.0f}", f"{best['p95_s']:.2f} s"])
    return table(["Network", "Passes", "GPUs", "Robots served in time", "Answers/s", "95 % faster than"], rows)


def update() -> str:
    d = load("update")
    return table(["Version", "Whole games", "Won"], [[v, g["games"], share(g["won"], g["games"])] for v, g in sorted(d["games"].items())])


def fault() -> str:
    d = load("fault")
    return table(["", "Requests", "Failed", "Answers/s", "95 % faster than"],
                 [[name, d[k]["requests"], d[k]["failed"], d[k]["answers_per_s"], f"{d[k]['p95_s']:.2f} s"]
                  for name, k in (("All servers work", "before"), ("One server is gone", "after"))])


def main() -> None:
    readme = HERE / "README.md"
    text = old = readme.read_text()
    for f in (engines, profile, passes, gather, scale, update, fault):
        name = f.__name__
        text, n = re.subn(rf"(<!-- table:{name} -->\n).*?(<!-- end:{name} -->)", lambda m: m[1] + f() + "\n" + m[2], text, flags=re.S)
        assert n == 1, f"README.md needs one place for the table {name}"
    if "--check" in sys.argv:
        sys.exit(text != old and "README.md is not current: run report.py")
    readme.write_text(text)


if __name__ == "__main__":
    main()
