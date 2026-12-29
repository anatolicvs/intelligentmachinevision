"""Compare two runs with the same settings, episode by episode and step by step (ours).

    python -m vla.rl_post_training.repeat --a DIR --b DIR --out FILE

The env actors write a short hash of the camera images, the observation, the RADIO features and the action of
each step when RL_TRACE=1 (env_worker.py). For each episode (group, member) the tool finds the first step where
the two runs differ and names what differs there. A difference that starts in the features while the images are
equal comes from the GPU computation; one that starts in the images while the observation is equal comes from
the renderer.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

from .env_worker import TRACE_KEYS


def episodes(run: pathlib.Path) -> dict:
    out = {}
    for line in (run / "episodes.jsonl").read_text().splitlines():
        e = json.loads(line)
        out[(e["group"], e["member"])] = e
    return out


def first_difference(a: dict, b: dict) -> dict | None:
    """None for equal episodes; else the first different step and the hashes that differ there."""
    if a["physics_digest"] == b["physics_digest"] and a["chain_digest"] == b["chain_digest"]:
        return None
    ta, tb = a.get("trace"), b.get("trace")
    if not ta or not tb:
        return {"step": None, "differs": ["no trace"]}
    n = min(len(ta[k]) for k in TRACE_KEYS)
    for t in range(n):
        diff = [k for k in TRACE_KEYS if t < len(tb[k]) and ta[k][t] != tb[k][t]]
        if diff:
            return {"step": t, "differs": diff}
    return {"step": n, "differs": ["after the trace"]}


def compare(run_a: pathlib.Path, run_b: pathlib.Path) -> dict:
    ea, eb = episodes(run_a), episodes(run_b)
    rows, by_iteration = [], {}
    for key in sorted(set(ea) & set(eb)):
        d = first_difference(ea[key], eb[key])
        it = ea[key]["iteration"]
        tally = by_iteration.setdefault(str(it), {"episodes": 0, "equal": 0})
        tally["episodes"] += 1
        tally["equal"] += d is None
        if d is not None:
            rows.append({"group": key[0], "member": key[1], "iteration": it, "worker": ea[key]["worker"], **d})
    first = [r for r in rows if r["step"] is not None and "no trace" not in r["differs"]]
    starts = {}
    for r in first:
        name = "+".join(r["differs"])
        starts[name] = starts.get(name, 0) + 1
    ra, rb = (json.loads((r / "run.json").read_text()) for r in (run_a, run_b))
    return {"a": run_a.name, "b": run_b.name, "episodes": len(set(ea) & set(eb)),
            "equal_episodes": sum(t["equal"] for t in by_iteration.values()), "by_iteration": by_iteration,
            "run_digest_equal": ra["run_digest"] == rb["run_digest"],
            "weights_digest_equal": ra.get("policy_weights_digest") == rb.get("policy_weights_digest"),
            "radio_precision": [ra["config"].get("radio_precision"), rb["config"].get("radio_precision")],
            "first_difference_kinds": starts, "different_episodes": rows}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--a", type=pathlib.Path, required=True)
    p.add_argument("--b", type=pathlib.Path, required=True)
    p.add_argument("--out", type=pathlib.Path, required=True)
    args = p.parse_args()
    res = compare(args.a, args.b)
    args.out.write_text(json.dumps(res, indent=1) + "\n")
    print(f"[repeat] {res['a']} / {res['b']} ({res['radio_precision']}): {res['equal_episodes']} of "
          f"{res['episodes']} episodes equal, run digest equal {res['run_digest_equal']}; first differences "
          f"{res['first_difference_kinds']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
