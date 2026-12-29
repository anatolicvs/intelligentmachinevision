"""Does recovery help, or only the second try? One failed pick, three ways to go on, the same failed state for each.

    python -m real2sim2real.recovery.benchmark --scene $IMV_DATA/real2sim2real/scenes/openarm_truth

For each shift of the object and each seed: a first try with the stale plan. After a failure, `repeat`, `look` and
`skill` (recovery/pick.py) start from copies of the failed state, with at most two tries each. `skill` runs again with
an error on the object position (--sigmas). `look_first` is the reference: no stale try, one look, one pick by `skill`.
Output: real2sim2real/results/recovery_<scene>.json. Intervals: Wilson 95 %; pairs: exact McNemar test.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from math import comb
from pathlib import Path

import numpy as np

from ..core.bundle import SceneBundle
from ..policy.rollout import wilson

REPO = Path(__file__).resolve().parents[2]
SHIFTS = (0.0, 0.02, 0.04, 0.06, 0.08, 0.10)
SIGMAS = (0.0, 0.005, 0.01, 0.02, 0.03)


def _job(args) -> dict:
    from . import pick as R
    rdir, seed, shift, sigmas = args
    w, stale_fp, rejected = R.begin(Path(rdir), seed, shift)
    first = w.fork()
    row = {"seed": seed, "shift_m": shift, "rejected": rejected}
    # Reference: look before the first try.
    found = R.plan_skill(first, R.look(first, 0.0, None))
    if found is None:
        row["look_first"] = {"success": False, "failure": "unreachable", "clean": False}
    else:
        first.side = found[0]
        R.grasp(first, found[1])
        row["look_first"] = R.verify(first)
    plan = R.plan_pick(w, stale_fp)
    R.grasp(w, plan)
    row["first"] = R.verify(w)
    if not row["first"]["success"]:
        runs = [("repeat", 0.0), ("look", 0.0), *(("skill", s) for s in sigmas)]
        row["recovery"] = {}
        for name, s in runs:
            rng = np.random.default_rng([seed, int(round(shift * 1e4)), int(round(s * 1e4))])
            tries = R.recover(w.fork(), name, row["first"]["failure"], plan, s, rng)
            row["recovery"][f"{name}@{s:g}"] = [{k: v for k, v in t.items() if k != "record"} for t in tries]
    return row


def rate(k: int, n: int) -> dict:
    lo, hi = wilson(k, n) if n else (None, None)
    return {"successes": k, "episodes": n, "rate": k / n if n else None, "wilson95": [lo, hi]}


def mcnemar(a: list[bool], b: list[bool]) -> dict:
    """Exact two-sided McNemar test on pairs: only_a and only_b count the pairs in which one of the two succeeds."""
    x, y = sum(p and not q for p, q in zip(a, b)), sum(q and not p for p, q in zip(a, b))
    n = x + y
    p = min(1.0, 2 * sum(comb(n, i) for i in range(min(x, y) + 1)) / 2 ** n) if n else 1.0
    return {"only_a": x, "only_b": y, "p": p}


def summarize(rows: list[dict]) -> dict:
    failed = [r for r in rows if not r["first"]["success"]]
    keys = list(failed[0]["recovery"]) if failed else []
    ok = {k: [any(t["success"] for t in r["recovery"][k]) for r in failed] for k in keys}

    def final(r, k):  # success of the whole episode: the first try or a recovery
        return r["first"]["success"] or any(t["success"] for t in r["recovery"][k])

    shifts = sorted({r["shift_m"] for r in rows})
    by_shift = []
    for s in shifts:
        sel = [r for r in rows if r["shift_m"] == s]
        by_shift.append({"shift_m": s, "first": rate(sum(r["first"]["success"] for r in sel), len(sel)),
                         "look_first": rate(sum(r["look_first"]["success"] for r in sel), len(sel)),
                         **{k: rate(sum(final(r, k) for r in sel), len(sel)) for k in keys}})
    recovered = {}
    for k in keys:
        first_try = [bool(r["recovery"][k]) and r["recovery"][k][0]["success"] for r in failed]
        clean = [any(t["clean"] for t in r["recovery"][k]) for r in failed]
        upright = [any(t["success"] and t["tilt_deg"] < 45 for t in r["recovery"][k]) for r in failed]
        end = [r["recovery"][k][-1]["failure"] if r["recovery"][k] else "no skill" for r in failed]
        recovered[k] = {**rate(sum(ok[k]), len(failed)), "in_first_try": sum(first_try), "clean": sum(clean),
                        "upright_in_hand": sum(upright), "end": {e: end.count(e) for e in sorted(set(end))}}
    by_failure = {f: {"cases": sum(r["first"]["failure"] == f for r in failed),
                      **{k: sum(o for o, r in zip(ok[k], failed) if r["first"]["failure"] == f) for k in keys}}
                  for f in sorted({r["first"]["failure"] for r in failed})}
    tests = {f"{a} vs {b}": mcnemar(ok[a], ok[b]) for a, b in
             (("skill@0", "repeat@0"), ("look@0", "repeat@0"), ("skill@0", "look@0")) if a in ok and b in ok}
    held = [r["first"] for r in rows if r["first"]["success"]]
    return {"first_try": {**rate(len(held), len(rows)), "held_on_its_side": sum(h["tilt_deg"] >= 45 for h in held)},
            "failed_first_tries": len(failed), "recovered": recovered, "by_failure": by_failure, "pairs": tests,
            "by_shift": by_shift}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scene", type=Path, required=True)
    ap.add_argument("--seeds", type=int, default=60)
    ap.add_argument("--shifts", type=float, nargs="+", default=SHIFTS)
    ap.add_argument("--sigmas", type=float, nargs="+", default=SIGMAS)
    ap.add_argument("--workers", type=int, default=len(os.sched_getaffinity(0)))
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"
    rdir = SceneBundle(a.scene).stage_dir("robot")
    jobs = [(str(rdir), s, sh, tuple(a.sigmas)) for sh in a.shifts for s in range(1, a.seeds + 1)]
    t0 = time.time()
    with mp.get_context("spawn").Pool(a.workers) as pool:
        rows = pool.map(_job, jobs, chunksize=1)
    s = summarize(rows)
    out = a.out or REPO / "real2sim2real" / "results" / f"recovery_{Path(a.scene).name}.json"
    out.write_text(json.dumps({"scene": Path(a.scene).name, "seeds": a.seeds, "seconds": round(time.time() - t0, 1),
                               "workers": a.workers, "summary": s, "rows": rows}, indent=1) + "\n")
    print(json.dumps({k: v for k, v in s.items() if k != "by_shift"}, indent=1))
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
