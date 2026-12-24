"""Do policies survive a new look? Success counts of look_eval.py, compared pair by pair and training run by training run.

    python -m real2sim2real.r2s2r.look_compare

Two questions, two tests, both written before the second set of policies had finished training:

- One policy, two looks. Each start appears once with each look, so the test counts only the starts whose result changed
  (exact McNemar test).
- Two training sets, one look. Policies from the same data differ much between training seeds, so the unit is the training
  run, not the episode: an exact permutation test over all ways to deal the runs into two groups. The main question is the
  held-out look ("ood").
"""
from __future__ import annotations

import json
import math
import sys
from itertools import combinations
from pathlib import Path

from ..policy.rollout import wilson

RESULTS = Path(__file__).resolve().parents[1] / "results"
LOOKS = ("clean", "train", "ood")
ARMS = {"main": "clean pictures", "relook": "random looks"}  # tag of the training -> pictures it saw


def mcnemar(lost: int, gained: int) -> float:
    """Two-sided exact p value: a changed start goes either way with chance one half."""
    n, k = lost + gained, min(lost, gained)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def permutation(a: list[int], b: list[int]) -> float:
    """Two-sided exact p value for the difference of the group sums, over all regroupings of the runs."""
    runs, seen = a + b, abs(sum(a) / len(a) - sum(b) / len(b))
    total = sum(runs)
    gaps = [abs(sum(g) / len(a) - (total - sum(g)) / len(b)) for g in combinations(runs, len(a))]
    return sum(g >= seen - 1e-12 for g in gaps) / len(gaps)


def load(tag: str) -> list[dict[tuple[str, int], bool]]:
    """One table (look, start) -> success for each training run."""
    runs = []
    for f in sorted(RESULTS.glob(f"r2s2r_pi05_{tag}_seed*.json")):
        runs.append({(r["look"], r["seed"]): r["success"] for r in json.loads(f.read_text())["episodes_detail"]})
    return runs


def summary(runs: list[dict]) -> dict:
    out = {}
    for look in LOOKS:
        per_run = [sum(v for (k, _), v in r.items() if k == look) for r in runs]
        n = sum(k == look for r in runs for k, _ in r)
        out[look] = {"successes_per_training_run": per_run, "successes": sum(per_run), "episodes": n,
                     "wilson95": wilson(sum(per_run), n)}
        if look != "clean":
            pairs = [(r["clean", s], v) for r in runs for (k, s), v in r.items() if k == look]
            lost, gained = sum(c and not v for c, v in pairs), sum(v and not c for c, v in pairs)
            out[look]["against_clean"] = {"lost": lost, "gained": gained, "mcnemar_p": mcnemar(lost, gained)}
    return out


def main() -> int:
    arms = {tag: load(tag) for tag in ARMS}
    arms = {tag: runs for tag, runs in arms.items() if runs}
    out = {"policies": {tag: {"training_pictures": ARMS[tag], **summary(runs)} for tag, runs in arms.items()}}
    if len(arms) == 2:
        a, b = (out["policies"][t] for t in ("relook", "main"))
        out["random looks against clean pictures"] = {
            k: {"difference_points": 100 * (a[k]["successes"] / a[k]["episodes"] - b[k]["successes"] / b[k]["episodes"]),
                "permutation_p": permutation(a[k]["successes_per_training_run"], b[k]["successes_per_training_run"])}
            for k in LOOKS}
    (RESULTS / "r2s2r_policy_looks.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
