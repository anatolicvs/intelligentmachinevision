"""How much do the published success counts prove? Wilson intervals, Fisher's exact test, and the size of a gate.

    python -m real2sim2real.r2s2r.claims

Counts: InSpatio-R2S2R, arXiv 2612.21930. Table 3, 4 and 5 give rates; appendix D gives the number of trials (88
in-distribution, 44 lighting, 40 new objects; 60, 44 and 40 for Table 4). Rate times trials gives a whole number each time.
Fisher's test treats the trials as independent. Trials on the same object are not, so the real evidence is weaker.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

from ..policy.rollout import wilson

RESULTS = Path(__file__).resolve().parents[1] / "results"
SPLITS = ("in-distribution", "lighting", "new objects")
TRIALS = (88, 44, 40)
ROBOT = {  # successes on the real robot
    "pi0.5": (81, 39, 32), "INTACT": (71, 19, 20), "code policy": (72, 26, 21),
    "pi0.5, layout randomization only": (50, 18, 22), "pi0.5, earlier expert": (64, 33, 19)}
RATES = {"pi0.5": (92.0, 88.6, 80.0), "INTACT": (80.7, 43.2, 50.0), "code policy": (81.8, 59.1, 52.5),
         "pi0.5, layout randomization only": (56.8, 40.9, 55.0), "pi0.5, earlier expert": (72.7, 75.0, 47.5)}
TELEOP_TRIALS = (60, 44, 40)
SIM_1200, TELEOP_180 = (58, 40, 37), (59, 42, 36)
RATES_T4 = {"sim": (96.7, 90.9, 92.5), "teleop": (98.3, 95.5, 90.0)}


def fisher(k1: int, n1: int, k2: int, n2: int) -> float:
    """Two-sided p value: the chance of a table at least as unlikely as this one when both rates are equal."""
    n, k = n1 + n2, k1 + k2
    pmf = {x: math.comb(n1, x) * math.comb(n2, k - x) / math.comb(n, k) for x in range(max(0, k - n2), min(n1, k) + 1)}
    return min(1.0, sum(p for p in pmf.values() if p <= pmf[k1] * (1 + 1e-9)))


def trials_for_gate(rate: float) -> int:
    """Fewest trials, all of them successes, whose Wilson 95 % lower bound reaches `rate`."""
    n = 1
    while wilson(n, n)[0] < rate:
        n += 1
    return n


def report() -> dict:
    rows = [{"policy": p, "split": s, "successes": k, "trials": n, "wilson95": wilson(k, n)}
            for p, ks in ROBOT.items() for s, k, n in zip(SPLITS, ks, TRIALS)]
    def compare(a, b, ns):
        return [{"split": s, "a": f"{x}/{n}", "b": f"{y}/{n}", "difference_points": 100 * (x - y) / n,
                 "fisher_p": fisher(x, n, y, n)} for s, x, y, n in zip(SPLITS, a, b, ns)]
    return {"source": "arXiv 2612.21930, Tables 3 to 5 and appendix D", "robot": rows,
            "full randomization against layout only": compare(ROBOT["pi0.5"], ROBOT["pi0.5, layout randomization only"], TRIALS),
            "refined expert against earlier expert": compare(ROBOT["pi0.5"], ROBOT["pi0.5, earlier expert"], TRIALS),
            "1200 simulated against 180 teleoperated": compare(SIM_1200, TELEOP_180, TELEOP_TRIALS),
            "gate": {"perfect_trials_needed_for_95": trials_for_gate(0.95), "perfect_trials_needed_for_90": trials_for_gate(0.90),
                     "lower_bound_of_4_of_4": wilson(4, 4)[0]}}


def main() -> int:
    r = report()
    (RESULTS / "r2s2r_claims.json").write_text(json.dumps(r, indent=1) + "\n")
    print(json.dumps(r, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
