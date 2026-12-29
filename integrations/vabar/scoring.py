"""Turn execution records into the numbers of a benchmark table.

Three questions decide a success rate: what is one trial, how many trials are there,
and how sure is the rate. Source of the rules: the paper, section "Evaluation
Protocol", and the run summary of the upstream runner (`wilson_interval`).
"""

import math
from fractions import Fraction


def wilson(successes, trials, z=1.96):
    """Wilson score interval of a success rate: (low, high). z = 1.96 gives 95 %."""
    if trials <= 0:
        return (0.0, 1.0)
    p = successes / trials
    denom = 1.0 + z * z / trials
    centre = (p + z * z / (2 * trials)) / denom
    half = z * math.sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def fisher_exact(k1, n1, k2, n2):
    """Two-sided Fisher exact test for two success counts. Returns the p-value.

    The p-value is the chance of a table at least this uneven when both systems have
    the same true rate. A small value says that the two rates differ.
    """
    total_k, total_n = k1 + k2, n1 + n2

    def prob(a):
        return Fraction(math.comb(n1, a) * math.comb(n2, total_k - a), math.comb(total_n, total_k))

    observed = prob(k1)
    lo, hi = max(0, total_k - n2), min(n1, total_k)
    return float(sum(p for p in (prob(a) for a in range(lo, hi + 1)) if p <= observed))


def rates(episodes):
    """Object-level and instance-level success of a list of episodes.

    Each episode needs `done` (sub-goals reached) and `total` (sub-goals of the instance).
    Object level: each sub-goal is one trial. Instance level: one episode is one trial,
    and it counts only when each sub-goal is reached.
    """
    done = sum(e["done"] for e in episodes)
    total = sum(e["total"] for e in episodes)
    solved = sum(1 for e in episodes if e["done"] == e["total"])
    return {
        "objects_done": done, "objects": total, "object_rate": done / total if total else 0.0,
        "object_interval": wilson(done, total),
        "instances_solved": solved, "instances": len(episodes),
        "instance_rate": solved / len(episodes) if episodes else 0.0,
        "instance_interval": wilson(solved, len(episodes)),
    }


def median_cycle_time(episodes):
    """Median time of the successful episodes, in s. None when no episode succeeded (the paper prints N/A)."""
    times = sorted(e["time_s"] for e in episodes if e["done"] == e["total"])
    if not times:
        return None
    mid = len(times) // 2
    return times[mid] if len(times) % 2 else 0.5 * (times[mid - 1] + times[mid])


def counts_for(rate_percent, trials, decimals=1):
    """Each success count k for which k / trials prints as `rate_percent` with that many decimals."""
    return [k for k in range(trials + 1) if round(100.0 * k / trials, decimals) == round(rate_percent, decimals)]


def spearman(a, b):
    """Spearman rank correlation of two equally long lists. Ties get the mean rank."""
    def ranks(values):
        order = sorted(range(len(values)), key=lambda i: values[i])
        out, i = [0.0] * len(values), 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
                j += 1
            for k in range(i, j + 1):
                out[order[k]] = 0.5 * (i + j) + 1.0
            i = j + 1
        return out

    ra, rb = ranks(a), ranks(b)
    ma, mb = sum(ra) / len(ra), sum(rb) / len(rb)
    cov = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    var = math.sqrt(sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb))
    return cov / var if var else 0.0
