"""Statistics of the held-out evaluation (ours): win rates against the base model with bootstrap intervals.

Each policy answers the same held-out prompts with the same number of samples as the base model. Sample k of a
policy meets sample k of the base model on the same prompt. A judge reward model scores both answers.
A win counts 1, a tie 0.5, a loss 0. The interval comes from a bootstrap over prompts (a cluster bootstrap: the
samples of one prompt stay together), so the correlation of the samples of one prompt does not shrink the interval.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Iterable, Sequence

import numpy as np


def pair_outcomes(policy: dict, base: dict) -> dict[str, list[float]]:
    """Outcome of each meeting, grouped by prompt.

    policy, base: {(prompt_id, sample_index): score}. Only keys in both dicts count.
    Returns {prompt_id: [1.0 win, 0.5 tie, 0.0 loss, ...]}.
    """
    out: dict[str, list[float]] = defaultdict(list)
    for key in sorted(set(policy) & set(base)):
        a, b = policy[key], base[key]
        out[key[0]].append(1.0 if a > b else 0.5 if a == b else 0.0)
    return dict(out)


def cluster_bootstrap(groups: Sequence[Sequence[float]], n_boot: int = 2000, seed: int = 0,
                      alpha: float = 0.05) -> tuple[float, float, float]:
    """Mean over all values and its percentile interval, resampling whole groups with replacement."""
    if len(groups) == 0:
        return float("nan"), float("nan"), float("nan")
    sums = np.array([float(np.sum(g)) for g in groups])
    counts = np.array([len(g) for g in groups], dtype=float)
    point = sums.sum() / counts.sum()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(groups), size=(n_boot, len(groups)))
    boot = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    lo, hi = np.quantile(boot, [alpha / 2, 1 - alpha / 2])
    return float(point), float(lo), float(hi)


def win_rate(policy: dict, base: dict, n_boot: int = 2000, seed: int = 0) -> dict:
    """Win rate of `policy` against `base` with a 95 % cluster-bootstrap interval."""
    groups = pair_outcomes(policy, base)
    point, lo, hi = cluster_bootstrap(list(groups.values()), n_boot=n_boot, seed=seed)
    flat = [v for g in groups.values() for v in g]
    return {"win_rate": point, "ci95": [lo, hi], "n_pairs": len(flat), "n_prompts": len(groups),
            "wins": int(sum(v == 1.0 for v in flat)), "ties": int(sum(v == 0.5 for v in flat))}


def mean_ci(values_by_prompt: dict[str, Iterable[float]], n_boot: int = 2000, seed: int = 0) -> dict:
    """Mean of a per-sample value (score, length, KL) with a 95 % cluster-bootstrap interval."""
    groups = [list(v) for v in values_by_prompt.values()]
    point, lo, hi = cluster_bootstrap(groups, n_boot=n_boot, seed=seed)
    return {"mean": point, "ci95": [lo, hi], "n": int(sum(len(g) for g in groups))}


def length_matched(policy: dict, base: dict, policy_len: dict, base_len: dict, ratio: float = 1.25) -> tuple[dict, dict]:
    """Keep only the meetings where the longer answer is at most `ratio` times the shorter one.

    A judge that prefers long answers rewards a policy that only grew longer. The win rate on length-matched
    meetings removes most of that effect.
    """
    keep = [k for k in set(policy) & set(base)
            if max(policy_len[k], base_len[k]) <= ratio * max(1, min(policy_len[k], base_len[k]))]
    return {k: policy[k] for k in keep}, {k: base[k] for k in keep}


def pairwise_accuracy(chosen: Sequence[float], rejected: Sequence[float], n_boot: int = 2000, seed: int = 0) -> dict:
    """Share of held-out pairs where the reward model scores the chosen answer above the rejected one.

    A tie counts 0.5. The interval is a plain bootstrap over pairs (one pair per prompt).
    """
    c, r = np.asarray(chosen, dtype=float), np.asarray(rejected, dtype=float)
    hits = np.where(c > r, 1.0, np.where(c == r, 0.5, 0.0))
    point, lo, hi = cluster_bootstrap([[h] for h in hits], n_boot=n_boot, seed=seed)
    return {"accuracy": point, "ci95": [lo, hi], "n_pairs": int(len(hits))}
