"""Group advantages for multi-reward RL: GRPO, GDPO and the variants of the GDPO paper, in NumPy.

Our code, written from the equations of S.-Y. Liu et al., "GDPO: Group reward-Decoupled Normalization Policy
Optimization for Multi-reward RL Optimization", arXiv 2601.05242 v1 (2026-01-08, CC BY 4.0). Equation numbers are
the numbers of that PDF. No function of the upstream repository NVlabs/GDPO (commit 4ad86b4) is copied: its license
is unclear (LICENSE file: Apache-2.0; README: NVIDIA Source Code License-NC). Upstream lines are cited for behavior.

Shapes
------
rewards     (B, G, n): B groups (one prompt or one start state each), G rollouts per group, n rewards.
weights     (n,): one weight for each reward. Default: all 1.
advantages  (B, G): one number for each rollout.

Standard deviation
------------------
All standard deviations are sample standard deviations (ddof=1), as `torch.std` in the upstream code. The toy
numbers of the paper need it: the rewards (0, 1) give (-0.7071, 0.7071) (Section 2). ddof=0 would give (-1, 1).

Epsilon
-------
Eq. 2 and Eq. 4 have no epsilon. Eq. 6 adds epsilon to the batch standard deviation. The upstream TRL code adds 1e-4
to every standard deviation (trl-GDPO/trl-0.18.0-gdpo/trl/trainer/grpo_trainer.py:1238, 1248, 1266). Our default
EPS = 1e-4 follows the TRL code. With eps=0, a group with zero standard deviation gets the advantage 0.
"""

from __future__ import annotations

import itertools
from typing import Callable, Sequence

import numpy as np

EPS = 1e-4
METHODS = ("grpo", "grpo_no_std", "gdpo", "gdpo_no_bn")


def _as_rewards(rewards) -> np.ndarray:
    r = np.asarray(rewards, dtype=np.float64)
    if r.ndim == 2:  # (B, G): one reward
        r = r[..., None]
    if r.ndim != 3:
        raise ValueError(f"rewards must have the shape (B, G, n) or (B, G), not {r.shape}")
    if r.shape[1] < 2:
        raise ValueError("a group needs 2 or more rollouts (upstream TRL refuses num_generations < 2 as well)")
    return r


def _as_weights(weights, n: int) -> np.ndarray:
    if weights is None:
        return np.ones(n)
    w = np.asarray(weights, dtype=np.float64).reshape(-1)
    if w.shape != (n,):
        raise ValueError(f"need {n} weights, got {w.shape}")
    return w


def _divide(num: np.ndarray, std: np.ndarray, eps: float) -> np.ndarray:
    """num / (std + eps). With eps == 0, a zero std gives 0 (not NaN)."""
    if eps > 0:
        return num / (std + eps)
    out = np.zeros_like(num)
    np.divide(num, std, out=out, where=std > 0)
    return out


def group_normalize(x, eps: float = EPS, scale: bool = True, ddof: int = 1) -> np.ndarray:
    """Normalize along the last axis (the G rollouts of one group): (x - mean) / (std + eps).

    Eq. 2 (on the summed reward) and Eq. 4 (on one reward). scale=False keeps only x - mean (GRPO w/o std).
    """
    x = np.asarray(x, dtype=np.float64)
    centered = x - x.mean(axis=-1, keepdims=True)
    if not scale:
        return centered
    return _divide(centered, x.std(axis=-1, ddof=ddof, keepdims=True), eps)


def batch_normalize(x, eps: float = EPS, ddof: int = 1, token_counts=None) -> np.ndarray:
    """Eq. 6: (x - mean) / (std + eps) over the whole batch (all groups, all rollouts).

    token_counts (same shape as x) gives the verl variant: verl-GDPO/verl/trainer/ppo/ray_trainer.py:199 calls
    masked_whiten on the token-level advantages, so each rollout counts once for each response token. Its mean and
    variance are token-weighted, the variance has the Bessel factor N/(N-1) with N = all tokens, and the epsilon
    1e-8 sits inside the square root (verl-GDPO/verl/utils/torch_functional.py:112-136). Pass eps=None for that.
    """
    x = np.asarray(x, dtype=np.float64)
    if token_counts is None:
        return _divide(x - x.mean(), x.std(ddof=ddof), eps)
    w = np.asarray(token_counts, dtype=np.float64)
    total = w.sum()
    mean = (w * x).sum() / total
    var = (w * (x - mean) ** 2).sum() / total * total / (total - 1)
    return (x - mean) / np.sqrt(var + (1e-8 if eps is None else eps))


def summed_reward(rewards, weights=None) -> np.ndarray:
    """Eq. 1 with the weights of Section 3.2: r_sum = w_1 r_1 + ... + w_n r_n.

    NaN counts as 0, as `nansum` in the upstream GRPO path (grpo_trainer.py:1254).
    """
    r = _as_rewards(rewards)
    return np.nansum(r * _as_weights(weights, r.shape[-1]), axis=-1)


def grpo_advantages(rewards, weights=None, eps: float = EPS, scale: bool = True) -> np.ndarray:
    """GRPO for several rewards: sum the rewards (Eq. 1), then normalize within each group (Eq. 2).

    scale=False is "GRPO w/o std" (Dr. GRPO), A = r_sum - mean (Section 2, last paragraph).
    """
    return group_normalize(summed_reward(rewards, weights), eps=eps, scale=scale)


def gdpo_reward_advantages(rewards, eps: float = EPS) -> np.ndarray:
    """Eq. 4: normalize each reward within each group on its own. Output (B, G, n).

    NaN becomes 0 first, as `torch.nan_to_num` in grpo_trainer.py:1226. Note: nan_to_num also turns +-inf into
    the largest finite float; this function does the same.
    """
    r = np.nan_to_num(_as_rewards(rewards))
    return np.moveaxis(group_normalize(np.moveaxis(r, -1, 1), eps=eps), 1, -1)


def gdpo_advantages(rewards, weights=None, eps: float = EPS, batch_norm: bool = True, token_counts=None) -> np.ndarray:
    """GDPO: Eq. 4 for each reward, the weighted sum (Eq. 5, weights Eq. 7), then Eq. 6 over the batch.

    batch_norm=False is "GDPO w/o BN" of Appendix A. token_counts selects the verl form of Eq. 6 (see
    batch_normalize). The mean subtraction of Eq. 6 has no effect in the per-sample form: each A_k has zero mean
    in each group, so the batch mean of A_sum is 0. Eq. 6 only rescales. The token-weighted form shifts.
    """
    per_reward = gdpo_reward_advantages(rewards, eps=eps)
    a_sum = (per_reward * _as_weights(weights, per_reward.shape[-1])).sum(axis=-1)
    if not batch_norm:
        return a_sum
    if token_counts is not None:
        return batch_normalize(a_sum, eps=None, token_counts=token_counts)
    return batch_normalize(a_sum, eps=eps)


def advantages(method: str, rewards, weights=None, eps: float = EPS) -> np.ndarray:
    """One entry point for the four methods of the paper: grpo, grpo_no_std, gdpo, gdpo_no_bn."""
    if method == "grpo":
        return grpo_advantages(rewards, weights, eps=eps)
    if method == "grpo_no_std":
        return grpo_advantages(rewards, weights, eps=eps, scale=False)
    if method == "gdpo":
        return gdpo_advantages(rewards, weights, eps=eps)
    if method == "gdpo_no_bn":
        return gdpo_advantages(rewards, weights, eps=eps, batch_norm=False)
    raise ValueError(f"unknown method {method!r}; choose from {METHODS}")


def conditioned_reward(r_k, r_l, threshold: float) -> np.ndarray:
    """Eq. 8: r_k counts only where r_l >= threshold, else 0. Example: the length reward only for a correct answer."""
    r_k = np.asarray(r_k, dtype=np.float64)
    return np.where(np.asarray(r_l) >= threshold, r_k, 0.0)


# --- Counting distinct advantage groups (Section 2, Figure 2 and Figure 3) ----------------------------------------


def _signature(adv: np.ndarray, decimals: int) -> np.ndarray:
    """Sorted, rounded advantage vector of each group: the rollout order does not matter, as in Figure 2."""
    return np.sort(np.round(adv, decimals) + 0.0, axis=-1)  # + 0.0 turns -0.0 into 0.0


def binary_reward_groups(num_rollouts: int, num_rewards: int) -> np.ndarray:
    """All groups of binary rewards, rollout order ignored: (M, G, n) with M = C(G + 2^n - 1, G).

    Each rollout gets one of the 2^n reward tuples. A group is a multiset of G tuples.
    """
    types = np.array(list(itertools.product((0.0, 1.0), repeat=num_rewards)))
    combos = np.array(list(itertools.combinations_with_replacement(range(len(types)), num_rollouts)))
    return types[combos]


def distinct_advantage_groups(
    method: str,
    num_rollouts: int,
    num_rewards: int,
    decimals: int = 6,
    eps: float = 0.0,
    chunk: int = 200_000,
) -> int:
    """Number of distinct advantage groups over all binary reward groups (the y-axis of Figure 3).

    Two groups count as one when their sorted advantage vectors are equal after rounding. For GDPO the count uses
    the advantages before Eq. 6, as the paper does ("the batch-wise normalization ... does not change the number
    of distinct advantage groups", Figure 2 caption). eps=0: Eq. 2 and Eq. 4 have no epsilon.
    """
    seen: set[bytes] = set()
    if method in ("grpo", "grpo_no_std"):
        # GRPO sees only the summed reward of each rollout, 0..n: enumerate multisets of sums (same count, fewer).
        sums = np.array(list(itertools.combinations_with_replacement(range(num_rewards + 1), num_rollouts)), float)
        groups = sums[..., None]
    else:
        groups = binary_reward_groups(num_rollouts, num_rewards)
    method = "gdpo_no_bn" if method == "gdpo" else method
    for start in range(0, len(groups), chunk):
        adv = advantages(method, groups[start : start + chunk], eps=eps)
        sig = _signature(adv, decimals)
        seen.update(row.tobytes() for row in sig)
    return len(seen)


def distinct_advantage_groups_bruteforce(method: str, num_rollouts: int, num_rewards: int, decimals: int = 6) -> int:
    """The same count from all 2^(G n) ordered assignments: an independent check of the multiset shortcut."""
    bits = np.array(list(itertools.product((0.0, 1.0), repeat=num_rollouts * num_rewards)))
    groups = bits.reshape(-1, num_rollouts, num_rewards)
    adv = advantages("gdpo_no_bn" if method == "gdpo" else method, groups, eps=0.0)
    return len({row.tobytes() for row in _signature(adv, decimals)})


def collapse_table(
    methods: Sequence[str] = METHODS[:3],
    rollouts: Sequence[int] = range(2, 12),
    rewards: Sequence[int] = range(2, 7),
    fixed_rewards: int = 2,
    fixed_rollouts: int = 4,
    counter: Callable[..., int] = distinct_advantage_groups,
) -> dict:
    """The two panels of Figure 3: counts over the number of rollouts (2 rewards) and over the number of rewards
    (4 rollouts)."""
    return {
        "by_rollouts": {m: {g: counter(m, g, fixed_rewards) for g in rollouts} for m in methods},
        "by_rewards": {m: {n: counter(m, fixed_rollouts, n) for n in rewards} for m in methods},
    }


def gdpo_refines_grpo(num_rollouts: int, num_rewards: int, decimals: int = 6) -> dict:
    """Does equal GDPO advantage imply equal GRPO advantage? Counts the GDPO classes that hold two or more GRPO
    classes (GDPO merges what GRPO keeps apart) and the reverse."""
    groups = binary_reward_groups(num_rollouts, num_rewards)
    g = [row.tobytes() for row in _signature(advantages("grpo", groups, eps=0.0), decimals)]
    d = [row.tobytes() for row in _signature(advantages("gdpo_no_bn", groups, eps=0.0), decimals)]
    gdpo_to_grpo: dict[bytes, set] = {}
    grpo_to_gdpo: dict[bytes, set] = {}
    for a, b in zip(d, g):
        gdpo_to_grpo.setdefault(a, set()).add(b)
        grpo_to_gdpo.setdefault(b, set()).add(a)
    return {
        "groups": len(groups),
        "grpo_classes": len(grpo_to_gdpo),
        "gdpo_classes": len(gdpo_to_grpo),
        "gdpo_classes_merging_grpo_classes": sum(len(v) > 1 for v in gdpo_to_grpo.values()),
        "grpo_classes_split_by_gdpo": sum(len(v) > 1 for v in grpo_to_gdpo.values()),
    }
