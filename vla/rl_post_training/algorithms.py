"""GRPO and GDPO advantages, the reward-collapse count and the PPO loss with off-policy correction (ours).

Written from the equations of the papers; no upstream code is copied.

GRPO (Shao et al. 2024, arXiv 2402.03300), one scalar reward per rollout. For the G rollouts of one group:
    R = sum_k w_k r_k,      A = (R - mean_group(R)) / (std_group(R) + eps)

GDPO (Liu et al. 2026, arXiv 2601.05242, Eq. 4 to 7). Each reward component on its own, then the batch:
    A_k = (r_k - mean_group(r_k)) / (std_group(r_k) + eps)        for each component k
    A_sum = sum_k w_k A_k
    A = (A_sum - mean_batch(A_sum)) / (std_batch(A_sum) + eps)

Both use the sample standard deviation (ddof = 1), as the GDPO paper's toy numbers (0.7071) need, and eps = 1e-4.
A group with equal rewards gets advantage 0 for each of its rollouts.

PPO with stale samples. The actors sample with behavior weights mu (version v_mu). The learner holds weights
pi_prox at the start of an update (version v). Decoupled PPO (Hilton et al. 2022, arXiv 2110.00641) separates
the two roles: the clip keeps pi_theta near pi_prox, and an importance weight pi_prox / mu corrects the samples
for the lag. As in V-trace (Espeholt et al. 2018, arXiv 1802.01561), the weight is truncated at rho_bar:
    w = min(pi_prox / mu, rho_bar),      r = pi_theta / pi_prox
    L = - mean( w * min(r * A, clip(r, 1 - eps_k, 1 + eps_k) * A) )
For on-policy samples (v_mu = v) pi_prox = mu, w = 1, and L is the PPO-clip loss. As in DPPO, each denoising
step is one action with its own ratio; eps_k grows from clip_base (first step) to clip (last step).
"""

from __future__ import annotations

import math

import numpy as np


def _std(x: np.ndarray, axis: int = -1) -> np.ndarray:
    n = x.shape[axis]
    return x.std(axis=axis, ddof=1) if n > 1 else np.zeros(np.delete(x.shape, axis))


def _ratio(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    """num / den, with 0 where den is 0 (then num is 0 too: a constant reward has no spread)."""
    num, den = np.broadcast_arrays(num, den)
    return np.divide(num, den, out=np.zeros(num.shape), where=den > 0)


def grpo_advantages(rewards: np.ndarray, weights=None, eps: float = 1e-4) -> np.ndarray:
    """rewards (groups, G, K) -> advantages (groups, G) of the weighted sum."""
    r = np.asarray(rewards, np.float64)
    w = np.ones(r.shape[-1]) if weights is None else np.asarray(weights, np.float64)
    total = (r * w).sum(-1)
    mean = total.mean(axis=1, keepdims=True)
    std = _std(total, axis=1)[:, None]
    return _ratio(total - mean, std + eps)


def gdpo_advantages(rewards: np.ndarray, weights=None, eps: float = 1e-4, batch_norm: bool = True) -> np.ndarray:
    """rewards (groups, G, K) -> advantages (groups, G): each component normalized in its group, then the batch."""
    r = np.asarray(rewards, np.float64)
    w = np.ones(r.shape[-1]) if weights is None else np.asarray(weights, np.float64)
    mean = r.mean(axis=1, keepdims=True)
    std = _std(r, axis=1)[:, None, :]
    a_sum = (_ratio(r - mean, std + eps) * w).sum(-1)
    if not batch_norm:
        return a_sum
    flat = a_sum.reshape(-1)
    return _ratio(a_sum - flat.mean(), np.asarray((flat.std(ddof=1) if flat.size > 1 else 0.0) + eps))


def advantages(name: str, rewards: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    if name == "grpo":
        return grpo_advantages(rewards, eps=eps)
    if name == "gdpo":
        return gdpo_advantages(rewards, eps=eps)
    raise ValueError(f"unknown algorithm {name!r}")


def collapse_counts(rewards: np.ndarray, eps: float = 1e-4, decimals: int = 6) -> dict:
    """How often two rollouts of one group have different reward vectors but the same advantage.

    rewards (groups, G, K). For every group and every pair of rollouts with different reward vectors, the pair
    "collapses" under a method if the two advantages are equal (rounded to `decimals`). Also counts, for each
    group, the distinct reward vectors and the distinct advantage values of each method.
    GDPO is taken before its batch step (Eq. 6), which only rescales: it cannot split or merge values.
    """
    r = np.asarray(rewards, np.float64)
    a_grpo = np.round(grpo_advantages(r, eps=eps), decimals)
    a_gdpo = np.round(gdpo_advantages(r, eps=eps, batch_norm=False), decimals)
    pairs = grpo_same = gdpo_same = 0
    combos = classes_grpo = classes_gdpo = 0
    examples = {}
    for g in range(r.shape[0]):
        vecs = [tuple(int(v) if float(v).is_integer() else float(v) for v in row) for row in r[g]]
        combos += len(set(vecs))
        classes_grpo += len(set(a_grpo[g].tolist()))
        classes_gdpo += len(set(a_gdpo[g].tolist()))
        for i in range(len(vecs)):
            for j in range(i + 1, len(vecs)):
                if vecs[i] == vecs[j]:
                    continue
                pairs += 1
                if a_grpo[g, i] == a_grpo[g, j]:
                    grpo_same += 1
                    key = str(sorted([vecs[i], vecs[j]]))
                    examples[key] = examples.get(key, 0) + 1
                if a_gdpo[g, i] == a_gdpo[g, j]:
                    gdpo_same += 1
    return {"groups": int(r.shape[0]), "pairs_with_different_rewards": pairs,
            "pairs_same_advantage_grpo": grpo_same, "pairs_same_advantage_gdpo": gdpo_same,
            "distinct_reward_vectors": combos, "distinct_advantages_grpo": classes_grpo,
            "distinct_advantages_gdpo": classes_gdpo, "grpo_collapsed_pairs_by_rewards": examples}


def clip_schedule(T: int, clip: float, base: float, rate: float) -> np.ndarray:
    """Clip coefficient of transition j = 1..T (DPPO): base for the first (noisiest) step, clip for the last."""
    if T == 1:
        return np.array([clip])
    t = np.arange(T) / (T - 1)
    return base + (clip - base) * (np.exp(rate * t) - 1.0) / (math.exp(rate) - 1.0)


def ppo_loss(logp_new, logp_prox, logp_mu, adv, clip, is_clip: float):
    """Decoupled PPO-clip loss with truncated importance weights. Torch tensors.

    logp_new, logp_prox, logp_mu: (N, T) log-densities of the transitions; adv: (N,); clip: (T,) or a float.
    Returns (loss, stats). logp_prox and logp_mu carry no gradient.
    """
    import torch

    ratio = torch.exp(logp_new - logp_prox)
    w = torch.exp(logp_prox - logp_mu).clamp(max=is_clip)
    a = adv.unsqueeze(-1)
    c = clip if isinstance(clip, torch.Tensor) else torch.tensor(clip, dtype=ratio.dtype, device=ratio.device)
    surr = torch.minimum(ratio * a, torch.clamp(ratio, 1.0 - c, 1.0 + c) * a)
    loss = -(w * surr).mean()
    with torch.no_grad():
        log_r = logp_new - logp_prox
        stats = {"approx_kl": float(((torch.exp(log_r) - 1.0) - log_r).mean()),
                 "clip_frac": float(((ratio - 1.0).abs() > c).float().mean()),
                 "is_weight_mean": float(w.mean()), "is_weight_min": float(w.min()),
                 "is_truncated_frac": float(((logp_prox - logp_mu) > math.log(is_clip) + 1e-3).float().mean())}
    return loss, stats
