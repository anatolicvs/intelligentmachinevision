"""V-trace from the IMPALA paper (Espeholt et al. 2018, arXiv 1802.01561), in NumPy (ours).

Shapes are time-major: [T, B]. `discounts[t]` is gamma, or 0 at a terminal step (RLlib's convention,
appo_torch_learner.py:141-152 at ray-2.61.0). `bootstrap` [B] is V(x_T).

Eq. 1 (the n-step V-trace target, n = T - s):
    v_s = V(x_s) + sum_{t=s}^{T-1} ( prod_{i=s}^{t-1} gamma_i c_i ) delta_t
    delta_t = rho_t ( r_t + gamma_t V(x_{t+1}) - V(x_t) )
    rho_t = min(rho_bar, pi(a_t|x_t) / mu(a_t|x_t)),   c_i = min(c_bar, pi(a_i|x_i) / mu(a_i|x_i))
Remark 1 (the same value, computed backwards):
    v_s = V(x_s) + delta_s + gamma_s c_s ( v_{s+1} - V(x_{s+1}) )
Section 4.2 (the policy-gradient advantage):
    A_s = rho_pg_s ( r_s + gamma_s v_{s+1} - V(x_s) ),   rho_pg_s = min(rho_bar_pg, pi / mu)
"""

from __future__ import annotations

import numpy as np


def _prepare(log_rhos, discounts, rewards, values, bootstrap):
    arrays = [np.asarray(a, np.float64) for a in (log_rhos, discounts, rewards, values)]
    shape = arrays[0].shape
    if any(a.shape != shape for a in arrays) or len(shape) != 2:
        raise ValueError(f"log_rhos, discounts, rewards, values must share one [T, B] shape, got "
                         f"{[a.shape for a in arrays]}")
    boot = np.asarray(bootstrap, np.float64)
    if boot.shape != shape[1:]:
        raise ValueError(f"bootstrap must have shape [B] = {shape[1:]}, got {boot.shape}")
    return (*arrays, boot)


def clipped_weights(log_rhos, rho_bar=1.0, c_bar=1.0, rho_bar_pg=1.0):
    """(rho, c, rho_pg) from log(pi / mu). A threshold None means no clipping."""
    ratio = np.exp(np.asarray(log_rhos, np.float64))
    clip = (lambda x, bar: x if bar is None else np.minimum(bar, x))
    return clip(ratio, rho_bar), clip(ratio, c_bar), clip(ratio, rho_bar_pg)


def vtrace_eq1(log_rhos, discounts, rewards, values, bootstrap, rho_bar=1.0, c_bar=1.0, rho_bar_pg=1.0):
    """V-trace targets vs and policy-gradient advantages by the direct sum of Eq. 1. O(T^2 B): a reference only."""
    log_rhos, discounts, rewards, values, boot = _prepare(log_rhos, discounts, rewards, values, bootstrap)
    T = values.shape[0]
    rho, c, rho_pg = clipped_weights(log_rhos, rho_bar, c_bar, rho_bar_pg)
    next_values = np.concatenate([values[1:], boot[None]], axis=0)                 # V(x_{t+1})
    delta = rho * (rewards + discounts * next_values - values)                      # delta_t V
    vs = values.copy()
    for s in range(T):
        weight = np.ones_like(boot)                                                 # prod_{i=s}^{t-1} gamma_i c_i
        for t in range(s, T):
            vs[s] += weight * delta[t]
            weight = weight * discounts[t] * c[t]
    next_vs = np.concatenate([vs[1:], boot[None]], axis=0)                          # v_{s+1}, v_T = V(x_T)
    adv = rho_pg * (rewards + discounts * next_vs - values)
    return vs, adv


def vtrace_recursive(log_rhos, discounts, rewards, values, bootstrap, rho_bar=1.0, c_bar=1.0, rho_bar_pg=1.0):
    """The same targets by the backward recursion of Remark 1. O(T B)."""
    log_rhos, discounts, rewards, values, boot = _prepare(log_rhos, discounts, rewards, values, bootstrap)
    rho, c, rho_pg = clipped_weights(log_rhos, rho_bar, c_bar, rho_bar_pg)
    next_values = np.concatenate([values[1:], boot[None]], axis=0)
    delta = rho * (rewards + discounts * next_values - values)
    acc = np.zeros_like(boot)                                                       # v_{s+1} - V(x_{s+1})
    vs_minus_v = np.zeros_like(values)
    for s in reversed(range(values.shape[0])):
        acc = delta[s] + discounts[s] * c[s] * acc
        vs_minus_v[s] = acc
    vs = values + vs_minus_v
    next_vs = np.concatenate([vs[1:], boot[None]], axis=0)
    adv = rho_pg * (rewards + discounts * next_vs - values)
    return vs, adv


def n_step_return(discounts, rewards, bootstrap):
    """The on-policy n-step return: what V-trace gives when pi = mu and rho_bar, c_bar >= 1 (Section 4.1)."""
    discounts = np.asarray(discounts, np.float64)
    rewards = np.asarray(rewards, np.float64)
    g = np.asarray(bootstrap, np.float64).copy()
    out = np.zeros_like(rewards)
    for t in reversed(range(rewards.shape[0])):
        g = rewards[t] + discounts[t] * g
        out[t] = g
    return out


def toy_batch(T: int = 5, B: int = 3, seed: int = 0, gamma: float = 0.9, lag: float = 0.3):
    """A random [T, B] batch with one terminal step, for tests and the notebook."""
    rng = np.random.default_rng(seed)
    discounts = np.full((T, B), gamma)
    discounts[T // 2, 0] = 0.0                                                      # a terminal step in column 0
    return {"log_rhos": rng.normal(0.0, lag, (T, B)), "discounts": discounts, "rewards": rng.normal(0, 1, (T, B)),
            "values": rng.normal(0, 1, (T, B)), "bootstrap": rng.normal(0, 1, (B,))}
