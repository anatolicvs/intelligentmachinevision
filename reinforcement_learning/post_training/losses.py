"""The loss functions of the post-training service, in PyTorch (ours).

The service runs these losses on its own trainer and does not publish that code. This file follows the public
description: docs.together.ai/docs/post-training/loss-functions.md, grpo-recipes.md ("Loss variants") and the
forward-backward page of the API reference. Where the description leaves a choice, the docstring names the choice.

Notation, for one trained token t of one sequence:

    logp   log pi_theta(x_t), from the trainer, with gradient
    old    log pi_old(x_t), from the generator at sampling time, no gradient
    A      advantage, a constant
    r      exp(logp - old), the importance ratio

Every tensor has the shape (B, T). `mask` holds the sample's `weights`: 0 on prompt and padding positions.
Each function returns a scalar loss to minimize and a dict of floats (the service's metric names).
"""

from __future__ import annotations

from typing import NamedTuple

import torch

CLIP = {"LOSS_TYPE_GRPO": (0.8, 1.2), "LOSS_TYPE_PPO": (0.8, 1.2), "LOSS_TYPE_CISPO": (0.0, 4.0)}
AGG = "GRPO_LOSS_AGGREGATION_TYPE_"
RATIO_SEQUENCE = "GRPO_LOSS_RATIO_TYPE_SEQUENCE"


class Totals(NamedTuple):
    """Sizes of the whole batch. A micro-batch needs them, so that its part of the loss has the right weight."""

    batch: int        # number of sequences
    width: int        # length of the longest sequence, the padded length
    trained: float    # sum of the masks

    @classmethod
    def of(cls, mask: torch.Tensor) -> "Totals":
        return cls(mask.shape[0], mask.shape[1], float(mask.sum()))


def cross_entropy(logp: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
    """Weighted next-token cross-entropy, summed over the tokens. The caller divides by the trained tokens."""
    return -(logp * mask).sum(), {}


def aggregate(per_token: torch.Tensor, mask: torch.Tensor, agg_type: str, totals: Totals | None = None) -> torch.Tensor:
    """Reduce (B, T) token losses to a scalar, with the three types of grpo-recipes.md.

    With `totals`, the result is the part of one micro-batch; the parts add up to the value of the whole batch.
    """
    kind, totals = agg_type.removeprefix(AGG), totals or Totals.of(mask)
    total = (per_token * mask).sum()
    if kind == "FIXED_HORIZON":    # the masked sum over all batch tokens, with padding
        return total / (totals.batch * totals.width)
    if kind == "TOKEN_MEAN":
        return total / max(totals.trained, 1e-8)
    if kind == "SEQUENCE_MEAN":
        return ((per_token * mask).sum(1) / mask.sum(1).clamp_min(1e-8)).sum() / totals.batch
    raise ValueError(f"unknown aggregation type {agg_type!r}")


def importance_ratio(logp: torch.Tensor, old: torch.Tensor, mask: torch.Tensor, sequence: bool = False) -> torch.Tensor:
    """r for each token. GSPO (`sequence=True`) uses exp(mean of the log ratio) of the whole completion."""
    log_ratio = (logp - old) * mask
    if sequence:
        log_ratio = (log_ratio.sum(1, keepdim=True) / mask.sum(1, keepdim=True).clamp_min(1e-8)).expand_as(logp)
    return log_ratio.exp()


def clipped_surrogate(ratio: torch.Tensor, adv: torch.Tensor, low: float, high: float) -> torch.Tensor:
    """-min(r A, clip(r) A). The gradient is zero for A > 0 with r > high, and for A < 0 with r < low."""
    return -torch.minimum(ratio * adv, ratio.clamp(low, high) * adv)


def cispo(logp: torch.Tensor, ratio: torch.Tensor, adv: torch.Tensor, low: float, high: float) -> torch.Tensor:
    """-sg(clip(r)) A logp. The clipped ratio is a constant weight, so each token keeps a gradient."""
    return -ratio.detach().clamp(low, high) * adv * logp


def dro(logp: torch.Tensor, old: torch.Tensor, adv: torch.Tensor, beta: float) -> torch.Tensor:
    """-(A logp - beta/2 (logp - old)^2): policy gradient plus a quadratic log-ratio penalty.

    The factor 1/2 is our reading; the documentation says "quadratic log-ratio penalty" and names `beta` only.
    """
    return -(adv * logp - 0.5 * beta * (logp - old) ** 2)


def dppo(logp: torch.Tensor, old: torch.Tensor, adv: torch.Tensor, delta_low: float, delta_high: float):
    """-r A on the kept tokens. A token drops out when its probability moved too far in the direction of A."""
    move = logp.detach().exp() - old.exp()
    keep = ~(((adv > 0) & (move > delta_high)) | ((adv < 0) & (move < -delta_low)))
    return -(logp - old).exp() * adv * keep, keep


def kl_reference(logp: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    """Non-negative estimate of KL(pi_theta || pi_ref) at the sampled token: exp(d) - d - 1, d = ref - logp."""
    d = ref - logp
    return d.exp() - d - 1.0


def policy_loss(loss: dict, logp: torch.Tensor, batch: dict[str, torch.Tensor],
                totals: Totals | None = None) -> tuple[torch.Tensor, dict[str, float]]:
    """Dispatch one `LossConfig` of the SDK. `batch` holds `mask` and, for the policy losses, `old` and `adv`."""
    kind, mask = loss["type"], batch["mask"]
    if kind == "LOSS_TYPE_CROSS_ENTROPY":
        return cross_entropy(logp, mask)
    old, adv = batch["old"], batch["adv"]
    params = dict(loss.get(kind.removeprefix("LOSS_TYPE_").lower() + "_params") or {})
    low, high = CLIP.get(kind, (0.0, float("inf")))
    low, high = params.get("clip_low_threshold", low), params.get("clip_high_threshold", high)
    ratio = importance_ratio(logp, old, mask, sequence=params.get("ratio_type") == RATIO_SEQUENCE)
    metrics = ratio_metrics(ratio.detach(), logp.detach(), old, adv, mask, low, high)
    if kind == "LOSS_TYPE_GRPO":
        per_token = clipped_surrogate(ratio, adv, low, high)
        if params.get("beta", 0.0) > 0:
            kl = kl_reference(logp, batch["ref"])
            per_token = per_token + params["beta"] * kl
            metrics["loss/kl_ref/mean"] = _mean(kl.detach(), mask)
        return aggregate(per_token, mask, params.get("agg_type", AGG + "FIXED_HORIZON"), totals), metrics
    if kind == "LOSS_TYPE_PPO":
        per_token = clipped_surrogate(ratio, adv, low, high)
    elif kind == "LOSS_TYPE_CISPO":
        per_token = cispo(logp, ratio, adv, low, high)
    elif kind == "LOSS_TYPE_IMPORTANCE_SAMPLING":
        per_token = -ratio * adv
    elif kind == "LOSS_TYPE_DRO":
        per_token = dro(logp, old, adv, params["beta"])
    elif kind == "LOSS_TYPE_DPPO":
        per_token, keep = dppo(logp, old, adv, params.get("delta_low", 0.15), params.get("delta_high", 0.15))
        metrics["loss/dropped_fraction"] = 1.0 - _mean(keep.float(), mask)
    else:
        raise ValueError(f"unsupported loss type {kind!r}")
    return (per_token * mask).sum(), metrics      # every loss but GRPO sums over the tokens


def _mean(values: torch.Tensor, mask: torch.Tensor) -> float:
    trained = (mask > 0).float()
    return float((values * trained).sum() / trained.sum().clamp_min(1.0))


def ratio_metrics(ratio, logp, old, adv, mask, low: float, high: float) -> dict[str, float]:
    """The health metrics of docs.together.ai/docs/post-training/monitoring.md, under the service's names."""
    log_ratio = logp - old
    return {
        "loss/ratio/mean": _mean(ratio, mask),
        "loss/kl_policy/mean": _mean(-log_ratio, mask),
        "loss/kl_policy/k3/mean": _mean(log_ratio.exp() - 1.0 - log_ratio, mask),
        "loss/clip/high_fraction": _mean(((adv > 0) & (ratio > high)).float(), mask),
        "loss/clip/low_fraction": _mean(((adv < 0) & (ratio < low)).float(), mask),
        "loss/clip/clipped_ratio/mean": _mean(ratio.clamp(low, high), mask),
    }
