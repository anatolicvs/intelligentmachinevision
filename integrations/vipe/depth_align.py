"""Smooth depth alignment of ViPE (paper, Section 3.3, Eq. 6), own implementation. No upstream code.

A video depth network gives a relative inverse depth for each frame: right in shape, unknown in scale and offset.
The bundle adjustment gives a metric depth that is right in scale but sparse and coarse.
ViPE fits a scale and an offset in inverse depth so that the relative map agrees with the metric one:

    alpha_i, beta_i = argmin sum_u M[u] (alpha * r_i[u] + beta - 1 / D_i[u])^2

and then smooths the pair over time with a momentum m:  a_i = m a_(i-1) + (1 - m) alpha_i.
The upstream code fits with torch.linalg.lstsq after it drops the lowest and highest 10 % of both maps
(third_party/vipe/vipe/priors/depth/alignment.py:19-68). Its momentum is 0.99
(third_party/vipe/vipe/pipeline/processors.py:248, 369-377).

One detail of the code: the caller's mask sets only the 10 % and 90 % bounds. The line that applies the bounds
replaces the mask (alignment.py:53), so masked pixels inside the bounds still enter the fit. `fit_affine_inv`
has a switch `mask_in_fit` to compute both forms.
"""

from __future__ import annotations

import numpy as np


def fit_affine_inv(
    source_inv: np.ndarray,
    target_depth: np.ndarray,
    mask: np.ndarray | None = None,
    quantile: bool = True,
    mask_in_fit: bool = True,
) -> tuple[float, float]:
    """Scale and offset (alpha, beta) with alpha * source_inv + beta close to 1 / target_depth.

    mask_in_fit=True: the mask removes pixels from the fit (the form of Eq. 6).
    mask_in_fit=False: the mask only sets the quantile bounds (the form of the upstream code).
    """
    source_inv = np.asarray(source_inv, dtype=float)
    target_depth = np.asarray(target_depth, dtype=float)
    with np.errstate(divide="ignore"):
        target_inv = np.where(target_depth > 0, 1.0 / target_depth, 0.0)
    src_ok = source_inv > 0
    tgt_ok = target_depth > 0
    if mask is not None:
        tgt_ok = tgt_ok & mask
    if quantile:
        s_lo, s_hi = np.quantile(source_inv[src_ok], [0.1, 0.9])
        t_lo, t_hi = np.quantile(target_inv[tgt_ok], [0.1, 0.9])
        src_in = (source_inv > s_lo) & (source_inv < s_hi)
        tgt_in = (target_inv > t_lo) & (target_inv < t_hi)
        if mask_in_fit:
            src_ok, tgt_ok = src_ok & src_in, tgt_ok & tgt_in
        else:
            src_ok, tgt_ok = src_in, tgt_in
    use = src_ok & tgt_ok
    A = np.stack([source_inv[use], np.ones(use.sum())], axis=1)
    (alpha, beta), *_ = np.linalg.lstsq(A, target_inv[use], rcond=None)
    return float(alpha), float(beta)


def apply_affine_inv(source_inv: np.ndarray, alpha: float, beta: float, min_inv: float = 1e-3) -> np.ndarray:
    """Metric depth from the relative inverse depth: 1 / max(alpha r + beta, 1e-3), as processors.py:379-381."""
    return 1.0 / np.maximum(alpha * np.asarray(source_inv) + beta, min_inv)


def smooth(params: np.ndarray, momentum: float) -> np.ndarray:
    """Momentum update of a sequence of (alpha, beta) pairs. The first frame keeps its own value."""
    params = np.asarray(params, dtype=float)
    out = np.empty_like(params)
    out[0] = params[0]
    for k in range(1, len(params)):
        out[k] = momentum * out[k - 1] + (1.0 - momentum) * params[k]
    return out


def frames_to_follow(momentum: float, fraction: float = 1.0 - np.exp(-1.0)) -> int:
    """Frames that the smoothed value needs to cover `fraction` of a sudden step: smallest k with 1 - m^k >= fraction."""
    return int(np.ceil(np.log(1.0 - fraction) / np.log(momentum)))


def median_scale(source_depth: np.ndarray, target_depth: np.ndarray, mask: np.ndarray | None = None) -> float:
    """One scale factor: the median of target / source. The simple alignment of
    alignment.py:120-123, and of the hand placement of video_to_data."""
    ok = (source_depth > 0) & (target_depth > 0)
    if mask is not None:
        ok &= mask
    return float(np.median(target_depth[ok] / source_depth[ok]))
