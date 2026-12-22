"""Depth and trajectory metrics of the benchmark (ours, Apache-2.0).

Depth follows the protocol that the OmniWorld paper names (appendix "3D Geometric Prediction": MonST3R,
CUT3R, Pi3): Abs Rel and delta < 1.25 over pixels with a valid ground truth. Three alignments:
  per_frame_median   mono depth: each frame gets s = median(gt) / median(pred)
  scale_l1           video depth "scale": one s for the sequence, minimising sum |s p - g| (exact weighted median)
  scale_shift_l1     video depth "scale&shift": one (s, t) for the sequence, minimising sum |s p + t - g| (IRLS)
  none               metric depth against metric ground truth
The CUT3R evaluation code (no license file) was read for behaviour only; no line is copied.
Trajectories: ATE (RMSE after a Sim(3) Umeyama fit), RPE translation and rotation between consecutive frames.
"""
from __future__ import annotations

import numpy as np


def abs_rel_delta(pred: np.ndarray, gt: np.ndarray) -> tuple[float, float]:
    pred, gt = np.asarray(pred, float).ravel(), np.asarray(gt, float).ravel()
    ratio = np.maximum(pred / gt, gt / np.maximum(pred, 1e-12))
    return float(np.mean(np.abs(pred - gt) / gt)), float(np.mean(ratio < 1.25))


def median_scale(pred: np.ndarray, gt: np.ndarray) -> float:
    return float(np.median(gt) / np.median(pred))


def scale_l1(pred: np.ndarray, gt: np.ndarray) -> float:
    """argmin_s sum |s p - g| exactly: sum p |s - g/p| is minimal at the weighted median of g/p with weights p.

    CUT3R stops its Weiszfeld (IRLS) loop after 10 steps, which can stop short of this minimum."""
    p, g = np.asarray(pred, float).ravel(), np.asarray(gt, float).ravel()
    r = g / p
    order = np.argsort(r)
    cw = np.cumsum(p[order])
    k = int(np.searchsorted(cw, 0.5 * cw[-1]))
    return max(float(r[order][k]), 1e-3)


def scale_shift_l1(pred: np.ndarray, gt: np.ndarray, iters: int = 50) -> tuple[float, float]:
    """argmin_(s,t) sum |s p + t - g| by IRLS, starting from the median scale and zero shift."""
    p, g = np.asarray(pred, float).ravel(), np.asarray(gt, float).ravel()
    s, t = median_scale(p, g), 0.0
    A = np.stack([p, np.ones_like(p)], 1)
    for _ in range(iters):
        w = 1.0 / (np.abs(s * p + t - g) + 1e-8)
        Aw = A * w[:, None]
        s, t = np.linalg.solve(A.T @ Aw, Aw.T @ g)
    return float(s), float(t)


def evaluate_depth(preds: list[np.ndarray], gts: list[np.ndarray], masks: list[np.ndarray], align: str) -> dict:
    """Metrics over a list of frames. Mean over frames for per_frame_median, over all pixels otherwise."""
    if align == "per_frame_median":
        rows = []
        for p, g, m in zip(preds, gts, masks):
            pp, gg = p[m], g[m]
            rows.append(abs_rel_delta(pp * median_scale(pp, gg), gg))
        a = np.array(rows)
        return {"abs_rel": float(a[:, 0].mean()), "delta_1_25": float(a[:, 1].mean()), "frames": len(rows)}
    p = np.concatenate([p[m] for p, m in zip(preds, masks)])
    g = np.concatenate([g[m] for g, m in zip(gts, masks)])
    s, t = 1.0, 0.0
    if align == "scale_l1":
        s = scale_l1(p, g)
    elif align == "scale_shift_l1":
        s, t = scale_shift_l1(p, g)
    elif align != "none":
        raise ValueError(align)
    ar, d = abs_rel_delta(np.maximum(s * p + t, 1e-6), g)
    return {"abs_rel": ar, "delta_1_25": d, "scale": s, "shift": t, "frames": len(preds)}


def umeyama_sim3(src: np.ndarray, dst: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """(s, R, t) minimising sum |s R src + t - dst|^2 (Umeyama 1991)."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    C = xd.T @ xs / len(src)
    U, D, Vt = np.linalg.svd(C)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    var = (xs**2).sum() / len(src)
    s = float(np.trace(np.diag(D) @ S) / var) if var > 0 else 1.0
    return s, R, mu_d - s * R @ mu_s


def trajectory_errors(pred_c2w: np.ndarray, gt_c2w: np.ndarray) -> dict:
    """ATE after Sim(3), RPE between consecutive frames after the same scale (in gt units, rotation in degrees)."""
    s, R, t = umeyama_sim3(pred_c2w[:, :3, 3], gt_c2w[:, :3, 3])
    aligned = (s * (R @ pred_c2w[:, :3, 3].T)).T + t
    ate = float(np.sqrt(np.mean(np.sum((aligned - gt_c2w[:, :3, 3]) ** 2, 1))))
    P = pred_c2w.copy()
    P[:, :3, :3] = R @ P[:, :3, :3]
    P[:, :3, 3] = aligned
    trans, rot = [], []
    for k in range(len(P) - 1):
        dp = np.linalg.inv(P[k]) @ P[k + 1]
        dg = np.linalg.inv(gt_c2w[k]) @ gt_c2w[k + 1]
        e = np.linalg.inv(dg) @ dp
        trans.append(np.linalg.norm(e[:3, 3]))
        rot.append(np.degrees(np.arccos(np.clip((np.trace(e[:3, :3]) - 1) / 2, -1, 1))))
    return {"ate": ate, "rpe_trans": float(np.mean(trans)), "rpe_rot_deg": float(np.mean(rot)), "sim3_scale": s}
