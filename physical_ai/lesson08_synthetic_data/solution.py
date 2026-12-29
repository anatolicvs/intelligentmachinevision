"""Lesson 08, synthetic data: our solution (ours).

A synthetic data set is a program: distributions make the scenes, the ID image makes the labels, and a formula
makes the score. Ex 1 checks the distributions before any render. Ex 2 turns ID images into boxes, occlusion,
truncation and KITTI lines. Ex 3 scores detections with the average precision (AP), an area under a curve.
The extension (Ex 4) compares three 101-point and all-point forms of AP and averages over IoU thresholds.
"""

from __future__ import annotations

import math

import numpy as np


# ---------------------------------------------------------------- Ex 1: check the randomizer before you render
def audit(dist: dict) -> dict:
    """Closed-form facts of one randomizer distribution: {"mean", "std", "negative_share", "constant"}.

    dist  {"kind": "normal", "mean", "std"}, {"kind": "uniform", "low", "high"} or {"kind": "choice", "values"}
    negative_share  the probability of a draw below 0. For a choice of booleans, "mean" is the share of True.
    constant        True if every draw is the same value (std 0)
    """
    kind = dist["kind"]
    if kind == "normal":
        mean, std = float(dist["mean"]), float(dist["std"])
        negative = 0.5 * math.erfc(mean / (std * math.sqrt(2.0))) if std > 0 else float(mean < 0)
    elif kind == "uniform":
        low, high = float(dist["low"]), float(dist["high"])
        mean, std = 0.5 * (low + high), (high - low) / math.sqrt(12.0)
        negative = min(1.0, max(0.0, -low / (high - low))) if high > low else float(low < 0)
    elif kind == "choice":
        values = np.asarray(dist["values"], float)
        mean, std = float(values.mean()), float(values.std())
        negative = float(np.mean(values < 0))
    else:
        raise ValueError(f"unknown distribution kind {kind!r}")
    return {"mean": mean, "std": std, "negative_share": negative, "constant": std == 0.0}


def exposure_factor(low_stops: float, high_stops: float) -> dict:
    """Brightness factor 2^U for an exposure U drawn uniformly in [low, high] stops (one stop doubles the light).

    Returns {"darker_share", "median", "mean", "min", "max"}: darker_share = P(2^U < 1); mean = E[2^U].
    """
    span = high_stops - low_stops
    return {"darker_share": min(1.0, max(0.0, -low_stops / span)),
            "median": 2.0 ** (0.5 * (low_stops + high_stops)),
            "mean": (2.0 ** high_stops - 2.0 ** low_stops) / (span * math.log(2.0)),
            "min": 2.0 ** low_stops, "max": 2.0 ** high_stops}


def reset_draws(rng: np.random.Generator, n_resets: int, n_envs: int, low: float, high: float,
                per_env: bool = True) -> np.ndarray:
    """Uniform draws in [low, high] at each reset of n_envs environments: an array (n_resets, n_envs).

    per_env=True   each environment gets its own draw (shape (n_resets, n_envs) from the generator)
    per_env=False  one draw per call, shared by all environments of the call (a column of n_resets draws)
    """
    if per_env:
        return rng.uniform(low, high, size=(n_resets, n_envs))
    return np.repeat(rng.uniform(low, high, size=(n_resets, 1)), n_envs, axis=1)


# ---------------------------------------------------------------- Ex 2: labels come from the ID image
def label_image(ids: np.ndarray, table: np.ndarray) -> np.ndarray:
    """Class id of each pixel: table[shape index]; 0 (background) where the shape index is -1."""
    out = np.zeros(ids.shape, dtype=np.int64)
    hit = ids >= 0
    out[hit] = np.asarray(table)[ids[hit]]
    return out


def boxes_from_ids(ids: np.ndarray) -> dict[int, tuple[int, int, int, int]]:
    """The tight box of each shape index in the image: {index: (left, top, right, bottom)} in pixel edges.

    Pixel (row i, column j) covers [j, j + 1) x [i, i + 1), so right = last column + 1, bottom = last row + 1.
    """
    out = {}
    for k in np.unique(ids[ids >= 0]):
        rows, cols = np.nonzero(ids == k)
        out[int(k)] = (int(cols.min()), int(rows.min()), int(cols.max()) + 1, int(rows.max()) + 1)
    return out


def visibility(ids: np.ndarray, solo: dict[int, int], wide: dict[int, int]) -> dict[int, dict]:
    """{index: {"occlusion", "truncation"}} of each object in solo.

    occlusion   1 - (pixels of the object in the image) / (its pixels when it is alone: solo)
    truncation  1 - solo / (its pixels alone on a wider canvas with the same pixels: wide)
    """
    out = {}
    for k, n_solo in solo.items():
        seen = int((ids == k).sum())
        out[k] = {"occlusion": 1.0 - seen / n_solo if n_solo else 1.0,
                  "truncation": 1.0 - n_solo / wide[k] if wide[k] else 1.0}
    return out


def occlusion_level(occlusion: float) -> int:
    """The integer occlusion field of KITTI: 0 fully visible (<= 0.1), 1 partly (<= 0.5), 2 largely (> 0.5)."""
    return 0 if occlusion <= 0.1 else (1 if occlusion <= 0.5 else 2)


def to_kitti(rows: list[dict]) -> str:
    """KITTI label lines, one per object: type, truncated, occluded, alpha, left, top, right, bottom, then 7 fields
    of the 3D box. A 2D label writes 0.00 for alpha and the 3D fields. rows: {"type", "truncation", "occlusion",
    "box"}."""
    lines = []
    for r in rows:
        left, top, right, bottom = r["box"]
        lines.append(f"{r['type']} {r['truncation']:.2f} {occlusion_level(r['occlusion'])} 0.00 "
                     f"{left:.2f} {top:.2f} {right:.2f} {bottom:.2f} " + " ".join(["0.00"] * 7))
    return "\n".join(lines) + ("\n" if lines else "")


def from_kitti(text: str) -> list[dict]:
    """Read KITTI label lines: [{"type", "truncated", "occluded", "box"}]."""
    out = []
    for line in text.splitlines():
        f = line.split()
        if len(f) < 15:
            continue
        out.append({"type": f[0], "truncated": float(f[1]), "occluded": int(f[2]),
                    "box": tuple(float(x) for x in f[4:8])})
    return out


# ---------------------------------------------------------------- Ex 3: AP is an area, not an accuracy
def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Intersection over union of each box of a (N, 4) with each box of b (M, 4): (N, M). Boxes (l, t, r, b)."""
    a = np.asarray(a, float).reshape(-1, 4)
    b = np.asarray(b, float).reshape(-1, 4)
    w = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    h = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    inter = w * h
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.where(union > 0, union, 1.0), 0.0)


def match(boxes: np.ndarray, scores: np.ndarray, gt: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """True positives of one image: detections in order of falling score take the free ground-truth box with the
    largest IoU; a detection is true if that IoU >= threshold. Each ground-truth box counts once."""
    boxes = np.asarray(boxes, float).reshape(-1, 4)
    tp = np.zeros(len(boxes), bool)
    if len(boxes) == 0 or len(gt) == 0:
        return tp
    overlap = iou(boxes, gt)
    free = np.ones(len(gt), bool)
    for d in np.argsort(-np.asarray(scores, float), kind="stable"):
        cand = np.where(free, overlap[d], -1.0)
        g = int(np.argmax(cand))
        if cand[g] >= threshold:
            tp[d], free[g] = True, False
    return tp


def pr_curve(scores: np.ndarray, is_tp: np.ndarray, n_gt: int) -> tuple[np.ndarray, np.ndarray]:
    """Recall and precision at each distinct score threshold, from the highest score down.

    Detections with equal scores pass the threshold together. recall = TP / n_gt counts the missed objects too.
    """
    s = np.asarray(scores, float)
    t = np.asarray(is_tp, bool)
    order = np.argsort(-s, kind="stable")
    s, t = s[order], t[order]
    tp, fp = np.cumsum(t), np.cumsum(~t)
    last = np.r_[np.nonzero(np.diff(s))[0], len(s) - 1] if len(s) else np.array([], int)
    return tp[last] / n_gt, tp[last] / (tp[last] + fp[last])


def average_precision(scores: np.ndarray, is_tp: np.ndarray, n_gt: int) -> float:
    """AP as a step sum: the sum over the thresholds of (recall gain) times (precision at that threshold)."""
    recall, precision = pr_curve(scores, is_tp, n_gt)
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


# ---------------------------------------------------------------- Ex 4 (extension): other forms of AP, mAP over IoU
def ap_forms(recall: np.ndarray, precision: np.ndarray, method: str = "coco") -> float:
    """AP of a precision-recall curve with the precision envelope p*(r) = max precision at recall >= r.

    "envelope"   all-point form: sum over the curve points of (recall gain) times p*
    "coco"       the mean of p* at the 101 recalls 0, 0.01, ..., 1 (p* = 0 beyond the last recall)
    "trapezoid"  add the points (0, 1), (last recall, 0) and (1, 0); take the envelope; integrate its linear
                 interpolation at the 101 recalls with the trapezoid rule
    """
    r = np.asarray(recall, float)
    p = np.asarray(precision, float)
    grid = np.linspace(0.0, 1.0, 101)
    if method == "envelope":
        env = np.maximum.accumulate(p[::-1])[::-1]
        return float(np.sum(np.diff(np.r_[0.0, r]) * env))
    if method == "coco":
        env = np.maximum.accumulate(p[::-1])[::-1]
        idx = np.searchsorted(r, grid, side="left")
        return float(np.mean(np.where(idx < len(r), env[np.minimum(idx, len(r) - 1)], 0.0)))
    if method == "trapezoid":
        mr = np.concatenate([[0.0], r, [r[-1] if len(r) else 1.0], [1.0]])
        mp = np.concatenate([[1.0], p, [0.0], [0.0]])
        mp = np.maximum.accumulate(mp[::-1])[::-1]
        y = np.interp(grid, mr, mp)
        return float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(grid)))
    raise ValueError(f"unknown method {method!r}")


def map_over_iou(images: list[dict], thresholds=None) -> dict:
    """AP (step sum) of a data set at each IoU threshold, and their mean.

    images  [{"boxes" (N, 4), "scores" (N,), "gt" (M, 4)}]
    Returns {"ap": {threshold: AP}, "mean": the mean over the thresholds}. Default thresholds 0.50, 0.55, ..., 0.95.
    """
    thresholds = np.round(np.arange(0.50, 0.951, 0.05), 2) if thresholds is None else thresholds
    n_gt = sum(len(im["gt"]) for im in images)
    out = {}
    for th in thresholds:
        scores, tps = [], []
        for im in images:
            scores.append(np.asarray(im["scores"], float))
            tps.append(match(im["boxes"], im["scores"], im["gt"], float(th)))
        out[float(th)] = average_precision(np.concatenate(scores), np.concatenate(tps), n_gt)
    return {"ap": out, "mean": float(np.mean(list(out.values())))}
