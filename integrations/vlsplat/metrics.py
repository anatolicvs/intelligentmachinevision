"""The two evaluation protocols of VLSplat (our own code, numpy).

Render level (upstream script/exp_eval_common.py, compute_semantic_metrics lines 344-431 and
aggregate_metric_dicts lines 433-500): 13 classes with ids 0..12, void = 255.
    * Pixels with void ground truth do not count.
    * A void prediction on a valid pixel goes to an extra column: it lowers the recall of the true class but adds
      to no predicted class.
    * One confusion matrix sums all test views; IoU_c = TP / (GT_c + PRED_c - TP); the mean runs over the classes
      that occur in the ground truth.

Point level (upstream script/eval_3d_point_semantic.py, calculate_iou_3d lines 170-185, semantic_metrics
lines 406-446, assign_roi_thing_only lines 508-556): one label per Gaussian, ids 1..13, 0 = no label.
    * Ground-truth 0 is not removed: a Gaussian with ground truth 0 and a predicted class c is a false positive of c.
    * The mean runs over classes 1..13 that occur in the ground truth.
    * "ROI-thing" (the dagger rows of the paper): drop the Gaussians of a thing node that lie outside its box.
"""
from __future__ import annotations

import numpy as np

N_RENDER = 13
VOID = 255
POINT_CLASSES = ("wall", "floor", "cabinet", "ceiling", "bed", "chair", "sofa", "door", "window", "picture", "desk",
                 "curtain", "monitor")  # ids 1..13 (EVAL_CLASS_NAMES, lines 28-42)
THING_POINT_IDS = frozenset({3, 5, 6, 7, 10, 11, 13})  # cabinet, bed, chair, sofa, picture, desk, monitor (line 52)


def render_confusion(gt: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """(13, 14) confusion matrix of one view: rows = ground truth, column 13 = void or unknown prediction."""
    gt = gt.reshape(-1).astype(np.int64)
    pred = pred.reshape(-1).astype(np.int64)
    valid = gt != VOID
    g, p = gt[valid], pred[valid]
    p = np.where((p >= 0) & (p < N_RENDER), p, N_RENDER)
    conf = np.zeros((N_RENDER, N_RENDER + 1), dtype=np.int64)
    np.add.at(conf, (g, p), 1)
    return conf


def render_scores(conf: np.ndarray) -> dict:
    """mIoU, mAcc and per-class IoU from a summed render confusion matrix."""
    tp = np.diag(conf[:, :N_RENDER]).astype(np.float64)
    gt_count = conf.sum(axis=1).astype(np.float64)
    pred_count = conf[:, :N_RENDER].sum(axis=0).astype(np.float64)
    union = gt_count + pred_count - tp
    iou = np.divide(tp, union, out=np.zeros_like(tp), where=union > 0)
    acc = np.divide(tp, gt_count, out=np.zeros_like(tp), where=gt_count > 0)
    present = gt_count > 0
    return {"mIoU": float(iou[present].mean()) if present.any() else 0.0,
            "mAcc": float(acc[present].mean()) if present.any() else 0.0,
            "iou": iou, "acc": acc, "present": present}


def point_scores(pred: np.ndarray, gt: np.ndarray, eval_mask: np.ndarray | None = None) -> dict:
    """Point-level mIoU and mAcc over classes 1..13 that occur in the ground truth."""
    if eval_mask is not None:
        pred, gt = pred[eval_mask], gt[eval_mask]
    iou = np.zeros(14)
    acc = np.zeros(14)
    present = np.zeros(14, dtype=bool)
    for c in range(1, 14):
        p, t = pred == c, gt == c
        union = np.sum(p | t)
        if union:
            iou[c] = np.sum(p & t) / union
        if t.any():
            acc[c] = np.sum(p & t) / t.sum()
            present[c] = True
    return {"mIoU": float(iou[present].mean()) if present.any() else float("nan"),
            "mAcc": float(acc[present].mean()) if present.any() else float("nan"),
            "iou": iou, "acc": acc, "present": present}


def roi_thing_mask(xyz: np.ndarray, groups: np.ndarray, nodes: list[dict]) -> np.ndarray:
    """Keep mask of the ROI-thing protocol.

    nodes: dicts with 'groups' (list of group ids), 'class_id' (1..13 or 0) and for things 'box' ((2, 3) array).
    A Gaussian of a thing node outside that node's box is dropped. All other Gaussians stay, also unmapped ones.
    """
    thing_group = np.zeros(len(xyz), bool)
    thing_keep = np.zeros(len(xyz), bool)
    for node in nodes:
        if node["class_id"] <= 0:
            continue
        member = np.isin(groups, node["groups"])
        if node["class_id"] in THING_POINT_IDS:
            thing_group |= member
            box = node.get("box")
            if box is not None:
                inside = np.all((xyz >= box[0]) & (xyz <= box[1]), axis=1)
                thing_keep |= member & inside
    return ~(thing_group & ~thing_keep)


def predict_points(groups: np.ndarray, nodes: list[dict]) -> np.ndarray:
    """Class id of each Gaussian from its group; groups without a node get 0."""
    pred = np.zeros(len(groups), dtype=np.int64)
    for node in nodes:
        pred[np.isin(groups, node["groups"])] = node["class_id"]
    return pred
