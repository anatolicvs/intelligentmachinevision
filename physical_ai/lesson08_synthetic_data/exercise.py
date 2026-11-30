"""Lesson 08, synthetic data: your scaffold.

Fill in each function. Each one raises NotImplementedError until you do.
Check your work (from the repository root):
  pixi run --frozen -e pora python physical_ai/check.py run --lesson 08
Read README.md of this folder first. The functions match solution.py one to one.
Use NumPy and the standard library. The tests use SciPy, scikit-learn and Ultralytics as the independent oracles:
do not call them here (lesson.toml, [forbid]).
"""

from __future__ import annotations

import math  # noqa: F401

import numpy as np  # noqa: F401


# ---------------------------------------------------------------- Ex 1: check the randomizer before you render
def audit(dist: dict) -> dict:
    """Ex 1: closed-form facts of one randomizer distribution. Return {"mean", "std", "negative_share", "constant"}.

    dist is {"kind": "normal", "mean", "std"}, {"kind": "uniform", "low", "high"} or {"kind": "choice", "values"}.
      negative_share  the probability that a draw is below 0. Normal: Phi(-mean / std), with
                      Phi(x) = erfc(-x / sqrt(2)) / 2. Uniform: the share of [low, high] below 0.
      mean, std       of the distribution; for a choice, of its values (True counts 1, False 0)
      constant        True if the standard deviation is 0: every draw gives the same value
    """
    raise NotImplementedError("lesson 08, Ex 1: audit")


def exposure_factor(low_stops: float, high_stops: float) -> dict:
    """Ex 1: the brightness factor 2^U for an exposure U drawn uniformly in [low_stops, high_stops].

    Return {"darker_share", "median", "mean", "min", "max"}:
      darker_share  P(2^U < 1)          median  2^((low + high) / 2)
      mean          E[2^U] = (2^high - 2^low) / ((high - low) ln 2)
    """
    raise NotImplementedError("lesson 08, Ex 1: exposure_factor")


def reset_draws(rng: np.random.Generator, n_resets: int, n_envs: int, low: float, high: float,
                per_env: bool = True) -> np.ndarray:
    """Ex 1: uniform draws in [low, high] at each reset of n_envs environments. Return (n_resets, n_envs).

    per_env=True   each environment gets its own draw: one call rng.uniform(low, high, size=(n_resets, n_envs))
    per_env=False  one draw per reset, shared by all environments: rng.uniform(low, high, size=(n_resets, 1)),
                   repeated along the environments
    """
    raise NotImplementedError("lesson 08, Ex 1: reset_draws")


# ---------------------------------------------------------------- Ex 2: labels come from the ID image
def label_image(ids: np.ndarray, table: np.ndarray) -> np.ndarray:
    """Ex 2: the class id of each pixel: table[shape index]. A pixel with the shape index -1 gets 0 (background)."""
    raise NotImplementedError("lesson 08, Ex 2: label_image")


def boxes_from_ids(ids: np.ndarray) -> dict[int, tuple[int, int, int, int]]:
    """Ex 2: the tight box of each shape index of the image: {index: (left, top, right, bottom)}.

    Pixel edges: pixel (row i, column j) covers [j, j + 1) x [i, i + 1). So left = first column, top = first row,
    right = last column + 1, bottom = last row + 1. Leave out the index -1.
    """
    raise NotImplementedError("lesson 08, Ex 2: boxes_from_ids")


def visibility(ids: np.ndarray, solo: dict[int, int], wide: dict[int, int]) -> dict[int, dict]:
    """Ex 2: {index: {"occlusion", "truncation"}} for each index of solo.

    solo[k]   pixels of object k when it is alone in front of the same camera
    wide[k]   pixels of object k alone on a wider canvas (same focal length, more pixels on each side)
    occlusion = 1 - (pixels of k in ids) / solo[k];  truncation = 1 - solo[k] / wide[k]
    """
    raise NotImplementedError("lesson 08, Ex 2: visibility")


def occlusion_level(occlusion: float) -> int:
    """Ex 2: the integer occlusion field of KITTI: 0 if occlusion <= 0.1, 1 if <= 0.5, else 2."""
    raise NotImplementedError("lesson 08, Ex 2: occlusion_level")


def to_kitti(rows: list[dict]) -> str:
    """Ex 2: one KITTI label line per row {"type", "truncation", "occlusion", "box"}, each line ending in a newline.

    The 15 fields: type, truncated (2 decimals), occluded (occlusion_level), alpha, left, top, right, bottom,
    then height, width, length, x, y, z, rotation_y. A 2D label writes 0.00 for alpha and the last 7 fields.
    """
    raise NotImplementedError("lesson 08, Ex 2: to_kitti")


def from_kitti(text: str) -> list[dict]:
    """Ex 2: read KITTI label lines. Return [{"type", "truncated" (float), "occluded" (int), "box" (4 floats)}]."""
    raise NotImplementedError("lesson 08, Ex 2: from_kitti")


# ---------------------------------------------------------------- Ex 3: AP is an area, not an accuracy
def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Ex 3: intersection over union of each box of a (N, 4) with each box of b (M, 4). Return (N, M).

    Boxes are (left, top, right, bottom). Boxes that do not overlap give 0.
    """
    raise NotImplementedError("lesson 08, Ex 3: iou")


def match(boxes: np.ndarray, scores: np.ndarray, gt: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """Ex 3: which detections of one image are true positives (bool array, one per detection).

    In the order of falling score, each detection takes the free ground-truth box with the largest IoU. It is a
    true positive if that IoU >= threshold; the box is then no longer free. Equal scores keep their input order.
    """
    raise NotImplementedError("lesson 08, Ex 3: match")


def pr_curve(scores: np.ndarray, is_tp: np.ndarray, n_gt: int) -> tuple[np.ndarray, np.ndarray]:
    """Ex 3: (recall, precision) at each distinct score threshold, from the highest score down.

    All detections with the same score pass a threshold together. recall = TP / n_gt, where n_gt counts every
    ground-truth object, also the ones that no detection found. precision = TP / (TP + FP).
    """
    raise NotImplementedError("lesson 08, Ex 3: pr_curve")


def average_precision(scores: np.ndarray, is_tp: np.ndarray, n_gt: int) -> float:
    """Ex 3: AP as a step sum over pr_curve: sum of (recall - previous recall) * precision; the first previous
    recall is 0."""
    raise NotImplementedError("lesson 08, Ex 3: average_precision")


# ---------------------------------------------------------------- Ex 4 (extension): other forms of AP, mAP over IoU
def ap_forms(recall: np.ndarray, precision: np.ndarray, method: str = "coco") -> float:
    """Ex 4: AP of a precision-recall curve, with the envelope p*(r) = the largest precision at a recall >= r.

    "envelope"   sum over the curve points of (recall - previous recall) * p*(recall)
    "coco"       the mean of p* at the 101 recalls 0.00, 0.01, ..., 1.00; p* is 0 beyond the last recall
    "trapezoid"  add the points (0, 1) at the start, then (last recall, 0) and (1, 0) at the end; take the
                 envelope; interpolate it linearly at the 101 recalls; integrate with the trapezoid rule
    """
    raise NotImplementedError("lesson 08, Ex 4: ap_forms")


def map_over_iou(images: list[dict], thresholds=None) -> dict:
    """Ex 4: the AP of a data set at each IoU threshold and their mean. Return {"ap": {threshold: AP}, "mean"}.

    images = [{"boxes" (N, 4), "scores" (N,), "gt" (M, 4)}]. Default thresholds: 0.50, 0.55, ..., 0.95.
    Match each image on its own, then pool the detections of all images for average_precision.
    """
    raise NotImplementedError("lesson 08, Ex 4: map_over_iou")
