"""Compare the belief with the truth. The live logger and the query script use the same two functions.

Plain words. A believed object is right if a true object is near it. Each true object can match one believed object.
A believed object with no true object is a ghost. A true object with no confirmed track is a missing object.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

MATCH_RADIUS = 0.08  # a track matches a true object within this distance [m]. The objects are 0.14 m apart or more.


def match_to_truth(track_positions: np.ndarray, confirmed: np.ndarray, truth_positions: np.ndarray,
                   radius: float = MATCH_RADIUS) -> np.ndarray:
    """For each track: the index of its true object, or -1. One-to-one, smallest total distance.

    A confirmed track wins against a track that is not confirmed.
    """
    track_positions = np.asarray(track_positions, dtype=float).reshape(-1, 3)
    truth_positions = np.asarray(truth_positions, dtype=float).reshape(-1, 3)
    match = np.full(len(track_positions), -1, dtype=int)
    if len(track_positions) == 0 or len(truth_positions) == 0:
        return match
    distance = np.linalg.norm(track_positions[:, None, :] - truth_positions[None, :, :], axis=-1)
    forbidden = 1e6
    cost = np.where(distance <= radius, distance + np.where(confirmed, 0.0, radius)[:, None], forbidden)
    rows, cols = linear_sum_assignment(cost)
    for r, c in zip(rows, cols):
        if cost[r, c] < forbidden:
            match[r] = c
    return match


def score_frame(track_positions, confirmed, track_classes, truth_positions, truth_classes,
                radius: float = MATCH_RADIUS) -> dict:
    """The numbers of one frame. Only confirmed tracks count as "objects in the map"."""
    track_positions = np.asarray(track_positions, dtype=float).reshape(-1, 3)
    truth_positions = np.asarray(truth_positions, dtype=float).reshape(-1, 3)
    confirmed = np.asarray(confirmed, dtype=bool).reshape(-1)
    match = match_to_truth(track_positions, confirmed, truth_positions, radius)
    good = confirmed & (match >= 0)
    errors = np.linalg.norm(track_positions[good] - truth_positions[match[good]], axis=-1)
    class_right = np.asarray(track_classes, dtype=int).reshape(-1)[good] == np.asarray(truth_classes, dtype=int)[match[good]]
    return {
        "match": match,  # for each track: index of the true object, or -1 (a ghost)
        "true_positives": int(good.sum()),  # confirmed tracks with a true object
        "false_positives": int((confirmed & (match < 0)).sum()),  # confirmed tracks with no true object
        "false_negatives": int(len(truth_positions) - good.sum()),  # true objects with no confirmed track
        "errors": errors,  # position error of each true positive [m]
        "class_right": int(class_right.sum()),
    }


def precision_recall(true_positives: int, false_positives: int, false_negatives: int) -> tuple[float, float]:
    precision = true_positives / (true_positives + false_positives) if true_positives + false_positives else 1.0
    recall = true_positives / (true_positives + false_negatives) if true_positives + false_negatives else 1.0
    return precision, recall
