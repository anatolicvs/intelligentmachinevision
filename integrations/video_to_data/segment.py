"""Stage 1: find the part of the recording where the hand works on the object.

Upstream cuts long recordings into "atomic clips" with one rule (CHORD report, appendix D; code:
robotic_grounding/scripts/segment_to_atomic.py:102-130): the hand is active in a frame when one fingertip is
nearer than 2 cm to the object. Short breaks are bridged.

A second upstream tool, the video ingestion agent, finds clips with a vision language model before any
3D data exist. This file does not copy that tool. It needs no model: it uses distances.
"""

from __future__ import annotations

import numpy as np

from .geometry import nearest_on_box

THRESHOLD = 0.02  # m, upstream default (segment_to_atomic.py:489)
GAP_FRAMES = 15  # upstream default (segment_to_atomic.py:495), for recordings at 30 Hz
MIN_FRAMES = 30  # upstream default (segment_to_atomic.py:501)


def tip_distances(tips_object, half) -> np.ndarray:
    """Distance of each fingertip to the surface of the box. tips_object: (T, N, 3) in the frame of the box."""
    tips_object = np.asarray(tips_object, dtype=float)
    out = np.full(tips_object.shape[:2], np.inf)
    for t, frame in enumerate(tips_object):
        for i, tip in enumerate(frame):
            if np.all(np.isfinite(tip)):
                out[t, i] = nearest_on_box(tip, half)[2]
    return out


def detect_contact(tips: np.ndarray, threshold: float = THRESHOLD) -> np.ndarray:
    """True for each frame in which the nearest fingertip is nearer than the threshold."""
    return np.asarray(tips).min(axis=1) < threshold


def fill_gaps(mask: np.ndarray, gap_frames: int = GAP_FRAMES) -> np.ndarray:
    """Close each run of False that is shorter than gap_frames and has True on both sides."""
    mask = np.asarray(mask, dtype=bool)
    result = mask.copy()
    if gap_frames <= 0:
        return result
    edges = np.flatnonzero(np.diff(np.concatenate(([True], mask, [True])).astype(int)))
    for start, end in zip(edges[::2], edges[1::2]):  # [start, end) is one run of False
        if 0 < start and end < len(mask) and end - start < gap_frames:
            result[start:end] = True
    return result


def clips(mask: np.ndarray, min_frames: int = 1) -> list[tuple[int, int]]:
    """The runs of True as (first frame, last frame + 1). Runs shorter than min_frames are dropped."""
    padded = np.concatenate(([False], np.asarray(mask, dtype=bool), [False])).astype(int)
    edges = np.flatnonzero(np.diff(padded))
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2]) if b - a >= min_frames]


def interval_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    """Frames in both masks divided by frames in one of them."""
    mask_a, mask_b = np.asarray(mask_a, dtype=bool), np.asarray(mask_b, dtype=bool)
    union = np.sum(mask_a | mask_b)
    return float(np.sum(mask_a & mask_b) / union) if union else 1.0


def reference_contacts(tips_object, half, threshold: float):
    """Contact points and normals on the box, guessed from fingertip keypoints.

    Upstream does this with the meshes of hand and object (contact_utils.py:11-85): a point of the object is
    a contact when a hand vertex is nearer than the threshold. Here a fingertip keypoint stands for the hand.
    Returns (points, normals) with shape (T, N, 3). A zero normal means: no contact.
    """
    tips_object = np.asarray(tips_object, dtype=float)
    points, normals = np.zeros_like(tips_object), np.zeros_like(tips_object)
    for t, frame in enumerate(tips_object):
        for i, tip in enumerate(frame):
            if not np.all(np.isfinite(tip)):
                continue
            surface, normal, distance = nearest_on_box(tip, half)
            if distance < threshold:
                points[t, i], normals[t, i] = surface, normal
    return points, normals
