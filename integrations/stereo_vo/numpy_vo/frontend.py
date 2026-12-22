# SPDX-License-Identifier: Apache-2.0
"""Front end of the NumPy stereo VO (own code): corners, pyramidal Lucas-Kanade, stereo matching.

It mirrors the stages of twin_vo (third_party/Stereo_VO, commit 374efde) with NumPy and SciPy only:

  stage                 twin_vo                                   this file
  corners               FAST, threshold 20, strongest first,      Shi-Tomasi minimum eigenvalue, strongest first,
                        10 px apart, 8 px border                  10 px apart, 8 px border
                        (src/frontend/feature_tracker.cpp:11-17, 63-85)
  temporal tracking     cv::calcOpticalFlowPyrLK, 21 x 21,        pyramidal Lucas-Kanade after Bouguet (2001), 21 x 21,
                        3 levels, 30 iterations or 0.01 px,       3 levels, 30 iterations or 0.01 px,
                        round trip <= 1 px (feature_tracker.cpp:35-61)   the same round-trip check
  stereo matching       KLT left -> right from the same pixel,    the same, with the same checks
                        row <= 1.5 px, disparity 1-250 px, round trip <= 1 px, z <= max depth
                        (src/frontend/stereo_matcher.cpp:10-54)

Images are 2-D uint8 or float arrays. Pixel coordinates are (x, y) = (column, row), as in OpenCV.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

from integrations.stereo_vo.numpy_vo.geometry import StereoCamera

WINDOW = 21              # KLT window, px (twin_vo: cv::Size kKltWindow(21, 21))
LEVELS = 3               # pyramid levels above the image (twin_vo: kKltLevels = 3; OpenCV maxLevel counts from 0)
MAX_ITER, EPS = 30, 0.01  # twin_vo: TermCriteria(COUNT + EPS, 30, 0.01)
ROUND_TRIP_PX = 1.0
BORDER_PX = 8
MIN_SPACING_PX = 10
MAX_ROW_DIFF_PX = 1.5
MIN_DISPARITY_PX, MAX_DISPARITY_PX = 1.0, 250.0
MIN_EIG = 1e-4           # smallest eigenvalue of the mean gradient matrix of a window (intensities in [0, 1])

_SCHARR = np.array([[-3.0, 0.0, 3.0], [-10.0, 0.0, 10.0], [-3.0, 0.0, 3.0]], dtype=np.float32) / 32.0


def as_float(image: np.ndarray) -> np.ndarray:
    image = np.asarray(image)
    return image.astype(np.float32) / 255.0 if image.dtype == np.uint8 else image.astype(np.float32)


def gradients(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Scharr derivatives d/dx (columns) and d/dy (rows), as cv::calcOpticalFlowPyrLK uses."""
    return (ndimage.correlate(image, _SCHARR, mode="nearest"), ndimage.correlate(image, _SCHARR.T, mode="nearest"))


@dataclass
class Level:
    image: np.ndarray
    gx: np.ndarray
    gy: np.ndarray


def pyramid(image: np.ndarray, levels: int = LEVELS) -> list[Level]:
    """Level 0 is the image; each next level is the Gaussian-blurred image at half size."""
    img = as_float(image)
    out = []
    for lv in range(levels + 1):
        if lv > 0:
            img = ndimage.gaussian_filter(img, 1.0, mode="nearest")[::2, ::2]
        gx, gy = gradients(img)
        out.append(Level(img, gx, gy))
    return out


def sample(image: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Bilinear interpolation at float positions; positions outside are clamped to the border."""
    h, w = image.shape
    x = np.clip(x, 0.0, w - 1.001)
    y = np.clip(y, 0.0, h - 1.001)
    x0 = np.floor(x).astype(np.int64)
    y0 = np.floor(y).astype(np.int64)
    ax, ay = (x - x0).astype(np.float32), (y - y0).astype(np.float32)
    flat = image.ravel()
    i = y0 * w + x0
    top = flat[i] * (1 - ax) + flat[i + 1] * ax
    bottom = flat[i + w] * (1 - ax) + flat[i + w + 1] * ax
    return top * (1 - ay) + bottom * ay


def _offsets(window: int) -> tuple[np.ndarray, np.ndarray]:
    half = window // 2
    oy, ox = np.mgrid[-half:half + 1, -half:half + 1]
    return ox.ravel().astype(np.float32), oy.ravel().astype(np.float32)


def lucas_kanade(prev: list[Level], curr: list[Level], points: np.ndarray, guess: np.ndarray | None = None,
                 window: int = WINDOW, max_iter: int = MAX_ITER, eps: float = EPS) -> tuple[np.ndarray, np.ndarray]:
    """Pyramidal Lucas-Kanade (Bouguet 2001): where do the (n, 2) points of `prev` lie in `curr`?

    guess: start positions in `curr` (n, 2), as cv::OPTFLOW_USE_INITIAL_FLOW; default: the same pixels.
    Each level solves G d = b. G uses the gradients of the template window of `prev` only,
    so it stays constant during the iterations of a level (Bouguet 2001, section 2.4).
    Returns the tracked positions (n, 2) and a status vector (n,) of bools.
    """
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    n = len(pts)
    if n == 0:
        return pts.copy(), np.zeros(0, bool)
    ox, oy = _offsets(window)
    half = window // 2
    top = len(prev) - 1
    flow = np.zeros((n, 2)) if guess is None else (np.asarray(guess, float).reshape(-1, 2) - pts)
    g = flow / 2.0**top             # flow guess at the top level
    ok = np.ones(n, bool)
    for lv in range(top, -1, -1):
        P, C = prev[lv], curr[lv]
        p = pts / 2.0**lv
        xs = (p[:, 0:1] + ox).astype(np.float32)
        ys = (p[:, 1:2] + oy).astype(np.float32)
        T = sample(P.image, xs, ys)
        Ix = sample(P.gx, xs, ys)
        Iy = sample(P.gy, xs, ys)
        a, b_, c = (Ix * Ix).sum(1), (Ix * Iy).sum(1), (Iy * Iy).sum(1)
        det = a * c - b_ * b_
        min_eig = ((a + c) - np.sqrt((a - c) ** 2 + 4 * b_ * b_)) / (2.0 * window * window)
        # As OpenCV's LKTrackerInvoker: a window with too little texture skips the level; it fails only at level 0.
        good = ok & (min_eig > MIN_EIG) & (det > 1e-12)
        d = np.zeros((n, 2))
        active = good.copy()
        for _ in range(max_iter):
            idx = np.flatnonzero(active)
            if len(idx) == 0:
                break
            gx, gy = g[idx, 0] + d[idx, 0], g[idx, 1] + d[idx, 1]
            J = sample(C.image, xs[idx] + gx[:, None].astype(np.float32), ys[idx] + gy[:, None].astype(np.float32))
            e = T[idx] - J
            bx, by = (e * Ix[idx]).sum(1), (e * Iy[idx]).sum(1)
            step_x = (c[idx] * bx - b_[idx] * by) / det[idx]
            step_y = (a[idx] * by - b_[idx] * bx) / det[idx]
            nx = p[idx, 0] + gx + step_x
            ny = p[idx, 1] + gy + step_y
            hh, ww = C.image.shape
            # As OpenCV: a point whose window leaves the image stops at its last position (a failure at level 0).
            out_of = (nx < -half) | (ny < -half) | (nx > ww - 1 + half) | (ny > hh - 1 + half)
            step_x, step_y = np.where(out_of, 0.0, step_x), np.where(out_of, 0.0, step_y)
            d[idx, 0] += step_x
            d[idx, 1] += step_y
            if lv == 0:
                good[idx[out_of]] = False
            done = out_of | (step_x**2 + step_y**2 < eps * eps)
            active[idx[done]] = False
        if lv == 0:
            ok = good
        g = g + d
        if lv > 0:
            g = 2.0 * g
    out = pts + g
    h, w = curr[0].image.shape
    ok &= np.isfinite(out).all(1) & (out[:, 0] >= 0) & (out[:, 1] >= 0) & (out[:, 0] <= w - 1) & (out[:, 1] <= h - 1)
    return out, ok


def shi_tomasi(image: np.ndarray, block: int = 3) -> np.ndarray:
    """Smallest eigenvalue of the gradient matrix averaged over a block x block window, at each pixel."""
    img = as_float(image)
    gx, gy = gradients(img)
    a = ndimage.uniform_filter(gx * gx, block, mode="nearest")
    b = ndimage.uniform_filter(gx * gy, block, mode="nearest")
    c = ndimage.uniform_filter(gy * gy, block, mode="nearest")
    return 0.5 * (a + c) - np.sqrt(0.25 * (a - c) ** 2 + b * b)


def _disk(radius: int) -> np.ndarray:
    yy, xx = np.mgrid[-radius:radius + 1, -radius:radius + 1]
    return xx * xx + yy * yy <= radius * radius


def detect(image: np.ndarray, existing: np.ndarray, max_new: int, quality: float = 0.01,
           min_response: float = 2e-4) -> np.ndarray:
    """New corners, strongest first, at least MIN_SPACING_PX from each other and from `existing` points,
    and BORDER_PX from the border (twin_vo FeatureTracker::topUp, feature_tracker.cpp:63-85)."""
    if max_new <= 0:
        return np.zeros((0, 2))
    resp = shi_tomasi(image)
    h, w = resp.shape
    peak = (resp == ndimage.maximum_filter(resp, size=3)) & (resp > max(quality * float(resp.max()), min_response))
    peak[:BORDER_PX, :] = peak[h - BORDER_PX:, :] = False
    peak[:, :BORDER_PX] = peak[:, w - BORDER_PX:] = False
    ys, xs = np.nonzero(peak)
    order = np.argsort(-resp[ys, xs], kind="stable")
    free = np.ones((h + 2 * MIN_SPACING_PX, w + 2 * MIN_SPACING_PX), bool)   # padded occupancy mask
    disk = _disk(MIN_SPACING_PX)
    r = MIN_SPACING_PX

    def block(x, y):
        free[y:y + 2 * r + 1, x:x + 2 * r + 1] &= ~disk

    for x, y in np.round(np.asarray(existing, float).reshape(-1, 2)).astype(int):
        if 0 <= x < w and 0 <= y < h:
            block(x, y)
    new = []
    for k in order:
        x, y = int(xs[k]), int(ys[k])
        if not free[y + r, x + r]:
            continue
        new.append((x, y))
        block(x, y)
        if len(new) >= max_new:
            break
    return np.asarray(new, dtype=float).reshape(-1, 2)


@dataclass
class Features:
    """Features of the left image, each with a track id that stays while it is tracked."""

    points: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    ids: np.ndarray = field(default_factory=lambda: np.zeros(0, int))

    def __len__(self) -> int:
        return len(self.points)

    def subset(self, keep: np.ndarray) -> "Features":
        return Features(self.points[keep], self.ids[keep])


class Tracker:
    """KLT tracking with a round-trip check, and top-up with new corners (twin_vo FeatureTracker)."""

    def __init__(self) -> None:
        self.next_id = 0

    def track(self, prev: list[Level], curr: list[Level], features: Features) -> tuple[Features, np.ndarray]:
        """Returns the surviving features and, for each, its index in `features` (the source)."""
        if len(features) == 0:
            return Features(), np.zeros(0, int)
        fwd, ok_f = lucas_kanade(prev, curr, features.points)
        back, ok_b = lucas_kanade(curr, prev, fwd)
        h, w = curr[0].image.shape
        keep = ok_f & ok_b & (np.linalg.norm(back - features.points, axis=1) <= ROUND_TRIP_PX)
        keep &= (fwd[:, 0] >= BORDER_PX) & (fwd[:, 1] >= BORDER_PX) & (fwd[:, 0] < w - BORDER_PX) & (fwd[:, 1] < h - BORDER_PX)
        src = np.flatnonzero(keep)
        return Features(fwd[src], features.ids[src]), src

    def top_up(self, image: np.ndarray, features: Features, max_features: int) -> Features:
        new = detect(image, features.points, max_features - len(features))
        ids = np.arange(self.next_id, self.next_id + len(new))
        self.next_id += len(new)
        return Features(np.vstack([features.points, new]), np.concatenate([features.ids, ids]))


def stereo_match(left: list[Level], right: list[Level], points: np.ndarray, cam: StereoCamera,
                 max_depth: float) -> tuple[np.ndarray, np.ndarray]:
    """Find each left feature in the right image (twin_vo StereoMatcher::match, stereo_matcher.cpp:22-56).

    Returns right_u (n,), NaN where no match, and points_cam (n, 3) in the left camera, z = 0 where no match.
    """
    pts = np.asarray(points, float).reshape(-1, 2)
    n = len(pts)
    right_u = np.full(n, np.nan)
    points_cam = np.zeros((n, 3))
    if n == 0:
        return right_u, points_cam
    in_right, ok = lucas_kanade(left, right, pts, guess=pts)
    back, ok_b = lucas_kanade(right, left, in_right, guess=in_right)
    disparity = pts[:, 0] - in_right[:, 0]
    good = ok & ok_b
    good &= np.abs(in_right[:, 1] - pts[:, 1]) <= MAX_ROW_DIFF_PX
    good &= (disparity >= MIN_DISPARITY_PX) & (disparity <= MAX_DISPARITY_PX)
    good &= np.linalg.norm(back - pts, axis=1) <= ROUND_TRIP_PX
    z = np.where(good, cam.fx * cam.baseline / np.where(good, disparity, 1.0), np.inf)
    good &= z <= max_depth
    right_u[good] = in_right[good, 0]
    points_cam[good] = cam.back_project(pts[good, 0], pts[good, 1], z[good])
    return right_u, points_cam
