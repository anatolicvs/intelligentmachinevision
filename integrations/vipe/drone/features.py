"""Feature tracks on the drone videos, checked against the true motion. Needs OpenCV (the ViPE environment has it).

Own code. For each pair of neighbour frames (k, k + 1):
  1. Shi-Tomasi corners in frame k (cv2.goodFeaturesToTrack: at most 1000, quality 0.01, 8 px apart).
  2. Pyramidal Lucas-Kanade to frame k + 1, then back to frame k. A track is good when both directions succeed
     and the back track ends within 1 px of the start (forward-backward check).
  3. The true position in frame k + 1 comes from the true depth and the two true poses. A corner on the sky, or
     one that another surface hides in frame k + 1, has no true position.
  4. Endpoint error (EPE) = distance from the tracked to the true position, for good tracks with a true position.
The video is the same H.264 file that ViPE reads.
"""

from __future__ import annotations

import numpy as np

from integrations.vipe.drone import conventions as CV

LK = {"winSize": (21, 21), "maxLevel": 3}
FB_MAX_PX = 1.0


def read_gray(path: str) -> list[np.ndarray]:
    import cv2

    cap = cv2.VideoCapture(path)
    frames = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
    cap.release()
    return frames


def true_next(pts: np.ndarray, depth_k: np.ndarray, depth_k1: np.ndarray, K, c2w_k, c2w_k1, zfar: float):
    """True positions in frame k + 1 of pixels pts (n, 2) of frame k, and a mask of pixels that have one."""
    H, W = depth_k.shape
    iu = np.clip(np.round(pts[:, 0]).astype(int), 0, W - 1)
    iv = np.clip(np.round(pts[:, 1]).astype(int), 0, H - 1)
    z = depth_k[iv, iu].astype(np.float64)
    surface = z < 0.999 * zfar
    X = CV.unproject_opencv(z, K, c2w_k, pts)
    uv, z1 = CV.project_opencv(X, c2w_k1, K)
    inside = surface & (z1 > 0.05) & (uv[:, 0] >= 0) & (uv[:, 0] <= W - 1) & (uv[:, 1] >= 0) & (uv[:, 1] <= H - 1)
    ju = np.clip(np.round(uv[:, 0]).astype(int), 0, W - 1)
    jv = np.clip(np.round(uv[:, 1]).astype(int), 0, H - 1)
    seen = depth_k1[jv, ju].astype(np.float64)
    visible = np.abs(seen - z1) < 0.05 * np.maximum(z1, 1e-6)
    return uv, inside & visible, surface


def track_stats(video: str, c2w: np.ndarray, K: np.ndarray, depth: np.ndarray, zfar: float) -> dict:
    import cv2

    cv2.setNumThreads(1)
    frames = read_gray(video)
    n = min(len(frames), len(c2w))
    corners, good, sky, epe = [], [], [], []
    for k in range(n - 1):
        p0 = cv2.goodFeaturesToTrack(frames[k], maxCorners=1000, qualityLevel=0.01, minDistance=8, blockSize=7)
        if p0 is None:
            corners.append(0)
            good.append(0)
            continue
        p1, st1, _ = cv2.calcOpticalFlowPyrLK(frames[k], frames[k + 1], p0, None, **LK)
        p0b, st2, _ = cv2.calcOpticalFlowPyrLK(frames[k + 1], frames[k], p1, None, **LK)
        p0, p1, p0b = p0.reshape(-1, 2), p1.reshape(-1, 2), p0b.reshape(-1, 2)
        ok = (st1.ravel() == 1) & (st2.ravel() == 1) & (np.linalg.norm(p0b - p0, axis=1) < FB_MAX_PX)
        uv_true, has_true, surface = true_next(p0.astype(np.float64), depth[k], depth[k + 1], K, c2w[k], c2w[k + 1], zfar)
        corners.append(len(p0))
        good.append(int(ok.sum()))
        sky.append(float(np.mean(~surface)))
        m = ok & has_true
        epe.extend(np.linalg.norm(p1[m] - uv_true[m], axis=1).tolist())
    epe_a = np.asarray(epe)
    return {
        "corners_per_frame": float(np.mean(corners)) if corners else 0.0,
        "good_tracks_per_frame": float(np.mean(good)) if good else 0.0,
        "good_fraction": float(np.sum(good) / max(1, np.sum(corners))),
        "corners_on_sky_fraction": float(np.mean(sky)) if sky else float("nan"),
        "epe_median_px": float(np.median(epe_a)) if len(epe_a) else float("nan"),
        "epe_p90_px": float(np.percentile(epe_a, 90)) if len(epe_a) else float("nan"),
        "epe_over_3px_fraction": float(np.mean(epe_a > 3.0)) if len(epe_a) else float("nan"),
        "epe_count": len(epe_a),
    }
