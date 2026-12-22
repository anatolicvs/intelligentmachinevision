# SPDX-License-Identifier: Apache-2.0
"""The NumPy stereo VO (own code): the frame loop of twin_vo StereoOdometry::process in NumPy and SciPy.

Order of one frame k (twin_vo src/stereo_odometry.cpp:21-102, commit 374efde):
  1. track the features of left k-1 into left k (KLT, round trip)
  2. motion from the tracks that had stereo depth in frame k-1 (RANSAC, then refinement); drop the outliers;
     too few inliers: keep the last motion (constant velocity)
  3. top up with new corners below features_min; stereo-match every feature of frame k
  4. refine the pose with the sliding window (unless bundle_adjustment is off)
One difference in step 2: the RANSAC hypotheses use 3 matches with depth in both frames (see pnp.py), so this
pipeline stereo-matches the tracked features of frame k before the motion step, and the new corners after it.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from integrations.stereo_vo.numpy_vo import frontend as fe
from integrations.stereo_vo.numpy_vo.geometry import StereoCamera
from integrations.stereo_vo.numpy_vo.pnp import estimate_motion
from integrations.stereo_vo.numpy_vo.window_ba import SlidingWindowBA


@dataclass
class Config:
    """The keys and defaults of twin_vo StereoConfig (include/twin_vo/stereo_config.hpp:11-28)."""

    fx: float
    fy: float
    cx: float
    cy: float
    baseline: float
    max_depth: float = 80.0
    features_min: int = 300
    features_max: int = 700
    smoother_lag_frames: int = 10
    pnp_min_inliers: int = 30
    max_stereo_factors: int = 150
    landmark_gate_px: float = 5.0
    bundle_adjustment: bool = True
    pnp_only_ransac_px: float = 0.5   # config/kitti.yaml:38; the struct default is 2
    ba_ransac_px: float = 2.0         # src/motion/pnp_motion.cpp:9

    @property
    def camera(self) -> StereoCamera:
        return StereoCamera(self.fx, self.fy, self.cx, self.cy, self.baseline)


@dataclass
class FrameResult:
    pose: np.ndarray          # camera-to-world; world = first camera frame
    features: int
    with_depth: int
    pnp_inliers: int
    pnp_failed: bool
    stereo_factors: int
    seconds: float


class StereoVO:
    def __init__(self, config: Config, seed: int = 0):
        self.cfg = config
        self.cam = config.camera
        self.tracker = fe.Tracker()
        self.rng = np.random.default_rng(seed)
        self.ba = SlidingWindowBA(self.cam, lag=config.smoother_lag_frames, max_factors=config.max_stereo_factors,
                                  gate_px=config.landmark_gate_px) if config.bundle_adjustment else None
        self.k = 0
        self.pose = np.eye(4)
        self.motion = np.eye(4)
        self.prev_pyr: list[fe.Level] | None = None
        self.prev = fe.Features()
        self.prev_points_cam = np.zeros((0, 3))

    def process(self, left: np.ndarray, right: np.ndarray) -> FrameResult:
        t0 = time.perf_counter()
        cfg, cam = self.cfg, self.cam
        lp, rp = fe.pyramid(left), fe.pyramid(right)
        inliers, failed, motion = 0, False, None
        if self.k == 0:
            feats = fe.Features()
            right_u, points_cam = np.zeros(0), np.zeros((0, 3))
        else:
            # 1. track
            feats, src = self.tracker.track(self.prev_pyr, lp, self.prev)
            right_u, points_cam = fe.stereo_match(lp, rp, feats.points, cam, cfg.max_depth)
            # 2. motion from the tracks with depth in the previous frame
            had = self.prev_points_cam[src, 2] > 0
            use = np.flatnonzero(had)
            threshold = cfg.ba_ransac_px if cfg.bundle_adjustment else cfg.pnp_only_ransac_px
            est = estimate_motion(cam, self.prev_points_cam[src[use]], feats.points[use], points_cam[use],
                                  threshold_px=threshold, min_inliers=cfg.pnp_min_inliers, rng=self.rng)
            if est is not None:
                motion = est.T_prev_curr
                inliers = len(est.inliers)
                keep = np.ones(len(feats), bool)
                outlier = np.ones(len(use), bool)
                outlier[est.inliers] = False
                keep[use[outlier]] = False
                feats, right_u, points_cam = feats.subset(keep), right_u[keep], points_cam[keep]
            else:
                motion, failed = self.motion, True
        predicted = self.pose @ motion if motion is not None else self.pose
        # 3. new corners, then stereo for them
        if len(feats) < cfg.features_min:
            n_old = len(feats)
            feats = self.tracker.top_up(left, feats, cfg.features_max)
            ru, pc = fe.stereo_match(lp, rp, feats.points[n_old:], cam, cfg.max_depth)
            right_u, points_cam = np.concatenate([right_u, ru]), np.vstack([points_cam, pc])
        # 4. sliding window
        factors = 0
        estimate = predicted
        if self.ba is not None:
            if self.k == 0:
                self.ba.reset(0, self.pose)
            out = self.ba.add_frame(self.k, predicted, motion, feats.ids, feats.points, right_u, points_cam)
            estimate, factors = out["pose"], out["stereo_factors"]
        if self.k > 0:
            self.motion = np.linalg.inv(self.pose) @ estimate
        self.pose = estimate
        self.prev_pyr, self.prev, self.prev_points_cam = lp, feats, points_cam
        self.k += 1
        return FrameResult(self.pose.copy(), len(feats), int(np.isfinite(right_u).sum()), inliers, failed, factors,
                           time.perf_counter() - t0)
