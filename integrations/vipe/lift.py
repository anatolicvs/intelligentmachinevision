"""From a pixel track, depth and camera poses to a 3D trajectory in the world. Own code.

This is the step that makes a video useful for imitation learning: a hand or a gripper seen by a moving camera
becomes a path in one fixed frame. ViPE gives the three inputs: the intrinsics, the camera-to-world poses
(third_party/vipe/vipe/utils/io.py:146-164) and the metric depth (io.py:253-277).
"""

from __future__ import annotations

import numpy as np

from integrations.vipe import camera


def lift_camera(uv: np.ndarray, depth: np.ndarray, f: float, cx: float, cy: float) -> np.ndarray:
    """Points in the frame of the camera of each sample: P = z K^-1 (u, v, 1)."""
    return camera.unproject(uv, 1.0 / np.asarray(depth, dtype=float), f, cx, cy)


def lift_world(uv: np.ndarray, depth: np.ndarray, R: np.ndarray, t: np.ndarray, f: float, cx: float, cy: float) -> np.ndarray:
    """Points in the world: X_w = R^T (z K^-1 (u, v, 1) - t) for world-to-camera poses (R, t) of each sample."""
    P = lift_camera(uv, depth, f, cx, cy)
    return np.einsum("nba,nb->na", R, P - t)


def observe(points_w: np.ndarray, R: np.ndarray, t: np.ndarray, f: float, cx: float, cy: float):
    """Pixel and depth of one world point for each frame: the measurements of a tracker and a depth network."""
    P = np.einsum("nab,nb->na", R, points_w) + t
    return camera.project(P, f, cx, cy), P[:, 2]


def hand_path(frames: int) -> np.ndarray:
    """A reach toward the near crate of the scene, in the frame of camera 0. Meters."""
    s = np.linspace(0.0, 1.0, frames)
    start = np.array([-0.35, 0.45, 1.9])
    end = np.array([0.35, 0.25, 2.5])
    lift = np.stack([np.zeros(frames), -0.15 * np.sin(np.pi * s), np.zeros(frames)], 1)
    return start + s[:, None] * (end - start) + lift
