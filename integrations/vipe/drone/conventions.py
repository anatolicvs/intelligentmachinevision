"""Camera conventions of MuJoCo and of OpenCV / ViPE, and the exact ground truth of a MuJoCo camera.

Own code. Facts and sources:

* MuJoCo: a camera looks along -z of its frame; +x points to the image right, +y to the image top
  (MuJoCo documentation, "camera" element; integrations/drone_mujoco/scene/course.py, project_points).
  `data.cam_xmat` holds the camera axes as the columns of a rotation matrix in the world frame.
* MuJoCo sets the focal length from the vertical field of view: f = (H / 2) / tan(fovy / 2), square pixels, the
  principal point at the image centre (course.py, project_points).
* OpenCV and ViPE: the camera looks along +z; +x points to the image right, +y to the image bottom.
  ViPE writes camera-to-world 4 x 4 matrices in these axes (vipe/utils/io.py L146-L164 at the pinned commit).
* Pixel coordinates: OpenCV puts the centre of pixel (0, 0) at (0, 0). Then the image centre is
  ((W - 1) / 2, (H - 1) / 2). ViPE writes cx = W / 2 and cy = H / 2 (vipe/pipeline/processors.py L60-L64);
  the 0.5 px difference does not change the focal length.

The two camera frames differ by a turn of 180 degrees about the x axis: x stays, y and z change sign.
"""

from __future__ import annotations

import math

import numpy as np

# Columns: the OpenCV camera axes, written in the MuJoCo camera frame. x_cv = x_mj, y_cv = -y_mj, z_cv = -z_mj.
R_MJ_FROM_CV = np.diag([1.0, -1.0, -1.0])


def focal_from_fovy(fovy_deg: float, height: int) -> float:
    """Focal length in pixels of a MuJoCo camera: f = (H / 2) / tan(fovy / 2)."""
    return (height / 2.0) / math.tan(math.radians(fovy_deg) / 2.0)


def intrinsics(fovy_deg: float, width: int, height: int) -> np.ndarray:
    """fx, fy, cx, cy of a MuJoCo camera in OpenCV pixel coordinates (centre of pixel (0, 0) at (0, 0))."""
    f = focal_from_fovy(fovy_deg, height)
    return np.array([f, f, (width - 1) / 2.0, (height - 1) / 2.0])


def c2w_opencv(cam_xpos: np.ndarray, cam_xmat: np.ndarray) -> np.ndarray:
    """Camera-to-world 4 x 4 matrix in OpenCV axes, from the MuJoCo camera position and axes."""
    T = np.eye(4)
    T[:3, :3] = np.asarray(cam_xmat, dtype=float).reshape(3, 3) @ R_MJ_FROM_CV
    T[:3, 3] = cam_xpos
    return T


def project_opencv(points_w: np.ndarray, c2w: np.ndarray, K: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pixels (n, 2) in OpenCV coordinates and depth z (n,) of world points, for a camera-to-world pose."""
    R, p = c2w[:3, :3], c2w[:3, 3]
    X = (np.asarray(points_w, dtype=float) - p) @ R  # R^T (X - p), row form
    fx, fy, cx, cy = K
    with np.errstate(divide="ignore", invalid="ignore"):
        u = fx * X[:, 0] / X[:, 2] + cx
        v = fy * X[:, 1] / X[:, 2] + cy
    return np.stack([u, v], axis=-1), X[:, 2]


def unproject_opencv(depth: np.ndarray, K: np.ndarray, c2w: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """World points (n, 3) of pixels uv (n, 2) with depth z along the camera axis (planar depth)."""
    fx, fy, cx, cy = K
    z = np.asarray(depth, dtype=float)
    X = np.stack([(uv[:, 0] - cx) / fx * z, (uv[:, 1] - cy) / fy * z, z], axis=-1)
    return X @ c2w[:3, :3].T + c2w[:3, 3]


def sky_mask(depth: np.ndarray, zfar: float) -> np.ndarray:
    """True where the MuJoCo depth render hit the far plane (the sky box): no surface, no ground truth."""
    return depth >= 0.999 * zfar
