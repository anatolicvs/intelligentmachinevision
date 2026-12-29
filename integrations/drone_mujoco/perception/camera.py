"""Pinhole camera of a MuJoCo render, written in the conventions of OpenCV.

Facts (MuJoCo XML reference, element body/camera, https://mujoco.readthedocs.io/en/3.1.1/XMLreference.html):
  - "fovy": the vertical field of view in degrees. Pixels are square, so fx = fy.
  - A MuJoCo camera looks along -z of its frame; +x points right in the image, +y points up.
OpenCV (calib3d docs, "Camera Calibration and 3D Reconstruction") looks along +z with +y down.
So one fixed rotation joins the two frames: diag(1, -1, -1), a turn of 180 degrees about x.

Pixel centres: OpenCV puts the centre of pixel (row i, column j) at (u, v) = (j, i). The image then spans
[-0.5, W - 0.5], and the principal point of a centred camera is ((W - 1) / 2, (H - 1) / 2).
`camera.py` uses this convention everywhere. `tests/test_camera.py` measures the half-pixel error of the
other convention, cx = W / 2, against a segmentation render.
"""

from __future__ import annotations

import math

import cv2
import mujoco
import numpy as np

R_CV_FROM_MJ = np.diag([1.0, -1.0, -1.0])  # MuJoCo camera axes -> OpenCV camera axes (180 deg about x)


def focal_from_fovy(fovy_deg: float, height: int) -> float:
    """Focal length in pixels: half the image height over tan(fovy / 2)."""
    return (height / 2.0) / math.tan(math.radians(fovy_deg) / 2.0)


def intrinsics(fovy_deg: float, width: int, height: int) -> np.ndarray:
    """K of a MuJoCo camera with vertical field of view fovy_deg, rendered at width x height pixels."""
    f = focal_from_fovy(fovy_deg, height)
    return np.array([[f, 0.0, (width - 1) / 2.0], [0.0, f, (height - 1) / 2.0], [0.0, 0.0, 1.0]])


def camera_intrinsics(model: mujoco.MjModel, camera: str | int, width: int, height: int) -> np.ndarray:
    """K of a named camera of a model."""
    cam = model.camera(camera)
    return intrinsics(float(model.cam_fovy[cam.id]), width, height)


def extrinsics_from_mj(cam_xpos: np.ndarray, cam_xmat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """World-to-camera pose (R, t) in OpenCV axes: X_cv = R X_world + t.

    cam_xmat holds the MuJoCo camera axes as columns, in world coordinates (row-major 3 x 3).
    """
    R_wc = np.asarray(cam_xmat, dtype=float).reshape(3, 3)
    R = R_CV_FROM_MJ @ R_wc.T
    t = -R @ np.asarray(cam_xpos, dtype=float)
    return R, t


def camera_extrinsics(model: mujoco.MjModel, data: mujoco.MjData, camera: str | int) -> tuple[np.ndarray, np.ndarray]:
    """(R, t) of a named camera after mj_forward (or mj_kinematics + mj_camlight)."""
    cid = model.camera(camera).id
    return extrinsics_from_mj(data.cam_xpos[cid], data.cam_xmat[cid])


def pose_from_extrinsics(R: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Inverse of extrinsics_from_mj: MuJoCo camera position and axes (columns) from an OpenCV pose."""
    R_wc = (R_CV_FROM_MJ @ R).T  # R_CV_FROM_MJ is its own inverse
    pos = -R.T @ t
    return pos, R_wc


def mat_to_quat(mat: np.ndarray) -> np.ndarray:
    """Quaternion (w, x, y, z) of a 3 x 3 rotation, with MuJoCo's own routine."""
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(mat, dtype=float).reshape(-1))
    return q


def project(K: np.ndarray, R: np.ndarray, t: np.ndarray, X: np.ndarray, dist=None) -> tuple[np.ndarray, np.ndarray]:
    """Pixels (N, 2) and depths (N,) of world points X (N, 3). dist: OpenCV (k1, k2, p1, p2[, k3]) or None."""
    X = np.asarray(X, dtype=float).reshape(-1, 3)
    Xc = X @ R.T + t
    z = Xc[:, 2]
    xn = Xc[:, :2] / z[:, None]
    if dist is not None:
        xn = distort_normalized(xn, dist)
    uv = xn @ K[:2, :2].T + K[:2, 2]
    return uv, z


# --------------------------------------------------------------------------------------------- lens distortion


def distort_normalized(xn: np.ndarray, dist) -> np.ndarray:
    """Brown-Conrady model of OpenCV: radial k1, k2, k3 and tangential p1, p2, on normalized points (N, 2)."""
    d = np.zeros(5)
    d[: len(dist)] = dist
    k1, k2, p1, p2, k3 = d
    x, y = xn[:, 0], xn[:, 1]
    r2 = x * x + y * y
    radial = 1.0 + k1 * r2 + k2 * r2**2 + k3 * r2**3
    xd = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
    yd = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
    return np.stack([xd, yd], -1)


def undistort_normalized(xd: np.ndarray, dist, iters: int = 30) -> np.ndarray:
    """Inverse of distort_normalized by Newton's method with the analytic 2 x 2 Jacobian.

    Own code: cv2.undistortPoints stops after 5 fixed-point steps by default, too coarse for a strong lens.
    Raises if the residual stays above 1e-10 (a lens model that folds over has no inverse there).
    """
    d = np.zeros(5)
    d[: len(dist)] = dist
    k1, k2, p1, p2, k3 = d
    xd = np.asarray(xd, dtype=float)
    x = xd.copy()
    for _ in range(iters):
        X, Y = x[:, 0], x[:, 1]
        r2 = X * X + Y * Y
        rad = 1.0 + k1 * r2 + k2 * r2**2 + k3 * r2**3
        g = k1 + 2.0 * k2 * r2 + 3.0 * k3 * r2**2
        res = distort_normalized(x, d) - xd
        a = rad + 2 * g * X * X + 2 * p1 * Y + 6 * p2 * X
        b = 2 * g * X * Y + 2 * p1 * X + 2 * p2 * Y
        c = rad + 2 * g * Y * Y + 6 * p1 * Y + 2 * p2 * X
        det = a * c - b * b
        x = x - np.stack([(c * res[:, 0] - b * res[:, 1]) / det, (a * res[:, 1] - b * res[:, 0]) / det], -1)
    if np.abs(distort_normalized(x, d) - xd).max() > 1e-10:
        raise ValueError("undistortion did not converge")
    return x


def undistort_pixels(uv: np.ndarray, K: np.ndarray, dist) -> np.ndarray:
    """Normalized undistorted points (N, 2) of distorted pixels (N, 2)."""
    uv = np.asarray(uv, dtype=float).reshape(-1, 2)
    xd = np.stack([(uv[:, 0] - K[0, 2]) / K[0, 0], (uv[:, 1] - K[1, 2]) / K[1, 1]], -1)
    if abs(K[0, 1]) > 0:
        xd[:, 0] -= K[0, 1] * xd[:, 1] / K[0, 0]
    return undistort_normalized(xd, dist)


def padded_fovy(K: np.ndarray, height: int, pad: int) -> float:
    """fovy of a render that keeps the focal length of K but adds pad pixels on each side."""
    return math.degrees(2.0 * math.atan((height / 2.0 + pad) / K[1, 1]))


def distortion_maps(K: np.ndarray, dist, width: int, height: int, pad: int) -> tuple[np.ndarray, np.ndarray]:
    """Maps for cv2.remap that turn a padded pinhole render into a distorted image of width x height.

    For each pixel u_d of the distorted image, the map holds the pinhole pixel u_u with distort(u_u) = u_d.
    The pinhole render has size (width + 2 pad) x (height + 2 pad) and the same focal length, so a ray
    that leaves the distorted frame still lands inside it.
    """
    u, v = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    xn = undistort_pixels(np.stack([u.ravel(), v.ravel()], -1), K, dist)
    uu = K[0, 0] * xn[:, 0] + K[0, 2] + pad
    vu = K[1, 1] * xn[:, 1] + K[1, 2] + pad
    if (uu.min() < 0) or (vu.min() < 0) or (uu.max() > width + 2 * pad - 1) or (vu.max() > height + 2 * pad - 1):
        raise ValueError("pad too small for this distortion: a ray leaves the padded render")
    return uu.reshape(height, width).astype(np.float32), vu.reshape(height, width).astype(np.float32)


def apply_distortion(padded: np.ndarray, maps: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    """Distorted image from a padded pinhole render (bilinear resampling)."""
    return cv2.remap(padded, maps[0], maps[1], interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def ray_error_px(K_true, dist_true, K_est, dist_est, width: int, height: int, step: int = 8) -> np.ndarray:
    """Error of an estimated camera model over the image, in pixels.

    For each pixel u of a grid, the true model gives the ray x = undistort_true(u). The estimated model
    projects the same ray to a pixel u_est = K_est distort_est(x). |u_est - u| is the error that a user of
    the estimated model makes for a known ray. It uses only the forward model of the estimate, so it stays
    defined when a poor estimate folds over (has no inverse) near the corners. It does not depend on the
    calibration views, so it shows what a low reprojection RMS can hide.
    """
    u, v = np.meshgrid(np.arange(0, width, step, dtype=float), np.arange(0, height, step, dtype=float))
    uv = np.stack([u.ravel(), v.ravel()], -1)
    x = undistort_pixels(uv, K_true, dist_true)
    xd = distort_normalized(x, dist_est)
    uv_est = xd @ np.asarray(K_est)[:2, :2].T + np.asarray(K_est)[:2, 2]
    return np.linalg.norm(uv_est - uv, axis=1)
