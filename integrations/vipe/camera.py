"""Camera models and rotations of the ViPE lesson.

Own implementation from the ViPE paper (Huang et al., arXiv 2508.10934, Section 3.2.5). No upstream code.
Conventions, the same as ViPE:
  - Camera axes of OpenCV: x right, y down, z forward.
  - One focal length f for both axes. The principal point is the image center (paper, Eq. 5).
  - A pose (R, t) maps world to camera: X_c = R X_w + t. ViPE keeps world-to-camera poses inside its
    bundle adjustment (third_party/vipe/vipe/slam/ba/terms.py:100-106) and writes camera-to-world
    matrices to its output files (third_party/vipe/vipe/utils/io.py:146-164).
  - Disparity d = 1 / z. ViPE optimizes disparity, not depth (third_party/vipe/vipe/slam/ba/terms.py:265-327).
"""

from __future__ import annotations

import numpy as np


# ----------------------------------------------------------------------------------------- rotations


def hat(w: np.ndarray) -> np.ndarray:
    """Skew matrix [w]x with [w]x a = w x a. Works on (3,) and on (..., 3)."""
    w = np.asarray(w, dtype=float)
    z = np.zeros(w.shape[:-1])
    return np.stack(
        [
            np.stack([z, -w[..., 2], w[..., 1]], -1),
            np.stack([w[..., 2], z, -w[..., 0]], -1),
            np.stack([-w[..., 1], w[..., 0], z], -1),
        ],
        -2,
    )


def so3_exp(w: np.ndarray) -> np.ndarray:
    """Rotation matrix of the rotation vector w (Rodrigues formula)."""
    w = np.asarray(w, dtype=float)
    theta = np.linalg.norm(w)
    K = hat(w)
    if theta < 1e-10:
        return np.eye(3) + K
    return np.eye(3) + np.sin(theta) / theta * K + (1.0 - np.cos(theta)) / theta**2 * K @ K


def so3_log(R: np.ndarray) -> np.ndarray:
    """Rotation vector of the rotation matrix R. Inverse of so3_exp for angles below pi."""
    cos = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    theta = np.arccos(cos)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if theta < 1e-8:
        return 0.5 * v
    return theta / (2.0 * np.sin(theta)) * v


def rotation_angle_deg(R_a: np.ndarray, R_b: np.ndarray) -> float:
    """Angle of R_a^T R_b in degrees."""
    return float(np.degrees(np.linalg.norm(so3_log(R_a.T @ R_b))))


def look_rotation(yaw: float, pitch: float = 0.0) -> np.ndarray:
    """World-to-camera rotation of a camera that turns by yaw about the y axis, then by pitch about x."""
    R_wc = so3_exp(np.array([0.0, yaw, 0.0])) @ so3_exp(np.array([pitch, 0.0, 0.0]))
    return R_wc.T


def invert(R: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Inverse of the pose (R, t): world-to-camera becomes camera-to-world and back."""
    return R.T, -R.T @ t


def center(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Position of the camera in the world for a world-to-camera pose (R, t)."""
    return -R.T @ t


# ------------------------------------------------------------------------------------ camera models


def fov_to_focal(fov_rad: float, size_px: float) -> float:
    """Focal length in pixels for a field of view across size_px pixels.

    ViPE turns the vertical field of view of GeoCalib into fx = fy this way
    (third_party/vipe/vipe/pipeline/processors.py:60-64).
    """
    return size_px / (2.0 * np.tan(fov_rad / 2.0))


def focal_to_fov(f: float, size_px: float) -> float:
    """Field of view in radians across size_px pixels. Inverse of fov_to_focal."""
    return 2.0 * np.arctan(size_px / (2.0 * f))


def project(P: np.ndarray, f: float, cx: float, cy: float) -> np.ndarray:
    """Pinhole projection of camera points P (..., 3) to pixels (..., 2): u = f x / z + cx."""
    P = np.asarray(P, dtype=float)
    z = P[..., 2]
    return np.stack([f * P[..., 0] / z + cx, f * P[..., 1] / z + cy], -1)


def unproject(uv: np.ndarray, disp: np.ndarray, f: float, cx: float, cy: float) -> np.ndarray:
    """Camera point of pixel uv with disparity disp = 1 / z. Inverse of project."""
    uv = np.asarray(uv, dtype=float)
    disp = np.asarray(disp, dtype=float)
    ray = np.stack([(uv[..., 0] - cx) / f, (uv[..., 1] - cy) / f, np.ones(uv.shape[:-1])], -1)
    return ray / disp[..., None]


def project_unified(P: np.ndarray, f: float, alpha: float, cx: float, cy: float) -> np.ndarray:
    """Unified camera model of ViPE for wide-angle lenses (paper, Eq. 5).

    theta is the angle between the ray and the optical axis, phi the angle in the image plane.
    q(theta) = tan(theta) / (1 + alpha * sqrt(tan(theta)^2 + 1)); u = f q cos(phi) + cx, v = f q sin(phi) + cy.
    alpha = 0 gives the pinhole model.
    """
    P = np.asarray(P, dtype=float)
    x, y, z = P[..., 0], P[..., 1], P[..., 2]
    r = np.hypot(x, y)
    theta = np.arctan2(r, z)
    phi = np.arctan2(y, x)
    tan = np.tan(theta)
    q = tan / (1.0 + alpha * np.sqrt(tan**2 + 1.0))
    return np.stack([f * q * np.cos(phi) + cx, f * q * np.sin(phi) + cy], -1)


def project_unified_direct(P: np.ndarray, f: float, alpha: float, cx: float, cy: float) -> np.ndarray:
    """The same model in the usual form u = f x / (z + alpha |P|) + cx. Valid in front of the camera."""
    P = np.asarray(P, dtype=float)
    denom = P[..., 2] + alpha * np.linalg.norm(P, axis=-1)
    return np.stack([f * P[..., 0] / denom + cx, f * P[..., 1] / denom + cy], -1)


def transform(R: np.ndarray, t: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Apply the pose (R, t) to points X (..., 3)."""
    return np.asarray(X, dtype=float) @ R.T + t


def relative(R_i: np.ndarray, t_i: np.ndarray, R_j: np.ndarray, t_j: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pose that maps camera i points to camera j points: T_j T_i^-1 (the transform inside Eq. 2)."""
    R_ji = R_j @ R_i.T
    return R_ji, t_j - R_ji @ t_i


def induced_flow(
    uv: np.ndarray, disp: np.ndarray, R_i, t_i, R_j, t_j, f: float, cx: float, cy: float
) -> tuple[np.ndarray, np.ndarray]:
    """Where pixels of frame i land in frame j for a pose pair and a disparity map: Pi(T_j T_i^-1 Pi^-1(u, d)).

    Returns the target pixels (..., 2) and a mask of points in front of camera j.
    """
    R_ji, t_ji = relative(R_i, t_i, R_j, t_j)
    P_j = transform(R_ji, t_ji, unproject(uv, disp, f, cx, cy))
    valid = P_j[..., 2] > 1e-3
    return project(P_j, f, cx, cy), valid
