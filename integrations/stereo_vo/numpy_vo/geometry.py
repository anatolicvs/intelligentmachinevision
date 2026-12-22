# SPDX-License-Identifier: Apache-2.0
"""Rotations, rigid motions and the rectified stereo camera of the NumPy stereo VO (own code).

Conventions follow twin_vo (third_party/Stereo_VO, commit 374efde) and the cuVSLAM lesson:
  camera frame   x right, y down, z forward (OpenCV)
  pose           4 x 4 camera-to-world matrix T_wc; the world is the first camera frame
  stereo pixel   (uL, uR, v): the column in the left image, the column in the right image, the common row.
                 A point (X, Y, Z) in the left camera gives uL = fx X / Z + cx, uR = fx (X - b) / Z + cx,
                 v = fy Y / Z + cy (gtsam::StereoCamera, used by twin_vo/src/backend/sliding_window_ba.cpp:79-82)
  perturbation   right: R <- R Exp(w), t <- t + R rho, with the 6-vector delta = (w, rho)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def hat(w: np.ndarray) -> np.ndarray:
    """Skew matrix [w]x of one 3-vector or of an (n, 3) array."""
    w = np.asarray(w, dtype=float)
    out = np.zeros(w.shape[:-1] + (3, 3))
    out[..., 0, 1], out[..., 0, 2] = -w[..., 2], w[..., 1]
    out[..., 1, 0], out[..., 1, 2] = w[..., 2], -w[..., 0]
    out[..., 2, 0], out[..., 2, 1] = -w[..., 1], w[..., 0]
    return out


def so3_exp(w: np.ndarray) -> np.ndarray:
    """Rotation matrix of the rotation vector w (Rodrigues)."""
    w = np.asarray(w, dtype=float)
    theta = float(np.linalg.norm(w))
    k = hat(w)
    if theta < 1e-10:
        return np.eye(3) + k + 0.5 * k @ k
    return np.eye(3) + np.sin(theta) / theta * k + (1.0 - np.cos(theta)) / theta**2 * k @ k


def so3_log(R: np.ndarray) -> np.ndarray:
    """Rotation vector of a rotation matrix (inverse of so3_exp for angles below pi)."""
    c = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    theta = float(np.arccos(c))
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if theta < 1e-8:
        return 0.5 * v
    if np.pi - theta < 1e-6:  # near pi: the axis is the column of R + I with the largest norm
        m = R + np.eye(3)
        axis = m[:, int(np.argmax(np.linalg.norm(m, axis=0)))]
        return theta * axis / np.linalg.norm(axis)
    return theta / (2.0 * np.sin(theta)) * v


def make_pose(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    return T


def invert(T: np.ndarray) -> np.ndarray:
    R, t = T[:3, :3], T[:3, 3]
    return make_pose(R.T, -R.T @ t)


def retract(T: np.ndarray, delta: np.ndarray) -> np.ndarray:
    """Apply a 6-vector correction delta = (w, rho) on the right: R Exp(w), t + R rho."""
    R, t = T[:3, :3], T[:3, 3]
    return make_pose(R @ so3_exp(delta[:3]), t + R @ delta[3:])


def local(T_a: np.ndarray, T_b: np.ndarray) -> np.ndarray:
    """The 6-vector delta with retract(T_a, delta) = T_b."""
    R_a, t_a = T_a[:3, :3], T_a[:3, 3]
    return np.concatenate([so3_log(R_a.T @ T_b[:3, :3]), R_a.T @ (T_b[:3, 3] - t_a)])


@dataclass(frozen=True)
class StereoCamera:
    """A rectified stereo pair: the same intrinsics in both cameras, the right camera b metres along +x."""

    fx: float
    fy: float
    cx: float
    cy: float
    baseline: float

    @property
    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]])

    def depth(self, disparity: np.ndarray) -> np.ndarray:
        """z = fx b / d (twin_vo/src/frontend/stereo_matcher.cpp:46)."""
        return self.fx * self.baseline / np.asarray(disparity, dtype=float)

    def back_project(self, u: np.ndarray, v: np.ndarray, z: np.ndarray) -> np.ndarray:
        """Left pixel and depth to a point in the left camera frame (stereo_matcher.cpp:51-53)."""
        u, v, z = (np.asarray(a, dtype=float) for a in (u, v, z))
        return np.stack([(u - self.cx) * z / self.fx, (v - self.cy) * z / self.fy, z], axis=-1)

    def project_left(self, p_cam: np.ndarray) -> np.ndarray:
        """(n, 3) points in the left camera to (n, 2) left pixels."""
        p = np.asarray(p_cam, dtype=float)
        return np.stack([self.fx * p[..., 0] / p[..., 2] + self.cx, self.fy * p[..., 1] / p[..., 2] + self.cy], axis=-1)

    def project_stereo(self, p_cam: np.ndarray) -> np.ndarray:
        """(n, 3) points in the left camera to (n, 3) stereo pixels (uL, uR, v)."""
        p = np.asarray(p_cam, dtype=float)
        X, Y, Z = p[..., 0], p[..., 1], p[..., 2]
        return np.stack([self.fx * X / Z + self.cx, self.fx * (X - self.baseline) / Z + self.cx,
                         self.fy * Y / Z + self.cy], axis=-1)

    def stereo_jacobian(self, p_cam: np.ndarray) -> np.ndarray:
        """(n, 3, 3) derivative of (uL, uR, v) by the camera point (X, Y, Z)."""
        p = np.asarray(p_cam, dtype=float)
        X, Y, Z = p[..., 0], p[..., 1], p[..., 2]
        J = np.zeros(p.shape[:-1] + (3, 3))
        J[..., 0, 0] = self.fx / Z
        J[..., 0, 2] = -self.fx * X / Z**2
        J[..., 1, 0] = self.fx / Z
        J[..., 1, 2] = -self.fx * (X - self.baseline) / Z**2
        J[..., 2, 1] = self.fy / Z
        J[..., 2, 2] = -self.fy * Y / Z**2
        return J

    def left_jacobian(self, p_cam: np.ndarray) -> np.ndarray:
        """(n, 2, 3) derivative of the left pixel (u, v) by the camera point."""
        return self.stereo_jacobian(p_cam)[..., [0, 2], :]


def to_camera(T_wc: np.ndarray, points_w: np.ndarray) -> np.ndarray:
    """World points (n, 3) into the frame of the camera with pose T_wc: R^T (p - t)."""
    R, t = T_wc[:3, :3], T_wc[:3, 3]
    return (np.asarray(points_w, dtype=float) - t) @ R
