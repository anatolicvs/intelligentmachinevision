"""Rotations for the filter: the maps between a rotation matrix and its 3-vector.

A rotation matrix has 9 numbers but only 3 degrees of freedom. The filter keeps the
matrix as the estimate and a 3-vector as the small error. `exp` turns the vector into
a matrix, `log` does the reverse. Convention: an error is applied on the right,
R_new = R @ exp(delta). Source: Sola et al., "A micro Lie theory for state estimation
in robotics", arXiv 1812.01537, Appendix B.
"""

import numpy as np


def hat(v):
    """The matrix [v]x with [v]x @ w = cross(v, w). Works on (..., 3)."""
    v = np.asarray(v, dtype=float)
    out = np.zeros(v.shape[:-1] + (3, 3))
    out[..., 0, 1], out[..., 0, 2] = -v[..., 2], v[..., 1]
    out[..., 1, 0], out[..., 1, 2] = v[..., 2], -v[..., 0]
    out[..., 2, 0], out[..., 2, 1] = -v[..., 1], v[..., 0]
    return out


def exp(phi):
    """Rotation matrix of the rotation vector phi (axis times angle, rad)."""
    phi = np.asarray(phi, dtype=float)
    angle = np.linalg.norm(phi)
    K = hat(phi)
    if angle < 1e-8:
        return np.eye(3) + K + 0.5 * K @ K
    return np.eye(3) + np.sin(angle) / angle * K + (1.0 - np.cos(angle)) / angle**2 * K @ K


def log(R):
    """Rotation vector of the rotation matrix R. Valid for angles below pi."""
    cos_angle = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    angle = np.arccos(cos_angle)
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if angle < 1e-8:
        return 0.5 * w
    return angle / (2.0 * np.sin(angle)) * w


def right_jacobian(phi):
    """J_r with exp(phi + d) ~ exp(phi) @ exp(J_r @ d) for a small d."""
    phi = np.asarray(phi, dtype=float)
    angle = np.linalg.norm(phi)
    K = hat(phi)
    if angle < 1e-6:
        return np.eye(3) - 0.5 * K + K @ K / 6.0
    return (np.eye(3) - (1.0 - np.cos(angle)) / angle**2 * K
            + (angle - np.sin(angle)) / angle**3 * K @ K)


def right_jacobian_inv(phi):
    """Inverse of J_r: log(exp(phi) @ exp(d)) ~ phi + J_r^-1 @ d for a small d."""
    phi = np.asarray(phi, dtype=float)
    angle = np.linalg.norm(phi)
    K = hat(phi)
    if angle < 1e-6:
        return np.eye(3) + 0.5 * K + K @ K / 12.0
    c = 1.0 / angle**2 - (1.0 + np.cos(angle)) / (2.0 * angle * np.sin(angle))
    return np.eye(3) + 0.5 * K + c * K @ K


def euler_zyx(yaw, pitch, roll):
    """Rotation matrices R = Rz(yaw) Ry(pitch) Rx(roll) for arrays of angles: (..., 3, 3)."""
    yaw, pitch, roll = np.broadcast_arrays(np.asarray(yaw, float), np.asarray(pitch, float),
                                           np.asarray(roll, float))
    cy, sy, cp, sp, cr, sr = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch), np.cos(roll), np.sin(roll)
    R = np.empty(yaw.shape + (3, 3))
    R[..., 0, 0], R[..., 0, 1], R[..., 0, 2] = cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr
    R[..., 1, 0], R[..., 1, 1], R[..., 1, 2] = sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr
    R[..., 2, 0], R[..., 2, 1], R[..., 2, 2] = -sp, cp * sr, cp * cr
    return R
