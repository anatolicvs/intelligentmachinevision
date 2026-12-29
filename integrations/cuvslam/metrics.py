# SPDX-License-Identifier: Apache-2.0
"""Rotations, quaternions and the IMU-only baseline of the cuVSLAM lesson.

All poses are 4 x 4 homogeneous matrices `world_from_camera` in the OpenCV camera convention
(x right, y down, z forward), the convention of cuVSLAM (`cuvslam.Pose`) and of the ViPE drone lesson.
The error measures (ATE, RPE, scale) come from `integrations/vipe/drone/gt_metrics.py`, so the numbers of both lessons
use one protocol.
"""
from __future__ import annotations

import numpy as np

GRAVITY = np.array([0.0, 0.0, -9.81])  # world frame of the MuJoCo scene: z up


def so3_exp(w: np.ndarray) -> np.ndarray:
    """Rotation matrix of the rotation vector w (Rodrigues)."""
    theta = np.linalg.norm(w)
    k = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
    if theta < 1e-12:
        return np.eye(3) + k
    return np.eye(3) + np.sin(theta) / theta * k + (1 - np.cos(theta)) / theta ** 2 * k @ k


def imu_dead_reckoning(t: np.ndarray, gyro: np.ndarray, accel: np.ndarray, pose0: np.ndarray,
                       vel0: np.ndarray, gravity: np.ndarray = GRAVITY) -> np.ndarray:
    """Integrate gyro and accelerometer from a known start: world_from_imu poses at the IMU times.

    gyro (rad/s) and accel (m/s^2, specific force) are in the IMU frame. Semi-implicit Euler:
    R_{k+1} = R_k exp(w_k dt), v_{k+1} = v_k + (R_k f_k + g) dt, p_{k+1} = p_k + v_k dt + (R_k f_k + g) dt^2 / 2.
    """
    poses = np.empty((len(t), 4, 4))
    rot, pos, vel = pose0[:3, :3].copy(), pose0[:3, 3].copy(), np.asarray(vel0, float).copy()
    poses[0] = pose0
    for k in range(len(t) - 1):
        dt = t[k + 1] - t[k]
        acc_w = rot @ accel[k] + gravity
        pos = pos + vel * dt + 0.5 * acc_w * dt * dt
        vel = vel + acc_w * dt
        rot = rot @ so3_exp(gyro[k] * dt)
        poses[k + 1] = np.eye(4)
        poses[k + 1][:3, :3], poses[k + 1][:3, 3] = rot, pos
    return poses


def quat_xyzw_to_matrix(q: np.ndarray) -> np.ndarray:
    x, y, z, w = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def matrix_to_quat_xyzw(rot: np.ndarray) -> np.ndarray:
    m = rot
    tr = np.trace(m)
    if tr > 0:
        s = np.sqrt(tr + 1.0) * 2
        q = [(m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, 0.25 * s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        q = [0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s, (m[2, 1] - m[1, 2]) / s]
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        q = [(m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s, (m[0, 2] - m[2, 0]) / s]
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        q = [(m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s, (m[1, 0] - m[0, 1]) / s]
    q = np.array(q)
    return q / np.linalg.norm(q)


def pose_from_tq(translation, quat_xyzw) -> np.ndarray:
    pose = np.eye(4)
    pose[:3, :3] = quat_xyzw_to_matrix(quat_xyzw)
    pose[:3, 3] = translation
    return pose
