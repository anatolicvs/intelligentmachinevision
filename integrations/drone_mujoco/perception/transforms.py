"""Rigid transforms of the drone camera: the chain world <- body <- camera.

Notation: T_AB is a 4 x 4 matrix that maps coordinates in frame B to coordinates in frame A:
    X_A = T_AB X_B,  T_AC = T_AB T_BC,  T_BA = inv(T_AB) = [[R^T, -R^T p], [0, 1]].
Frames: W world (z up), B the X2 body, C the MuJoCo camera (looks along -z), O the OpenCV camera (looks along +z).

Quaternion orders (a common source of silent errors):
  - MuJoCo stores (w, x, y, z): qpos of a free joint, xquat, cam_quat (MuJoCo docs, "Floating objects" and mjData).
  - scipy.spatial.transform.Rotation.from_quat takes (x, y, z, w) by default (scalar-last).
Both use the Hamilton product and the same active rotation, so only the order of the four numbers differs.
"""

from __future__ import annotations

import mujoco
import numpy as np

from integrations.drone_mujoco.perception.camera import R_CV_FROM_MJ


def wxyz_to_xyzw(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=float)
    return np.concatenate([q[..., 1:], q[..., :1]], -1)


def xyzw_to_wxyz(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=float)
    return np.concatenate([q[..., 3:], q[..., :3]], -1)


def quat_to_mat(q_wxyz: np.ndarray) -> np.ndarray:
    """Rotation matrix of a unit quaternion (w, x, y, z), Hamilton convention. Own code, no library."""
    w, x, y, z = np.asarray(q_wxyz, dtype=float) / np.linalg.norm(q_wxyz)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton product a * b of two (w, x, y, z) quaternions: the rotation b first, then a."""
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ]
    )


def se3(R: np.ndarray, p: np.ndarray) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = p
    return T


def se3_inv(T: np.ndarray) -> np.ndarray:
    """Closed-form inverse: no general matrix inverse, so no round-off from it."""
    R, p = T[:3, :3], T[:3, 3]
    return se3(R.T, -R.T @ p)


def apply(T: np.ndarray, X: np.ndarray) -> np.ndarray:
    """T applied to points X (N, 3)."""
    return np.asarray(X, dtype=float) @ T[:3, :3].T + T[:3, 3]


def rotation_angle_deg(Ra: np.ndarray, Rb: np.ndarray) -> float:
    """Angle of Ra^T Rb in degrees: the geodesic distance on SO(3)."""
    c = (np.trace(Ra.T @ Rb) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


# ----------------------------------------------------------------------------------------------- MuJoCo frames


def body_pose(data: mujoco.MjData, body_id: int) -> np.ndarray:
    """T_WB from xpos and xquat (computed by mj_kinematics)."""
    return se3(quat_to_mat(data.xquat[body_id]), data.xpos[body_id])


def camera_in_body(model: mujoco.MjModel, cam_id: int) -> np.ndarray:
    """T_BC of a camera in mode "fixed": cam_pos and cam_quat relative to its body (cam_bodyid)."""
    if int(model.cam_mode[cam_id]) != int(mujoco.mjtCamLight.mjCAMLIGHT_FIXED):
        raise ValueError("camera_in_body holds only for cameras in mode 'fixed'")
    return se3(quat_to_mat(model.cam_quat[cam_id]), model.cam_pos[cam_id])


def camera_pose_chain(model: mujoco.MjModel, data: mujoco.MjData, camera: str | int) -> np.ndarray:
    """T_WC = T_WB T_BC: the MuJoCo camera frame in the world, from the body pose and the camera offset."""
    cid = model.camera(camera).id
    return body_pose(data, int(model.cam_bodyid[cid])) @ camera_in_body(model, cid)


def opencv_camera_pose(T_WC: np.ndarray) -> np.ndarray:
    """T_WO: the OpenCV camera frame in the world. O = C turned by 180 degrees about x."""
    return T_WC @ se3(R_CV_FROM_MJ, np.zeros(3))


def world_to_opencv(T_WC: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(R, t) with X_O = R X_W + t, the extrinsics that cv2 expects."""
    T_OW = se3_inv(opencv_camera_pose(T_WC))
    return T_OW[:3, :3], T_OW[:3, 3]


def body_pose_for_camera(model: mujoco.MjModel, camera: str | int, T_WC: np.ndarray) -> np.ndarray:
    """The body pose T_WB that puts a fixed camera at T_WC: T_WB = T_WC inv(T_BC)."""
    cid = model.camera(camera).id
    return T_WC @ se3_inv(camera_in_body(model, cid))


def freejoint_qpos(T_WB: np.ndarray) -> np.ndarray:
    """qpos (x, y, z, qw, qx, qy, qz) of a free joint for a body pose."""
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(T_WB[:3, :3]).reshape(-1))
    return np.concatenate([T_WB[:3, 3], q])


def look_at(eye: np.ndarray, target: np.ndarray, up=(0.0, 0.0, 1.0), roll_deg: float = 0.0) -> np.ndarray:
    """T_WC of a MuJoCo camera at eye that looks at target (-z_C toward the target), turned by roll about the view."""
    eye = np.asarray(eye, dtype=float)
    back = eye - np.asarray(target, dtype=float)
    z = back / np.linalg.norm(back)  # +z_C points away from the target
    x = np.cross(np.asarray(up, dtype=float), z)
    if np.linalg.norm(x) < 1e-9:
        x = np.cross(np.array([0.0, 1.0, 0.0]), z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z], 1)
    if roll_deg:
        c, s = np.cos(np.radians(roll_deg)), np.sin(np.radians(roll_deg))
        R = R @ np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return se3(R, eye)
