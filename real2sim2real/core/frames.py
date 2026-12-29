"""Axis conventions of cameras and worlds, and the conversions between them.

Every tool of the pipeline uses its own axes. One table holds them all, and each conversion is
one fixed rotation. The testbed world is metric, right-handed and +Z up, as in MuJoCo and ROS.

Camera axes (where the x, y and z axis of the camera point, seen from behind the camera):

| Name   | x     | y    | z        | Used by                                         |
|--------|-------|------|----------|-------------------------------------------------|
| opencv | right | down | forward  | COLMAP, VGGT, gsplat, SpAItial cameras.json      |
| opengl | right | up   | backward | ARKit camera, nerfstudio transforms.json, Blender |

World axes:

| Name       | up  | Used by                                             |
|------------|-----|-----------------------------------------------------|
| z_up       | +z  | MuJoCo, ROS, URDF, this testbed                     |
| y_up       | +y  | ARKit with gravity alignment, glTF, SpAItial viewer  |
| opencv_rdf | -y  | world with the axes of an OpenCV camera: VGGT (its first camera), SpAItial .spz |

A pose is a 4 x 4 matrix T_a_from_b that maps points of frame b into frame a.

Pixel centres: K in the testbed follows the OpenCV rule (pixel (0, 0) has its centre at (0, 0)).
COLMAP and gsplat put that centre at (0.5, 0.5); convert_intrinsics changes K at those two boundaries.
"""
from __future__ import annotations

import numpy as np

CAMERA_CONVENTIONS = ("opencv", "opengl")
WORLD_CONVENTIONS = ("z_up", "y_up", "opencv_rdf")

# Camera axes: the matrix maps a direction in the named camera axes into OpenCV camera axes.
_CV_FROM_CAMERA = {
    "opencv": np.eye(3),
    "opengl": np.diag([1.0, -1.0, -1.0]),
}

# World axes: the matrix maps a point in the named world axes into z_up world axes.
_ZUP_FROM_WORLD = {
    "z_up": np.eye(3),
    # glTF / ARKit: x right, y up, z toward the viewer. (x, y, z) -> (x, -z, y).
    "y_up": np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]]),
    # OpenCV first camera: x right, y down, z forward. (x, y, z) -> (x, z, -y).
    "opencv_rdf": np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]]),
}


def _check(name: str, allowed: tuple[str, ...]) -> None:
    if name not in allowed:
        raise ValueError(f"unknown convention {name!r}, expected one of {allowed}")


def homogeneous(R: np.ndarray, t: np.ndarray | None = None) -> np.ndarray:
    """4 x 4 matrix from a 3 x 3 rotation (or linear map) and a translation."""
    T = np.eye(4)
    T[:3, :3] = R
    if t is not None:
        T[:3, 3] = t
    return T


def invert_rigid(T: np.ndarray) -> np.ndarray:
    """Inverse of a rigid 4 x 4 transform (rotation and translation only), batched over leading axes."""
    T = np.asarray(T, float)
    R, t = T[..., :3, :3], T[..., :3, 3]
    out = np.zeros_like(T)
    Rt = np.swapaxes(R, -1, -2)
    out[..., :3, :3] = Rt
    out[..., :3, 3] = -np.einsum("...ij,...j->...i", Rt, t)
    out[..., 3, 3] = 1.0
    return out


def world_rotation(src: str, dst: str) -> np.ndarray:
    """3 x 3 rotation that maps a point in world axes `src` into world axes `dst`."""
    _check(src, WORLD_CONVENTIONS)
    _check(dst, WORLD_CONVENTIONS)
    return _ZUP_FROM_WORLD[dst].T @ _ZUP_FROM_WORLD[src]


def camera_axes(src: str, dst: str) -> np.ndarray:
    """3 x 3 rotation that maps a direction in camera axes `src` into camera axes `dst`."""
    _check(src, CAMERA_CONVENTIONS)
    _check(dst, CAMERA_CONVENTIONS)
    return _CV_FROM_CAMERA[dst].T @ _CV_FROM_CAMERA[src]


def convert_world_from_camera(T_wc: np.ndarray, *, cam_src: str = "opencv", cam_dst: str = "opencv",
                              world_src: str = "z_up", world_dst: str = "z_up") -> np.ndarray:
    """Re-express camera poses T_world_from_camera, shape (..., 4, 4), in other camera and world axes.

    The camera centre moves only with the world rotation. The optical axis keeps its direction in space.
    """
    W = homogeneous(world_rotation(world_src, world_dst))
    C = homogeneous(camera_axes(cam_dst, cam_src))  # maps dst camera axes into src camera axes
    return W @ np.asarray(T_wc, float) @ C


def convert_points(P: np.ndarray, src: str, dst: str) -> np.ndarray:
    """Points (..., 3) from world axes `src` into world axes `dst`."""
    return np.asarray(P, float) @ world_rotation(src, dst).T


def intrinsics_matrix(fx: float, fy: float, cx: float, cy: float) -> np.ndarray:
    """Pinhole matrix K. Pixel centres follow the OpenCV rule: the first pixel centre is at (0, 0)."""
    return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])


# K coordinate of the centre of the top-left pixel. The testbed (cameras.json, capture bundles) keeps the
# OpenCV rule. COLMAP uses 0.5 (https://colmap.github.io/cameras.html; src/colmap/sensor/models.h:81-82 at
# tag 3.12.6, the version of pycolmap in the gsplat environment). gsplat 1.5.3 samples pixel j at
# j + 0.5 (gsplat/cuda/csrc/RasterizeToPixels3DGSFwd.cu:62-63), so it needs the 0.5 rule too.
PIXEL_CENTRE = {"opencv": 0.0, "colmap": 0.5, "gsplat": 0.5}


def convert_intrinsics(K: np.ndarray, src: str, dst: str) -> np.ndarray:
    """K (..., 3, 3) of the same camera under another pixel-centre rule: c_dst = c_src + centre_dst - centre_src."""
    _check(src, tuple(PIXEL_CENTRE))
    _check(dst, tuple(PIXEL_CENTRE))
    K2 = np.array(K, float)
    K2[..., 0, 2] += PIXEL_CENTRE[dst] - PIXEL_CENTRE[src]
    K2[..., 1, 2] += PIXEL_CENTRE[dst] - PIXEL_CENTRE[src]
    return K2


def scale_intrinsics(K: np.ndarray, sx: float, sy: float) -> np.ndarray:
    """K of the same camera after an image resize by sx (width) and sy (height).

    With the OpenCV pixel-centre rule a resize maps the centre c to (c + 0.5) s - 0.5.
    """
    K2 = np.array(K, float)
    K2[0, 0] *= sx
    K2[1, 1] *= sy
    K2[0, 2] = (K[0, 2] + 0.5) * sx - 0.5
    K2[1, 2] = (K[1, 2] + 0.5) * sy - 0.5
    return K2


def project(K: np.ndarray, T_cw: np.ndarray, P_world: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Project world points with an OpenCV camera. Returns pixels (N, 2) and depth along +z (N,)."""
    P = np.asarray(P_world, float) @ T_cw[:3, :3].T + T_cw[:3, 3]
    z = P[:, 2]
    uv = (P @ np.asarray(K, float).T)[:, :2] / z[:, None]
    return uv, z


def look_at_opencv(eye, target, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    """T_world_from_camera of an OpenCV camera at `eye` that looks at `target`; world up is `up`."""
    eye, target, up = (np.asarray(v, float) for v in (eye, target, up))
    z = target - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    if np.linalg.norm(x) < 1e-9:
        raise ValueError("view direction is parallel to up")
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return homogeneous(np.stack([x, y, z], axis=1), eye)


def mujoco_camera_to_opencv(cam_xpos: np.ndarray, cam_xmat: np.ndarray) -> np.ndarray:
    """T_world_from_camera (OpenCV axes) of a MuJoCo camera. A MuJoCo camera looks along -z, y up (OpenGL)."""
    R_gl = np.asarray(cam_xmat, float).reshape(3, 3)
    return homogeneous(R_gl @ camera_axes("opencv", "opengl"), np.asarray(cam_xpos, float))
