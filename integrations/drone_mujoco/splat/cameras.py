"""Camera conventions of the hybrid renderer: MuJoCo, OpenCV/COLMAP and gsplat.

| Frame | x | y | view direction | Source |
|---|---|---|---|---|
| MuJoCo camera | image right | image up | -z | MuJoCo XML reference, camera (3.1.1 docs) |
| OpenCV / COLMAP camera | image right | image down | +z | https://colmap.github.io/format.html |
| gsplat viewmat | as OpenCV | as OpenCV | +z | gsplat 1.5.3 rasterization(): viewmats are world-to-camera |

One rotation joins MuJoCo and OpenCV camera axes: diag(1, -1, -1).
Pixel centres: gsplat evaluates pixel (row i, column j) at (j + 0.5, i + 0.5) (gsplat 1.5.3,
cuda/csrc/RasterizeToPixels3DGSFwd.cu: px = (float)j + 0.5f). MuJoCo (OpenGL) samples the same pixel centres.
So the principal point of a centred MuJoCo camera is (W / 2, H / 2) in gsplat coordinates.
tests/test_splat.py (test_principal_point_against_mujoco_renderer) checks this against a mujoco.Renderer mask.

A splat trained on COLMAP poses lives in the COLMAP frame. align.py gives a similarity
X_course = s * R_a @ X_colmap + t_a. A rigid viewmat cannot carry the scale s, so camera_to_splat_viewmat()
maps a course camera into the COLMAP frame and divides the translation by s. Depths of the splat render
then come out in COLMAP units: multiply them by s for metres.
"""

from __future__ import annotations

import math

import numpy as np

R_CV_FROM_MJ = np.diag([1.0, -1.0, -1.0])


def focal_px(fovy_deg: float, height: int) -> float:
    return (height / 2.0) / math.tan(math.radians(fovy_deg) / 2.0)


def K_gsplat(fovy_deg: float, width: int, height: int) -> np.ndarray:
    """Intrinsics of a MuJoCo camera for gsplat (pixel centres at + 0.5)."""
    f = focal_px(fovy_deg, height)
    return np.array([[f, 0.0, width / 2.0], [0.0, f, height / 2.0], [0.0, 0.0, 1.0]])


def K_opencv(fovy_deg: float, width: int, height: int) -> np.ndarray:
    """Intrinsics in the OpenCV convention (pixel centres at integers), for solvePnP and labels."""
    K = K_gsplat(fovy_deg, width, height)
    K[0, 2] -= 0.5
    K[1, 2] -= 0.5
    return K


def viewmat_from_mj(cam_xpos: np.ndarray, cam_xmat: np.ndarray) -> np.ndarray:
    """World-to-camera 4x4 in OpenCV axes from MuJoCo cam_xpos (..., 3) and cam_xmat (..., 9 or 3x3)."""
    p = np.asarray(cam_xpos, dtype=np.float64)
    Rw = np.asarray(cam_xmat, dtype=np.float64).reshape(p.shape[:-1] + (3, 3))
    R = R_CV_FROM_MJ @ np.swapaxes(Rw, -1, -2)  # rows: camera axes (OpenCV) in world coordinates
    V = np.zeros(p.shape[:-1] + (4, 4))
    V[..., :3, :3] = R
    V[..., :3, 3] = -np.einsum("...ij,...j->...i", R, p)
    V[..., 3, 3] = 1.0
    return V


def camera_to_splat_viewmat(V_course: np.ndarray, s: float, R_a: np.ndarray, t_a: np.ndarray) -> np.ndarray:
    """Viewmat of a course camera, expressed in the COLMAP frame of the splat.

    X_course = s R_a X_c + t_a. A course camera maps X_course to x = R X_course + T. So
    x = s (R R_a X_c + (R t_a + T) / s): the same image, with depth scaled by s.
    """
    R = V_course[..., :3, :3]
    T = V_course[..., :3, 3]
    V = np.zeros_like(V_course)
    V[..., :3, :3] = R @ R_a
    V[..., :3, 3] = (np.einsum("...ij,j->...i", R, t_a) + T) / s
    V[..., 3, 3] = 1.0
    return V


def project(K: np.ndarray, V: np.ndarray, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pixels (n, 2) and depths (n,) of world points X (n, 3) under one viewmat V and intrinsics K."""
    x = (V[:3, :3] @ np.asarray(X, dtype=np.float64).T).T + V[:3, 3]
    uv = (K @ x.T).T
    return uv[:, :2] / uv[:, 2:3], x[:, 2]


def look_at_mj(eye, target, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    """MuJoCo cam_xmat (3x3, columns = camera x, y, z in the world) of a camera at eye that looks at target."""
    eye, target, up = (np.asarray(v, dtype=np.float64) for v in (eye, target, up))
    back = eye - target
    back /= np.linalg.norm(back)  # camera +z points away from the view direction
    right = np.cross(up, back)
    right /= np.linalg.norm(right)
    cam_up = np.cross(back, right)
    return np.stack([right, cam_up, back], axis=1)


def viewmats_torch(cam_xpos, cam_xmat, s: float, R_a, t_a):
    """GPU version of viewmat_from_mj followed by camera_to_splat_viewmat, for the RL loop.

    cam_xpos (n, 3), cam_xmat (n, 3, 3) torch tensors (for example wp.to_torch of MuJoCo Warp data).
    Returns (n, 4, 4) float32 viewmats in the COLMAP frame of the splat.
    """
    import torch

    flip = torch.tensor([1.0, -1.0, -1.0], device=cam_xpos.device)
    R = cam_xmat.transpose(-1, -2) * flip[:, None]  # rows of R_CV_FROM_MJ @ R_wc^T
    T = -torch.einsum("nij,nj->ni", R, cam_xpos)
    Ra = torch.as_tensor(R_a, dtype=R.dtype, device=R.device)
    ta = torch.as_tensor(t_a, dtype=R.dtype, device=R.device)
    V = torch.zeros(len(R), 4, 4, dtype=torch.float32, device=R.device)
    V[:, :3, :3] = R @ Ra
    V[:, :3, 3] = (torch.einsum("nij,j->ni", R, ta) + T) / s
    V[:, 3, 3] = 1.0
    return V
