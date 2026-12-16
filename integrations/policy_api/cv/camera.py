# SPDX-License-Identifier: Apache-2.0
"""Camera model and coordinate frames (ours): pixel -> ray -> camera -> machine -> world, as SE(3) matrices.

Frames.
    camera C   OpenCV: x right, y down, z forward (the optical axis).
    machine M  ROS REP 103: x forward, y left, z up. Origin on the ground below the machine reference point.
    world W    x, y on a flat ground, z up. The machine pose in W is (x, y, yaw).

A transform T_AB is a 4 x 4 matrix that maps homogeneous coordinates in frame B to frame A:
p_A = T_AB p_B. So T_WC = T_WM T_MC, and inv(T_AB) = T_BA.

The chain of one pixel (u, v):
    1. undistort:       (u, v) -> normalized (xn, yn), the inverse of the Brown-Conrady lens model
    2. ray in C:        d_C = (xn, yn, 1), from the camera center o_C = 0
    3. ray in W:        o_W = t_WC, d_W = R_WC d_C
    4. flat ground:     lambda = -o_W.z / d_W.z  (> 0 only below the horizon), P_W = o_W + lambda d_W

For points on the plane z_W = 0 the chain is a homography: s (u, v, 1) = K [r1 r2 t] (X, Y, 1), with
[R | t] = T_CW. Its inverse is the inverse perspective mapping (IPM) of a bird's-eye view.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np

# --------------------------------------------------------------------------------------------- SE(3) helpers


def rot_x(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def rot_y(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def rot_z(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def se3(r: np.ndarray, t) -> np.ndarray:
    """4 x 4 homogeneous matrix [[R, t], [0, 1]]."""
    m = np.eye(4)
    m[:3, :3] = r
    m[:3, 3] = np.asarray(t, float)
    return m


def se3_inv(m: np.ndarray) -> np.ndarray:
    """Inverse of a rigid transform without a general matrix inverse: [[R^T, -R^T t], [0, 1]]."""
    r, t = m[:3, :3], m[:3, 3]
    return se3(r.T, -r.T @ t)


def apply(m: np.ndarray, p) -> np.ndarray:
    """Apply a 4 x 4 transform to points of shape (..., 3)."""
    p = np.asarray(p, float)
    return p @ m[:3, :3].T + m[:3, 3]


def rotation_angle_deg(r: np.ndarray) -> float:
    """Angle of a rotation matrix in degrees (the geodesic distance to the identity)."""
    c = (np.trace(r) - 1.0) / 2.0
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


# --------------------------------------------------------------------------------------------- intrinsics


@dataclasses.dataclass(frozen=True)
class Intrinsics:
    """Pinhole intrinsics and the OpenCV distortion (k1, k2, p1, p2, k3). Square pixels when fx == fy."""
    fx: float
    fy: float
    cx: float
    cy: float
    dist: tuple = (0.0, 0.0, 0.0, 0.0, 0.0)

    @property
    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]])

    @classmethod
    def from_hfov(cls, width: int, height: int, hfov_deg: float) -> "Intrinsics":
        f = (width / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
        return cls(f, f, width / 2.0, height / 2.0)

    def resized(self, sx: float, sy: float) -> "Intrinsics":
        """Intrinsics after an image resize by sx in x and sy in y. Unequal factors make the pixels non-square."""
        # Pixel centers: u' + 0.5 = sx (u + 0.5), so cx' = sx (cx + 0.5) - 0.5.
        return Intrinsics(self.fx * sx, self.fy * sy, sx * (self.cx + 0.5) - 0.5, sy * (self.cy + 0.5) - 0.5,
                          self.dist)


def distort(xn, yn, dist) -> tuple[np.ndarray, np.ndarray]:
    """Brown-Conrady model of OpenCV: normalized undistorted (xn, yn) -> normalized distorted (xd, yd)."""
    k1, k2, p1, p2, k3 = (list(dist) + [0.0] * 5)[:5]
    xn, yn = np.asarray(xn, float), np.asarray(yn, float)
    r2 = xn * xn + yn * yn
    radial = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 ** 3
    xd = xn * radial + 2.0 * p1 * xn * yn + p2 * (r2 + 2.0 * xn * xn)
    yd = yn * radial + p1 * (r2 + 2.0 * yn * yn) + 2.0 * p2 * xn * yn
    return xd, yd


def undistort(xd, yd, dist, iters: int = 20) -> tuple[np.ndarray, np.ndarray]:
    """Inverse of `distort` by fixed-point iteration, as cv2.undistortPoints does: x <- (xd - tangential) / radial."""
    k1, k2, p1, p2, k3 = (list(dist) + [0.0] * 5)[:5]
    xd, yd = np.asarray(xd, float), np.asarray(yd, float)
    x, y = xd.copy(), yd.copy()
    for _ in range(iters):
        r2 = x * x + y * y
        radial = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 ** 3
        safe_r = np.where(np.abs(radial) > 1e-12, radial, 1.0)
        dx = 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
        dy = p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
        x, y = (xd - dx) / safe_r, (yd - dy) / safe_r
    return x, y


def project(intr: Intrinsics, p_c) -> np.ndarray:
    """Pixels (N, 2) of camera-frame points (N, 3) with z > 0, distortion included."""
    p_c = np.asarray(p_c, float)
    xd, yd = distort(p_c[..., 0] / p_c[..., 2], p_c[..., 1] / p_c[..., 2], intr.dist)
    return np.stack([intr.fx * xd + intr.cx, intr.fy * yd + intr.cy], axis=-1)


def pixel_to_ray(intr: Intrinsics, u, v) -> np.ndarray:
    """Ray direction (N, 3) in the camera frame, d = (xn, yn, 1), of distorted pixels (u, v)."""
    xd = (np.asarray(u, float) - intr.cx) / intr.fx
    yd = (np.asarray(v, float) - intr.cy) / intr.fy
    xn, yn = undistort(xd, yd, intr.dist)
    return np.stack([xn, yn, np.ones_like(xn)], axis=-1)


# --------------------------------------------------------------------------------------------- the frame chain


def camera_mount(height: float, pitch: float, forward: float = 0.0, left: float = 0.0, yaw: float = 0.0,
                 roll: float = 0.0) -> np.ndarray:
    """T_MC: a camera at (forward, left, height) on the machine, tilted down by `pitch` (rad).

    The level camera has its axes x_C = -y_M, y_C = -z_M, z_C = x_M. Then yaw (about z_M, left positive),
    pitch (about the camera x axis, down positive) and roll (about the optical axis) turn it.
    """
    level = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])   # columns: x_C, y_C, z_C in M
    # A pitch down turns the optical axis toward -z_M: a rotation of -pitch about the camera x axis.
    r = rot_z(yaw) @ level @ rot_x(-pitch) @ rot_z(roll)
    return se3(r, (forward, left, height))


def machine_pose(x: float = 0.0, y: float = 0.0, yaw: float = 0.0) -> np.ndarray:
    """T_WM of a machine on flat ground at (x, y) with heading yaw (rad, counterclockwise from world x)."""
    return se3(rot_z(yaw), (x, y, 0.0))


def pixel_to_world(intr: Intrinsics, t_wc: np.ndarray, u, v) -> np.ndarray:
    """World points (N, 3) on the plane z_W = 0 of pixels (u, v). NaN rows for rays at or above the horizon."""
    d_w = pixel_to_ray(intr, u, v) @ t_wc[:3, :3].T
    o_w = t_wc[:3, 3]
    dz = d_w[..., 2]
    ok = dz < -1e-12                                  # the ray must go down to meet the ground in front
    lam = np.where(ok, -o_w[2] / np.where(ok, dz, -1.0), np.nan)
    return o_w + lam[..., None] * d_w


def world_to_pixel(intr: Intrinsics, t_wc: np.ndarray, p_w) -> np.ndarray:
    """Pixels (N, 2) of world points (N, 3); NaN for points behind the camera."""
    p_c = apply(se3_inv(t_wc), p_w)
    in_front = p_c[..., 2] > 1e-9
    safe_pc = p_c.copy()
    safe_pc[..., 2] = np.where(in_front, p_c[..., 2], 1.0)
    uv = project(intr, safe_pc)
    return np.where(in_front[..., None], uv, np.nan)


def ground_homography(intr: Intrinsics, t_wc: np.ndarray) -> np.ndarray:
    """H with s (u, v, 1) = H (X, Y, 1) for world points (X, Y, 0) and an undistorted image: H = K [r1 r2 t]."""
    t_cw = se3_inv(t_wc)
    return intr.K @ np.column_stack([t_cw[:3, 0], t_cw[:3, 1], t_cw[:3, 3]])


def ipm(intr: Intrinsics, t_wc: np.ndarray, u, v) -> np.ndarray:
    """Inverse perspective mapping: world (X, Y) of undistorted pixels by the inverse ground homography."""
    hinv = np.linalg.inv(ground_homography(intr, t_wc))
    u_arr, v_arr = np.asarray(u, float), np.asarray(v, float)
    q = np.stack([u_arr, v_arr, np.ones_like(u_arr)], axis=-1) @ hinv.T
    denom = q[..., 2:3]
    valid = np.abs(denom) > 1e-12
    safe = np.where(valid, denom, 1.0)
    return np.where(valid, q[..., :2] / safe, np.nan)


def birdseye(image: np.ndarray, intr: Intrinsics, t_wc: np.ndarray, fwd_range, left_range, m_per_px: float):
    """Bird's-eye view of the world ground: up in the output is world +x, right in the output is world -y.

    Output row i shows x_W = fwd_range[1] - i m, output column j shows y_W = left_range[1] - j m (m = m_per_px).
    The image must be undistorted first (cv2.undistort) when the lens has distortion.
    """
    import cv2

    w = int(round((left_range[1] - left_range[0]) / m_per_px))
    h = int(round((fwd_range[1] - fwd_range[0]) / m_per_px))
    # Output pixel (j, i, 1) -> world (x, y, 1) is the affine map a; the ground homography maps world -> input.
    a = np.array([[0.0, -m_per_px, fwd_range[1]], [-m_per_px, 0.0, left_range[1]], [0.0, 0.0, 1.0]])
    m = ground_homography(intr, t_wc) @ a           # output pixel -> input pixel
    return cv2.warpPerspective(image, m, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)


def horizon_row(intr: Intrinsics, t_wc: np.ndarray, u: float) -> float:
    """Row of the horizon (the vanishing line of the ground) at column u, for an undistorted image."""
    # The vanishing line l = K^-T n_C, with n_C the ground normal in camera coordinates.
    n_c = t_wc[:3, :3].T @ np.array([0.0, 0.0, 1.0])
    line = np.linalg.inv(intr.K).T @ n_c
    if abs(line[1]) <= 1e-12:
        return float("nan")
    return float(-(line[0] * u + line[2]) / line[1])


# --------------------------------------------------------------------------------------------- the prototype


def prototype_cell(px: float, py: float, width: int = 1460, height_px: int = 659, height: float = 2.0,
                   pitch_deg: float = 30.0) -> tuple[float, float]:
    """get_cam_params and pixel_to_world of the Colab prototype (cell 11), copied as they were.

    TARGET_SIZE was (1460, 659), f = w / 2, a 2 m camera, 30 degrees down. The scale s = -height / Yc has
    the wrong sign; geometry.prototype_pixel_to_world holds the same map for any camera.
    """
    f = width / 2.0
    cx, cy = width / 2.0, height_px / 2.0
    pitch = math.radians(pitch_deg)
    x_cam, y_cam, z_cam = px - cx, py - cy, f
    yc = z_cam * math.sin(pitch) + y_cam * math.cos(pitch)
    zc = z_cam * math.cos(pitch) - y_cam * math.sin(pitch)
    s = -height / yc
    return x_cam * s, zc * s


def corrected_cell(px: float, py: float, width: int = 1460, height_px: int = 659, height: float = 2.0,
                   pitch_deg: float = 30.0) -> np.ndarray:
    """The same camera through the full chain of this module: machine at the world origin, heading +x.

    Returns world (x forward, y left). The prototype reports (right, forward), so its pair maps to (y = -right).
    """
    intr = Intrinsics(width / 2.0, width / 2.0, width / 2.0, height_px / 2.0)
    t_wc = machine_pose() @ camera_mount(height, math.radians(pitch_deg))
    return pixel_to_world(intr, t_wc, px, py)[:2]


def box_ground_points(box, rule: str = "bottom_center") -> tuple[float, float]:
    """The pixel of a box (x1, y1, x2, y2) that should touch the ground: its bottom center for an upright object.

    The prototype used the box center; a center lies above the ground, so the flat-ground map puts it too far.
    """
    x1, y1, x2, y2 = box
    if rule == "center":
        return (x1 + x2) / 2.0, (y1 + y2) / 2.0
    return (x1 + x2) / 2.0, float(y2)
