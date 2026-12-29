# SPDX-License-Identifier: Apache-2.0
"""Flat-ground pinhole geometry: from a pixel to a point on the ground, and how errors in the camera spread.

Frames. Camera: x right, y down, z forward (the OpenCV convention). Ground: X right, Y forward, Z up.
The camera sits at height h above a flat ground, looks forward, and tilts down by the pitch angle theta.
It has no roll and no yaw. The image has focal length f (pixels) and principal point (cx, cy).

A pixel (u, v) gives the normalized coordinates xn = (u - cx) / f and yn = (v - cy) / f.
The ray of the pixel in ground axes is d = (xn, cos(theta) - yn sin(theta), -(sin(theta) + yn cos(theta))).
The ray leaves the camera center (0, 0, h) and meets the ground Z = 0 at

    X = h xn / D,   Y = h N / D,   with D = sin(theta) + yn cos(theta),  N = cos(theta) - yn sin(theta).

The ray meets the ground only if D > 0, so only rows below the horizon row v_h = cy - f tan(theta) map.
The derivatives below are exact; tests compare them with finite differences.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np


@dataclasses.dataclass(frozen=True)
class Camera:
    f: float            # focal length in pixels
    cx: float           # principal point, pixels
    cy: float
    height: float       # meters above the ground
    pitch: float        # radians, positive = looking down

    @classmethod
    def assumed(cls, width: int, height_px: int, cam_height: float = 2.0, pitch_deg: float = 30.0,
                hfov_deg: float = 90.0) -> "Camera":
        """The camera of the earlier prototype: f = w / 2 (a 90 degree horizontal field of view), 2 m, 30 degrees."""
        f = (width / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
        return cls(f=f, cx=width / 2.0, cy=height_px / 2.0, height=cam_height, pitch=math.radians(pitch_deg))


def horizon_row(cam: Camera) -> float:
    """The image row of the horizon. Pixels above it (smaller v) never meet the ground."""
    return cam.cy - cam.f * math.tan(cam.pitch)


def _dn(cam: Camera, u, v):
    xn = (np.asarray(u, float) - cam.cx) / cam.f
    yn = (np.asarray(v, float) - cam.cy) / cam.f
    s, c = math.sin(cam.pitch), math.cos(cam.pitch)
    return xn, yn, s + yn * c, c - yn * s


def pixel_to_ground(cam: Camera, u, v):
    """Ground point (X lateral, Y forward) in meters of pixel (u, v). NaN for a pixel at or above the horizon."""
    xn, yn, d, n = _dn(cam, u, v)
    ok = d > 1e-9
    safe = np.where(ok, d, 1.0)
    x = np.where(ok, cam.height * xn / safe, np.nan)
    y = np.where(ok, cam.height * n / safe, np.nan)
    return x, y


def ground_to_pixel(cam: Camera, x, y):
    """Pixel (u, v) of the ground point (X, Y, 0): the inverse map, written as a projection with K [R | t]."""
    s, c = math.sin(cam.pitch), math.cos(cam.pitch)
    # Rows of R are the camera axes in ground coordinates: x_c, y_c (down) and z_c (forward).
    r = np.array([[1.0, 0.0, 0.0], [0.0, -s, -c], [0.0, c, -s]])
    p = np.stack([np.asarray(x, float), np.asarray(y, float), np.zeros_like(np.asarray(x, float))], axis=-1)
    pc = (p - np.array([0.0, 0.0, cam.height])) @ r.T
    k = np.array([[cam.f, 0.0, cam.cx], [0.0, cam.f, cam.cy], [0.0, 0.0, 1.0]])
    q = pc @ k.T
    return q[..., 0] / q[..., 2], q[..., 1] / q[..., 2]


def ground_jacobian(cam: Camera, u, v) -> dict:
    """Exact derivatives of the ground point (X, Y) with respect to height, pitch and focal length.

    dX/dh = X / h               dY/dh = Y / h
    dX/dtheta = -h xn N / D^2   dY/dtheta = -h (1 + yn^2) / D^2
    dX/df = -h xn sin(theta) / (f D^2)    dY/df = h yn / (f D^2)
    """
    xn, yn, d, n = _dn(cam, u, v)
    h, f, s = cam.height, cam.f, math.sin(cam.pitch)
    d2 = d * d
    return {
        "dX_dh": xn / d, "dY_dh": n / d,
        "dX_dpitch": -h * xn * n / d2, "dY_dpitch": -h * (1.0 + yn * yn) / d2,
        "dX_df": -h * xn * s / (f * d2), "dY_df": h * yn / (f * d2),
    }


def prototype_pixel_to_world(px: float, py: float, f: float, cx: float, cy: float, height: float, pitch: float):
    """The map of the earlier prototype, copied as it was, so that a test can show its sign error.

    Its scale s = -height / Yc is negative for every pixel below the horizon (Yc > 0 there), so the forward
    distance comes out negative. The corrected scale is s = height / Yc; then the result equals pixel_to_ground.
    """
    x_cam, y_cam, z_cam = px - cx, py - cy, f
    yc = z_cam * math.sin(pitch) + y_cam * math.cos(pitch)
    zc = z_cam * math.cos(pitch) - y_cam * math.sin(pitch)
    s = -height / yc
    return x_cam * s, zc * s


def sensitivity_grid(width: int, height_px: int, rows, heights=(1.5, 2.0, 2.5, 3.0), pitches_deg=(20, 25, 30, 35, 40),
                     hfovs_deg=(70, 90, 110)) -> list[dict]:
    """Forward distance of the image column center at each row, for each assumed camera. One dict for each case."""
    out = []
    for h in heights:
        for p in pitches_deg:
            for fov in hfovs_deg:
                cam = Camera.assumed(width, height_px, h, p, fov)
                _, y = pixel_to_ground(cam, np.full(len(rows), width / 2.0), np.asarray(rows, float))
                out.append({"height": h, "pitch_deg": p, "hfov_deg": fov,
                            "forward_m": [None if not np.isfinite(t) else float(t) for t in y]})
    return out
