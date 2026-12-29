"""Camera geometry shared by the MuJoCo world and the Gaussian splat (ours). Only numpy.

The policy cameras are MuJoCo free cameras: a look-at point, a distance, an azimuth and an elevation (degrees). The
splat renderer needs the same camera as a pinhole matrix K and a world-to-camera matrix in the OpenCV convention.
"""

from __future__ import annotations

import math

import numpy as np


def lookat_frame(lookat, distance: float, azimuth: float, elevation: float) -> np.ndarray:
    """Camera-to-world 4x4 in the OpenCV convention (x right, y down, z forward) of a MuJoCo free camera.

    MuJoCo (mjv_updateCamera): forward = (ce ca, ce sa, se), up = (-se ca, -se sa, ce), position = lookat -
    distance * forward, with a = azimuth and e = elevation. tests/test_robosplat.py checks it against the scene
    camera of the MuJoCo renderer.
    """
    a, e = math.radians(azimuth), math.radians(elevation)
    fwd = np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
    up = np.array([-math.sin(e) * math.cos(a), -math.sin(e) * math.sin(a), math.cos(e)])
    right = np.cross(fwd, up)
    c2w = np.eye(4)
    c2w[:3, 0], c2w[:3, 1], c2w[:3, 2] = right, -up, fwd
    c2w[:3, 3] = np.asarray(lookat, dtype=float) - distance * fwd
    return c2w


def intrinsics(fovy_deg: float, size: int) -> np.ndarray:
    """Pinhole matrix of a square image: the OpenGL frustum of MuJoCo, principal point at the image centre."""
    f = 0.5 * size / math.tan(math.radians(fovy_deg) / 2)
    return np.array([[f, 0.0, size / 2], [0.0, f, size / 2], [0.0, 0.0, 1.0]])


def jitter_camera(spec: dict, jitter: dict, rng: np.random.Generator) -> dict:
    """A camera spec moved uniformly within +- jitter (RoboSplat Sec. IV-B3: target point and sphere coordinates)."""
    la = np.asarray(spec["lookat"]) + rng.uniform(-jitter["lookat"], jitter["lookat"], 3)
    return {"lookat": tuple(float(v) for v in la),
            "distance": float(spec["distance"] + rng.uniform(-jitter["distance"], jitter["distance"])),
            "azimuth": float(spec["azimuth"] + rng.uniform(-jitter["azimuth"], jitter["azimuth"])),
            "elevation": float(spec["elevation"] + rng.uniform(-jitter["elevation"], jitter["elevation"]))}
