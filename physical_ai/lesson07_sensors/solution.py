"""Lesson 07, sensors: our solution (ours).

A depth pixel and a lidar beam are both one ray. The sensor reports the distance along the ray to the first surface
that it can see. Ex 1 turns a USD camera into one ray per pixel, Ex 2 finds the first surface of each ray, Ex 3
casts the rays of a lidar and writes the ranges as ROS REP 117 asks.

NumPy only: lesson 08 loads this module in the pixi environment pora. The tests compare it with pxr (Gf.Camera),
Newton (SensorCamera) and MuJoCo (mj_multiRay).
"""

from __future__ import annotations

import math

import numpy as np

from physical_ai import course

helpers = course.sibling(__file__, "helpers")

T_MIN = 1e-9      # a hit closer than this to the ray origin does not count (the origin itself)


# ---------------------------------------------------------------- Ex 1: a pixel is a ray
def intrinsics(focal_length: float, horizontal_aperture: float, vertical_aperture: float, width: int, height: int,
               h_offset: float = 0.0, v_offset: float = 0.0) -> dict:
    """Pinhole numbers of a USD camera for an image of width x height pixels.

    Lens and film share one unit (tenths of a scene unit in USD), so only their ratios matter.
    Image coordinates: u to the right, v down, pixel (row i, column j) has its center at (j + 0.5, i + 0.5).
    A film offset moves the window on the film: a positive horizontal offset moves the principal point left.
    """
    fx = width * focal_length / horizontal_aperture
    fy = height * focal_length / vertical_aperture
    cx = 0.5 * width - width * h_offset / horizontal_aperture
    cy = 0.5 * height + height * v_offset / vertical_aperture
    return {"fx": fx, "fy": fy, "cx": cx, "cy": cy,
            "hfov_deg": math.degrees(2.0 * math.atan(0.5 * horizontal_aperture / focal_length)),
            "vfov_deg": math.degrees(2.0 * math.atan(0.5 * vertical_aperture / focal_length))}


def camera_rays(K: dict, width: int, height: int) -> np.ndarray:
    """Unit ray direction of each pixel center in the camera frame (look along -Z, +Y up): shape (H, W, 3)."""
    u, v = np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5)
    d = np.stack([(u - K["cx"]) / K["fx"], -(v - K["cy"]) / K["fy"], -np.ones_like(u)], axis=-1)
    return d / np.linalg.norm(d, axis=-1, keepdims=True)


def project(points: np.ndarray, K: dict) -> np.ndarray:
    """Image coordinates (u, v) of points in the camera frame, shape (N, 2). NaN for a point not in front."""
    p = np.asarray(points, float).reshape(-1, 3)
    ahead = -p[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = K["cx"] + K["fx"] * p[:, 0] / ahead
        v = K["cy"] - K["fy"] * p[:, 1] / ahead
    out = np.stack([u, v], axis=1)
    out[ahead <= 0.0] = np.nan
    return out


# ---------------------------------------------------------------- Ex 2: the first surface along each ray
def _hit_plane(o: np.ndarray, d: np.ndarray, s) -> np.ndarray:
    n = s.rot[:, 2]
    dn = d @ n
    with np.errstate(divide="ignore", invalid="ignore"):
        t = ((s.pos - o) @ n) / dn
    t = np.where((dn < 0.0) & (t > T_MIN), t, np.inf)  # one-sided: only rays from the side of the normal
    p = o + np.where(np.isfinite(t), t, 0.0)[:, None] * d - s.pos
    half = (s.size + (0.0, 0.0))[:2]
    for axis, h in enumerate(half):
        if h > 0.0:
            t = np.where(np.abs(p @ s.rot[:, axis]) <= h, t, np.inf)
    return t


def _hit_sphere(o: np.ndarray, d: np.ndarray, s) -> np.ndarray:
    oc = o - s.pos
    b = np.einsum("ij,ij->i", d, oc)
    c = np.einsum("ij,ij->i", oc, oc) - s.size[0] ** 2
    disc = b * b - c
    root = np.sqrt(np.maximum(disc, 0.0))
    near, far = -b - root, -b + root
    t = np.where(near > T_MIN, near, far)                # from inside a sphere the ray sees the far side
    return np.where((disc >= 0.0) & (t > T_MIN), t, np.inf)


def _hit_box(o: np.ndarray, d: np.ndarray, s) -> np.ndarray:
    lo = (o - s.pos) @ s.rot                             # ray in the box frame
    ld = d @ s.rot
    h = np.asarray(s.size)
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = (-h - lo) / ld
        t2 = (h - lo) / ld
    parallel = ld == 0.0
    outside = parallel & (np.abs(lo) > h)
    t1 = np.where(parallel, -np.inf, t1)
    t2 = np.where(parallel, np.inf, t2)
    t_near = np.max(np.minimum(t1, t2), axis=1)
    t_far = np.min(np.maximum(t1, t2), axis=1)
    t = np.where(t_near > T_MIN, t_near, t_far)
    ok = (t_near <= t_far) & (t > T_MIN) & ~outside.any(axis=1)
    return np.where(ok, t, np.inf)


HIT = {"plane": _hit_plane, "sphere": _hit_sphere, "box": _hit_box}


def cast(origins: np.ndarray, directions: np.ndarray, scene: list, surfaces: str = "visual"
         ) -> tuple[np.ndarray, np.ndarray]:
    """The first surface along each ray: (distance (N,), shape index (N,)). No hit: distance +inf, index -1.

    origins: one origin (3,) for all rays, or one per ray (N, 3). directions: (N, 3), unit length.
    surfaces: "visual" (a camera sees shapes with a visual), "collision" (a physics query hits colliders), "all".
    A ray that starts inside a sphere or a box sees its far side. A plane is hit only from its front side.
    """
    d = np.asarray(directions, float).reshape(-1, 3)
    o = np.broadcast_to(np.asarray(origins, float), d.shape).reshape(-1, 3)
    best = np.full(d.shape[0], np.inf)
    index = np.full(d.shape[0], -1, dtype=np.int64)
    use = helpers.mask_of(scene, surfaces)
    for k, shape in enumerate(scene):
        if not use[k]:
            continue
        t = HIT[shape.kind](o, d, shape)
        closer = t < best
        best[closer] = t[closer]
        index[closer] = k
    return best, index


def render(scene: list, cam, surfaces: str = "visual") -> dict:
    """Depth images of a camera (helpers.Camera): {"depth", "forward", "ids"}, each (H, W).

    depth    distance along the ray of each pixel (Newton: depth); +inf where the ray hits nothing
    forward  distance along the optical axis (Newton: forward depth) = depth * cos(angle to the axis)
    ids      shape index of the first surface, -1 where the ray hits nothing
    """
    K = intrinsics(cam.focal_length, cam.horizontal_aperture, cam.vertical_aperture, cam.width, cam.height,
                   cam.h_offset, cam.v_offset)
    d_cam = camera_rays(K, cam.width, cam.height).reshape(-1, 3)
    dist, ids = cast(cam.pos, d_cam @ cam.rot.T, scene, surfaces)
    shape = (cam.height, cam.width)
    return {"depth": dist.reshape(shape), "forward": (dist * -d_cam[:, 2]).reshape(shape), "ids": ids.reshape(shape)}


# ---------------------------------------------------------------- Ex 3: a lidar scan
def scan(scene: list, origin, yaw: float, n_beams: int, range_min: float, range_max: float,
         surfaces: str = "collision") -> tuple[np.ndarray, np.ndarray]:
    """A planar lidar at `origin` with heading `yaw`: (angles (n,), ranges (n,)) in the frame of the sensor.

    Beam k has the angle -pi + k * 2 pi / n (the angle_min and angle_increment of sensor_msgs/LaserScan).
    Ranges follow ROS REP 117: no surface or a surface beyond range_max: +inf. A surface nearer than range_min: -inf.
    """
    angles = -math.pi + np.arange(n_beams) * (2.0 * math.pi / n_beams)
    world = yaw + angles
    dirs = np.stack([np.cos(world), np.sin(world), np.zeros(n_beams)], axis=1)
    dist, _ = cast(np.asarray(origin, float), dirs, scene, surfaces)
    ranges = np.where(dist > range_max, np.inf, dist)
    ranges = np.where(dist < range_min, -np.inf, ranges)
    return angles, ranges
