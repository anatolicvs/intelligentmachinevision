"""Lesson 07, sensors: your scaffold.

Fill in each function. Each one raises NotImplementedError until you do.
Check your work (from the repository root):
  pixi run --frozen -e pora python physical_ai/check.py run --lesson 07
Read README.md of this folder first. The functions match solution.py one to one.
Use NumPy only: lesson 08 loads the solution of this lesson in the environment pora (no Newton, no pxr).
Do not call Newton, Warp, MuJoCo or pxr here: the tests use them as the independent oracles (lesson.toml, [forbid]).
"""

from __future__ import annotations

import math  # noqa: F401

import numpy as np  # noqa: F401

from physical_ai import course

helpers = course.sibling(__file__, "helpers")


# ---------------------------------------------------------------- Ex 1: a pixel is a ray
def intrinsics(focal_length: float, horizontal_aperture: float, vertical_aperture: float, width: int, height: int,
               h_offset: float = 0.0, v_offset: float = 0.0) -> dict:
    """Ex 1: the pinhole numbers of a USD camera for an image of width x height pixels.

    Return {"fx", "fy", "cx", "cy", "hfov_deg", "vfov_deg"}.
      fx, fy     focal length in pixels: image size times focal_length / aperture, for each axis on its own
      cx, cy     principal point in pixels. Image coordinates: u right, v down; the center of pixel (row i,
                 column j) is (j + 0.5, i + 0.5). Without offsets the principal point is the image center.
                 A film offset moves the window on the film: cx = W/2 - W * h_offset / horizontal_aperture,
                 cy = H/2 + H * v_offset / vertical_aperture.
      hfov_deg   full horizontal field of view in degrees, from the horizontal aperture (no offset)
      vfov_deg   full vertical field of view in degrees, from the vertical aperture
    """
    raise NotImplementedError("lesson 07, Ex 1: intrinsics")


def camera_rays(K: dict, width: int, height: int) -> np.ndarray:
    """Ex 1: the unit direction of the ray through each pixel center, in the camera frame. Shape (H, W, 3).

    Camera frame of USD and Newton: the camera looks along -Z, +Y is up in the image, +X is right.
    Image v grows downward, camera y grows upward.
    """
    raise NotImplementedError("lesson 07, Ex 1: camera_rays")


def project(points: np.ndarray, K: dict) -> np.ndarray:
    """Ex 1: image coordinates (u, v) of points given in the camera frame, shape (N, 2).

    The inverse of camera_rays: project(a point on the ray of pixel (i, j)) == (j + 0.5, i + 0.5).
    A point that is not in front of the camera (z >= 0) gives (nan, nan).
    """
    raise NotImplementedError("lesson 07, Ex 1: project")


# ---------------------------------------------------------------- Ex 2: the first surface along each ray
def cast(origins: np.ndarray, directions: np.ndarray, scene: list, surfaces: str = "visual"
         ) -> tuple[np.ndarray, np.ndarray]:
    """Ex 2: the first surface along each ray. Return (distance (N,), shape index (N,)).

    origins     one origin (3,) for all rays, or one origin per ray (N, 3)
    directions  (N, 3) unit vectors
    scene       a list of helpers.Shape: kinds "plane", "sphere", "box" (see helpers.py for the sizes)
    surfaces    which shapes the sensor can hit: helpers.mask_of(scene, surfaces) gives the flags
    No hit: distance +inf and index -1. A hit at a distance of 1e-9 or less does not count.
    A plane is hit only by a ray that comes from the side of its normal (rot[:, 2]); its size limits it.
    A ray that starts inside a sphere or a box hits the far side.
    """
    raise NotImplementedError("lesson 07, Ex 2: cast")


def render(scene: list, cam, surfaces: str = "visual") -> dict:
    """Ex 2: the images of a camera (helpers.Camera). Return {"depth", "forward", "ids"}, each (H, W).

    depth    distance along the ray of each pixel; +inf where the ray hits nothing
    forward  distance along the optical axis: depth times the cosine of the angle between the ray and -Z
    ids      shape index of the first surface; -1 where the ray hits nothing
    Use intrinsics(), camera_rays() and cast(). cam.rot turns camera directions into world directions.
    """
    raise NotImplementedError("lesson 07, Ex 2: render")


# ---------------------------------------------------------------- Ex 3: a lidar scan
def scan(scene: list, origin, yaw: float, n_beams: int, range_min: float, range_max: float,
         surfaces: str = "collision") -> tuple[np.ndarray, np.ndarray]:
    """Ex 3: a planar 360-degree lidar at `origin` with heading `yaw`. Return (angles (n,), ranges (n,)).

    angles   in the sensor frame: beam k has -pi + k * 2 pi / n_beams (angle_min, angle_increment of LaserScan)
    beams    horizontal in the world: direction (cos(yaw + angle), sin(yaw + angle), 0)
    ranges   ROS REP 117: no surface, or a surface beyond range_max: +inf; a surface nearer than range_min: -inf;
             else the distance.
    A PhysX lidar hits colliders, so the default is surfaces="collision".
    """
    raise NotImplementedError("lesson 07, Ex 3: scan")
