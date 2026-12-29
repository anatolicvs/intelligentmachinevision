# SPDX-License-Identifier: Apache-2.0
"""Ground-plane geometry against an independent ray-plane intersection and finite differences."""

import dataclasses
import math

import numpy as np
import pytest

from integrations.policy_api import geometry as g

CAM = g.Camera(f=700.0, cx=640.0, cy=360.0, height=2.0, pitch=math.radians(20.0))
PIX = [(640.0, 600.0), (100.0, 700.0), (1200.0, 450.0), (640.0, 360.0)]


def ray_plane(cam, u, v):
    """Independent route: rotate the camera ray into ground axes with a rotation matrix, intersect Z = 0."""
    t = cam.pitch
    # Camera axes in ground coordinates, built from a rotation about the ground X axis.
    rx = np.array([[1, 0, 0], [0, math.cos(-t), -math.sin(-t)], [0, math.sin(-t), math.cos(-t)]])
    level = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]])     # columns: camera x, y, z of a level camera
    m = rx @ level                                              # camera -> ground
    d = m @ np.array([(u - cam.cx) / cam.f, (v - cam.cy) / cam.f, 1.0])
    s = -cam.height / d[2]
    return s * d[0], s * d[1]


@pytest.mark.parametrize("u,v", PIX)
def test_pixel_to_ground_matches_ray_plane(u, v):
    x, y = g.pixel_to_ground(CAM, u, v)
    xr, yr = ray_plane(CAM, u, v)
    assert float(x) == pytest.approx(xr, rel=1e-12, abs=1e-12)
    assert float(y) == pytest.approx(yr, rel=1e-12)


def test_center_row_distance_is_h_over_tan_pitch():
    _, y = g.pixel_to_ground(CAM, CAM.cx, CAM.cy)
    assert float(y) == pytest.approx(CAM.height / math.tan(CAM.pitch))


def test_round_trip_through_projection():
    u = np.array([p[0] for p in PIX])
    v = np.array([p[1] for p in PIX])
    x, y = g.pixel_to_ground(CAM, u, v)
    u2, v2 = g.ground_to_pixel(CAM, x, y)
    np.testing.assert_allclose(u2, u, atol=1e-9)
    np.testing.assert_allclose(v2, v, atol=1e-9)


def test_horizon():
    vh = g.horizon_row(CAM)
    assert np.isnan(g.pixel_to_ground(CAM, 640.0, vh - 1.0)[1])
    assert np.isfinite(g.pixel_to_ground(CAM, 640.0, vh + 1.0)[1])


def test_assumed_camera_puts_horizon_above_the_image():
    cam = g.Camera.assumed(1280, 720)            # f = 640, 30 degrees down
    assert cam.f == pytest.approx(640.0)
    assert g.horizon_row(cam) == pytest.approx(360 - 640 * math.tan(math.radians(30)))
    assert g.horizon_row(cam) < 0                # so a frame that shows sky contradicts this camera


@pytest.mark.parametrize("u,v", PIX)
@pytest.mark.parametrize("field,key", [("height", "h"), ("pitch", "pitch"), ("f", "f")])
def test_jacobian_matches_finite_differences(u, v, field, key):
    jac = g.ground_jacobian(CAM, u, v)
    step = {"height": 1e-6, "pitch": 1e-7, "f": 1e-4}[field]
    hi = dataclasses.replace(CAM, **{field: getattr(CAM, field) + step})
    lo = dataclasses.replace(CAM, **{field: getattr(CAM, field) - step})
    for k, axis in (("X", 0), ("Y", 1)):
        fd = (float(g.pixel_to_ground(hi, u, v)[axis]) - float(g.pixel_to_ground(lo, u, v)[axis])) / (2 * step)
        assert float(jac[f"d{k}_d{key}"]) == pytest.approx(fd, rel=1e-5, abs=1e-6)


@pytest.mark.parametrize("u,v", PIX)
def test_prototype_map_flips_both_signs(u, v):
    x, y = g.pixel_to_ground(CAM, u, v)
    xp, yp = g.prototype_pixel_to_world(u, v, CAM.f, CAM.cx, CAM.cy, CAM.height, CAM.pitch)
    assert xp == pytest.approx(-float(x), abs=1e-12)
    assert yp == pytest.approx(-float(y))
    assert yp < 0                                # a point in front of the camera comes out behind it


def test_sensitivity_grid_shape_and_monotone_in_height():
    rows = [500, 600, 700]
    grid = g.sensitivity_grid(1280, 720, rows, heights=(1.5, 3.0), pitches_deg=(30,), hfovs_deg=(90,))
    assert len(grid) == 2
    a, b = grid
    for ya, yb in zip(a["forward_m"], b["forward_m"]):
        assert yb == pytest.approx(ya * 2.0)    # Y is proportional to h
