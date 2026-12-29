# SPDX-License-Identifier: Apache-2.0
"""The frame chain: round trips, hand cases, the ground homography, and the link to ../geometry.py."""

import math

import numpy as np
import pytest

from integrations.policy_api import geometry as g
from integrations.policy_api.cv import camera as c

INTR = c.Intrinsics(1100.0, 1100.0, 652.5, 352.7, (-0.12, 0.03, 0.001, -0.0005, 0.0))


def test_se3_inverse_and_composition():
    rng = np.random.default_rng(0)
    a = c.se3(c.rot_z(0.3) @ c.rot_x(-0.2) @ c.rot_y(0.1), (1.0, -2.0, 0.5))
    b = c.se3(c.rot_y(0.7), (0.2, 0.0, 3.0))
    np.testing.assert_allclose(c.se3_inv(a) @ a, np.eye(4), atol=1e-12)
    np.testing.assert_allclose(c.se3_inv(a), np.linalg.inv(a), atol=1e-12)
    p = rng.normal(size=(5, 3))
    np.testing.assert_allclose(c.apply(a @ b, p), c.apply(a, c.apply(b, p)), atol=1e-12)
    np.testing.assert_allclose(c.apply(c.se3_inv(a @ b), c.apply(a @ b, p)), p, atol=1e-12)


def test_level_camera_axes_by_hand():
    t_mc = c.camera_mount(height=1.5, pitch=0.0)
    r = t_mc[:3, :3]
    np.testing.assert_allclose(r[:, 2], [1, 0, 0], atol=1e-15)   # optical axis = machine forward
    np.testing.assert_allclose(r[:, 0], [0, -1, 0], atol=1e-15)  # image right = machine right (-y)
    np.testing.assert_allclose(r[:, 1], [0, 0, -1], atol=1e-15)  # image down = machine down
    assert np.linalg.det(r) == pytest.approx(1.0)


def test_pitched_camera_center_ray_hits_h_over_tan_pitch():
    h, pitch = 2.0, math.radians(30.0)
    intr = c.Intrinsics(640.0, 640.0, 640.0, 360.0)
    p = c.pixel_to_world(intr, c.camera_mount(h, pitch), 640.0, 360.0)
    np.testing.assert_allclose(p, [h / math.tan(pitch), 0.0, 0.0], atol=1e-12)


def test_distortion_round_trip_and_opencv():
    cv2 = pytest.importorskip("cv2")
    rng = np.random.default_rng(1)
    xn, yn = rng.uniform(-0.6, 0.6, 50), rng.uniform(-0.35, 0.35, 50)
    xd, yd = c.distort(xn, yn, INTR.dist)
    x2, y2 = c.undistort(xd, yd, INTR.dist)
    np.testing.assert_allclose(x2, xn, atol=1e-9)
    np.testing.assert_allclose(y2, yn, atol=1e-9)
    pts = np.stack([xn, yn, np.ones_like(xn)], 1)
    uv_cv, _ = cv2.projectPoints(pts, np.zeros(3), np.zeros(3), INTR.K, np.array(INTR.dist))
    np.testing.assert_allclose(c.project(INTR, pts), uv_cv[:, 0], atol=1e-9)


@pytest.mark.parametrize("yaw", [0.0, 0.8, -2.5])
def test_world_pixel_world_round_trip(yaw):
    t_wc = c.machine_pose(12.0, -4.0, yaw) @ c.camera_mount(1.8, math.radians(12.0), forward=1.2, left=0.3,
                                                            yaw=0.05, roll=0.02)
    rng = np.random.default_rng(2)
    u, v = rng.uniform(0, 1280, 40), rng.uniform(450, 720, 40)
    p = c.pixel_to_world(INTR, t_wc, u, v)
    assert np.all(np.isfinite(p))
    np.testing.assert_allclose(p[:, 2], 0.0, atol=1e-9)
    uv = c.world_to_pixel(INTR, t_wc, p)
    np.testing.assert_allclose(uv[:, 0], u, atol=1e-6)
    np.testing.assert_allclose(uv[:, 1], v, atol=1e-6)


def test_above_horizon_is_nan_and_horizon_row_matches_geometry():
    intr = c.Intrinsics(700.0, 700.0, 640.0, 360.0)
    pitch = math.radians(5.0)
    t_wc = c.camera_mount(2.0, pitch)
    vh = c.horizon_row(intr, t_wc, 640.0)
    assert vh == pytest.approx(g.horizon_row(g.Camera(700.0, 640.0, 360.0, 2.0, pitch)))
    assert np.isnan(c.pixel_to_world(intr, t_wc, 640.0, vh - 1.0)).all()
    assert np.isfinite(c.pixel_to_world(intr, t_wc, 640.0, vh + 1.0)).all()


def test_chain_equals_geometry_module():
    """../geometry.py uses ground axes X right, Y forward; the machine frame has x forward, y left."""
    cam = g.Camera(f=900.0, cx=640.0, cy=360.0, height=1.6, pitch=math.radians(14.0))
    intr = c.Intrinsics(cam.f, cam.f, cam.cx, cam.cy)
    u, v = np.array([100.0, 640.0, 1200.0]), np.array([700.0, 600.0, 500.0])
    xg, yg = g.pixel_to_ground(cam, u, v)
    p = c.pixel_to_world(intr, c.camera_mount(cam.height, cam.pitch), u, v)
    np.testing.assert_allclose(p[:, 0], yg, rtol=1e-12)
    np.testing.assert_allclose(p[:, 1], -xg, rtol=1e-12, atol=1e-12)


def test_ground_homography_equals_chain_without_distortion():
    intr = c.Intrinsics(1000.0, 1000.0, 640.0, 360.0)
    t_wc = c.machine_pose(3.0, 1.0, 0.4) @ c.camera_mount(2.2, math.radians(18.0), forward=0.5)
    u, v = np.array([10.0, 640.0, 1270.0, 900.0]), np.array([710.0, 500.0, 420.0, 650.0])
    np.testing.assert_allclose(c.ipm(intr, t_wc, u, v), c.pixel_to_world(intr, t_wc, u, v)[:, :2], atol=1e-9)
    hmat = c.ground_homography(intr, t_wc)
    q = hmat @ np.array([20.0, 4.0, 1.0])
    uv = c.world_to_pixel(intr, t_wc, [[20.0, 4.0, 0.0]])[0]
    np.testing.assert_allclose(q[:2] / q[2], uv, atol=1e-9)


def test_birdseye_puts_a_ground_mark_at_its_world_cell():
    cv2 = pytest.importorskip("cv2")
    intr = c.Intrinsics(800.0, 800.0, 320.0, 240.0)
    t_wc = c.camera_mount(2.0, math.radians(25.0))
    img = np.zeros((480, 640), np.uint8)
    uv = c.world_to_pixel(intr, t_wc, [[6.0, -1.0, 0.0]])[0]      # 6 m ahead, 1 m right
    cv2.circle(img, (int(round(uv[0])), int(round(uv[1]))), 4, 255, -1)
    top = c.birdseye(img, intr, t_wc, fwd_range=(2.0, 10.0), left_range=(-4.0, 4.0), m_per_px=0.02)
    i, j = np.unravel_index(np.argmax(cv2.GaussianBlur(top.astype(np.float32), (9, 9), 0)), top.shape)
    assert 10.0 - i * 0.02 == pytest.approx(6.0, abs=0.12)    # forward
    assert 4.0 - j * 0.02 == pytest.approx(-1.0, abs=0.06)    # left (negative = right)


def test_prototype_cell_reproduces_its_printed_output():
    """Cell 16 printed 'Target pile at (-2.33m, -5.47m)' for the box center (1027.11, 201.98) of sns_img1."""
    x, y = c.prototype_cell(1027.1100463867188, 201.9834976196289)
    assert (round(x, 2), round(y, 2)) == (-2.33, -5.47)
    fwd, left = c.corrected_cell(1027.1100463867188, 201.9834976196289)
    assert fwd == pytest.approx(-y) and -left == pytest.approx(-x)   # same numbers, both signs flipped


def test_resize_makes_pixels_non_square():
    native = c.Intrinsics(1000.0, 1000.0, 639.5, 359.5)
    r = native.resized(1460 / 1280, 659 / 720)
    assert r.fx / r.fy == pytest.approx((1460 / 1280) / (659 / 720))
    assert r.cx == pytest.approx(1460 / 2 - 0.5) and r.cy == pytest.approx(659 / 2 - 0.5)


def test_box_center_maps_farther_than_bottom_center():
    intr = c.Intrinsics(1000.0, 1000.0, 640.0, 360.0)
    t_wc = c.camera_mount(2.0, math.radians(10.0))
    box = (500.0, 420.0, 780.0, 560.0)
    pc = c.pixel_to_world(intr, t_wc, *c.box_ground_points(box, "center"))
    pb = c.pixel_to_world(intr, t_wc, *c.box_ground_points(box))
    assert pc[0] > pb[0]
