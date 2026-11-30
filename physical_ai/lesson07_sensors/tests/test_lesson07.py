"""Tests of lesson 07 (ours). They run against solution.py, or against exercise.py with PAI_TARGET=exercise.

Oracles: closed forms (ray-plane distance, the disk of a sphere, the beams that hit a wheel), pxr (Gf.Camera and a
USD camera prim), Newton's SensorCamera (float32, on the CPU; on cuda:0 in the gpu test) and MuJoCo's mj_multiRay
(float64, a second engine). The solution may use none of them: lesson.toml lists them under [forbid].
"""

import math

import numpy as np
import pytest

from physical_ai import course

helpers = course.sibling(__file__, "helpers")
Shape, Camera = helpers.Shape, helpers.Camera
EPS32 = float(np.finfo(np.float32).eps)
NEWTON_ERR = 64.0          # Newton works in float32: |depth error| * cos(incidence) / depth <= 64 eps.
                           # Measured 18.7 eps on the room (results.json depth.newton_cpu); grazing rays on a
                           # sphere lose digits in b^2 - c, so the error grows as 1 / cos(incidence).


def bootcamp_camera(width=640, height=480, vertical_aperture=None, h_offset=0.0, v_offset=0.0, rot=None, pos=None):
    """focalLength 50 and horizontalAperture 36, the numbers of the bootcamp camera (BOOT lab 1)."""
    va = 36.0 * height / width if vertical_aperture is None else vertical_aperture
    return Camera(50.0, 36.0, va, width, height, np.eye(3) if rot is None else rot,
                  np.zeros(3) if pos is None else pos, h_offset, v_offset)


def K_of(mod, cam):
    return mod.intrinsics(cam.focal_length, cam.horizontal_aperture, cam.vertical_aperture, cam.width, cam.height,
                          cam.h_offset, cam.v_offset)


def edge_pixels(ids: np.ndarray) -> np.ndarray:
    """Pixels with a 4-neighbor of another shape index: the outline of each shape."""
    e = np.zeros(ids.shape, bool)
    e[:-1] |= ids[:-1] != ids[1:]
    e[1:] |= ids[1:] != ids[:-1]
    e[:, :-1] |= ids[:, :-1] != ids[:, 1:]
    e[:, 1:] |= ids[:, 1:] != ids[:, :-1]
    return e


# ---------------------------------------------------------------- Ex 1: a pixel is a ray
def test_ex1_field_of_view_equals_gf_camera(mod):
    """HFOV of focal length 50 and aperture 36 is 39.5978 degrees; the vertical FOV follows the vertical aperture."""
    for va in (27.0, helpers.USD_DEFAULT_APERTURE[1]):
        K = mod.intrinsics(50.0, 36.0, va, 640, 480)
        gf_h, gf_v = helpers.gf_field_of_view(50.0, 36.0, va)
        assert K["hfov_deg"] == pytest.approx(gf_h, abs=1e-5)       # Gf keeps the apertures in float32
        assert K["vfov_deg"] == pytest.approx(gf_v, abs=1e-5)
    assert mod.intrinsics(50.0, 36.0, 27.0, 640, 480)["hfov_deg"] == pytest.approx(39.5978, abs=5e-5)


def test_ex1_rays_equal_newton_rays_of_a_usd_camera(mod):
    """Newton reads the lens and film of a USD camera prim and builds one ray per pixel (float32)."""
    cam = bootcamp_camera(64, 48, vertical_aperture=20.25, h_offset=1.2, v_offset=-0.8)
    ours = mod.camera_rays(K_of(mod, cam), cam.width, cam.height)
    theirs = helpers.newton_usd_rays(cam)
    theirs /= np.linalg.norm(theirs, axis=-1, keepdims=True)
    cosine = np.clip(np.einsum("ijk,ijk->ij", ours, theirs), -1.0, 1.0)
    assert ours.shape == (48, 64, 3)
    assert np.allclose(np.linalg.norm(ours, axis=-1), 1.0, atol=1e-12)
    assert np.arccos(cosine).max() < 1e-6                              # float32 directions: about 1e-7 rad


def test_ex1_project_returns_the_pixel_centers(mod):
    cam = bootcamp_camera(40, 30, vertical_aperture=25.0, h_offset=-2.0, v_offset=1.5)
    K = K_of(mod, cam)
    rays = mod.camera_rays(K, cam.width, cam.height).reshape(-1, 3)
    for depth in (0.3, 7.0):
        uv = mod.project(rays * depth, K)
        j, i = np.meshgrid(np.arange(cam.width) + 0.5, np.arange(cam.height) + 0.5)
        assert np.allclose(uv, np.stack([j.ravel(), i.ravel()], axis=1), atol=1e-9)
    behind = mod.project(np.array([[0.0, 0.0, 1.0], [0.1, 0.0, 0.0]]), K)
    assert np.isnan(behind).all()


def test_ex1_two_numbers_do_not_fix_the_vertical_view(mod):
    """Source pitfall: focal length and horizontal aperture fix only the horizontal view (BOOT lab 1)."""
    square = mod.intrinsics(50.0, 36.0, 27.0, 640, 480)
    default = mod.intrinsics(50.0, 36.0, helpers.USD_DEFAULT_APERTURE[1], 640, 480)
    assert square["fy"] == pytest.approx(square["fx"], rel=1e-12)
    assert default["fx"] == pytest.approx(square["fx"], rel=1e-12)
    assert default["fy"] / default["fx"] == pytest.approx((480 / 15.2908) / (640 / 36.0), rel=1e-12)
    small = mod.intrinsics(50.0, 36.0, helpers.USD_DEFAULT_APERTURE[1], 64, 48)
    rays = helpers.newton_usd_rays(bootcamp_camera(64, 48, vertical_aperture=helpers.USD_DEFAULT_APERTURE[1]))
    top, bottom = rays[0, 32], rays[-1, 32]                  # Newton's rays of the first and the last row
    span = math.atan2(top[1], -top[2]) - math.atan2(bottom[1], -bottom[2])
    assert span == pytest.approx(2.0 * math.atan((24.0 - 0.5) / small["fy"]), abs=1e-6)


# ---------------------------------------------------------------- Ex 2: the first surface along each ray
def test_ex2_floor_depth_is_the_ray_plane_distance(mod, rng):
    floor = [Shape("plane", (0.0, 0.0, 0.0))]
    for _ in range(5):
        pos = np.array([rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(0.5, 3.0)])
        target = pos + np.array([rng.uniform(-1, 1), rng.uniform(-1, 1), -rng.uniform(1.0, 3.0)])
        cam = bootcamp_camera(48, 36, rot=helpers.look_at(pos, target), pos=pos)
        out = mod.render(floor, cam)
        dirs = mod.camera_rays(K_of(mod, cam), cam.width, cam.height) @ cam.rot.T
        down = -dirs[..., 2]
        expected = np.where(down > 0.0, pos[2] / np.where(down > 0.0, down, 1.0), np.inf)
        assert np.array_equal(np.isfinite(out["depth"]), np.isfinite(expected))
        hit = np.isfinite(expected)
        assert np.allclose(out["depth"][hit], expected[hit], rtol=1e-12)
        cos_axis = mod.camera_rays(K_of(mod, cam), cam.width, cam.height)[..., 2] * -1.0
        assert np.allclose(out["forward"][hit], (expected * cos_axis)[hit], rtol=1e-12)


def test_ex2_equals_mujoco_on_random_scenes(mod, rng):
    """MuJoCo's mj_multiRay (float64) is the second engine: same first surface, same distance, also from inside."""
    for _ in range(4):
        scene = [Shape("plane", (0.0, 0.0, 0.0), (rng.uniform(2, 4), rng.uniform(2, 4)))]
        for _ in range(6):
            rot = helpers.rot_axis(rng.normal(size=3), rng.uniform(0, math.pi))
            pos = (rng.uniform(1.5, 5.0), rng.uniform(-2, 2), rng.uniform(0.2, 1.5))
            if rng.uniform() < 0.5:
                scene.append(Shape("box", pos, tuple(rng.uniform(0.1, 0.5, 3)), rot))
            else:
                scene.append(Shape("sphere", pos, (rng.uniform(0.1, 0.5),)))
        origin = np.array([0.0, 0.0, rng.uniform(0.3, 2.5)])
        dirs = rng.normal(size=(800, 3)) + np.array([2.0, 0.0, -0.3])
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        dist, ids = mod.cast(origin, dirs, scene, "all")
        mj_dist, mj_ids = helpers.mujoco_cast(scene, origin, dirs, "all")
        assert np.array_equal(ids, mj_ids)
        hit = ids >= 0
        assert np.allclose(dist[hit], mj_dist[hit], rtol=0, atol=1e-9)
        assert np.all(np.isinf(dist[~hit]))
        for shape in scene[1:]:                                       # a ray from inside sees the far side
            dist, ids = mod.cast(shape.pos, dirs, scene, "all")
            mj_dist, mj_ids = helpers.mujoco_cast(scene, shape.pos, dirs, "all")
            assert np.all(ids >= 0) and np.array_equal(ids, mj_ids)
            assert np.allclose(dist, mj_dist, rtol=0, atol=1e-9)


def test_ex2_a_sphere_covers_its_disk(mod):
    """A sphere of radius r at distance z on the axis covers a disk of radius f r / sqrt(z^2 - r^2) pixels."""
    cam = bootcamp_camera(320, 240)
    f = K_of(mod, cam)["fx"]
    for r, z in ((0.2, 3.0), (0.5, 4.0), (0.1, 1.0)):
        out = mod.render([Shape("sphere", (0.0, 0.0, -z), (r,))], cam)
        count = int((out["ids"] == 0).sum())
        R = f * r / math.sqrt(z * z - r * r)
        half_diagonal = math.sqrt(0.5)          # a pixel center inside R lies within R + 0.71 of any of its points
        assert math.pi * (R - half_diagonal) ** 2 <= count <= math.pi * (R + half_diagonal) ** 2


def assert_newton_agrees(mod, ours: dict, depth: np.ndarray, forward: np.ndarray, ids: np.ndarray, scene, cam):
    """Same shape index except on outlines; depth within the float32 error, which grows as 1 / cos(incidence)."""
    differ = ours["ids"] != ids
    assert differ.sum() <= 0.002 * differ.size
    assert np.all(edge_pixels(ours["ids"])[differ])
    same = ~differ & (ours["ids"] >= 0)
    dirs = (mod.camera_rays(K_of(mod, cam), cam.width, cam.height).reshape(-1, 3) @ cam.rot.T)[same.ravel()]
    points = cam.pos + ours["depth"][same][:, None] * dirs
    cos_inc = np.abs(np.einsum("ij,ij->i", helpers.surface_normals(scene, points, ours["ids"][same]), dirs))
    for theirs, key in ((depth, "depth"), (forward, "forward")):
        rel = np.abs(theirs[same] - ours[key][same]) / ours[key][same]
        assert np.all(rel * cos_inc <= NEWTON_ERR * EPS32)


def test_ex2_newton_camera_agrees(mod):
    """Newton's SensorCamera on the CPU is the first engine (float32)."""
    scene, cam = helpers.room_scene(), helpers.room_camera(160, 120)
    theirs = helpers.newton_render(scene, cam, "cpu")
    assert_newton_agrees(mod, mod.render(scene, cam), theirs["depth"][0], theirs["forward"][0], theirs["ids"][0],
                         scene, cam)


def test_ex2_a_camera_sees_visuals_not_colliders(mod):
    """A box with a visual only and a box with a collider only, side by side in front of the camera."""
    scene = [Shape("box", (-0.6, 0.0, -4.0), (0.4, 0.4, 0.4), collision=False, label="poster"),
             Shape("box", (0.6, 0.0, -4.0), (0.4, 0.4, 0.4), visual=False, label="barrier")]
    cam = bootcamp_camera(64, 48)
    assert set(np.unique(mod.render(scene, cam)["ids"])) == {-1, 0}
    assert set(np.unique(mod.render(scene, cam, "collision")["ids"])) == {-1, 1}
    assert set(np.unique(mod.render(scene, cam, "all")["ids"])) == {-1, 0, 1}
    assert set(np.unique(helpers.newton_render(scene, cam, "cpu")["ids"])) == {-1, 0}   # Newton renders visuals


# ---------------------------------------------------------------- Ex 3: a lidar scan
def test_ex3_ranges_follow_rep_117(mod):
    wall = [Shape("box", (2.0, 0.0, 0.5), (1.0, 3.0, 0.5))]           # front face at x = 1.0
    angles, ranges = mod.scan(wall, (0.0, 0.0, 0.5), 0.0, 8, 0.1, 10.0)
    assert np.allclose(angles, -math.pi + np.arange(8) * math.pi / 4, atol=1e-15)
    k0 = int(np.argmin(np.abs(angles)))
    assert ranges[k0] == pytest.approx(1.0, abs=1e-12)
    assert ranges[0] == math.inf                                        # the beam behind: no surface
    assert mod.scan(wall, (0.0, 0.0, 0.5), 0.0, 8, 1.5, 10.0)[1][k0] == -math.inf    # nearer than range_min
    assert mod.scan(wall, (0.0, 0.0, 0.5), 0.0, 8, 0.1, 0.5)[1][k0] == math.inf      # beyond range_max
    turned = mod.scan(wall, (0.0, 0.0, 0.5), math.pi / 4, 8, 0.1, 10.0)[1]
    assert turned[int(np.argmin(np.abs(angles + math.pi / 4)))] == pytest.approx(1.0, abs=1e-12)


def test_ex3_physics_lidar_and_camera_lidar_see_other_surfaces(mod):
    """A PhysX lidar hits colliders; an RTX lidar hits what a camera renders. MuJoCo geom groups are the oracle."""
    scene = helpers.room_scene()
    labels = {s.label: k for k, s in enumerate(scene)}
    origin = np.array([0.6, 0.0, 0.5])
    n = 720
    for surfaces, sees, misses in (("collision", "barrier", "poster"), ("visual", "poster", "barrier")):
        angles, ranges = mod.scan(scene, origin, 0.0, n, 0.05, 30.0, surfaces)
        dirs = np.stack([np.cos(angles), np.sin(angles), np.zeros(n)], axis=1)
        mj_dist, mj_ids = helpers.mujoco_cast(scene, origin, dirs, surfaces)
        assert np.allclose(np.where(np.isfinite(ranges), ranges, -1.0), np.where(np.isfinite(mj_dist), mj_dist, -1.0),
                           rtol=0, atol=1e-9)
        assert labels[sees] in set(mj_ids) and labels[misses] not in set(mj_ids)
        behind = labels["cabinet"] in set(mod.cast(origin, dirs, scene, surfaces)[1])
        assert behind == (surfaces == "collision")         # the cabinet stands behind the poster


@pytest.mark.parametrize("h", [0.02, 0.06, 0.10, 0.14, 0.19, 0.30])
def test_ex3_a_low_lidar_sees_its_own_wheels(mod, h):
    """Closed form: the horizontal plane at height h cuts a wheel of radius r if |h - r| < r."""
    r = 0.1
    origin, robot = helpers.robot_parts(h, r)
    _, ranges = mod.scan(robot, origin, 0.0, 360, 0.05, 10.0)
    wheels = [tuple(s.pos[:2]) for s in robot if s.label == "robot_wheel"]
    assert int(np.isfinite(ranges).sum()) == helpers.wheel_beams(h, 360, wheels, r)
    if h > 2 * r + 0.05:
        assert np.all(ranges == math.inf)


# ---------------------------------------------------------------- GPU: many worlds in one render call
@pytest.mark.gpu
def test_gpu_many_worlds_give_the_cpu_image(mod):
    """1024 copies of the room in one render call on cuda:0: every copy gives the image of our CPU caster."""
    scene, cam = helpers.room_scene(), helpers.room_camera(160, 120)
    gpu = helpers.newton_render(scene, cam, "cuda:0", worlds=1024)
    assert np.array_equal(gpu["ids"], np.broadcast_to(gpu["ids"][0], gpu["ids"].shape))
    assert np.array_equal(gpu["depth"], np.broadcast_to(gpu["depth"][0], gpu["depth"].shape))
    assert_newton_agrees(mod, mod.render(scene, cam), gpu["depth"][0], gpu["forward"][0], gpu["ids"][0], scene, cam)
