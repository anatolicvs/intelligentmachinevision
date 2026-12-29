"""Tests of the RoboSplat lesson (ours). No data files and no GPU needed.

Run in either environment, from the repository root:
  python -m pytest imitation_learning/robosplat/tests -q
The MuJoCo tests skip where mujoco is missing (the GPU environment); the torch tests skip where torch is missing.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from imitation_learning.robosplat import cameras, pins, report, textures
from imitation_learning.robosplat import kinematics as K


# ---- geometry ----------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("yaw", [-3.0, -1.0, -0.2, 0.0, 0.5, 1.6, 3.1])
def test_fold_yaw_is_equivalent_and_near(yaw):
    ref = 0.3
    f = K.fold_yaw(yaw, ref, 4)
    assert abs(f - ref) <= math.pi / 4 + 1e-9
    k = (f - yaw) / (math.pi / 2)
    assert abs(k - round(k)) < 1e-9  # a multiple of 90 degrees away: the same cube


def test_rotvec_inverts_axis_angle():
    rng = np.random.default_rng(0)
    for _ in range(20):
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        ang = rng.uniform(0.01, 3.0)
        Kx = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
        R = np.eye(3) + math.sin(ang) * Kx + (1 - math.cos(ang)) * Kx @ Kx
        assert np.allclose(K.rotvec(R), axis * ang, atol=1e-7)


def test_min_jerk_ends_at_one_and_rises():
    s = K.min_jerk(10)
    assert len(s) == 10 and abs(s[-1] - 1) < 1e-12 and np.all(np.diff(s) > 0)


def test_lookat_frame_is_a_rotation_that_looks_at_the_point():
    spec = {"lookat": (0.2, -0.1, 0.05), "distance": 0.7, "azimuth": 130.0, "elevation": -40.0}
    T = cameras.lookat_frame(**spec)
    assert np.allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), atol=1e-12)
    assert abs(np.linalg.det(T[:3, :3]) - 1) < 1e-12
    p = np.linalg.inv(T) @ np.array([*spec["lookat"], 1.0])  # the look-at point in the camera frame
    assert np.allclose(p[:2], 0, atol=1e-12) and abs(p[2] - spec["distance"]) < 1e-12
    Kp = cameras.intrinsics(pins.FOVY, 128)
    assert np.allclose((Kp @ p[:3] / p[2])[:2], 64.0)  # it projects to the image centre


def test_lookat_frame_matches_mujoco_free_camera():
    mujoco = pytest.importorskip("mujoco")
    m = mujoco.MjModel.from_xml_string("<mujoco><worldbody><geom size='.1'/></worldbody></mujoco>")
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    scn = mujoco.MjvScene(m, maxgeom=10)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    spec = {"lookat": (0.25, 0.05, 0.1), "distance": 0.6, "azimuth": 70.0, "elevation": -30.0}
    cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = spec["lookat"], 0.6, 70.0, -30.0
    mujoco.mjv_updateScene(m, d, mujoco.MjvOption(), None, cam, mujoco.mjtCatBit.mjCAT_ALL, scn)
    # Mono rendering uses the mean of the two eye cameras (mjv_averageCamera).
    pos = (np.array(scn.camera[0].pos) + np.array(scn.camera[1].pos)) / 2
    T = cameras.lookat_frame(**spec)
    assert np.allclose(pos, T[:3, 3], atol=1e-6)
    assert np.allclose(scn.camera[0].forward, T[:3, 2], atol=1e-6)
    assert np.allclose(scn.camera[0].up, -T[:3, 1], atol=1e-6)


def test_ik_reaches_a_reachable_pose_of_a_three_link_arm():
    mujoco = pytest.importorskip("mujoco")
    xml = """<mujoco><worldbody><body><joint name='a' type='hinge' axis='0 0 1'/><geom type='capsule' fromto='0 0 0 .3 0 0' size='.02'/>
      <body pos='.3 0 0'><joint name='b' type='hinge' axis='0 1 0'/><geom type='capsule' fromto='0 0 0 .3 0 0' size='.02'/>
      <body pos='.3 0 0'><joint name='c' type='hinge' axis='0 1 0'/><geom type='capsule' fromto='0 0 0 .2 0 0' size='.02'/>
      <site name='tip' pos='.2 0 0'/></body></body></body></worldbody></mujoco>"""
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "tip")
    qadr = np.array([m.jnt_qposadr[i] for i in range(3)])
    dadr = np.array([m.jnt_dofadr[i] for i in range(3)])
    jr = np.array([[-3.0, 3.0]] * 3)
    target = K.site_fk(m, d, site, qadr, np.array([0.4, -0.5, 0.7]))
    _, ep, er = K.solve_ik(m, d, site, qadr, dadr, target, np.zeros(3), jr)
    assert ep < 1e-5 and er < 1e-3


# ---- statistics, textures -----------------------------------------------------------------------------------------
def test_wilson_interval_known_values():
    lo, hi = report.wilson(0, 50)
    assert lo == 0.0 and abs(hi - 0.0713) < 1e-3
    lo, hi = report.wilson(25, 50)
    assert abs(lo - 0.3664) < 1e-3 and abs(hi - 0.6336) < 1e-3


def test_textures_are_deterministic_images():
    a = textures.make(np.random.default_rng([1, 2]))
    b = textures.make(np.random.default_rng([1, 2]))
    assert a.shape == (256, 256, 3) and a.dtype == np.uint8 and np.array_equal(a, b)
    for fam in textures.FAMILIES:
        assert textures.make(np.random.default_rng(0), 64, fam).shape == (64, 64, 3)


# ---- torch parts --------------------------------------------------------------------------------------------------
def test_quaternions_agree_with_matrices():
    torch = pytest.importorskip("torch")
    from imitation_learning.robosplat.splat import quat_from_matrix, quat_mul

    def mat(q):
        w, x, y, z = q
        return torch.tensor([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                             [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                             [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
    g = torch.Generator().manual_seed(0)
    for _ in range(20):
        a = torch.nn.functional.normalize(torch.randn(4, generator=g, dtype=torch.float64), dim=0)
        b = torch.nn.functional.normalize(torch.randn(4, generator=g, dtype=torch.float64), dim=0)
        Ra, Rb = mat(a).double(), mat(b).double()
        qa = quat_from_matrix(Ra)
        assert torch.allclose(mat(qa).double(), Ra, atol=1e-6)
        assert torch.allclose(mat(quat_mul(a, b)).double(), Ra @ Rb, atol=1e-6)


def test_backprojection_inverts_the_pinhole():
    pytest.importorskip("torch")
    from imitation_learning.robosplat.splat import backproject
    c2w = cameras.lookat_frame((0.2, 0.0, 0.0), 0.5, 90.0, -45.0)
    Kp = cameras.intrinsics(pins.FOVY, 32)
    depth = np.full((32, 32), 0.4)
    pts, (v, u) = backproject(depth, Kp, c2w)
    cam = (np.linalg.inv(c2w) @ np.c_[pts, np.ones(len(pts))].T).T[:, :3]
    uv = (Kp @ cam.T).T
    assert np.allclose(uv[:, 0] / uv[:, 2], u + 0.5) and np.allclose(uv[:, 1] / uv[:, 2], v + 0.5)


def test_policy_shapes_and_ensemble():
    torch = pytest.importorskip("torch")
    from imitation_learning.robosplat.policy import Policy, TemporalEnsemble
    p = Policy()
    imgs = [torch.randint(0, 255, (2, pins.IMAGE, pins.IMAGE, 3), dtype=torch.uint8) for _ in pins.CAMERAS]
    out = p.act_chunk(imgs, torch.zeros(2, 6))
    assert out.shape == (2, pins.CHUNK, 6)
    ens = TemporalEnsemble(20)
    for t in range(5):
        a = ens(t, torch.full((pins.CHUNK, 6), float(t)))
    w = torch.exp(-pins.ENSEMBLE_M * torch.arange(5.0))
    assert torch.allclose(a, (torch.arange(5.0) * w).sum() / w.sum() * torch.ones(6))


def test_augment_2d_keeps_shape_and_range():
    torch = pytest.importorskip("torch")
    from imitation_learning.robosplat.train import augment_2d
    x = torch.rand(4, 3, 32, 32)
    y = augment_2d(x, torch.Generator().manual_seed(0))
    assert y.shape == x.shape and float(y.min()) >= 0 and float(y.max()) <= 1


def test_render_with_depth_takes_an_rgb_background():
    """The background stays RGB: gsplat 1.5.3 adds the depth channel to it."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("gsplat")
    if not torch.cuda.is_available():
        pytest.skip("gsplat rasterization needs a CUDA GPU")
    from imitation_learning.robosplat import splat

    rng = np.random.default_rng(0)
    pts = rng.normal(0.0, 0.05, (64, 3)) + np.array([0.0, 0.0, 1.0])
    p = splat.init_params(pts, rng.uniform(0.0, 1.0, (64, 3)), 1, "cuda")
    batch, size = 2, 32
    view = torch.eye(4, device="cuda")[None].repeat(batch, 1, 1)
    k = torch.tensor([[40.0, 0, 16], [0, 40.0, 16], [0, 0, 1]], device="cuda")[None].repeat(batch, 1, 1)
    bg = torch.rand(batch, 3, device="cuda")
    out, alpha, _ = splat.render_params(p, view, k, size, 1, bg, depth=True)
    assert out.shape == (batch, size, size, 4)
    # A corner pixel sees no Gaussian: it shows the background colour and depth 0.
    empty = alpha[:, 0, 0, 0] < 1e-6
    assert bool(empty.all())
    assert torch.allclose(out[:, 0, 0, :3], bg, atol=1e-5)
    assert torch.allclose(out[:, 0, 0, 3], torch.zeros(batch, device="cuda"), atol=1e-5)
