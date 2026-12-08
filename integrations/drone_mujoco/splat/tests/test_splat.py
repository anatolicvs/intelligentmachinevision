"""Tests of the splat lesson: camera conventions, COLMAP I/O, alignment, compositing, gate sampling, providers.

CPU only, a few seconds:  python -m pytest integrations/drone_mujoco/splat/tests -q   (mujofil venv)
"""

from __future__ import annotations

import json
import pickle

import numpy as np
import pytest
import torch

from integrations.drone_mujoco.splat import cameras as camlib
from integrations.drone_mujoco.splat.align import align_scene, to_course
from integrations.drone_mujoco.splat.background import camera_xmat
from integrations.drone_mujoco.splat.colmap_io import qvec_to_rotmat, read_sparse, rotmat_to_qvec, write_sparse


def random_rotation(rng) -> np.ndarray:
    q = rng.normal(size=4)
    return qvec_to_rotmat(q / np.linalg.norm(q))


# ------------------------------------------------------------------------------------------------ cameras


def test_mujoco_camera_axes_to_opencv():
    """A point on the view axis projects to the image centre; camera +x is image right; camera +y is image up."""
    rng = np.random.default_rng(0)
    p = rng.normal(size=3)
    xmat = camera_xmat(0.3, -0.1, 0.2)
    V = camlib.viewmat_from_mj(p, xmat)
    K = camlib.K_opencv(90.0, 256, 192)
    fwd, right, up = -xmat[:, 2], xmat[:, 0], xmat[:, 1]
    uv, z = camlib.project(K, V, np.stack([p + 2 * fwd, p + 2 * fwd + 0.5 * right, p + 2 * fwd + 0.5 * up]))
    assert np.allclose(z, 2.0)
    assert np.allclose(uv[0], [127.5, 95.5])
    assert uv[1, 0] > 127.5 and abs(uv[1, 1] - 95.5) < 1e-9
    assert uv[2, 1] < 95.5 and abs(uv[2, 0] - 127.5) < 1e-9


def test_intrinsics_match_the_perception_lesson():
    K = camlib.K_opencv(90.0, 256, 192)
    assert np.allclose(K, [[96.0, 0, 127.5], [0, 96.0, 95.5], [0, 0, 1]])
    assert np.allclose(camlib.K_gsplat(90.0, 256, 192)[:2, 2], [128.0, 96.0])  # gsplat pixel centres at + 0.5


def test_mujoco_camera_math_matches_mujoco():
    """viewmat_from_mj with MuJoCo's own cam_xpos/cam_xmat: the camera body origin lies at depth 0."""
    mujoco = pytest.importorskip("mujoco")
    m = mujoco.MjModel.from_xml_string("""<mujoco><worldbody><body pos="1 2 3" euler="10 20 30">
        <camera name="c" pos="0.1 0 0" euler="0 -90 0" fovy="90"/><geom size="0.1"/></body></worldbody></mujoco>""")
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    mujoco.mj_camlight(m, d)
    V = camlib.viewmat_from_mj(d.cam_xpos[0], d.cam_xmat[0].reshape(3, 3))
    assert np.allclose(V[:3, :3] @ d.cam_xpos[0] + V[:3, 3], 0.0)
    ahead = d.cam_xpos[0] - 3.0 * d.cam_xmat[0].reshape(3, 3)[:, 2]
    assert np.isclose((V[:3, :3] @ ahead + V[:3, 3])[2], 3.0)


def _egl_renderer_ok() -> bool:
    import os

    if os.environ.get("MUJOCO_GL") != "egl":
        return False
    try:
        import mujoco

        r = mujoco.Renderer(mujoco.MjModel.from_xml_string("<mujoco/>"), 8, 8)
        r.close()
        return True
    except Exception:
        return False


@pytest.mark.skipif(not _egl_renderer_ok(), reason="needs MUJOCO_GL=egl and an EGL device")
def test_principal_point_against_mujoco_renderer():
    """A small sphere off the optical axis: its mask centroid in a mujoco.Renderer image equals the K_opencv
    projection (pixel index coordinates, cx = (W - 1) / 2). K_gsplat adds the half pixel of gsplat."""
    import mujoco

    W, H = 320, 240
    m = mujoco.MjModel.from_xml_string(f"""<mujoco><visual><global offwidth="{W}" offheight="{H}"/></visual>
        <worldbody><camera name="c" pos="0 0 0" xyaxes="1 0 0 0 1 0" fovy="90"/>
        <geom type="sphere" size="0.1" pos="0.31 -0.17 -2.0" rgba="1 1 1 1"/></worldbody></mujoco>""")
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    r = mujoco.Renderer(m, H, W)
    r.enable_segmentation_rendering()
    r.update_scene(d, camera="c")
    seg = r.render()[..., 0]
    r.close()
    v, u = np.nonzero(seg == 0)
    # Ray cast of the same sphere through the pixel centres that K_opencv assumes (pixel index = centre).
    V = camlib.viewmat_from_mj(d.cam_xpos[0], d.cam_xmat[0].reshape(3, 3))
    K = camlib.K_opencv(90.0, W, H)
    c = V[:3, :3] @ np.array([0.31, -0.17, -2.0]) + V[:3, 3]  # sphere centre in the OpenCV camera
    jj, ii = np.meshgrid(np.arange(W), np.arange(H))
    rays = np.stack([(jj - K[0, 2]) / K[0, 0], (ii - K[1, 2]) / K[1, 1], np.ones_like(jj, float)], -1)
    rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
    hit = (rays @ c) ** 2 - (c @ c - 0.1**2) >= 0
    vv, uu = np.nonzero(hit)
    assert abs(len(u) - len(uu)) <= 0.05 * len(uu)
    assert np.allclose([u.mean(), v.mean()], [uu.mean(), vv.mean()], atol=0.05)  # a half-pixel error fails
    assert np.allclose(camlib.K_gsplat(90.0, W, H)[:2, 2], camlib.K_opencv(90.0, W, H)[:2, 2] + 0.5)


def test_viewmats_torch_matches_numpy():
    rng = np.random.default_rng(1)
    n = 5
    pos = rng.normal(size=(n, 3))
    mats = np.stack([camera_xmat(*rng.uniform(-0.5, 0.5, 3)) for _ in range(n)])
    s, R_a, t_a = 0.7, random_rotation(rng), rng.normal(size=3)
    ref = camlib.camera_to_splat_viewmat(camlib.viewmat_from_mj(pos, mats), s, R_a, t_a)
    got = camlib.viewmats_torch(torch.tensor(pos), torch.tensor(mats), s, R_a, t_a).numpy()
    assert np.allclose(ref, got, atol=1e-5)


def test_camera_to_splat_viewmat_is_the_same_camera():
    """A course point and its COLMAP point land on the same pixel; the depth scales by 1/s."""
    rng = np.random.default_rng(2)
    s, R_a, t_a = 0.45, random_rotation(rng), rng.normal(size=3)
    V = camlib.viewmat_from_mj(np.array([0.5, -0.2, 1.4]), camera_xmat(0.2, -0.05, 0.1))
    X_course = np.array([[3.0, 0.4, 1.0], [2.5, -0.6, 0.3]])
    X_colmap = (X_course - t_a) @ R_a / s  # inverse of X_course = s R_a X + t_a
    K = camlib.K_gsplat(90.0, 256, 192)
    uv1, z1 = camlib.project(K, V, X_course)
    uv2, z2 = camlib.project(K, camlib.camera_to_splat_viewmat(V, s, R_a, t_a), X_colmap)
    assert np.allclose(uv1, uv2) and np.allclose(z1, z2 * s)


# ------------------------------------------------------------------------------------------------ COLMAP and alignment


def synthetic_capture(rng, s_true=0.5, n_cams=40):
    """Cameras 1.5 m above a floor (course frame, metres), seen in a COLMAP frame = random similarity."""
    R_true, t_true = random_rotation(rng), rng.normal(size=3)
    ang = np.linspace(0, 2 * np.pi, n_cams, endpoint=False)
    C = np.stack([2 * np.cos(ang), 2 * np.sin(ang), np.full(n_cams, 1.5)], 1)
    floor = np.c_[rng.uniform(-4, 4, (800, 2)), np.zeros(800)]
    clutter = np.c_[rng.uniform(-4, 4, (200, 2)), rng.uniform(0.2, 2.5, 200)]
    to_colmap = lambda X: (X @ R_true.T * s_true) + t_true  # noqa: E731
    R_wc, t_wc = [], []
    for c, a in zip(C, ang):
        xmat = camera_xmat(a + np.pi + rng.uniform(-0.3, 0.3), rng.uniform(-0.3, 0.0), rng.uniform(-0.1, 0.1))
        V = camlib.viewmat_from_mj(c, xmat)  # course frame
        R = V[:3, :3] @ R_true.T  # same camera in the COLMAP frame
        R_wc.append(R)
        t_wc.append(-R @ to_colmap(c))
    return np.array(R_wc), np.array(t_wc), to_colmap(np.vstack([floor, clutter])), s_true


def test_colmap_roundtrip(tmp_path):
    from integrations.drone_mujoco.splat.colmap_io import Camera

    rng = np.random.default_rng(3)
    R_wc, t_wc, pts, _ = synthetic_capture(rng)
    cams = {1: Camera("PINHOLE", 640, 480, np.array([500.0, 500.0, 320.0, 240.0]))}
    rows = [(f"img_{i:03d}.jpg", 1, rotmat_to_qvec(R), t) for i, (R, t) in enumerate(zip(R_wc, t_wc))]
    write_sparse(tmp_path, cams, rows, pts, np.zeros((len(pts), 3), np.uint8))
    m = read_sparse(tmp_path)
    assert m.names[0] == "img_000.jpg" and len(m.names) == len(R_wc)
    assert np.allclose(m.R, R_wc, atol=1e-9) and np.allclose(m.t, t_wc) and np.allclose(m.points, pts)
    assert np.allclose(m.cameras[1].K(), [[500, 0, 320], [0, 500, 240], [0, 0, 1]])


def test_alignment_recovers_gravity_scale_and_height():
    rng = np.random.default_rng(4)
    R_wc, t_wc, pts, s_true = synthetic_capture(rng)
    al = align_scene(R_wc, t_wc, pts, camera_height_m=1.5)
    assert abs(al["s"] - 1.0 / s_true) < 0.01 * (1.0 / s_true)
    C = -np.einsum("nji,nj->ni", R_wc, t_wc)
    Cc = to_course(al, C)
    assert np.allclose(Cc[:, 2], 1.5, atol=0.02)  # heights above the floor
    floor_c = to_course(al, pts[:800])
    assert np.abs(floor_c[:, 2]).max() < 0.02  # the floor is z = 0


# ------------------------------------------------------------------------------------------------ compositing


def test_composite_depth_order():
    from integrations.drone_mujoco.splat.foreground import composite

    fg_rgb, bg_rgb = torch.ones(1, 1, 4, 3), torch.zeros(1, 1, 4, 3)
    fg_d = torch.tensor([[[0.0, 1.0, 3.0, 3.0]]])  # no foreground, in front, behind, behind but splat empty
    bg_d = torch.tensor([[[2.0, 2.0, 2.0, 2.0]]])
    bg_a = torch.tensor([[[1.0, 1.0, 1.0, 0.1]]])
    img, mask = composite(fg_rgb, fg_d, bg_rgb, bg_d, bg_a)
    assert mask.tolist() == [[[False, True, False, True]]]
    assert img[0, 0, :, 0].tolist() == [0.0, 1.0, 0.0, 1.0]


def test_sample_gate_respects_view_and_free_space():
    from integrations.drone_mujoco.splat.foreground import gate_check_points, sample_gate

    rng = np.random.default_rng(5)
    W, H = 256, 192
    K = camlib.K_opencv(90.0, W, H)
    pos, xmat = np.array([0.0, 0.0, 1.2]), camera_xmat(0.0, 0.0, 0.0)
    wall = np.full((H, W), 3.0)  # a wall 3 m ahead
    V = camlib.viewmat_from_mj(pos, xmat)
    for _ in range(20):
        r = sample_gate(rng, pos, xmat, K, W, H, bg_depth=wall, clearance=0.3)
        assert r is not None
        uv, z = camlib.project(K, V, gate_check_points(*r))
        assert (z < 3.0 - 0.3 + 1e-9).all()
        assert (uv[:4] >= 4).all() and (uv[:4, 0] <= W - 5).all() and (uv[:4, 1] <= H - 5).all()
    assert sample_gate(rng, pos, xmat, K, W, H, bg_depth=np.full((H, W), 1.0), tries=30) is None


# ------------------------------------------------------------------------------------------------ data helpers


def test_splat_bank_provider_pickles_and_serves(tmp_path):
    from integrations.drone_mujoco.splat.providers import SplatBank

    bank = np.random.default_rng(6).integers(0, 255, (5, 96, 128, 3), dtype=np.uint8)
    np.save(tmp_path / "b.npy", bank)
    p = SplatBank(tmp_path / "b.npy", "splat_test")
    img = p(np.random.default_rng(0), 96, 128)
    q = pickle.loads(pickle.dumps(p))
    assert q._bank is None and q.name == "splat_test"
    assert img.shape == (96, 128, 3) and img.dtype == np.uint8
    assert q(np.random.default_rng(0), 192, 256).shape == (192, 256, 3)


def test_hue_rules_and_gate_corners():
    cv2 = pytest.importorskip("cv2")  # noqa: F841
    from integrations.drone_mujoco.splat import perception_data as pdata

    rng = np.random.default_rng(7)
    h = np.array([pdata.train_hue(rng) for _ in range(2000)])
    assert ((h < 150) | (h >= 210)).all() and h.min() >= 0 and h.max() < 360
    img = np.zeros((4, 4, 3), np.uint8)
    img[..., 0] = 200  # red
    mask = np.zeros((4, 4), bool)
    mask[0, 0] = True
    out = pdata.set_hue(img, mask, 120.0)
    assert out[0, 0, 1] > 150 and out[0, 0, 0] < 50 and (out[1:, :, 0] == 200).all()
    try:
        from integrations.drone_mujoco.perception.scenes import GATE_CORNERS_LOCAL
    except Exception:  # the perception lesson needs its own venv; the constant is copied there
        return
    assert np.allclose(pdata.CORNERS_LOCAL, GATE_CORNERS_LOCAL)


def test_rl_budget_formula(tmp_path):
    from integrations.drone_mujoco.splat import rl_budget

    L = {"gpu": "test", "rows": [{"encoder": "impala_cnn", "res": 128, "n_worlds": 256, "policy_fps": 1000.0,
                                  "update_samples_per_s": 4000.0}]}
    C = {"rows": [{"mode": "plain", "res": 128, "n": 256, "fps": 1000.0}]}
    (tmp_path / "l.json").write_text(json.dumps(L))
    (tmp_path / "c.json").write_text(json.dumps(C))
    rl_budget.table(tmp_path / "l.json", tmp_path / "c.json", None, tmp_path / "o.json", steps=(1e6,), epochs=4)
    r = json.loads((tmp_path / "o.json").read_text())["rows"][0]
    assert r["collect_fps"] == pytest.approx(500.0)
    assert r["hours_1e+06"] == pytest.approx((1e6 / 500 + 4e6 / 4000) / 3600)


def test_pair_cap_stays_below_the_uint32_limit_of_the_sh_kernel():
    from integrations.drone_mujoco.splat.background import SplatScene

    sp = object.__new__(SplatScene)  # no checkpoint needed: pair_cap uses colors and pairs_per_view only
    sp.colors = torch.zeros(1, 16, 3)  # sh_degree 3: K = 16 coefficients
    for pairs in (7_940_420.0, 3_000_000.0, 556_321.0, 1.0):
        sp.pairs_per_view = pairs
        cap = sp.pair_cap()
        assert cap >= 1
        assert cap * pairs * 16 * 3 < 2**32  # the index elem_id * K * 3 of SphericalHarmonicsCUDA.cu fits in uint32
    sp.pairs_per_view = 7_940_420.0  # garden 30k, all Gaussians visible: 6 views per call
    assert sp.pair_cap() == 6
