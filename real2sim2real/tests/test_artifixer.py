"""CPU tests of the ArtiFixer wrapper logic: COLMAP binary I/O, the shared pinhole camera, the benchmark splits and
the upstream command lines. The GPU runs (container) are in slurms/artifixer_bench.sh."""
from __future__ import annotations

import struct

import numpy as np
import pytest

from real2sim2real.experiments import artifixer_bench as B
from real2sim2real.plugins import artifixer_scene as S
from real2sim2real.plugins import colmap_bin as cb
from real2sim2real.plugins import recon_3dgrut as R
from real2sim2real.plugins import refine_artifixer as F


def random_rotation(rng) -> np.ndarray:
    q = rng.normal(size=4)
    return cb.qvec_to_rotmat(q / np.linalg.norm(q))


def test_quaternion_round_trip():
    rng = np.random.default_rng(0)
    for _ in range(200):
        R_ = random_rotation(rng)
        assert np.allclose(R_ @ R_.T, np.eye(3), atol=1e-12)
        assert np.allclose(cb.qvec_to_rotmat(cb.rotmat_to_qvec(R_)), R_, atol=1e-10)


def test_colmap_binary_round_trip(tmp_path):
    rng = np.random.default_rng(1)
    cams = [cb.Camera(1, "PINHOLE", 576, 864, np.array([300.0, 301.0, 288.0, 432.0]))]
    ims = [cb.Image(k, cb.rotmat_to_qvec(random_rotation(rng)), rng.normal(size=3), 1, f"{k:02d}_DSC0001.jpg")
           for k in (3, 1, 2)]
    xyz, rgb = rng.normal(size=(50, 3)), rng.integers(0, 256, (50, 3))
    cb.write_cameras(tmp_path / "cameras.bin", cams)
    cb.write_images(tmp_path / "images.bin", ims)
    cb.write_points3d(tmp_path / "points3D.bin", xyz, rgb)
    c = cb.read_cameras(tmp_path / "cameras.bin")[1]
    assert (c.model, c.width, c.height) == ("PINHOLE", 576, 864) and np.allclose(c.params, cams[0].params)
    back = cb.read_images(tmp_path / "images.bin")
    assert [i.name for i in back] == [i.name for i in ims]  # file order is kept
    for a, b in zip(ims, back):
        assert np.allclose(a.camera_from_world(), b.camera_from_world())
    x2, c2 = cb.read_points3d(tmp_path / "points3D.bin")
    assert np.allclose(x2, xyz) and (c2 == rgb).all()


def test_read_images_skips_2d_points(tmp_path):
    # One image with 3 observations (x, y as double, point id as int64): the reader must skip 72 bytes.
    with open(tmp_path / "images.bin", "wb") as f:
        f.write(struct.pack("<Q", 2))
        for iid, name in ((7, b"a.jpg"), (9, b"b.jpg")):
            f.write(struct.pack("<idddddddi", iid, 1, 0, 0, 0, 0.5, 0, 0, 1) + name + b"\x00")
            f.write(struct.pack("<Q", 3) + b"".join(struct.pack("<ddq", 1.0, 2.0, -1) for _ in range(3)))
    out = cb.read_images(tmp_path / "images.bin")
    assert [(i.id, i.name) for i in out] == [(7, "a.jpg"), (9, "b.jpg")]
    assert np.allclose(out[1].centre(), [-0.5, 0, 0])


def eyeful_like_views(rng, n=6):
    views = []
    for k in range(n):
        w, h = 1478 + 2 * k, 2239 + k
        f = 740 + 3 * k
        K = np.array([[f, 0, w / 2 + rng.uniform(-6, 6)], [0, f, h / 2 + rng.uniform(-6, 6)], [0, 0, 1]])
        T = np.eye(4)
        T[:3, :3] = random_rotation(rng)
        views.append(S.View(None, K, w, h, T, f"{16 + k}_DSC0001.jpg"))
    return views


def test_shared_focal_boxes_fit_and_one_is_tight():
    rng = np.random.default_rng(2)
    views = eyeful_like_views(rng)
    f = S.shared_focal(views, 576, 864)
    slack = []
    for v in views:
        x0, y0, x1, y1 = S.source_box(v.K, f, 576, 864)
        assert x0 >= -1e-9 and y0 >= -1e-9 and x1 <= v.width + 1e-9 and y1 <= v.height + 1e-9
        slack.append(min(x0, y0, v.width - x1, v.height - y1))
    assert min(slack) == pytest.approx(0.0, abs=1e-9)  # the smallest valid focal touches one edge


def test_shared_camera_keeps_the_ray_of_every_pixel():
    # A pixel of the shared image and its source pixel must see the same ray: K_s^-1 p_s == K_i^-1 p_i.
    rng = np.random.default_rng(3)
    views = eyeful_like_views(rng)
    W, H = 576, 864
    f = S.shared_focal(views, W, H)
    Ks = S.shared_K(f, W, H)
    for v in views:
        x0, y0, x1, y1 = S.source_box(v.K, f, W, H)
        for u, w_ in rng.uniform([0, 0], [W, H], (20, 2)):
            p_src = np.array([x0 + (x1 - x0) * u / W, y0 + (y1 - y0) * w_ / H, 1.0])
            ray_s = np.linalg.solve(Ks, [u, w_, 1.0])
            ray_i = np.linalg.solve(v.K, p_src)
            assert np.allclose(ray_s, ray_i, atol=1e-12)


def test_resample_moves_a_bright_dot_to_its_projection(tmp_path):
    from PIL import Image
    w, h = 400, 300
    K = np.array([[260.0, 0, 210.0], [0, 260.0, 140.0], [0, 0, 1]])
    T = np.eye(4)
    X = np.array([[0.31, -0.12, 2.0]])
    uv, _ = S.project(K, T, X)
    img = np.zeros((h, w, 3), np.uint8)
    yy, xx = np.mgrid[0:h, 0:w]
    blob = np.exp(-((xx + 0.5 - uv[0, 0]) ** 2 + (yy + 0.5 - uv[0, 1]) ** 2) / (2 * 3.0 ** 2))
    img[..., 1] = (255 * blob).astype(np.uint8)
    Image.fromarray(img).save(tmp_path / "a.png")
    v = S.View(tmp_path / "a.png", K, w, h, T, "a.png")
    W, H = 192, 144
    f = S.shared_focal([v], W, H)
    out = np.asarray(S.resample(v, f, W, H), float)[..., 1]
    yy, xx = np.mgrid[0:H, 0:W]
    centroid = np.array([(out * (xx + 0.5)).sum(), (out * (yy + 0.5)).sum()]) / out.sum()
    expect, _ = S.project(S.shared_K(f, W, H), T, X)
    assert np.linalg.norm(centroid - expect[0]) < 0.25  # pixels of the shared image


def test_eyeful_split_counts_and_order():
    names = [f"{c}_DSC{1 + 9 * s:04d}.jpg" for c in ("16", "17", "18", "19", "20", "21", "22") for s in range(318)]
    train, test = B.eyeful_split(names)
    assert len(test) == 318 and len(train) == 5 * 32
    assert all(B.camera_of(n) == "17" for n in test)
    assert [B.shot_of(n) for n in test] == sorted(B.shot_of(n) for n in test)
    assert {B.shot_of(n) for n in train} == {1 + 9 * s for s in range(0, 318, 10)}
    assert not set(train) & set(test)


def test_farthest_point_order_and_mipnerf_split():
    line = np.array([[x, 0.0, 0.0] for x in (0, 1, 2, 3, 10)])
    assert B.farthest_point_order(line, 3) == [0, 4, 3]  # x = 3 is 3 from the nearest pick, x = 2 only 2
    rng = np.random.default_rng(4)
    names = [f"DSCF{k:04d}.JPG" for k in range(80)]
    angles = np.linspace(0, 2 * np.pi, 80, endpoint=False)
    centres = np.stack([np.cos(angles), np.sin(angles), 0.1 * rng.normal(size=80)], 1)
    train, test = B.mipnerf_split(names, centres, 9)
    assert test == names[::8] and len(train) == 9 and not set(train) & set(test)


def test_bootstrap_interval_holds_the_mean():
    x = np.random.default_rng(5).normal(20.0, 2.0, 318)
    s = B.summary(list(x))
    assert s["ci95"][0] < s["mean"] < s["ci95"][1]
    # The 95 % interval of a mean of 318 values with sd 2 has a half width near 1.96 * 2 / sqrt(318) = 0.22.
    assert 0.15 < (s["ci95"][1] - s["ci95"][0]) / 2 < 0.30


def test_shared_size_and_holdout():
    assert R.shared_size(1920, 1440, 960) == (960, 720)
    assert R.shared_size(779, 520, 960) == (768, 512)
    w, h = R.shared_size(1478, 2239, 864)
    assert w % 16 == 0 and h % 16 == 0 and h <= 864
    m = R.holdout_mask(17, 8)
    assert m.tolist().count(True) == 3 and m[0] and m[8] and m[16]
    assert not R.holdout_mask(5, 0).any()
    with pytest.raises(ValueError):
        R.holdout_mask(3, 1)


def test_upstream_command_lines(tmp_path):
    cmd = R.prep_command(tmp_path / "colmap", tmp_path / "root", tmp_path / "train.txt", {}, metric=True)
    assert cmd[cmd.index("--metric_scale") + 1] == "1.0"
    assert cmd[cmd.index("--reconstruction_steps") + 1] == "10000"
    with pytest.raises(ValueError):
        R.prep_command(tmp_path, tmp_path, tmp_path, {}, metric=False)
    assert "--metric_scale" not in R.prep_command(tmp_path, tmp_path, tmp_path, {"allow_moge": True}, metric=False)
    inf = F.inference_command(tmp_path / "split.json", tmp_path / "fix", "r", {"seed": 7})
    for flag, val in (("--frames_per_block", "7"), ("--local_attn_size", "21"), ("--sink_size", "7"),
                      ("--num_inference_steps", "4"), ("--seed", "7"), ("--inference_pipeline", "kv_cache")):
        assert inf[inf.index(flag) + 1] == val
    d = F.distill_command(tmp_path / "root", tmp_path / "pred", tmp_path / "a3d", {})
    assert d[d.index("--artifixer3d_steps") + 1] == "30000"


def test_registry_has_the_artifixer_plugins():
    from real2sim2real.core.bundle import STAGES
    from real2sim2real.core.registry import Registry
    reg = Registry.load()
    assert STAGES.index("recon") < STAGES.index("refine") < STAGES.index("segment")
    for name, stage in (("recon.3dgrut", "recon"), ("refine.artifixer", "refine")):
        p = reg.get(name)
        assert p.stage == stage and p.env == "artifixer" and p.gpu
    assert "artifixer" in reg.envs
