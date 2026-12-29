"""Shards, merge, pose AUC and the checked download."""

import hashlib
import json

import numpy as np
import pytest

from perception.recosplat import fetch as F
from perception.recosplat import re10k as R


def test_auc_by_hand():
    assert R.auc([0.0, 0.0], 5) == pytest.approx(1.0)
    assert R.auc([9.0, 12.0], 5) == 0.0
    # one scene at 2 degrees, one above the threshold: triangle 0.5 * 2 / 2, then 0.5 for the last 3 degrees
    assert R.auc([2.0, 50.0], 5) == pytest.approx((0.5 + 1.5) / 5)


def test_auc_equals_the_integral_of_the_recall():
    e = np.random.default_rng(0).gamma(2.0, 2.0, 400)
    x = np.linspace(0, 10, 200001)
    recall = np.interp(x, np.r_[0, np.sort(e)], np.arange(401) / 400)
    assert R.auc(list(e), 10) == pytest.approx(recall.mean(), abs=2e-3)


def test_auc_counts_an_undefined_error_as_a_failed_scene():
    nan = float("nan")
    assert R.auc([2.0, nan], 5) == R.auc([nan, 2.0], 5) == R.auc([2.0, 50.0], 5)


def test_shards_cover_each_file_once(tmp_path):
    files = [tmp_path / f"{i:06d}.torch" for i in range(23)]
    parts = [R.shard_files(files, k, 5) for k in range(5)]
    assert sorted(f for p in parts for f in p) == files


def test_merge_and_compare(tmp_path):
    for s, names in enumerate((["a", "b"], ["c"])):
        d = tmp_path / f"shard_{s}/recosplat/unposed_calibrated/re10k_64"
        d.mkdir(parents=True)
        (d / "per_scene.json").write_text(json.dumps(
            [{"scene": n, "psnr": 24.0 + ord(n) - 97, "ssim": 0.5, "lpips": 0.1, "pose_err_deg": 1.0} for n in names]))
    m = R.merge(tmp_path)
    assert m[("re10k_64", "unposed_calibrated")]["num_scenes"] == 3
    assert m[("re10k_64", "unposed_calibrated")]["psnr"] == pytest.approx(25.0)
    (tmp_path / "expected_quality.csv").write_text(
        "protocol,input_mode,num_scenes,psnr,ssim,lpips\nre10k_64,unposed_calibrated,3,25.05,0.6,0.1\n"
        "re10k_64,posed_calibrated,3,1,1,1\n")
    (tmp_path / "expected_pose.csv").write_text("protocol,input_mode,num_scenes,pose_auc@5,pose_auc@10,pose_auc@20\n")
    got = {r["metric"]: r["inside_upstream_limit"] for r in R.compare(m, tmp_path)}
    assert got == {"psnr": True, "ssim": False, "lpips": True}


def write_run(folder, mode, rows):
    d = folder / f"shard_0/recosplat/{mode}/re10k_64"
    d.mkdir(parents=True)
    (d / "per_scene.json").write_text(json.dumps(
        [{"scene": n, "psnr": p, "ssim": 0.5, "lpips": 0.1, "pose_err_deg": e} for n, p, e in rows]))


def test_two_runs_scene_by_scene(tmp_path):
    nan = float("nan")
    write_run(tmp_path / "a", "posed_calibrated", [("x", 20.0, 1.0), ("y", 22.0, 3.0), ("z", 24.0, nan)])
    write_run(tmp_path / "a", "unposed_calibrated", [("x", 19.0, 1.0), ("y", 21.0, 3.0), ("z", 23.0, nan)])
    write_run(tmp_path / "b", "posed_calibrated", [("x", 20.5, 2.0), ("y", 22.0, 3.0), ("z", 24.0, nan), ("w", 1.0, 1.0)])
    # the posed mode also gets a pose AUC; the undefined error of z counts as a failed scene
    m = R.merge(tmp_path / "a")[("re10k_64", "posed_calibrated")]
    assert m["undefined_pose_errors"] == 1 and m["pose_auc@5"] == pytest.approx(R.auc([1.0, 3.0, 50.0], 5))
    (got,) = R.same_scenes(tmp_path / "a", tmp_path / "b")
    assert got["mode"] == "posed_calibrated" and got["psnr_db"]["scenes"] == 3
    assert got["psnr_db"]["mean_abs"] == pytest.approx(0.5 / 3) and got["psnr_db"]["largest"] == 0.5
    # x differs by 1 degree, y is equal, z is undefined in both runs and counts as equal
    assert got["pose_err_deg"]["mean_abs"] == pytest.approx(1 / 3) and got["pose_err_deg"]["equal_share"] == pytest.approx(2 / 3)
    assert got["means"][1]["num_scenes"] == 4
    (share,) = R.modes_share_poses(tmp_path / "a")
    assert share["pose_err_deg"]["equal_share"] == 1.0 and share["pose_err_deg"]["one_undefined"] == 0


def test_merge_refuses_a_scene_twice(tmp_path):
    for s in range(2):
        d = tmp_path / f"shard_{s}/recosplat/posed_calibrated/re10k_64"
        d.mkdir(parents=True)
        (d / "per_scene.json").write_text('[{"scene": "a", "psnr": 1, "ssim": 1, "lpips": 1}]')
    with pytest.raises(ValueError):
        R.merge(tmp_path)


def test_needed_chunks():
    index = {"a": "0.torch", "b": "1.torch", "c": "1.torch", "d": "2.torch"}
    assert F.needed_chunks(index, [{"a": {}, "d": None}, {"c": {}, "x": {}}]) == ["0.torch", "1.torch"]


def test_get_checks_the_digest(tmp_path):
    src = tmp_path / "src.bin"
    src.write_bytes(b"gaussians")
    good = hashlib.sha256(b"gaussians").hexdigest()
    dst = tmp_path / "out/dst.bin"
    assert F.get(src.as_uri(), dst, good) == "fetched"
    assert F.get(src.as_uri(), dst, good) == "kept"
    with pytest.raises(OSError):
        F.get(src.as_uri(), tmp_path / "bad.bin", "0" * 64, tries=1)
    assert not (tmp_path / "bad.bin").exists()


def test_a_video_becomes_a_probe_case(tmp_path):
    """A chunk file in the pixelSplat layout: the pictures become 224 x 224, K follows the cut, held-out views are new."""
    import io

    torch = pytest.importorskip("torch")
    from PIL import Image

    from perception.recosplat.crosscheck import read_scene
    from perception.recosplat.probe import re10k_cases

    images, cameras = [], []
    for i in range(40):
        pic = np.zeros((360, 640, 3), np.uint8)
        pic[:, 320:] = 200  # the edge lies on the principal point, so it must stay in the centre
        buf = io.BytesIO()
        Image.fromarray(pic).save(buf, "PNG")
        images.append(torch.frombuffer(bytearray(buf.getvalue()), dtype=torch.uint8))
        E = np.eye(4)[:3].copy()
        E[0, 3] = -0.1 * i  # world-to-camera: the camera moves to +x
        cameras.append([0.5, 0.9, 0.5, 0.5, 0, 0, *E.ravel()])
    raw = {"key": "video", "images": images, "cameras": torch.tensor(cameras, dtype=torch.float32)}
    pics, K, T = read_scene(raw, [0, 3])
    assert pics.shape == (2, 224, 224, 3) and pics[0, :, 108].max() < 0.1 and pics[0, :, 116].min() > 0.7
    # 640 x 360 becomes 398 x 224, then 224 x 224: f_y stays 0.9 of the height, f_x = 0.5 * 398 / 224 of the width
    np.testing.assert_allclose(K[0, [0, 1], [0, 1]], [0.5 * 398 / 224, 0.9], rtol=1e-6)
    np.testing.assert_allclose(T[1][:3, 3], [0.3, 0, 0], atol=1e-6)

    torch.save([raw, {**raw, "key": "not in the protocol"}], tmp_path / "0.torch")
    (tmp_path / "p.json").write_text(json.dumps({"video": {"context": list(range(0, 40, 2)), "target": [1]}}))
    cases = list(re10k_cases([tmp_path / "0.torch"], tmp_path / "p.json", 5))
    assert len(cases) == 1
    name, _, _, rgb, _, _, rgb_held, _, T_held, depth = cases[0]()
    assert name == "video" and len(rgb) == 20 and len(rgb_held) == 7 and depth is None
    np.testing.assert_allclose(T_held[:, 0, 3], 0.1 * np.arange(25, 38, 2), atol=1e-6)
