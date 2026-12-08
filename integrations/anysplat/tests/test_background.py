"""BankBackground: the provider contract of keypoint_data.py (picklable, (rng, H, W) -> uint8 (H, W, 3))."""

import pickle

import numpy as np

from integrations.anysplat import background as B


def make_bank(tmp_path, n=6, h=48, w=64):
    imgs = np.stack([np.full((h, w, 3), i * 40, np.uint8) for i in range(n)])
    imgs[:, :, : w // 2] = 0  # left half black: shows the flip
    p = tmp_path / "bank.npz"
    np.savez(p, images=imgs, scene=np.array([0, 0, 0, 1, 1, 1]), K=np.eye(3))
    return p


def test_contract_and_pickle(tmp_path):
    prov = B.BankBackground(make_bank(tmp_path))
    rng = np.random.default_rng(0)
    img = prov(rng, 48, 64)
    assert img.shape == (48, 64, 3) and img.dtype == np.uint8
    clone = pickle.loads(pickle.dumps(prov))
    assert clone._images is None and clone.name == prov.name
    assert clone(np.random.default_rng(0), 48, 64).shape == (48, 64, 3)


def test_resize_and_scene_filter(tmp_path):
    prov = B.BankBackground(make_bank(tmp_path), scenes=[1])
    rng = np.random.default_rng(1)
    vals = {int(prov(rng, 24, 32)[:, -1].max()) for _ in range(50)} | {int(prov(rng, 24, 32)[:, 0].max()) for _ in range(50)}
    assert vals <= {0, 120, 160, 200}  # only scene 1 images (values 120, 160, 200) or the black half


def test_flip_happens_both_ways(tmp_path):
    prov = B.BankBackground(make_bank(tmp_path))
    rng = np.random.default_rng(2)
    left_black = [prov(rng, 48, 64)[:, 0].max() == 0 for _ in range(100)]
    assert 20 < sum(left_black) < 80


def test_intrinsics_for_fov():
    K = B.intrinsics_for_fov(90.0, 256, 192)
    assert np.isclose(K[1, 1], 96.0) and K[0, 2] == 128 and K[1, 2] == 96
