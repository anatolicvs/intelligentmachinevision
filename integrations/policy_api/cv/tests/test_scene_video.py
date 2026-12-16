# SPDX-License-Identifier: Apache-2.0
"""Synthetic scene ray casting, video mask/plan helpers, learned matcher guards, and common utilities."""

import math

import numpy as np
import pytest

from integrations.policy_api.cv import camera as cam
from integrations.policy_api.cv import common
from integrations.policy_api.cv import learned
from integrations.policy_api.cv import scene as S
from integrations.policy_api.cv import video as V

cv2 = pytest.importorskip("cv2")


def _square_worker(x: int) -> int:
    return x * x


def test_scene_ground_depth_matches_camera_model_and_moving_mask():
    sc = S.Scene((), seed=0)
    t_wc = cam.machine_pose(0.0, 0.0, 0.0) @ cam.camera_mount(2.0, math.radians(15.0))
    size = (160, 90)
    intr = S.INTR.resized(size[0] / S.SIZE[0], size[1] / S.SIZE[1])
    img, depth, mask = sc.render(t_wc, intr=intr, size=size, supersample=1, noise_dn=0.0)
    assert img.shape == (90, 160, 3) and img.dtype == np.uint8
    assert mask.sum() == 0
    # Top row sees sky (depth = 1e6).
    assert depth[0, 80] > 1e5
    # Ground pixel depth equals camera-frame Z of pixel_to_world.
    u, v = 80, 75
    pw = cam.pixel_to_world(intr, t_wc, float(u), float(v))
    pc = cam.apply(cam.se3_inv(t_wc), pw)
    assert depth[v, u] == pytest.approx(float(pc[2]), rel=1e-2)

    # Moving box produces a non-empty foreground mask.
    mover = {"box": S.Box((5.0, -1.0, 0.0), (8.0, 1.0, 2.0)), "offset": (0.0, 0.0)}
    _, depth_m, mask_m = sc.render(t_wc, intr=intr, size=size, supersample=1, moving=mover, noise_dn=0.0)
    assert mask_m.sum() > 50
    assert depth_m[mask_m > 0].min() < 9.0


def test_scene_trajectory_and_relative_pose():
    pan = S.trajectory(10, yaw_rate_deg=15.0, pan_only=True)
    for p in pan[1:]:
        np.testing.assert_allclose(p[:3, 3], pan[0][:3, 3], atol=1e-12)
    drive = S.trajectory(10, speed=3.0, yaw_rate_deg=0.0, fps=30.0)
    r21, t21 = S.relative_pose(drive[0], drive[9])
    assert cam.rotation_angle_deg(r21) < 1e-9
    assert np.linalg.norm(t21) == pytest.approx(0.9, abs=1e-6)


def test_video_yellow_mask_texture_energy_and_pair_plan():
    # Construct RGB patch: left half bright yellow, right half gray dirt.
    rgb = np.zeros((100, 200, 3), dtype=np.uint8)
    rgb[:, :100] = (230, 190, 20)     # bright yellow (HSV hue ~24, high sat/val)
    rgb[:, 100:] = (130, 120, 110)    # low-saturation brown/gray
    ym = V.yellow_mask(rgb, dilate_px=0)
    assert ym[:, 10:90].mean() > 0.95
    assert ym[:, 110:190].mean() < 0.05

    # Texture energy: 0 on flat image, positive on a coarse checkerboard (1-px checker is the Sobel Nyquist null).
    flat = np.full((64, 64, 3), 120, dtype=np.uint8)
    assert V.texture_energy(flat) == pytest.approx(0.0, abs=1e-6)
    chk = np.zeros((64, 64, 3), dtype=np.uint8)
    ys, xs = np.indices((64, 64))
    chk[((ys // 4 + xs // 4) % 2) == 0] = 255
    assert V.texture_energy(chk) > 50.0

    # Pair plan splits within-shot and across-cut pairs cleanly.
    shots = [0] * 40 + [1] * 40
    cuts = [40]
    plan = V.pair_plan(shots, cuts, gaps=(1, 10), step=20)
    within = [p for p in plan if p["kind"] == "within"]
    across = [p for p in plan if p["kind"] == "across_cut"]
    assert all(shots[p["a"]] == shots[p["b"]] for p in within)
    assert all(shots[p["a"]] != shots[p["b"]] for p in across)
    assert len(across) == 3


def test_common_stats_and_pool_map():
    assert common.quantiles([])["n"] == 0
    assert common.quantiles([np.nan, np.inf])["median"] is None
    q = common.quantiles([1.0, 2.0, 3.0, 4.0, 5.0])
    assert q["n"] == 5 and q["median"] == 3.0 and q["mean"] == 3.0
    assert common.bootstrap_median_ci([]) is None
    ci = common.bootstrap_median_ci([1.0, 2.0, 3.0, 4.0, 5.0], n=200, seed=0)
    assert ci is not None and ci[0] <= 3.0 <= ci[1]
    assert common.pool_map(_square_worker, [1, 2, 3, 4], workers=1) == [1, 4, 9, 16]
    assert common.pool_map(_square_worker, [1, 2, 3, 4], workers=2) == [1, 4, 9, 16]


def test_learned_device_and_loftr_dual_mask_guard(monkeypatch):
    monkeypatch.setenv("CV_DEVICE", "cpu")
    assert learned.device().type == "cpu"

    # Regression test for LoFTR dual-mask bug where mask2 indexed the unfiltered p2 array.
    torch = pytest.importorskip("torch")

    class _FakeLoFTR:
        def __call__(self, inp):
            return {
                "keypoints0": torch.tensor([[10.0, 10.0], [50.0, 10.0], [90.0, 10.0]]),
                "keypoints1": torch.tensor([[10.0, 10.0], [50.0, 10.0], [90.0, 10.0]]),
                "confidence": torch.tensor([0.9, 0.9, 0.9]),
            }

    monkeypatch.setitem(learned._MODELS, "loftr", _FakeLoFTR())
    img = np.zeros((64, 128, 3), dtype=np.uint8)
    m1 = np.ones((64, 128), dtype=bool)
    m1[:, :30] = False                 # drops point 0
    m2 = np.ones((64, 128), dtype=bool)
    m2[:, 70:] = False                 # drops point 2
    out = learned.loftr(img, img, width=128, mask1=m1, mask2=m2, conf=0.5)
    assert len(out["pts1"]) == 1 and len(out["pts2"]) == 1
    assert out["pts1"][0, 0] == pytest.approx(50.0, abs=1.0)
