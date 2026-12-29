"""Loader: member filter, back-projection, and (when the data is present) the pose convention."""
import numpy as np
import pytest

from real2sim2real.benchmarks.omniworld import data as D
from real2sim2real.benchmarks.omniworld.fetch import wanted


def test_member_filter_keeps_only_the_protocol_files():
    assert wanted("a_split-1/camera_poses.npy", 200) and wanted("a_split-1/video.mp4", 200)
    assert wanted("a_split-1/depth/000199.npy", 200) and not wanted("a_split-1/depth/000200.npy", 200)
    assert wanted("a_split-1/image/000000.png", 200) and not wanted("a_split-1/flow/000000.npy", 200)
    assert not wanted("a_split-1/depth/", 200)


def test_backproject_then_project_returns_the_pixel():
    K = np.array([[500.0, 0, 320], [0, 480.0, 240], [0, 0, 1]])
    d = np.full((6, 9), 3.0)
    P = D.backproject(d, K)
    u = K[0, 0] * P[..., 0] / P[..., 2] + K[0, 2]
    v = K[1, 1] * P[..., 1] / P[..., 2] + K[1, 2]
    U, V = np.meshgrid(np.arange(9) + 0.5, np.arange(6) + 0.5)
    assert np.allclose(u, U) and np.allclose(v, V) and np.allclose(P[..., 2], 3.0)


SEQS = D.sequences() if D.root().joinpath("bench_f200").exists() else []


@pytest.mark.skipif(not SEQS, reason="benchmark not unpacked (fetch.py extract)")
def test_poses_are_camera_to_world():
    # Depth of frame 0 moved into frame 10 must agree with the depth of frame 10 for the right convention.
    checked = 0
    for seq in SEQS[:5]:
        c2w = D.warp_depth_error(seq, 0, 10, "c2w")
        w2c = D.warp_depth_error(seq, 0, 10, "w2c")
        assert c2w < 0.05, (seq.name, c2w)
        assert c2w < w2c, (seq.name, c2w, w2c)
        checked += 1
    assert checked > 0
