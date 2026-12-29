"""Metrics and data preparation of the lesson on cases with a known answer. No GPU."""
from __future__ import annotations

import numpy as np

from integrations.vggt import eth3d, lab


def test_window_depth_takes_the_surface_and_refuses_an_edge():
    d = np.full((60, 60), np.inf, np.float32)
    d[::3, ::3] = 2.0                 # sparse laser points on a wall at 2 m
    d[:, 40:] = np.where(np.isfinite(d[:, 40:]), 5.0, np.inf)  # and at 5 m from column 40 on
    v = eth3d.window_depth(d, np.array([[20.2, 20.4], [40.0, 30.0], [50.0, 30.0], [1.0, 30.0]]))
    assert v.tolist() == [2.0, 0.0, 5.0, 0.0]   # wall, edge, second wall, too near to the border
    assert eth3d.window_depth(np.full((20, 20), np.inf), np.array([[10.0, 10.0]])).tolist() == [0.0]


def test_cloud_error_of_a_shifted_plane():
    g = np.stack(np.meshgrid(np.linspace(0, 1, 60), np.linspace(0, 1, 60)), -1).reshape(-1, 2)
    true = np.c_[g, np.zeros(len(g))]
    e = lab.cloud_error(true + [0, 0, 0.25], true)
    assert abs(e["acc"] - 0.25) < 1e-9 and abs(e["comp"] - 0.25) < 1e-9
    half = lab.cloud_error(true[g[:, 0] < 0.5], true)   # half of the plane is missing: exact, but not complete
    assert half["acc"] < 1e-9 and half["comp"] > 0.1


def test_missing_photos_count_as_missed_pairs():
    rng = np.random.default_rng(0)
    T = np.tile(np.eye(4), (4, 1, 1))
    T[:, :3, 3] = rng.normal(size=(4, 3))
    assert lab.pose_scores(T, T, np.ones(4, bool))["auc30"] == 1.0
    s = lab.pose_scores(T, T, np.array([True, True, True, False]))
    assert s["placed"] == 3 and abs(s["auc30"] - 0.5) < 1e-9   # 3 of 6 pairs
    assert lab.pose_scores(T, T, np.zeros(4, bool))["auc30"] == 0.0


def test_true_matches_of_two_shifted_cameras():
    """A wall at 2 m. The second camera stands 0.2 m to the right: each point moves f * 0.2 / 2 = 14 pixels = 1 patch."""
    K = np.array([[140.0, 0, 97.5], [0, 140.0, 69.5], [0, 0, 1]])
    T = np.tile(np.eye(4), (2, 1, 1))
    T[1, 0, 3] = -0.2
    src, dst = lab.true_matches({"depth": np.full((2, 140, 196), 2.0), "T_cw": T}, 0, 1, [K, K])
    assert len(src) == 10 * 13
    assert np.abs(dst[:, 0] - (src % 14 - 1)).max() < 0.05 and np.abs(dst[:, 1] - src // 14).max() < 0.05


def test_separation_counts_ordered_pairs():
    from integrations.vggt.report import separation
    a = np.array
    assert separation(a([3.0, 4.0]), a([1.0, 2.0])) == 1.0
    assert separation(a([1.0, 2.0]), a([1.0, 2.0])) == 0.5
