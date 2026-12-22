"""poses.lingbot: the camera and depth geometry against a scene with a known answer. No network and no GPU."""
from __future__ import annotations

import numpy as np
import pytest

from real2sim2real.core import frames as F
from real2sim2real.core.registry import Registry
from real2sim2real.plugins import poses_lingbot as L


def plane_scene(n=12, size=(98, 126), f=110.0, wall_z=4.0):
    """Cameras that slide along x and turn a little, in front of the plane z = wall_z. Exact depth maps."""
    h, w = size
    K = np.array([[f, 0, (w - 1) / 2], [0, f, (h - 1) / 2], [0, 0, 1.0]])
    T, depth = [], []
    v, u = np.mgrid[0:h, 0:w]
    rays = np.stack([(u - K[0, 2]) / f, (v - K[1, 2]) / f, np.ones((h, w))], -1)
    for k in range(n):
        a = np.radians(1.5 * k)
        R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
        t = np.array([0.1 * k, 0.02 * k, 0.0])
        depth.append((wall_z - t[2]) / (rays @ R.T)[..., 2])
        T.append(F.homogeneous(R, t))
    return np.array(depth), np.tile(K, (n, 1, 1)), np.array(T)


@pytest.mark.parametrize("size", [(1920, 1080), (1080, 1920), (779, 520), (640, 480)])
def test_intrinsics_come_back_through_the_resize(size):
    """A pinhole camera with a known focal length, seen through the resize and cut of the network."""
    w, h = size
    fx, fy = 0.9 * w, 0.9 * w
    resized, top, hn = L.network_size(w, h)
    assert resized % 14 == 0 and hn <= 518 and top + hn <= resized
    fov_w = 2 * np.arctan(L.NET_WIDTH / 2 / (fx * L.NET_WIDTH / w))
    fov_h = 2 * np.arctan(hn / 2 / (fy * resized / h))
    K = L.capture_intrinsics(fov_h, fov_w, w, h)
    assert np.allclose([K[0, 0], K[1, 1]], [fx, fy])
    assert abs(K[0, 2] - (w - 1) / 2) < 1e-6
    assert abs(K[1, 2] - (h - 1) / 2) <= 0.5 * h / resized + 1e-9  # an odd number of cut rows moves the centre by half a row
    Kn = L.network_intrinsics(K, w, h)
    assert np.allclose(Kn[:2, 2], [(L.NET_WIDTH - 1) / 2, (hn - 1) / 2])
    # One 3D point: the pixel in the network input and in the capture frame name the same place (edge coordinates).
    P = np.array([0.2, -0.1, 1.5])
    full, net = (K @ P)[:2] / P[2] + 0.5, (Kn @ P)[:2] / P[2] + 0.5
    assert np.allclose(net, [full[0] * L.NET_WIDTH / w, full[1] * resized / h - top])


def test_consistent_points_lie_on_the_plane():
    depth, K, T = plane_scene()
    images = np.zeros((*depth.shape, 3), np.uint8)
    pts = L.consistent_points(depth, np.ones_like(depth), K, T, images)
    assert len(pts["xyz"]) > 500 and pts["track"].min() >= 2
    assert np.abs(pts["xyz"][:, 2] - 4.0).max() < 1e-9
    assert np.median(pts["error"]) < 0.05


def test_a_wrong_depth_map_raises_the_error_or_loses_the_point():
    depth, K, T = plane_scene()
    bad = depth.copy()
    bad[5] *= 1.03  # inside the 5 % tolerance: the points stay, the error shows it
    images = np.zeros((*depth.shape, 3), np.uint8)
    conf = np.ones_like(depth)
    good_pts, bad_pts = (L.consistent_points(d, conf, K, T, images) for d in (depth, bad))
    assert bad_pts["error"].mean() > 5 * good_pts["error"].mean()
    bad[5] = depth[5] * 1.5  # outside the tolerance: no view agrees with frame 5
    lost = L.consistent_points(bad, conf, K, T, images)
    assert np.abs(lost["xyz"][:, 2] - 4.0).max() < 0.01


def test_pairs_follow_the_shared_surface():
    depth, K, T = plane_scene(n=30)
    turned = T.copy()
    turned[15:, :3, :3] = turned[15:, :3, :3] @ np.diag([-1.0, 1.0, -1.0])  # the second half looks the other way
    share = L.covisibility(depth, K, turned)
    assert np.allclose(np.diag(share), 1.0)
    pairs = L.covisible_pairs(share, neighbours=3)
    across = [(i, j) for i, j in pairs if i < 15 <= j]
    assert all(j - i <= 3 for i, j in across)                 # only the neighbours in time cross the turn
    assert all((i, i + 1) in pairs for i in range(29))
    assert any(j - i > 3 for i, j in pairs)                   # frames that see the same wall are matched
    assert len(pairs) == len(set(pairs)) and all(i < j for i, j in pairs)


def test_refinement_check():
    assert L.accept_refinement(100, 95, 0.6)[0]
    assert not L.accept_refinement(100, 60, 0.6)[0]
    assert not L.accept_refinement(100, 100, 3.0)[0]
    assert not L.accept_refinement(100, 100, float("nan"))[0]


def test_mutual_matches_find_a_permutation():
    torch = pytest.importorskip("torch")
    g = torch.Generator().manual_seed(0)
    a = torch.nn.functional.normalize(torch.randn(200, 128, generator=g), dim=1)
    perm = torch.randperm(200, generator=g)
    m = L.mutual_matches(a, a[perm])
    assert len(m) == 200 and np.array_equal(perm.numpy()[m[:, 1]], m[:, 0])
    assert len(L.mutual_matches(a, torch.cat([a, a]))) == 0   # two equal candidates: the ratio test refuses both


def test_a_quarter_turn_in_the_path_is_reported():
    _, _, T = plane_scene(n=20)
    assert L.turn_jumps(T) == []
    T[12:, :3, :3] = np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]]) @ T[12:, :3, :3]
    assert L.turn_jumps(T) == [12]


def test_registry_entry():
    r = Registry.load()
    spec = r.get("poses.lingbot")
    assert spec.stage == "poses" and spec.env in r.envs and "Apache-2.0" in spec.license
