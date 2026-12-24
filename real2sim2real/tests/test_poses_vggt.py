"""poses.vggt without the network: registry entry, picture resize, partners and points of an unordered photo set."""
from __future__ import annotations

import numpy as np

from real2sim2real.core.registry import Registry
from real2sim2real.plugins import poses_lingbot as L
from real2sim2real.plugins import poses_vggt as V
from real2sim2real.tests.test_poses_lingbot import plane_scene


def test_registry_entry_names_the_weight_license():
    r = Registry.load()
    spec = r.get("poses.vggt")
    assert spec.stage == "poses" and spec.env in r.envs and "CC BY-NC" in spec.license


def test_network_images_have_the_size_of_network_size():
    for w, h in ((640, 480), (1080, 1920), (1600, 1063)):
        x = V.network_images([np.zeros((h, w, 3), np.uint8)] * 2)
        assert x.shape == (2, L.network_size(w, h)[2], 518, 3) and x.shape[1] % 14 == 0


def test_partners_are_the_photos_with_the_most_shared_surface():
    share = np.array([[1, .9, .1, 0], [.8, 1, .3, 0], [.2, .4, 1, 0], [0, 0, 0, 1.0]])
    p = V.partners(share, count=2)
    assert p[0].tolist() == [1, 2] and p[1].tolist() == [0, 2] and p[2].tolist() == [1, 0] and p[3].tolist() == []


def test_points_do_not_depend_on_the_photo_order():
    """Neighbours in time fail for shuffled photos that lie far apart. Partners by shared surface do not."""
    depth, K, T = plane_scene(n=12)
    order = np.random.default_rng(0).permutation(12)
    images = np.zeros((*depth.shape, 3), np.uint8)

    def points(o):
        share = L.covisibility(depth[o], K[o], T[o])
        return L.consistent_points(depth[o], np.ones_like(depth), K[o], T[o], images, partners=V.partners(share, count=11))  # all, so that a tie cannot cut the list
    a, b = points(np.arange(12)), points(order)
    assert np.abs(a["xyz"][:, 2] - 4.0).max() < 1e-9
    assert len(a["xyz"]) == len(b["xyz"]) and sorted(a["track"]) == sorted(b["track"])


def test_a_photo_without_partner_gives_no_points():
    depth, K, T = plane_scene(n=3)
    pts = L.consistent_points(depth, np.ones_like(depth), K, T, np.zeros((*depth.shape, 3), np.uint8),
                              partners=[np.array([1]), np.array([0]), np.array([], int)])
    assert len(pts["xyz"]) and pts["track"].max() == 2


def test_agreement_ignores_world_and_unit_and_sees_a_wrong_turn():
    _, _, T = plane_scene(n=8)
    T = T.copy()
    T[:, :3, 3] += np.random.default_rng(0).normal(size=(8, 3))
    c, s = np.cos(1.0), np.sin(1.0)
    G = np.array([[c, -s, 0, 3], [s, c, 0, -2], [0, 0, 1, 5], [0, 0, 0, 1.0]])
    other = G @ T
    other[:, :3, 3] *= 7.0
    assert V.agreement(T, other) == 1.0
    other[4:, :3, :3] = other[4:, :3, :3] @ G[:3, :3]     # photos 4 to 7 turned by 57 degrees
    assert abs(V.agreement(T, other) - 6 / 28) < 1e-9     # only the six pairs of photos 0 to 3 are left


def test_a_guessed_path_stops_the_stage(monkeypatch, tmp_path):
    """The network is replaced by random cameras: the two passes contradict each other."""
    from types import SimpleNamespace

    import pytest
    rng = np.random.default_rng(0)

    def guess(model, images):
        T = np.tile(np.eye(4), (len(images), 1, 1))
        T[:, :3, :3] = np.linalg.qr(rng.normal(size=(len(images), 3, 3)))[0]
        T[:, :3, :3] *= np.linalg.det(T[:, :3, :3])[:, None, None]
        T[:, :3, 3] = rng.normal(size=(len(images), 3))
        return {"T_wc": T}
    monkeypatch.setattr(V, "forward", guess)
    monkeypatch.setattr(V, "load_model", lambda *a: None)
    monkeypatch.setattr(V.C, "read", lambda p: SimpleNamespace(n=6, image=lambda i: np.zeros((480, 640, 3), np.uint8)))
    with pytest.raises(RuntimeError, match="is a guess"):
        V.run(tmp_path, tmp_path, {})


def test_photos_without_any_match_keep_the_network_poses(tmp_path, monkeypatch):
    """Gray photos have no SIFT features. Photos of different noise have features, but no match. In the third
    case the matches are random, so they fit no geometry. All three keep the network result."""
    import pytest
    pytest.importorskip("pycolmap")
    pytest.importorskip("torch")
    from real2sim2real.core import capture as C
    _, _, T = plane_scene(n=3)
    K = np.array([[300.0, 0, 159.5], [0, 300.0, 119.5], [0, 0, 1]])
    rng = np.random.default_rng(0)
    gray = [np.full((240, 320, 3), 90 + 40 * i, np.uint8) for i in range(3)]
    noise = [rng.integers(0, 255, (60, 80, 3), np.uint8).repeat(4, 0).repeat(4, 1) for _ in range(3)]
    for name, photos in (("gray", gray), ("noise", noise), ("random", noise)):
        if name == "random":
            monkeypatch.setattr(L, "mutual_matches", lambda a, b, *_: np.stack(
                [rng.permutation(min(len(a), len(b)))[:60], rng.permutation(min(len(a), len(b)))[:60]], 1).astype(np.uint32))
        C.write(tmp_path / name, photos, K)
        cap = C.read(tmp_path / name)
        _, good, stats = L.refine(cap, K, T, [(0, 1), (1, 2)], tmp_path / (name + "_work"), {})
        assert good == [] and stats["points"] == 0 and stats["error_px_rounds"] == []
    assert L.accept_refinement(3, 0, float("inf"))[0] is False
