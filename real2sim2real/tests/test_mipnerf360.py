"""Mip-NeRF 360 scenario helpers: occlusion-aware carving (plugins/assets_visible.py), the splat PLY reader,
the experiment's interval and floor check. Real Mip-NeRF 360 data is not needed (the data stays out of git)."""
import json
import os

import numpy as np
import pytest

from real2sim2real.core import dispatch
from real2sim2real.core.bundle import SceneBundle
from real2sim2real.experiments import mipnerf360_hold as X
from real2sim2real.plugins import assets_visible as AV
from real2sim2real.policy import rollout as R

os.environ.setdefault("MUJOCO_GL", "egl")


@pytest.fixture(scope="module")
def scene(tmp_path_factory):
    b = SceneBundle(tmp_path_factory.mktemp("mip") / "tabletop").create()
    for p, kw in (("capture.synthetic", {"n_frames": 32, "width": 320, "height": 240}), ("poses.arkit", {}),
                  ("metric.gravity_floor", {}), ("segment.truth", {}),
                  ("assets.hull_visible", {"depth_from": "capture", "min_inside": 0.8})):
        dispatch.run(b, p, kw)
    return b


def test_visible_carving_matches_true_shapes(scene):
    """assets.hull_visible on exact depth: the bounds of tests/test_assets_hull.py (volume 15 %, height 1 cm)."""
    import trimesh
    truth = {o["name"]: o for o in json.loads((scene.root / "truth" / "truth.json").read_text())["objects"]}
    inst = {o["id"]: o for o in json.loads((scene.stage_dir("assets") / "instances.json").read_text())["objects"]}
    for name in ("tea_tin", "mug", "box", "block"):
        t, o = truth[name], inst[name]
        if t["shape"] == "cylinder":
            vol, height = np.pi * t["size"][0] ** 2 * 2 * t["size"][1], 2 * t["size"][1]
        else:
            vol, height = 8 * np.prod(t["size"]), 2 * t["size"][2]
        assert 0.85 < o["volume_m3"] / vol < 1.15, (name, o["volume_m3"], vol)
        mesh = trimesh.load(scene.stage_dir("assets") / o["mesh"], force="mesh")
        assert abs(mesh.extents[2] - height) < 0.01, (name, mesh.extents)
    assert inst["table"]["kind"] == "support"


def test_occluded_views_do_not_vote():
    """One point, four views from the same spot. Views 0-2 see it on their surface, inside the mask. View 3 sees a
    nearer surface in front of it (occluded) and its mask shows background there. The silhouette rule rejects the
    point (3 of 4 views inside, below 80 %); the visible rule gives view 3 no vote and keeps it."""
    from real2sim2real.plugins.segment_assets import silhouette_filter
    K = np.array([[100.0, 0, 50], [0, 100.0, 50], [0, 0, 1]])
    T = np.eye(4)                                   # camera at the origin looking along +z
    P = np.array([[0.0, 0.0, 1.0]])
    masks = np.zeros((4, 100, 100), np.uint8)
    masks[:3, 45:55, 45:55] = 1                     # views 0-2: the object around the centre pixel
    depth = {i: np.full((100, 100), 1.0) for i in range(3)}
    depth[3] = np.full((100, 100), 0.5)             # view 3: an occluder at 0.5 m
    frames = [(i, K, T) for i in range(4)]
    assert len(silhouette_filter(P, frames, masks, 1, 0.8)) == 0
    assert len(AV.visible_filter(P, frames, masks, 1, lambda i: depth[i], min_inside=0.8)) == 1
    depth[3] = np.full((100, 100), 2.0)             # view 3 now looks through the point at a wall behind it
    assert len(AV.visible_filter(P, frames, masks, 1, lambda i: depth[i], min_inside=0.8)) == 0


def test_largest_cluster_drops_the_far_blob():
    rng = np.random.default_rng(0)
    big = rng.normal(0, 0.01, (500, 3))
    small = rng.normal(0, 0.01, (50, 3)) + [0.5, 0, 0]
    kept = AV.largest_cluster(np.vstack([big, small]))
    assert len(kept) == 500 and np.all(kept[:, 0] < 0.2)


def test_splat_ply_round_trip(tmp_path):
    pytest.importorskip("plyfile")
    from real2sim2real.plugins import recon_gsplat as RG
    from real2sim2real.plugins import splat_depth as SD
    n = 7
    rng = np.random.default_rng(1)
    params = {"means": rng.normal(size=(n, 3)).astype(np.float32), "sh0": rng.normal(size=(n, 1, 3)).astype(np.float32),
              "shN": rng.normal(size=(n, 15, 3)).astype(np.float32), "opacities": rng.normal(size=n).astype(np.float32),
              "scales": rng.normal(size=(n, 3)).astype(np.float32), "quats": rng.normal(size=(n, 4)).astype(np.float32)}
    RG.save_ply(tmp_path / "s.ply", params)
    back = SD.load_ply(tmp_path / "s.ply")
    for k in params:
        np.testing.assert_allclose(back[k], params[k], rtol=0, atol=1e-6, err_msg=k)


def test_wilson_matches_the_rollout_interval():
    for k, n in ((0, 8), (50, 100), (200, 200)):
        np.testing.assert_allclose(X.wilson(k, n), R.wilson(k, n))
