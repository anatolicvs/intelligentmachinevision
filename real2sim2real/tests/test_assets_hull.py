"""Assets from depth and exact masks, scored against the true shapes; then the full chain to a settled scene."""
import json
import os

import numpy as np
import pytest

from real2sim2real.core import dispatch
from real2sim2real.core.bundle import SceneBundle

os.environ.setdefault("MUJOCO_GL", "egl")


@pytest.fixture(scope="module")
def scene(tmp_path_factory):
    b = SceneBundle(tmp_path_factory.mktemp("r2s") / "tabletop").create()
    for p, kw in (("capture.synthetic", {"n_frames": 32, "width": 320, "height": 240}), ("poses.arkit", {}),
                  ("metric.gravity_floor", {}), ("segment.truth", {}), ("assets.hull", {}), ("physics.table", {}),
                  ("curate.geometric", {}), ("export.mujoco_urdf", {})):
        dispatch.run(b, p, kw)
    return b


def _truth(b):
    return {o["name"]: o for o in json.loads((b.root / "truth" / "truth.json").read_text())["objects"]}


def _truth_to_metric(b):
    """Rigid map from the MuJoCo truth world into the metric world, fitted on the camera centres."""
    from real2sim2real.core import frames as F
    from real2sim2real.core import geometry as G
    from real2sim2real.plugins.poses import read_cameras
    T_est = F.invert_rigid(read_cameras(b.stage_dir("metric") / "cameras.json")["T_cw"])
    T_true = np.load(b.root / "truth" / "truth_frames.npz")["T_world_from_cam_zup"]
    return G.align_trajectories(T_true, T_est, with_scale=False).sim3


def test_hull_objects_match_true_shapes(scene):
    import trimesh
    truth = _truth(scene)
    to_metric = _truth_to_metric(scene)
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
        # The body origin is the bottom centre: truth centre minus half the height.
        bottom_centre = to_metric.apply(np.array(t["position"]) - [0, 0, height / 2])
        assert np.linalg.norm(np.array(o["position"]) - bottom_centre) < 0.01, name


def test_roles_and_settle_on_reconstructed_assets(scene):
    cur = {r["id"]: r for r in json.loads((scene.stage_dir("curate") / "sim_curation.json").read_text())["objects"]}
    assert cur["table"]["sim_role"] == "Support"
    assert {k for k, r in cur.items() if r["sim_role"] == "Movable"} == {"tea_tin", "mug", "box", "block"}
    assert cur["tea_tin"]["task_role"] == "target" and cur["mug"]["task_role"] == "distractor"
    rep = json.loads((scene.stage_dir("export") / "sim_report.json").read_text())
    assert rep["all_stable"], rep["bodies"]
