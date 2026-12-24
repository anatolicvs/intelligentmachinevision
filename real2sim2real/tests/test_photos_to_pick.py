"""The truth check of experiments/photos_to_pick.py, and the photo input of openarm/run.py."""
import numpy as np
import pytest

from real2sim2real.experiments import photos_to_pick as P
from real2sim2real.fixtures import tabletop as T
from real2sim2real.openarm.run import FEW_PHOTOS, chain


def _true_objects(turn=0.7, shift=(1.0, -2.0)):
    """The true table scene in another world: turned about the vertical and moved."""
    name = {v: k for k, v in P.TRUE_NAME.items()}
    R = np.array([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]])
    rows = []
    for o in T.OBJECTS:
        size = [2 * o[2][0], 2 * o[2][0], 2 * o[2][1]] if o[1] == "cylinder" else [2 * v for v in o[2]]
        rows.append({"id": name[o[0]], "size_m": size, "position": [*(R @ np.array(o[3]) + shift), T.TABLE["height"]]})
    return rows


def test_the_true_scene_is_right_in_any_world():
    e = P.scene_errors(_true_objects(), T.TABLE["height"])
    assert e["right"] and e["tin_size"] < 1e-9 and e["object_distances"] < 1e-9


@pytest.mark.parametrize("break_it", ["height", "missing", "scale", "moved"])
def test_a_wrong_scene_is_not_right(break_it):
    objs, height = _true_objects(), T.TABLE["height"]
    if break_it == "height":
        height += 0.04
    if break_it == "missing":
        objs = objs[:-1]
    if break_it == "scale":
        for o in objs:
            o["position"] = [1.2 * v for v in o["position"]]
    if break_it == "moved":
        objs[0]["position"][0] += 0.1
    assert not P.scene_errors(objs, height)["right"]


def test_few_photos_all_train_the_splat(tmp_path):
    def test_every(n):
        d = tmp_path / str(n)
        d.mkdir()
        for i in range(n):
            (d / f"{i}.jpg").touch()
        steps = dict(chain(d, ["table", "mug"], "mug", 150, 7000, 10, poses="poses.vggt"))
        assert "poses.vggt" in steps and "poses.colmap" not in steps
        return steps["recon.gsplat"].get("test_every")
    assert test_every(5) == 0 and test_every(FEW_PHOTOS + 1) is None
