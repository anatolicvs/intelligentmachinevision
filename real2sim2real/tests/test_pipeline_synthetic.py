"""The first stages on the synthetic tabletop, checked against the MuJoCo truth."""
import json
import os

import numpy as np
import pytest

from real2sim2real.core import capture as C
from real2sim2real.core import dispatch
from real2sim2real.core import frames as F
from real2sim2real.core import geometry as G
from real2sim2real.core.bundle import SceneBundle
from real2sim2real.plugins.poses import read_cameras

os.environ.setdefault("MUJOCO_GL", "egl")


@pytest.fixture(scope="module")
def scene(tmp_path_factory):
    b = SceneBundle(tmp_path_factory.mktemp("r2s") / "tabletop").create()
    dispatch.run(b, "capture.synthetic", {"n_frames": 24, "width": 320, "height": 240})
    dispatch.run(b, "poses.arkit")
    dispatch.run(b, "metric.gravity_floor")
    return b


def test_capture_round_trip(scene, tmp_path):
    cap = C.read(scene.capture_dir)
    assert cap.n == 24 and (cap.width, cap.height) == (320, 240)
    # ZIP round trip with the safety checks.
    import shutil
    z = shutil.make_archive(str(tmp_path / "cap"), "zip", scene.capture_dir)
    cap2 = C.read(z, extract_to=tmp_path / "x")
    assert np.allclose(cap2.camera_from_world, cap.camera_from_world) and np.allclose(cap2.K, cap.K)
    truth = np.load(scene.root / "truth" / "truth_frames.npz")
    d = cap.depth_m(3)
    ok = d > 0
    assert np.abs(d[ok] - truth["depth"][3][ok]).max() < 0.0006  # millimetre storage


def test_capture_rejects_gaps(scene, tmp_path):
    import shutil
    bad = tmp_path / "bad"
    shutil.copytree(scene.capture_dir, bad)
    (bad / "images" / "Image_000002.jpg").unlink()
    with pytest.raises(ValueError, match="without gaps"):
        C.read(bad)


def test_metric_world_matches_truth(scene):
    cams = read_cameras(scene.stage_dir("metric") / "cameras.json")
    assert cams["world"] == "z_up" and cams["metric"]
    T_est = F.invert_rigid(cams["T_cw"])
    T_true = np.load(scene.root / "truth" / "truth_frames.npz")["T_world_from_cam_zup"]
    # Heights are absolute: the floor is z = 0 in both worlds.
    assert np.abs(T_est[:, 2, 3] - T_true[:, 2, 3]).max() < 0.01
    # The rest is a turn about +z and a shift: fit it without scale, then compare.
    al = G.align_trajectories(T_est, T_true, with_scale=False)
    tilt = np.degrees(np.arccos(np.clip(al.sim3.R[2, 2], -1, 1)))
    assert tilt < 0.2 and al.rmse_m < 0.002 and al.rotation_rmse_deg < 0.1
    rep = json.loads((scene.stage_dir("metric") / "metric_transform.json").read_text())
    assert rep["scale_source"] == "arkit" and rep["floor"]["tilt_to_gravity_deg"] < 1.0
    # The table top (0.74 m in the truth) is a support plane.
    assert any(abs(s["height_m"] - 0.74) < 0.01 for s in rep["supports"]), rep["supports"]


def test_manifest_records_every_stage(scene):
    m = scene.manifest()
    assert m["selected"] == {"capture": "capture.synthetic", "poses": "poses.arkit", "metric": "metric.gravity_floor"}
    assert all(r["status"] == "done" and r["code"]["repository"] for r in m["records"])
    assert not (scene.capture_dir / "result.json").exists()  # the capture folder stays a clean bundle


def test_no_wall_of_the_room_looks_like_another():
    """Equal walls let a camera pose method confuse the sides of the room (a quarter turn looks the same)."""
    import re
    from real2sim2real.fixtures import tabletop
    walls = {w: sorted(re.findall(rf'name="picture_{w}\d+".*? size="[^"]*" rgba="([^"]*)"', tabletop.scene_xml()))
             for w in "nsew"}
    assert all(len(v) >= 10 for v in walls.values())
    assert len({tuple(v) for v in walls.values()}) == 4
    assert all(len(set(rgba.split()[:3])) == 1 for v in walls.values() for rgba in v)  # gray: no color word fits
