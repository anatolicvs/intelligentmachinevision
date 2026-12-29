"""merge_demos.py: episodes of several collections become one file in collection order; mismatches stop it."""
import json

import numpy as np
import pytest

h5py = pytest.importorskip("h5py")
from vla.urdf2vla.merge_demos import merge  # noqa: E402

ATTRS = {"urdf2vla_format": 2, "robot_name": "franka", "env_id": "Urdf2Vla-Franka-PickPlace-Teleop", "fps": 20.0,
         "action_names": json.dumps(["j1", "main_gripper.scalar"]), "state_names": json.dumps(["j1", "main_gripper.scalar"]),
         "joint_names_sim_order": json.dumps(["j1", "f1"]), "cameras": "[]", "vla_interface": "{}"}


def make(path, n, offset, success=None, **override):
    with h5py.File(path, "w") as f:
        g = f.create_group("data")
        for k, v in {**ATTRS, **override, "total": n}.items():
            g.attrs[k] = v
        for i in range(n):
            d = g.create_group(f"demo_{i}")
            d.attrs["success"] = True if success is None else success[i]
            d.create_dataset("actions", data=np.full((3, 2), offset + i, np.float32))
    return path


def test_merge_keeps_order_and_skips_failed(tmp_path):
    # 11 episodes: demo_10 must come after demo_9, not after demo_1
    a = make(tmp_path / "a.hdf5", 11, 0)
    b = make(tmp_path / "b.hdf5", 3, 100, success=[True, False, True])
    r = merge(tmp_path / "m.hdf5", [a, b])
    assert r["episodes"] == 13
    assert [c["kept"] for c in r["inputs"]] == [11, 2]
    with h5py.File(tmp_path / "m.hdf5") as f:
        g = f["data"]
        assert g.attrs["total"] == 13
        firsts = [float(g[f"demo_{i}/actions"][0, 0]) for i in range(13)]
        assert firsts == [*range(11), 100.0, 102.0]
        assert g["demo_12"].attrs["merged_from"] == "b.hdf5:demo_2"


def test_merge_refuses_other_cameras(tmp_path):
    a = make(tmp_path / "a.hdf5", 2, 0)
    b = make(tmp_path / "b.hdf5", 2, 0, cameras='[{"name": "wrist_cam"}]')
    with pytest.raises(ValueError, match="cameras"):
        merge(tmp_path / "m.hdf5", [a, b])
