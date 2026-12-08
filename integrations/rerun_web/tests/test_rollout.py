"""Tests of rollout.py (ours). Runs in the Playground environment of the Nemotron-VLA lesson:

  $IMV_DATA/nemotron_vla/playground_src/.venv/bin/python -m pytest integrations/rerun_web/tests/test_rollout.py -q

The main check: a geom pose rebuilt from the body pose and the local geom pose (what the viewer does with our
Transform3D entities) equals MjData.geom_xpos and geom_xmat. Then the recording shows the exact simulated scene.
"""

from __future__ import annotations

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")
pytest.importorskip("torch")
pytest.importorskip("mujoco_playground")
rollout = pytest.importorskip("integrations.rerun_web.rollout")

MJCF = """
<mujoco>
  <asset>
    <mesh name="tet" vertex="0 0 0  0.1 0 0  0 0.1 0  0 0 0.1"/>
    <material name="yellow" rgba="1 0.8 0.1 1"/>
  </asset>
  <worldbody>
    <geom name="floor" type="plane" size="1 1 0.1"/>
    <body name="link1" pos="0 0 0.1">
      <joint name="j1" type="hinge" axis="0 0 1"/>
      <geom name="g_mesh" type="mesh" mesh="tet" pos="0.05 0 0" euler="0 30 0" material="yellow" group="2"/>
      <geom name="g_collision" type="box" size="0.02 0.02 0.02" group="3"/>
      <body name="link2" pos="0.2 0 0" euler="10 0 0">
        <joint name="j2" type="hinge" axis="0 1 0"/>
        <geom name="g_box" type="box" size="0.01 0.02 0.03" pos="0 0.01 0" euler="0 0 45" rgba="0 1 0 1"/>
        <geom name="g_hidden" type="sphere" size="0.01" rgba="1 0 0 0"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position joint="j1"/>
    <position joint="j2"/>
  </actuator>
</mujoco>
"""


def quat_mat(q_wxyz: np.ndarray) -> np.ndarray:
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, np.asarray(q_wxyz, np.float64))
    return m.reshape(3, 3)


def test_visual_geoms_skip_collision_hidden_and_plane():
    m = mujoco.MjModel.from_xml_string(MJCF)
    names = [m.geom(g).name for g in rollout.visual_geoms(m)]
    assert names == ["g_mesh", "g_box"]


def test_rebuilt_geom_pose_equals_mujoco():
    m = mujoco.MjModel.from_xml_string(MJCF)
    d = mujoco.MjData(m)
    d.qpos[:] = [0.7, -0.4]
    mujoco.mj_forward(m, d)
    geo, arrays = rollout.geometry(m)
    assert geo["bodies"] == ["link1", "link2"]
    for g in geo["geoms"]:
        b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, g["body"])
        rb = quat_mat(d.xquat[b])
        pos = d.xpos[b] + rb @ np.array(g["pos"])
        rot = rb @ quat_mat(g["quat_wxyz"])
        assert np.allclose(pos, d.geom_xpos[g["index"]], atol=1e-6)
        assert np.allclose(rot, d.geom_xmat[g["index"]].reshape(3, 3), atol=1e-6)
    mesh = next(g for g in geo["geoms"] if g["kind"] == "mesh")
    assert arrays[f"mesh_vert_{mesh['index']}"].shape == (4, 3)
    assert arrays[f"mesh_face_{mesh['index']}"].shape[1] == 3
    assert mesh["rgba"] == pytest.approx([1.0, 0.8, 0.1, 1.0], abs=1e-4)


def test_parse_episodes():
    assert rollout.parse_episodes(["left:10000", "right:3"]) == [("left", 10000), ("right", 3)]
    with pytest.raises(SystemExit):
        rollout.parse_episodes(["up:1"])
    with pytest.raises(SystemExit):
        rollout.parse_episodes(["left"])
