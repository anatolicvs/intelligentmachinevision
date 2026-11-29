"""Tests for tools/hero_arm_apple.py: the physics pick behind the README image (SO-ARM100 arm, apple).

Run: third_party/mujoco_playground/.venv/bin/python -m pytest -q tools/tests/test_hero_arm_apple.py
The tests need MuJoCo, SciPy and the Menagerie model. They need no display and no GPU: nothing is rendered.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")
pytest.importorskip("scipy")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import hero_arm_apple as hero  # noqa: E402

pytestmark = pytest.mark.skipif(not hero.ARM_XML.exists(), reason="third_party/mujoco_menagerie is not checked out")


@pytest.fixture(scope="module")
def pick():
    """One run of the default pick, with all frames."""
    return hero.simulate()


def test_apple_mesh_is_a_closed_surface_with_a_stem_dimple():
    verts, faces, uv = hero.apple_mesh(0.025, n_lat=24, n_lon=36)
    assert verts.shape == (24 * 36, 3) and uv.shape == (24 * 36, 2)
    assert np.isfinite(verts).all()
    assert faces.min() == 0 and faces.max() == len(verts) - 1
    assert len(faces) == 2 * 23 * 36 - 2 * 36  # two triangles for each quad, one for each quad at the two poles
    assert np.linalg.norm(verts, axis=1).max() < 0.025 * 1.25  # stays near the nominal radius
    assert verts[0, 2] < verts[:, 2].max()  # the pole at the stem is lower than the shoulders: a dimple
    tri = verts[faces]  # no triangle without area, also not at the poles
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    assert area.min() > 0.0


def test_the_scene_adds_one_free_apple_and_does_not_change_the_arm():
    model, data, _ = hero.build()
    assert model.nq == 6 + 7 and model.nu == 6  # 6 arm joints, one free body, no new actuator
    apple = model.body("apple")
    assert model.body(apple.parentid[0]).name == "world"  # the apple is free: it is not attached to the gripper
    assert model.jnt_type[apple.jntadr[0]] == mujoco.mjtJoint.mjJNT_FREE
    assert 0.03 < model.body_mass[apple.id] < 0.2  # kg: a small apple


def test_inverse_kinematics_gives_a_level_gripper_at_the_target():
    model, data, mesh = hero.build()
    grip = hero.Gripper(model)
    assert abs(grip.approach @ grip.normal) < 1e-9
    target = np.array([0.0, -0.36, 0.09])
    q, e_pos, tilt, finger_dir = hero.solve_ik(model, grip, hero.LEVEL_REACH, target, 0.03)
    assert e_pos < 1e-4 and tilt < 0.05  # 0.1 mm, 0.05 deg
    assert abs(finger_dir[2]) < 1e-3 and finger_dir[1] < -0.9  # level, and it points away from the base
    for name, angle in zip(hero.ARM_JOINTS, q):
        lo, hi = model.jnt_range[model.joint(name).id]
        assert lo <= angle <= hi


def test_the_arm_picks_the_apple_and_holds_it(pick):
    log = pick["log"]
    assert log["success"]
    assert log["ik_position_error_mm"] < 0.1 and log["ik_tilt_error_deg"] < 0.05
    assert log["apple_pushed_before_grasp_mm"] < 1.0  # the open gripper goes around the apple and does not hit it
    assert log["lift_mm"] > 0.9 * hero.LIFT * 1000
    assert log["slip_in_hold_mm"] < 0.2  # in 3 s
    assert log["max_apple_speed_in_hold_mm_s"] < 2.0
    # Both jaws press on the apple, with more force than its weight, and the jaw is not at a joint limit.
    assert log["force_fixed_jaw_N"] > log["weight_N"] and log["force_moving_jaw_N"] > log["weight_N"]
    model = pick["model"]
    lo, hi = model.jnt_range[model.joint("Jaw").id]
    assert lo + 0.05 < log["jaw_angle_rad"] < hero.JAW_OPEN - 0.2
    # The closing torque is the one that the script asks for: kp * SQUEEZE.
    assert log["after_close"]["jaw_actuator_torque_Nm"] == pytest.approx(-50.0 * hero.SQUEEZE, abs=0.02)


def test_the_apple_leaves_the_block_only_when_the_jaws_hold_it(pick):
    """Trace columns: time, apple x y z, gripper z, jaw angle, force of the fixed jaw, force of the moving jaw."""
    trace = pick["trace"]
    z0 = trace[0, 3]
    in_air = trace[:, 3] > z0 + 0.005
    assert in_air.any()
    assert (trace[in_air, 6] > 1.0).all() and (trace[in_air, 7] > 1.0).all()


def test_the_grasp_holds_for_low_and_high_friction():
    for friction in (0.3, 1.0):
        assert hero.simulate(friction=friction, record=False)["log"]["success"]


def test_a_62_mm_apple_is_too_wide_for_this_gripper():
    """The measured limit of this grasp. If this test fails, the limit moved: update CREDITS.md."""
    log = hero.simulate(apple_radius=0.030, record=False)["log"]
    assert log["apple_widest_ring_mm"] > 60.0 and not log["success"]


def test_the_scene_file_has_one_mesh_and_one_pose_for_each_part(pick, tmp_path):
    path = tmp_path / "scene.npz"
    hero.export(pick, path)
    scene = np.load(path)
    n = len(scene["names"])
    assert scene["frames"].shape[1:] == (n, 12) and len(scene["frames"]) > 100
    assert list(scene["materials"]).count("apple") == 1
    assert {"printed", "servo", "apple"} == set(scene["materials"].tolist())
    k = list(scene["materials"]).index("apple")
    assert np.allclose(scene[f"v{k}"], pick["mesh"][0], atol=1e-6)  # our mesh, not the mesh that MuJoCo moved
    model, data = pick["model"], pick["data"]
    assert np.allclose(scene["frames"][-1][k][:3], data.xpos[model.body("apple").id], atol=2e-3)
    for i in range(n):  # each rotation matrix is a rotation
        rot = scene["frames"][-1][i][3:].reshape(3, 3)
        assert np.allclose(rot @ rot.T, np.eye(3), atol=1e-4)
