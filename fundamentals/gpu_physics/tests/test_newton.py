"""Tests of lab 5: the SO-101 in Newton with four solvers.

Run (from the repository root):  pixi run -e newton newton-test

Newton 1.8.0 pins MuJoCo 3.17. Thus these tests have their own pixi environment, `newton`.
The first run compiles kernels and takes some minutes.
"""

import numpy as np
import pytest

pytest.importorskip("newton", reason="the pixi environment `newton` has Newton")

from fundamentals.gpu_physics import newton_lab  # noqa: E402

DEVICE = newton_lab.default_device()
HAS_GPU = DEVICE.startswith("cuda")
STEPS = 120


@pytest.fixture(scope="module")
def reference():
    return newton_lab.reference_rollout(newton_lab.reach_target(), STEPS)


def test_the_newton_model_has_the_layout_of_the_mjcf_file():
    model = newton_lab.build_model("cpu")
    assert model.joint_coord_count == 13  # 6 arm angles + 7 numbers of the free box
    assert model.joint_dof_count == 12  # 6 arm joints + 6 of the free box
    gains = model.joint_target_ke.numpy()
    assert np.allclose(gains[:6], 998.22, atol=0.01)  # kp of the position actuators, so101.xml:38
    assert np.allclose(gains[6:], 0.0)  # the box has no servo


def test_the_reference_servo_is_torque_limited(reference):
    """The reach is slow because the servo torque stops at 2.94 N m for many steps."""
    assert reference["steps_at_torque_limit"] > 20
    assert newton_lab.time_to_reach(reference["joints"]) > 0.2


@pytest.mark.parametrize("solver", ["mujoco_c", "mujoco_warp"])
def test_newton_with_the_mujoco_solver_equals_mujoco_c(solver, reference):
    """MJCF to Newton model to MuJoCo and back: nothing is lost for this motion."""
    joints = newton_lab.rollout(solver, newton_lab.reach_target(), STEPS, DEVICE)
    assert np.abs(joints - reference["joints"]).max() < 1e-4


@pytest.mark.skipif(not HAS_GPU, reason="the collision pipeline is slow on the CPU device")
@pytest.mark.parametrize("solver", ["xpbd", "featherstone"])
def test_solvers_without_the_torque_limit_reach_the_target_too_fast(solver, reference):
    """XPBD and Featherstone do not use `joint_effort_limit` (Newton docs, table "Joint properties")."""
    assert not newton_lab.PROPERTY_SUPPORT["joint_effort_limit (servo torque limit)"][solver]
    joints = newton_lab.rollout(solver, newton_lab.reach_target(), STEPS, DEVICE)
    assert newton_lab.time_to_reach(joints) < 0.5 * newton_lab.time_to_reach(reference["joints"])
    assert np.abs(joints - reference["joints"]).max() > 0.5  # a large difference on the way
    assert np.abs(joints[-1] - reference["joints"][-1]).max() < 0.02  # but the same final pose


def test_each_newton_world_follows_its_own_targets():
    result = newton_lab.world_independence(worlds=3, steps=60, device=DEVICE)
    assert max(result["max_error_per_world_rad"]) < 1e-4
    assert result["spread_between_worlds_rad"] > 0.1
