"""Tests of vla/vla_lab/compvla_methods.py. Each test checks one statement of the CompVLA paper or of its code.

Run (from the repository root):
  pixi run --frozen python -m pytest -q -p no:cacheprovider vla/tests/test_compvla_methods.py
  pixi run --frozen -e pora python -m pytest -q -p no:cacheprovider vla/tests/test_compvla_methods.py
The first command needs NumPy only and skips the tests that import the official code.
The second command also compares with the official code in third_party/CompVLA (needs pandas, SciPy, OpenCV, PyTorch).
Paper: research/compvla_2609.23614.pdf. No GPU, no model weights.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import numpy as np
import pytest

VLA_DIR = Path(__file__).resolve().parents[1]
if str(VLA_DIR) not in sys.path:
    sys.path.insert(0, str(VLA_DIR))

from vla_lab import compvla_methods as cm  # noqa: E402

OFFICIAL = VLA_DIR.parent / "third_party" / "CompVLA"


@pytest.fixture(scope="module")
def official():
    """The official label code and Lie helpers. The import leaves no ``utils`` module behind for other tests."""
    if not (OFFICIAL / "datasets_convert" / "utils.py").exists():
        pytest.skip("submodule third_party/CompVLA is not checked out")
    for name in ("pandas", "scipy", "cv2", "torch", "tqdm"):
        pytest.importorskip(name)
    before = set(sys.modules)
    sys.path.insert(0, str(OFFICIAL))
    try:
        convert = importlib.import_module("datasets_convert.utils")
        lie = importlib.import_module("utils.Lie")
    finally:
        sys.path.remove(str(OFFICIAL))
        for name in set(sys.modules) - before:
            if name.split(".")[0] in ("utils", "datasets_convert"):
                del sys.modules[name]
    return convert, lie


def random_rotation(rng) -> np.ndarray:
    return cm.so3_exp(rng.normal(size=3))


# --- 0. Rotations ---------------------------------------------------------------------------------------------------


def test_exp_and_log_are_inverse_maps():
    rng = np.random.default_rng(0)
    for _ in range(200):
        w = rng.normal(size=3)
        w *= rng.uniform(0.0, np.pi - 1e-3) / np.linalg.norm(w)
        rotation = cm.so3_exp(w)
        assert rotation @ rotation.T == pytest.approx(np.eye(3), abs=1e-12)
        assert np.linalg.det(rotation) == pytest.approx(1.0)
        assert cm.so3_log(rotation) == pytest.approx(w, abs=1e-9)


def test_log_of_a_half_turn_keeps_the_axis():
    for axis in (np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.6, 0.8]), np.array([-0.36, 0.48, 0.8])):
        w = cm.so3_log(cm.so3_exp(np.pi * axis))
        assert np.linalg.norm(w) == pytest.approx(np.pi)
        assert abs(w @ axis) == pytest.approx(np.pi, abs=1e-6)  # +axis and -axis are the same half turn


def test_exp_and_log_equal_the_official_lie_helpers(official):
    _, lie = official
    rng = np.random.default_rng(1)
    vectors = rng.normal(size=(100, 3))
    rotations = lie.Expso3(vectors)
    for w, rotation in zip(vectors, rotations):
        assert cm.so3_exp(w) == pytest.approx(rotation, abs=1e-12)
        assert cm.so3_log(rotation) == pytest.approx(lie.LogSO3(rotation[None])[0], abs=1e-9)


# --- 1. Labels (Sec. 4.1, App. B.2) ---------------------------------------------------------------------------------


def test_stiffness_rule_has_three_pieces():
    """App. B.2: k_max below f_min, k_min above f_max, linear between. Translation: 500, 200 N/m, 1 N, 15 N."""
    assert cm.low_stiffness([0.0, 0.99], "force") == pytest.approx([500.0, 500.0])
    assert cm.low_stiffness([15.0, 15.01, 50.0], "force") == pytest.approx([200.0, 200.0, 200.0])
    assert cm.low_stiffness(8.0, "force") == pytest.approx(350.0)  # the middle of 1 N and 15 N
    assert cm.low_stiffness(1.0, "force") == pytest.approx(500.0)  # the line starts at k_max: no jump in k
    assert cm.low_stiffness([0.05, 1.3, 2.5, 9.0], "torque") == pytest.approx([30.0, 20.0, 10.0, 10.0])


def test_no_contact_gives_full_stiffness_and_no_displacement():
    k, d = cm.compliance_labels([[0.05, 0.0, 0.0, 0.3, -0.4, 0.5]])  # torque 0.05 Nm, force 0.71 N: both below f_min
    assert k[0] == pytest.approx([30.0, 30.0, 30.0, 500.0, 500.0, 500.0])
    assert np.all(d == 0.0)


def test_spring_gives_back_the_demonstrated_force():
    """Sec. 4.1, Force Modulation: |d| = |f| / k_low, so k_low * |d| = |f|, and d points along f."""
    rng = np.random.default_rng(2)
    wrench = rng.normal(size=(500, 6)) * np.array([1.0, 1.0, 1.0, 8.0, 8.0, 8.0])
    wrench[:100] *= 0.02  # 100 samples without contact
    k, d = cm.compliance_labels(wrench)
    reference = cm.force_reference(k, d)
    for column, first, kind in ((0, 0, "torque"), (1, 3, "force")):
        magnitude = np.linalg.norm(wrench[:, first:first + 3], axis=1)
        contact = magnitude >= cm.LABEL_RULES[kind].f_min
        assert contact.sum() > 50 and (~contact).sum() > 0
        assert reference[contact, column] == pytest.approx(magnitude[contact])
        assert np.all(reference[~contact, column] == 0.0)
        cosine = np.sum(d[contact, first:first + 3] * wrench[contact, first:first + 3], axis=1)
        cosine /= np.linalg.norm(d[contact, first:first + 3], axis=1) * magnitude[contact]
        assert cosine == pytest.approx(np.ones(contact.sum()))


def test_four_of_six_stiffness_labels_never_change():
    """Code fact (utils.py:451-453): only the first entry of each space moves. The model learns 2 numbers, not 6."""
    rng = np.random.default_rng(3)
    k, _ = cm.compliance_labels(rng.normal(size=(1000, 6)) * 20.0)
    assert np.all(k[:, [1, 2]] == 30.0) and np.all(k[:, [4, 5]] == 500.0)
    assert k[:, 0].min() == 10.0 and k[:, 3].min() == 200.0


def test_displacement_label_jumps_at_the_contact_threshold():
    """Ours: d is 0 just below f_min and f_min / k_max just above it: 2 mm in translation, 3.3 mrad in rotation."""
    _, below = cm.compliance_labels([[0.0, 0.0, 0.0999, 0.0, 0.0, 0.999]])
    _, above = cm.compliance_labels([[0.0, 0.0, 0.1001, 0.0, 0.0, 1.001]])
    assert np.all(below == 0.0)
    assert above[0, 5] == pytest.approx(1.0 / 500.0, rel=2e-3)
    assert above[0, 2] == pytest.approx(0.1 / 30.0, rel=2e-3)


def test_largest_displacement_labels():
    """Ours: the official clip is 50 N and 10 Nm (utils.py:53-54), so |d| is at most 0.25 m and 1 rad."""
    _, d = cm.compliance_labels([[0.0, 10.0, 0.0, 50.0, 0.0, 0.0], [0.0, 2.5, 0.0, 15.0, 0.0, 0.0]])
    assert d[0, 3] == pytest.approx(0.25) and d[0, 1] == pytest.approx(1.0)
    assert d[1, 3] == pytest.approx(0.075) and d[1, 1] == pytest.approx(0.25)


def test_labels_equal_the_official_code(official):
    convert, _ = official
    rng = np.random.default_rng(4)
    wrench = rng.normal(size=(5000, 6)) * np.array([0.8, 0.8, 0.8, 9.0, 9.0, 9.0])
    wrench[:10] = 0.0
    k_official, d_official = convert.compute_stiffness_and_vt_disp(wrench.copy())
    k, d = cm.compliance_labels(wrench)
    assert np.array_equal(k, k_official)
    assert np.array_equal(d, d_official)
    assert tuple(convert.K_PARAMS["force"]) == (500, 200, 1, 15) and tuple(convert.K_PARAMS["torque"]) == (30, 10, 0.1, 2.5)


# --- 2. Controller (App. A.2) ---------------------------------------------------------------------------------------


def test_compliance_frame_points_its_first_axis_along_the_contact():
    rng = np.random.default_rng(5)
    for _ in range(200):
        direction = rng.normal(size=3) * rng.uniform(1e-3, 30.0)
        frame = cm.compliance_frame(direction)
        unit = direction / np.linalg.norm(direction)
        assert frame @ frame.T == pytest.approx(np.eye(3), abs=1e-12)
        assert np.linalg.det(frame) == pytest.approx(1.0)
        assert frame[:, 0] == pytest.approx(unit, abs=1e-12)


def test_compliance_frame_is_the_closest_one_to_the_tcp_frame():
    """Sec. 4.1: among all frames with the first axis on u, ours has the smallest angle to the identity."""
    rng = np.random.default_rng(6)
    for _ in range(50):
        unit = rng.normal(size=3)
        unit /= np.linalg.norm(unit)
        frame = cm.compliance_frame(unit)
        angle = np.linalg.norm(cm.so3_log(frame))
        assert angle == pytest.approx(np.arccos(unit[0]), abs=1e-9)
        for spin in np.linspace(0.2, 2.0 * np.pi - 0.2, 12):
            other = frame @ cm.so3_exp([spin, 0.0, 0.0])  # the same first axis, turned about it
            assert other[:, 0] == pytest.approx(unit, abs=1e-12)
            assert np.linalg.norm(cm.so3_log(other)) > angle - 1e-9


def test_compliance_frame_edge_cases():
    assert np.array_equal(cm.compliance_frame([0.0, 0.0, 0.0]), np.eye(3))
    assert np.array_equal(cm.compliance_frame([2.0, 0.0, 0.0]), np.eye(3))
    back = cm.compliance_frame([-3.0, 0.0, 0.0])
    assert back[:, 0] == pytest.approx([-1.0, 0.0, 0.0]) and np.linalg.det(back) == pytest.approx(1.0)


def test_label_stiffness_is_soft_along_the_contact_and_stiff_across_it():
    """K = k_max I - (k_max - k_low) u u^T for a label. It does not depend on the free turn of the frame."""
    rng = np.random.default_rng(7)
    for _ in range(50):
        wrench = np.concatenate([rng.normal(size=3) * 1.5, rng.normal(size=3) * 12.0])
        k, d = cm.compliance_labels(wrench)
        stiffness = cm.task_stiffness(k[0], d[0])
        assert np.all(stiffness[:3, 3:] == 0.0) and np.all(stiffness[3:, :3] == 0.0)
        for first, kind in ((0, "torque"), (3, "force")):
            block = stiffness[first:first + 3, first:first + 3]
            if not np.any(d[0, first:first + 3]):
                assert block == pytest.approx(cm.LABEL_RULES[kind].k_max * np.eye(3))
                continue
            unit = wrench[first:first + 3] / np.linalg.norm(wrench[first:first + 3])
            k_max, k_low = cm.LABEL_RULES[kind].k_max, k[0, first]
            assert block == pytest.approx(k_max * np.eye(3) - (k_max - k_low) * np.outer(unit, unit), abs=1e-9)
            assert block @ unit == pytest.approx(k_low * unit, abs=1e-9)
            assert np.linalg.eigvalsh(block) == pytest.approx(sorted([k_low, k_max, k_max]), abs=1e-9)
            spun = cm.compliance_frame(unit) @ cm.so3_exp([rng.uniform(0.0, 6.0), 0.0, 0.0])
            assert cm.rotated_diagonal(k[0, first:first + 3], spun) == pytest.approx(block, abs=1e-9)


def test_damping_is_critical_for_a_unit_inertia():
    """App. A.2: c_i = 2 sqrt(k_i) in the same frames, so D D = 4 K."""
    k, d = cm.compliance_labels([[0.4, -1.1, 0.7, 6.0, -3.0, 9.0]])
    stiffness, damping = cm.task_stiffness(k[0], d[0]), cm.task_damping(k[0], d[0])
    assert damping @ damping == pytest.approx(4.0 * stiffness, rel=1e-12)
    assert np.all(np.linalg.eigvalsh(damping) > 0.0)


def test_virtual_target_shifts_the_reference_in_its_own_frame():
    """App. A.2: R_v = R_d Exp(d_R), p_v = p_d + R_d d_p."""
    rng = np.random.default_rng(8)
    reference_rotation, reference_position = random_rotation(rng), rng.normal(size=3)
    d = np.array([0.0, 0.0, 0.3, 0.0, 0.0, -0.05])
    target_rotation, target_position = cm.virtual_target(reference_rotation, reference_position, d)
    assert target_position == pytest.approx(reference_position - 0.05 * reference_rotation[:, 2])
    assert cm.so3_log(reference_rotation.T @ target_rotation) == pytest.approx([0.0, 0.0, 0.3])
    same_rotation, same_position = cm.virtual_target(reference_rotation, reference_position, np.zeros(6))
    assert same_rotation == pytest.approx(reference_rotation) and same_position == pytest.approx(reference_position)


def test_pose_error_does_not_depend_on_the_world_frame():
    """App. A.2: "this pose error does not depend on the choice of the global reference frame"."""
    rng = np.random.default_rng(9)
    for _ in range(20):
        rotation, position = random_rotation(rng), rng.normal(size=3)
        target_rotation, target_position = random_rotation(rng), rng.normal(size=3)
        world_rotation, world_shift = random_rotation(rng), rng.normal(size=3)
        error = cm.pose_error(rotation, position, target_rotation, target_position)
        moved = cm.pose_error(world_rotation @ rotation, world_rotation @ position + world_shift,
                              world_rotation @ target_rotation, world_rotation @ target_position + world_shift)
        assert moved == pytest.approx(error, abs=1e-9)


def test_controller_reproduces_the_demonstrated_wrench_at_the_reference_pose():
    """Labels (Sec. 4.1) and controller (App. A.2) fit: with the TCP on the reference pose, F = [torque, force]."""
    rng = np.random.default_rng(10)
    for _ in range(100):
        wrench = np.concatenate([rng.normal(size=3) * 1.2, rng.normal(size=3) * 12.0])
        k, d = cm.compliance_labels(wrench)
        rotation, position = random_rotation(rng), rng.normal(size=3)
        applied = cm.impedance_wrench(k[0], d[0], rotation, position, rotation, position)
        expected = wrench.copy()
        if np.linalg.norm(wrench[:3]) < 0.1:
            expected[:3] = 0.0
        if np.linalg.norm(wrench[3:]) < 1.0:
            expected[3:] = 0.0
        assert applied == pytest.approx(expected, abs=1e-9)


def test_without_the_virtual_displacement_the_spring_is_slack():
    """Sec. 1: "changing stiffness alone cannot generate a pressing force, since there is no spring deflection"."""
    k, d = cm.compliance_labels([[0.0, 0.0, 0.0, 0.0, 0.0, -10.0]])
    rotation, position = np.eye(3), np.array([0.4, 0.0, 0.2])
    with_shift = cm.impedance_wrench(k[0], d[0], rotation, position, rotation, position)
    assert with_shift == pytest.approx([0.0, 0.0, 0.0, 0.0, 0.0, -10.0])
    # "Comp w/o virtual" of Table 2: keep the stiffness and the frame of d, but do not move the target.
    error = cm.pose_error(rotation, position, rotation, position)
    assert np.all(cm.task_stiffness(k[0], d[0]) @ error == 0.0)


def test_velocity_error_is_damped():
    k, d = np.array([30.0, 30.0, 30.0, 500.0, 500.0, 500.0]), np.zeros(6)
    twist_error = np.array([0.0, 0.0, 0.0, 0.1, 0.0, 0.0])
    wrench = cm.impedance_wrench(k, d, np.eye(3), np.zeros(3), np.eye(3), np.zeros(3), twist_error)
    assert wrench == pytest.approx([0.0, 0.0, 0.0, -2.0 * np.sqrt(500.0) * 0.1, 0.0, 0.0])


# --- 3. Trajectory condition (App. A.1) -----------------------------------------------------------------------------


def random_path(rng, steps: int = 25, dt: float = 0.1):
    rotations, positions = [random_rotation(rng)], [rng.normal(size=3)]
    for _ in range(steps - 1):
        rotations.append(rotations[-1] @ cm.so3_exp(rng.normal(size=3) * 0.3 * dt))
        positions.append(positions[-1] + rng.normal(size=3) * 0.2 * dt)
    return np.array(rotations), np.array(positions)


def test_integrated_twists_give_the_poses_relative_to_the_first_pose():
    """App. A.1: X_bar_{t+i} = X_t^{-1} X_{t+i}, and the first relative pose is the identity."""
    rng = np.random.default_rng(11)
    rotations, positions = random_path(rng, steps=26)
    twists = cm.body_twists(rotations, positions, 0.1)  # 25 twists: one motion chunk (T = 25)
    assert twists.shape == (25, 6)
    relative_rotations, relative_positions = cm.integrate_twists(twists, 0.1)
    assert np.array_equal(relative_rotations[0], np.eye(3)) and np.all(relative_positions[0] == 0.0)
    for i in range(25):
        assert relative_rotations[i] == pytest.approx(rotations[0].T @ rotations[i], abs=1e-9)
        assert relative_positions[i] == pytest.approx(rotations[0].T @ (positions[i] - positions[0]), abs=1e-9)


def test_twists_equal_the_official_conversion(official):
    convert, _ = official
    rng = np.random.default_rng(12)
    rotations, positions = random_path(rng, steps=60)
    poses = np.tile(np.eye(4), (60, 1, 1))
    poses[:, :3, :3], poses[:, :3, 3] = rotations, positions
    assert cm.body_twists(rotations, positions, 0.1) == pytest.approx(convert.compute_tcp_velocity(poses, 0.1), abs=1e-9)


def test_condition_has_13_numbers_per_step_and_starts_at_the_identity():
    rng = np.random.default_rng(13)
    twists = rng.normal(size=(25, 6)) * 0.2
    gripper = (rng.uniform(size=25) > 0.5).astype(float)
    condition = cm.trajectory_condition(twists, gripper)
    assert condition.shape == (25, cm.CONDITION_SIZE)
    assert condition[0, :12] == pytest.approx([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0])  # [R | p] row by row
    assert np.array_equal(condition[:, 12], gripper)
    rotations, positions = cm.integrate_twists(twists, 0.1)
    assert condition[7, :12].reshape(3, 4)[:, :3] == pytest.approx(rotations[7])
    assert condition[7, :12].reshape(3, 4)[:, 3] == pytest.approx(positions[7])


def test_condition_fills_the_padding_of_the_pi0_input():
    """Official config: cp_dim 12 + traj_dim 13 + joint_dim 7 = max_action_dim 32. No channel is left."""
    assert cm.COMPLIANCE_SIZE + cm.CONDITION_SIZE + cm.JOINT_SIZE == cm.EXPERT_INPUT_SIZE == 32
    rng = np.random.default_rng(14)
    noisy, condition, joints = rng.normal(size=(25, 12)), rng.normal(size=(25, 13)), rng.normal(size=(25, 7))
    rows = cm.pack_compliance_input(noisy, condition, joints)
    assert rows.shape == (25, 32)
    assert np.array_equal(rows[:, :12], noisy) and np.array_equal(rows[:, 12:25], condition)
    assert np.array_equal(rows[:, 25:], joints)


# --- 4. Flow matching (App. A.1) ------------------------------------------------------------------------------------


def test_flow_path_runs_from_data_to_noise():
    rng = np.random.default_rng(15)
    target, noise = rng.normal(size=(25, 12)), rng.normal(size=(25, 12))
    assert np.array_equal(cm.noisy_target(target, noise, 0.0), target)
    assert np.array_equal(cm.noisy_target(target, noise, 1.0), noise)
    for tau in (0.2, 0.7):  # the velocity target is the slope of the path in tau
        slope = (cm.noisy_target(target, noise, tau + 1e-6) - cm.noisy_target(target, noise, tau)) / 1e-6
        assert slope == pytest.approx(cm.flow_target(target, noise), abs=1e-6)


def test_euler_steps_with_the_true_velocity_reach_the_data():
    """Inference integrates from tau = 1 to tau = 0. A straight path needs no small steps: 1 step equals 10."""
    rng = np.random.default_rng(16)
    target, noise = rng.normal(size=(25, 12)), rng.normal(size=(25, 12))
    for steps in (1, 10):
        assert cm.euler_denoise(lambda x, tau: noise - target, noise, steps=steps) == pytest.approx(target, abs=1e-12)


def test_euler_steps_keep_the_condition_channels():
    rng = np.random.default_rng(17)
    target, noise = rng.normal(size=(25, 32)), rng.normal(size=(25, 32))
    condition = rng.normal(size=(25, 13))
    index = (slice(None), slice(12, 25))
    result = cm.euler_denoise(lambda x, tau: noise - target, noise, steps=10, fixed=(index, condition))
    assert np.array_equal(result[:, 12:25], condition)
    assert result[:, :12] == pytest.approx(target[:, :12], abs=1e-12)


# --- 5. Point mass on a wall (ours) ---------------------------------------------------------------------------------

WALL = 5.0e4  # N/m, the default wall of press_rollout


def series(k: float) -> float:
    """Controller spring and wall spring in a row."""
    return k * WALL / (k + WALL)


def test_stiff_controller_on_the_surface_presses_with_no_force():
    """The demonstration records the TCP on the surface. A stiff spring to that pose is slack."""
    result = cm.press_rollout([500.0, 500.0, 500.0], np.zeros(3), height_error=0.0)
    assert result.normal_force == pytest.approx(0.0, abs=0.01)
    lost = cm.press_rollout([500.0, 500.0, 500.0], np.zeros(3), height_error=0.005)
    assert not lost.in_contact and lost.peak_force == 0.0


def test_labels_press_with_the_demonstrated_force():
    for force in (5.0, 15.0):
        k, d = cm.compliance_labels([[0.0, 0.0, 0.0, 0.0, 0.0, -force]])
        result = cm.press_rollout(k[0, 3:], d[0, 3:], height_error=0.0)
        assert result.in_contact
        assert result.normal_force == pytest.approx(force * series(k[0, 3]) / k[0, 3], rel=1e-3)
        assert result.normal_force == pytest.approx(force, rel=0.01)


def test_contact_survives_a_reference_above_the_surface_up_to_d():
    """Ours: the reference may sit |d| above the wall before contact is lost. 12.1 mm at 5 N, 75 mm at 15 N."""
    k, d = cm.compliance_labels([[0.0, 0.0, 0.0, 0.0, 0.0, -5.0]])
    margin = np.linalg.norm(d[0, 3:])
    assert margin == pytest.approx(5.0 / (500.0 - 300.0 * 4.0 / 14.0))
    assert cm.press_rollout(k[0, 3:], d[0, 3:], height_error=margin - 0.002).in_contact
    assert not cm.press_rollout(k[0, 3:], d[0, 3:], height_error=margin + 0.002).in_contact


def test_fixed_stiffness_with_the_learned_displacement_presses_too_hard():
    """Table 3 keeps d and fixes K at 500 N/m. Statics: the force grows by k_max / k_low, here 2.5 times."""
    k, d = cm.compliance_labels([[0.0, 0.0, 0.0, 0.0, 0.0, -15.0]])
    learned = cm.press_rollout(k[0, 3:], d[0, 3:])
    fixed = cm.press_rollout([500.0, 500.0, 500.0], d[0, 3:])
    assert fixed.normal_force / learned.normal_force == pytest.approx(series(500.0) / series(200.0), rel=1e-3)
    assert fixed.normal_force == pytest.approx(37.5 * series(500.0) / 500.0, rel=1e-3)


def test_stiff_axes_across_the_contact_keep_the_sliding_lag_small():
    """Directional compliance: soft along the normal, stiff along the wall. Lag under friction = mu N / k."""
    k, d = cm.compliance_labels([[0.0, 0.0, 0.0, 0.0, 0.0, -15.0]])
    directional = cm.press_rollout(k[0, 3:], d[0, 3:], speed=0.05, friction=0.5)
    soft = cm.press_rollout([200.0, 200.0, 200.0], d[0, 3:], speed=0.05, friction=0.5)
    assert directional.normal_force == pytest.approx(soft.normal_force, rel=1e-3)
    assert directional.tangential_lag == pytest.approx(0.5 * directional.normal_force / 500.0, rel=0.02)
    assert soft.tangential_lag == pytest.approx(0.5 * soft.normal_force / 200.0, rel=0.02)
    assert soft.tangential_lag / directional.tangential_lag == pytest.approx(2.5, rel=0.02)
