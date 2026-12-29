"""Tests on the RP1 model files in MuJoCo (ours). Needs mujoco, numpy, pyyaml."""

import mujoco
import numpy as np
import pytest

import audit_models as am
import rp1_common as rc

pytestmark = [pytest.mark.needs_model, pytest.mark.needs_config]

# variant: (nq, nv, nu, torque motors, total mass in kg to 2 decimals)
EXPECTED = {
    "24dof": (31, 30, 24, 24, 39.11),
    "28dof": (35, 34, 28, 28, 40.73),
    "hand_fixed": (35, 34, 28, 28, 41.35),
    "hand": (57, 56, 40, 28, 41.35),
}
VARIANTS = list(rc.VARIANTS)


def config_of(variant):
    return rc.load_deploy_config(variant.deploy_robot)


@pytest.mark.parametrize("key", VARIANTS)
def test_mjcf_sizes_and_mass(key):
    variant = rc.VARIANTS[key]
    model = rc.load_mjcf(variant, floor=False)
    nq, nv, nu, motors, mass = EXPECTED[key]
    assert (model.nq, model.nv, model.nu) == (nq, nv, nu)
    assert rc.joint_map(model).actuator.size == motors
    assert model.body_mass.sum() == pytest.approx(mass, abs=0.005)


@pytest.mark.parametrize("key", VARIANTS)
def test_urdf_with_free_base_matches_mjcf(key):
    variant = rc.VARIANTS[key]
    mjcf = rc.load_mjcf(variant, floor=False)
    urdf = rc.load_urdf_floating(variant, floor=False)
    assert (urdf.nq, urdf.nv) == (mjcf.nq, mjcf.nv)
    assert rc.joint_map(urdf).names == rc.joint_map(mjcf).names
    assert urdf.body_mass.sum() == pytest.approx(mjcf.body_mass.sum(), rel=1e-9)
    assert sum(rc.urdf_link_masses(variant.urdf_path).values()) == pytest.approx(mjcf.body_mass.sum(), rel=1e-9)


@pytest.mark.parametrize("key", VARIANTS)
def test_urdf_default_load_drops_base_mass_and_armature(key):
    """MuJoCo fuses the URDF base link into the world and does not read `armature`."""
    variant = rc.VARIANTS[key]
    raw = rc.load_urdf_raw(variant)
    base_mass = rc.urdf_link_masses(variant.urdf_path)["base_link"]
    full = sum(rc.urdf_link_masses(variant.urdf_path).values())
    assert raw.nu == 0
    assert not np.any(raw.jnt_type == mujoco.mjtJoint.mjJNT_FREE)
    assert raw.body_mass.sum() == pytest.approx(full - base_mass, rel=1e-9)
    assert np.all(raw.dof_armature == 0.0)
    assert np.all(rc.load_mjcf(variant, floor=False).dof_armature[6:] > 0.0)


@pytest.mark.parametrize("key", ["24dof", "28dof", "hand_fixed"])
def test_urdf_and_mjcf_agree_on_body_joints(key):
    result = am.compare_urdf_mjcf(rc.VARIANTS[key])
    assert result["mismatch_count"] == 0, result["mismatches"][:5]
    assert result["joint_order_same"]
    assert result["body_position_max_difference_m"] < 1e-6
    assert result["body_com_max_difference_m"] < 1e-6
    assert result["joint_axis_max_difference"] < 1e-6


def test_hand_variant_differs_only_in_finger_joints():
    result = am.compare_urdf_mjcf(rc.VARIANTS["hand"])
    assert result["mismatch_count"] > 0
    assert all("finger" in m["item"] for m in result["mismatches"])
    assert result["urdf_mimic_joints"] == result["mjcf_equality_constraints"] == 10
    assert result["body_position_max_difference_m"] < 1e-6


def test_collision_geometry_differs_between_formats():
    result = am.compare_urdf_mjcf(rc.VARIANTS["24dof"])
    assert set(result["collision_geoms_mjcf"]) == {"capsule"}
    assert "mesh" in result["collision_geoms_urdf"]


@pytest.mark.parametrize("key", VARIANTS)
@pytest.mark.parametrize("kind", ["mjcf", "urdf"])
def test_inertia_valid(key, kind):
    variant = rc.VARIANTS[key]
    path = variant.mjcf_path if kind == "mjcf" else variant.urdf_path
    model = rc.load_mjcf(variant, floor=False) if kind == "mjcf" else rc.load_urdf_floating(variant, floor=False)
    assert am.inertia_check_source(path)["invalid"] == []
    assert am.inertia_check_compiled(model)["invalid"] == []


def test_inertia_check_finds_a_bad_tensor():
    assert am._inertia_problem(1.0, np.diag([1.0, 1.0, 3.0])) is not None      # triangle rule
    assert am._inertia_problem(1.0, np.diag([1.0, 1.0, -0.1])) is not None     # not positive definite
    assert am._inertia_problem(0.0, np.diag([1.0, 1.0, 1.0])) is not None      # no mass
    assert am._inertia_problem(1.0, np.diag([1.0, 1.0, 1.5])) is None


@pytest.mark.parametrize("key", VARIANTS)
@pytest.mark.parametrize("kind", ["mjcf", "urdf"])
def test_meshes_load(key, kind):
    variant = rc.VARIANTS[key]
    model = rc.load_mjcf(variant, floor=False) if kind == "mjcf" else rc.load_urdf_floating(variant, floor=False)
    result = am.mesh_check(variant, kind, model)
    assert result["files_missing"] == []
    assert result["meshes_without_vertices"] == []
    assert result["meshes_compiled"] == result["files_referenced"] > 0


@pytest.mark.parametrize("key", VARIANTS)
def test_no_self_collision_at_default_and_zero_pose(key):
    variant = rc.VARIANTS[key]
    cfg = config_of(variant)
    model = rc.load_mjcf(variant, floor=True)
    joints = rc.joint_map(model)
    assert am.self_collision(model, joints, cfg.default_angle)["contacts"] == 0
    assert am.self_collision(model, joints, np.zeros(cfg.joint_num))["contacts"] == 0


def test_self_collision_check_finds_a_collision(cfg24):
    """Fold the left elbow into the body: the check must report a contact."""
    model = rc.load_mjcf(rc.VARIANTS["24dof"], floor=True)
    joints = rc.joint_map(model)
    pose = cfg24.default_angle.copy()
    pose[joints.names.index("left_shoulder_roll_joint")] = -0.47
    pose[joints.names.index("left_elbow_joint")] = -1.6
    pose[joints.names.index("left_shoulder_pitch_joint")] = 0.0
    assert am.self_collision(model, joints, pose)["contacts"] > 0


def test_set_pose_puts_the_feet_on_the_floor(cfg24):
    model = rc.load_mjcf(rc.VARIANTS["24dof"], floor=True)
    joints = rc.joint_map(model)
    data = mujoco.MjData(model)
    rc.set_pose(model, data, joints, cfg24.default_angle, clearance=0.001)
    geoms = rc.robot_geoms(model)
    collide = geoms[model.geom_contype[geoms] != 0]
    low, _ = rc.geom_z_extent(model, data, collide)
    assert low == pytest.approx(0.001, abs=1e-9)
    assert data.ncon == 0                                    # 1 mm above the floor: no contact yet
    np.testing.assert_allclose(data.qpos[joints.qpos], cfg24.default_angle)


def test_height_and_base_height(cfg24):
    model = rc.load_mjcf(rc.VARIANTS["24dof"], floor=True)
    joints = rc.joint_map(model)
    result = am.standing_height(model, joints, cfg24.default_angle)
    assert 1.25 < result["height_m"] < 1.40
    assert 0.74 < result["base_height_m"] < 0.80             # the MJCF file starts the base at 0.78 m


def test_projected_gravity():
    np.testing.assert_allclose(rc.projected_gravity(np.array([1.0, 0.0, 0.0, 0.0])), [0.0, 0.0, -1.0])
    half = np.sqrt(0.5)
    # 90 degrees about x: base y points to world +z. Gravity (world -z) is then base -y.
    np.testing.assert_allclose(rc.projected_gravity(np.array([half, half, 0.0, 0.0])), [0.0, -1.0, 0.0], atol=1e-12)
    # 90 degrees about y: base x points to world -z. Gravity is then base +x.
    np.testing.assert_allclose(rc.projected_gravity(np.array([half, 0.0, half, 0.0])), [1.0, 0.0, 0.0], atol=1e-12)


def test_ankle_springs_cannot_hold_the_robot(cfg24):
    model = rc.load_mjcf(rc.VARIANTS["24dof"], floor=True)
    result = am.passive_balance(model, rc.joint_map(model), cfg24)
    assert not result["ankle_springs_can_hold"]
    assert result["gravity_term_nm_per_rad"] > 3.0 * result["ankle_pitch_kp_sum_nm_per_rad"]


def test_stand_test_deploy_gains_fall_and_stiff_gains_stand(cfg24):
    model = rc.load_mjcf(rc.VARIANTS["24dof"], floor=True)
    joints = rc.joint_map(model)
    soft = am.stand_test(model, joints, cfg24, seconds=4.0)
    stiff = am.stand_test(model, joints, cfg24, seconds=4.0, gain_scale=am.STIFF_SCALE)
    assert soft["fell"] and soft["stood_s"] < 3.0
    assert not stiff["fell"]
    assert stiff["base_drift_xy_m"] < 0.10
    assert stiff["steps_with_a_saturated_motor"] == 0


def test_torque_limit_comes_from_the_model(cfg24):
    model = rc.load_mjcf(rc.VARIANTS["24dof"], floor=True)
    joints = rc.joint_map(model)
    limits = rc.urdf_joint_limits(rc.VARIANTS["24dof"].urdf_path)
    np.testing.assert_allclose(joints.torque_limit, [limits[name]["effort"] for name in joints.names])
    assert sorted(set(joints.torque_limit)) == [32.0, 55.0, 64.0, 140.0]
