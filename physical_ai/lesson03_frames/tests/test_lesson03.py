"""Tests of lesson 03 (ours). They run against solution.py, or against exercise.py with PAI_TARGET=exercise.

Oracles: SciPy Rotation, the Gf quaternions and the transform ops of OpenUSD, the quaternion functions of MuJoCo,
closed forms (half angles, chord lengths, the camera vectors of 90-degree turns), and the math module of Isaac
Lab 3.0 in its own interpreter (marker oracle).
"""

import itertools

import mujoco
import numpy as np
import pytest
from pxr import Gf, Usd, UsdGeom
from scipy.spatial.transform import Rotation

from physical_ai import course

helpers = course.sibling(__file__, "helpers")
TOL = 1e-12                                     # double precision: every oracle here computes in float64


# ---------------------------------------------------------------- Ex 1: the order of the four components
def test_ex1_to_wxyz_moves_the_scalar(mod, rng):
    q = rng.normal(size=(7, 4))
    assert mod.to_wxyz(q, "wxyz") == pytest.approx(q)
    assert mod.to_wxyz(q, "xyzw") == pytest.approx(np.column_stack([q[:, 3], q[:, 0], q[:, 1], q[:, 2]]))
    assert mod.to_wxyz([1, 2, 3, 4], "xyzw") == pytest.approx([4, 1, 2, 3])
    with pytest.raises(ValueError):
        mod.to_wxyz([1, 2, 3, 4], "zyxw")


def test_ex1_three_libraries_agree_after_the_right_permutation(mod, rng):
    """MuJoCo and OpenUSD keep the scalar first. SciPy keeps it last unless scalar_first=True."""
    a, b = helpers.random_quats(rng, 100), helpers.random_quats(rng, 100)
    v = rng.normal(size=(100, 3))
    ours, turned = mod.quat_mul(a, b), mod.quat_rotate(a, v)
    for i in range(100):
        mj = np.zeros(4)
        mujoco.mju_mulQuat(mj, a[i], b[i])
        gp = Gf.Quatd(a[i, 0], Gf.Vec3d(*a[i, 1:])) * Gf.Quatd(b[i, 0], Gf.Vec3d(*b[i, 1:]))
        sp = (Rotation.from_quat(a[i, [1, 2, 3, 0]]) * Rotation.from_quat(b[i, [1, 2, 3, 0]])).as_quat()
        assert ours[i] == pytest.approx(mj, abs=TOL)
        assert ours[i] == pytest.approx([gp.GetReal(), *gp.GetImaginary()], abs=TOL)
        assert helpers.same_rotation(ours[i], sp[[3, 0, 1, 2]], atol=TOL)
        mv = np.zeros(3)
        mujoco.mju_rotVecQuat(mv, v[i], a[i])
        assert turned[i] == pytest.approx(mv, abs=TOL)
        assert turned[i] == pytest.approx(Rotation.from_quat(a[i], scalar_first=True).apply(v[i]), abs=TOL)


def test_ex1_angle_axis_of_random_turns(mod, rng):
    for q in helpers.random_quats(rng, 50):
        angle, axis = mod.angle_axis(q)
        rotvec = Rotation.from_quat(q, scalar_first=True).as_rotvec()          # oracle: angle times axis
        assert 0.0 <= angle <= 180.0
        assert np.radians(angle) * axis == pytest.approx(rotvec, abs=1e-9)
        assert mod.angle_axis(-q)[0] == pytest.approx(angle)


def test_ex1_the_yaw_tuple_read_two_ways(mod):
    """LAB arm/02: (0, 0, 0.7071068, 0.7071068) is +90 degrees about Z in XYZW. Read as WXYZ it is a half turn."""
    angle, axis = mod.angle_axis(mod.to_wxyz(helpers.YAW_TUPLE, "xyzw"))
    assert angle == pytest.approx(90.0, abs=1e-5) and axis == pytest.approx([0, 0, 1], abs=1e-7)
    angle, axis = mod.angle_axis(mod.to_wxyz(helpers.YAW_TUPLE, "wxyz"))
    assert angle == pytest.approx(180.0) and axis == pytest.approx(np.array([0, 1, 1]) / np.sqrt(2), abs=1e-7)


def test_ex1_the_place_quaternion_and_two_misreads(mod):
    """ROS lab/04 names the fields; helpers.PLACE_FIELDS holds them. Closed forms: norm, 2 acos(w / norm), R e_z."""
    f = helpers.PLACE_FIELDS
    q = np.array([f["w"], f["x"], f["y"], f["z"]])
    norm = np.sqrt(np.sum(q ** 2))
    assert norm == pytest.approx(0.999646, abs=5e-7)
    angle, _ = mod.angle_axis(q)
    assert angle == pytest.approx(np.degrees(2 * np.arccos(q[0] / norm)))
    assert angle == pytest.approx(176.1, abs=0.05)
    tool_z = mod.quat_rotate(q, [0.0, 0.0, 1.0])
    assert tool_z == pytest.approx(Rotation.from_quat(q / norm, scalar_first=True).apply([0, 0, 1]), abs=TOL)
    assert tool_z == pytest.approx([0.0882, -0.0622, -0.9942], abs=5e-5)          # the gripper points down
    positional = mod.to_wxyz(helpers.PLACE_PRINTED, "xyzw")                       # the printed order, read as XYZW
    assert mod.angle_axis(positional)[0] == pytest.approx(np.degrees(2 * np.arccos(0.042 / norm)))
    swapped = np.array([f["x"], f["w"], f["y"], f["z"]])                           # the labels w and x swapped
    assert mod.angle_axis(swapped)[0] == pytest.approx(9.79, abs=0.005)
    for wrong in (positional, swapped):                                            # the error angle: 2 acos |a.b|
        rel = mod.quat_mul(q * [1, -1, -1, -1] / norm, wrong / np.linalg.norm(wrong))
        dot = abs(np.dot(q / norm, wrong / np.linalg.norm(wrong)))
        assert mod.angle_axis(rel)[0] == pytest.approx(np.degrees(2 * np.arccos(min(dot, 1.0))), abs=1e-9)


# ---------------------------------------------------------------- Ex 2: the order of the three angles
@pytest.mark.parametrize("order", helpers.ORDERS)
def test_ex2_euler_equals_the_rotate_ops_of_openusd(mod, rng, order):
    for _ in range(25):
        angles = rng.uniform(-180, 180, 3)
        assert mod.euler_to_matrix(angles, order) == pytest.approx(helpers.usd_rotation(order, angles), abs=TOL)


def test_ex2_same_letters_opposite_case(mod, rng):
    """USD rotateXYZ = SciPy "xyz" (lower case: fixed axes) = MuJoCo "XYZ" (upper case: fixed axes)."""
    for _ in range(25):
        angles = rng.uniform(-170, 170, 3)
        ours = mod.euler_to_matrix(angles, "XYZ")
        assert ours == pytest.approx(Rotation.from_euler("xyz", angles, degrees=True).as_matrix(), abs=TOL)
        q = np.zeros(4)
        mujoco.mju_euler2Quat(q, np.radians(angles), "XYZ")
        mat = np.zeros(9)
        mujoco.mju_quat2Mat(mat, q)
        assert ours == pytest.approx(mat.reshape(3, 3), abs=TOL)
        assert not np.allclose(ours, Rotation.from_euler("XYZ", angles, degrees=True).as_matrix(), atol=1e-6)


def test_ex2_the_course_camera_rotations(mod):
    """Closed forms of 90-degree turns: where the camera looks and where its image up points."""
    expect = {((0.0, -90.0, 0.0), o): ([1, 0, 0], [0, 1, 0]) for o in helpers.ORDERS}
    expect[((90.0, -90.0, 0.0), "XYZ")] = ([0, 1, 0], [-1, 0, 0])
    expect[((90.0, -90.0, 0.0), "YXZ")] = ([1, 0, 0], [0, 0, 1])
    expect[((90.0, -90.0, 0.0), "ZYX")] = ([1, 0, 0], [0, 0, 1])
    for (angles, order), (look, up) in expect.items():
        axes = mod.camera_axes(mod.euler_to_matrix(angles, order))
        assert axes["look"] == pytest.approx(look, abs=1e-12), (angles, order)
        assert axes["up"] == pytest.approx(up, abs=1e-12), (angles, order)
        assert np.cross(axes["right"], axes["up"]) == pytest.approx(-np.array(look), abs=1e-12)


def test_ex2_kit_writes_cameras_with_rotate_yxz(mod):
    """Newton's test asset cube_cylinder.usda (Apache-2.0) holds a camera that Kit wrote."""
    cam = helpers.kit_camera()
    assert cam["op"] == "xformOp:rotateYXZ"
    assert cam["op_order"] == ["xformOp:translate", "xformOp:rotateYXZ", "xformOp:scale"]
    R = mod.euler_to_matrix(cam["value"], "YXZ")
    assert R == pytest.approx(cam["world_row_major"][:3, :3].T, abs=TOL)           # both read the same float3 value


def test_ex2_orders_are_six_and_distinct(mod, rng):
    angles = rng.uniform(-80, 80, 3)
    mats = [mod.euler_to_matrix(angles, o) for o in helpers.ORDERS]
    for (i, a), (j, b) in itertools.combinations(enumerate(mats), 2):
        assert not np.allclose(a, b, atol=1e-6), (helpers.ORDERS[i], helpers.ORDERS[j])


# ---------------------------------------------------------------- Ex 3: the side of the multiplication
def test_ex3_pose_and_compose_local_equal_openusd_parenting(mod, rng):
    """OpenUSD: the world matrix of a child is (child local) x (parent world) with row vectors."""
    for _ in range(25):
        qp, qc = helpers.random_quats(rng, 2)
        tp, tc = rng.uniform(-2, 2, 3), rng.uniform(-1, 1, 3)
        stage = Usd.Stage.CreateInMemory()
        for path, q, t in (("/P", qp, tp), ("/P/C", qc, tc)):
            xf = UsdGeom.Xform.Define(stage, path)
            xf.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*t))
            xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(q[0], Gf.Vec3d(*q[1:])))
        child = np.array(UsdGeom.Xformable(stage.GetPrimAtPath("/P/C")).ComputeLocalToWorldTransform(
            Usd.TimeCode.Default())).T
        assert mod.compose_local(mod.pose(qp, tp), mod.pose(qc, tc)) == pytest.approx(child, abs=1e-12)
        assert mod.pose(qp, tp)[:3, :3] == pytest.approx(Rotation.from_quat(qp, scalar_first=True).as_matrix(),
                                                         abs=TOL)


def test_ex3_a_tool_frame_turn_keeps_the_tool_point(mod, rng):
    """Closed form: a turn by theta in the world frame moves the point p by 2 sin(theta / 2) |p_perp|."""
    for _ in range(25):
        T = mod.pose(helpers.random_quats(rng, 1)[0], rng.uniform(-1, 1, 3))
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        theta = rng.uniform(1, 179)
        q = np.concatenate([[np.cos(np.radians(theta) / 2)], np.sin(np.radians(theta) / 2) * axis])
        D = mod.pose(q, np.zeros(3))
        assert mod.compose_local(T, D)[:3, 3] == pytest.approx(T[:3, 3], abs=TOL)
        moved = mod.compose_world(T, D)[:3, 3]
        p = T[:3, 3]
        p_perp = p - np.dot(p, axis) * axis
        assert np.linalg.norm(moved - p) == pytest.approx(2 * np.sin(np.radians(theta) / 2) *
                                                          np.linalg.norm(p_perp), abs=1e-12)
        assert mod.compose_world(T, D)[:3, :3] == pytest.approx(D[:3, :3] @ T[:3, :3], abs=TOL)
        assert mod.compose_local(T, D)[:3, :3] == pytest.approx(T[:3, :3] @ D[:3, :3], abs=TOL)


def test_ex3_named_poses_repeat_and_jogs_add_up(mod, rng):
    """BOOT lab 1: LEFT is HOME with X -15 in the parent frame. Pressing LEFT twice gives the same pose."""
    home = mod.pose(helpers.random_quats(rng, 1)[0], rng.uniform(-50, 50, 3))
    shift = np.eye(4)
    shift[0, 3] = -helpers.NAMED_OFFSET
    left = mod.compose_world(home, shift)
    assert left[:3, 3] - home[:3, 3] == pytest.approx([-15, 0, 0], abs=1e-12)
    assert left[:3, :3] == pytest.approx(home[:3, :3], abs=TOL)                    # rotation and scale kept
    assert np.array_equal(mod.compose_world(home, shift), left)                    # a named pose repeats exactly
    jog = mod.compose_world(left, shift)                                           # a jog adds up
    assert jog[:3, 3] - home[:3, 3] == pytest.approx([-30, 0, 0], abs=1e-12)
    own = mod.compose_local(home, shift)                                           # X of the cube itself
    assert own[:3, 3] - home[:3, 3] == pytest.approx(home[:3, :3] @ [-15, 0, 0], abs=1e-12)


def test_ex3_a_delta_turn_on_either_side(mod, rng):
    """S2R 09 multiplies the random turn on the right: camera frame. The world-frame turn is its conjugate."""
    base = mod.to_wxyz(Rotation.from_euler("xyz", [60, 0, 90], degrees=True).as_quat(), "xyzw")
    for _ in range(25):
        rpy = rng.uniform(-helpers.S2R_ROT_RANGE, helpers.S2R_ROT_RANGE, 3)
        delta = mod.to_wxyz(Rotation.from_euler("xyz", rpy).as_quat(), "xyzw")
        local, world = mod.quat_mul(base, delta), mod.quat_mul(delta, base)
        conj = mod.quat_mul(mod.quat_mul(base * [1, -1, -1, -1], delta), base)       # base^-1 delta base
        assert helpers.same_rotation(world, mod.quat_mul(base, conj), atol=1e-12)
        assert mod.angle_axis(delta)[0] == pytest.approx(mod.angle_axis(conj)[0], abs=1e-9)


# ---------------------------------------------------------------- the oracle: Isaac Lab 3.0 in its own interpreter
@pytest.fixture(scope="module")
def isaaclab_cases():
    rng = np.random.default_rng(course.seed("lesson03 isaaclab oracle"))
    a, b = helpers.random_quats(rng, 100), helpers.random_quats(rng, 100)
    cases = {"a": a, "b": b, "v": rng.normal(size=(100, 3)), "euler": rng.uniform(-3.0, 3.0, size=(100, 3)),
             "t01": rng.uniform(-2, 2, size=(100, 3)), "t12": rng.uniform(-1, 1, size=(100, 3))}
    out = helpers.isaaclab_oracle(a[:, [1, 2, 3, 0]], b[:, [1, 2, 3, 0]], cases["v"], cases["euler"],
                                  cases["t01"], cases["t12"])
    return cases, out


@pytest.mark.oracle("isaaclab")
def test_oracle_isaaclab_quaternions_are_xyzw(mod, isaaclab_cases):
    cases, out = isaaclab_cases
    ours = mod.quat_mul(cases["a"], cases["b"])
    theirs = mod.to_wxyz(np.array(out["quat_mul"]), "xyzw")
    for i in range(100):
        assert helpers.same_rotation(ours[i], theirs[i], atol=1e-12)
    assert mod.quat_rotate(cases["a"], cases["v"]) == pytest.approx(np.array(out["quat_apply"]), abs=1e-12)


@pytest.mark.oracle("isaaclab")
def test_oracle_isaaclab_euler_xyz_is_rotate_xyz(mod, isaaclab_cases):
    cases, out = isaaclab_cases
    for i in range(100):
        ours = mod.euler_to_matrix(np.degrees(cases["euler"][i]), "XYZ")
        assert ours == pytest.approx(np.array(out["matrix_from_quat"][i]), abs=1e-12)


@pytest.mark.oracle("isaaclab")
def test_oracle_isaaclab_combine_frame_transforms_is_compose_local(mod, isaaclab_cases):
    cases, out = isaaclab_cases
    for i in range(100):
        T = mod.compose_local(mod.pose(cases["a"][i], cases["t01"][i]), mod.pose(cases["b"][i], cases["t12"][i]))
        assert T[:3, 3] == pytest.approx(out["t02"][i], abs=1e-12)
        assert helpers.same_rotation(mod.to_wxyz(np.array(out["q02"][i]), "xyzw"),
                                     mod.quat_mul(cases["a"][i], cases["b"][i]), atol=1e-12)
