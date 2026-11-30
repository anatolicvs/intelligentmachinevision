"""Tests of lesson 05 (ours). They run against solution.py, or against exercise.py with PAI_TARGET=exercise.

Oracles: pxr (its physics parser and its world transforms), SciPy rotations, Newton's URDF importer (add_urdf)
against Newton's USD importer (add_usd) on the files that your functions write, and Newton's forward kinematics.
The comparison of Ex 2 lives in this file and does not use your audit of Ex 3.
"""

import math
import warnings

import numpy as np
import pytest
from pxr import Gf, Usd, UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation

from physical_ai import course

helpers = course.sibling(__file__, "helpers")
CHASSIS = {"pos": np.array([0.0, 0.0, helpers.ROBOT_HEIGHT]), "rot": np.array([1.0, 0, 0, 0]),
           "scale": np.array(helpers.CHASSIS_SCALE)}
RX90 = helpers.quat_from_axis_angle((1, 0, 0), math.pi / 2)


def wheel_body(name: str) -> dict:
    x, y = helpers.WHEELS[name]
    return {"pos": np.array([x, y, helpers.ROBOT_HEIGHT]), "rot": RX90, "scale": np.array(helpers.WHEEL_SCALE)}


def wheel_joint(name: str) -> dict:
    """The joint frame of the course: at the wheel center, axes of the chassis (its Y is the axle)."""
    return {"pos": wheel_body(name)["pos"], "rot": np.array([1.0, 0, 0, 0])}


def scipy_rot(q) -> Rotation:
    return Rotation.from_quat([q[1], q[2], q[3], q[0]])


def angle_between(qa, qb) -> float:
    """The angle (radians) between two rotations (w, x, y, z), stable near zero: 2 atan2(|v|, |w|) of qa^-1 qb."""
    r = helpers.quat_mul(helpers.quat_conj(np.asarray(qa, float)), np.asarray(qb, float))
    return 2.0 * math.atan2(float(np.linalg.norm(r[1:])), abs(float(r[0])))


def random_quat(rng) -> np.ndarray:
    q = rng.normal(size=4)
    return q / np.linalg.norm(q)


def pxr_parse(stage) -> dict:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        return UsdPhysics.LoadUsdPhysicsFromRange(stage, ["/"])


def pxr_world_frames(stage, joint_path):
    """The two world frames of a joint from pxr alone: body world matrices times the authored local frames."""
    joint = UsdPhysics.Joint(stage.GetPrimAtPath(joint_path))
    out = []
    for rel, pos_attr, rot_attr in ((joint.GetBody0Rel(), joint.GetLocalPos0Attr(), joint.GetLocalRot0Attr()),
                                    (joint.GetBody1Rel(), joint.GetLocalPos1Attr(), joint.GetLocalRot1Attr())):
        m = UsdGeom.Xformable(stage.GetPrimAtPath(rel.GetTargets()[0])).ComputeLocalToWorldTransform(
            Usd.TimeCode.Default())
        p = np.array(m.Transform(Gf.Vec3d(pos_attr.Get())))
        r = Gf.Matrix4d(m).GetOrthonormalized().ExtractRotationQuat()
        q = r * Gf.Quatd(rot_attr.Get())
        out.append((p, helpers.np_quat(q)))
    return out


# ---------------------------------------------------------------- Ex 1: one frame written twice
def test_ex1_the_course_value_minus_90_about_x(mod):
    pos0, rot0, pos1, rot1 = mod.local_frames(CHASSIS, wheel_body("Front_Left"), wheel_joint("Front_Left"))
    assert np.allclose(scipy_rot(rot1).as_euler("xyz", degrees=True), [-90.0, 0.0, 0.0], atol=1e-9)
    assert np.allclose(scipy_rot(rot0).as_matrix(), np.eye(3), atol=1e-12)
    assert np.allclose(pos0, [0.25, 0.75, 0.0], atol=1e-12)          # in the scaled chassis frame
    assert np.allclose(pos1, 0.0, atol=1e-12)


def test_ex1_pxr_scales_the_local_position_with_the_body(mod):
    """pxr's parser maps localPos0 (0.25, 0.75, 0) through the chassis scale (2, 1, 0.5) to (0.5, 0.75, 0)."""
    frames = {n: mod.local_frames(CHASSIS, wheel_body(n), wheel_joint(n)) for n in helpers.WHEELS}
    stage = helpers.simple_robot_stage(frames)
    descs = {str(path): d for path, d in zip(*pxr_parse(stage)[UsdPhysics.ObjectType.RevoluteJoint])}
    for name, (x, y) in helpers.WHEELS.items():
        d = descs[f"/World/SimpleRobot/{name}_Joint"]
        assert np.allclose(d.localPose0Position, [x, y, 0.0], atol=1e-6)


def test_ex1_frame_gap_is_90_degrees_before_and_0_after_the_fix(mod):
    good = mod.local_frames(CHASSIS, wheel_body("Front_Left"), wheel_joint("Front_Left"))
    bad = (good[0], good[1], good[2], np.array([1.0, 0, 0, 0]))
    for frames, angle in ((good, 0.0), (bad, 90.0)):
        got = mod.frame_gap(CHASSIS, wheel_body("Front_Left"), frames)
        stage = helpers.simple_robot_stage({n: frames for n in helpers.WHEELS})
        (p0, q0), (p1, q1) = pxr_world_frames(stage, "/World/SimpleRobot/Front_Left_Joint")
        oracle = math.degrees(angle_between(q0, q1))                 # float32 attributes: 1e-3 degrees
        assert got[0] == pytest.approx(angle, abs=1e-6) and oracle == pytest.approx(angle, abs=1e-3)
        assert got[1] == pytest.approx(np.linalg.norm(p0 - p1), abs=1e-6) == pytest.approx(0.0, abs=1e-6)


def test_ex1_newton_keeps_the_wheel_only_where_the_frames_agree(mod):
    """Newton places each child by forward kinematics from the two local frames. Right frames keep the authored
    wheel; localRot1 = identity turns the wheel so that its axis points up: a coin on a table."""
    good = {n: mod.local_frames(CHASSIS, wheel_body(n), wheel_joint(n)) for n in helpers.WHEELS}
    bad = {n: (f[0], f[1], f[2], np.array([1.0, 0, 0, 0])) for n, f in good.items()}
    for frames, axis_z in ((good, 0.0), (bad, 1.0)):
        model = helpers.newton_model(helpers.simple_robot_stage(frames), urdf=False)
        poses = helpers.newton_fk(model)
        for name, (x, y) in helpers.WHEELS.items():
            p = poses[f"{name}_Wheel"]
            assert np.allclose(p[:3], [x, y, helpers.ROBOT_HEIGHT], atol=1e-6)
            axis = scipy_rot([p[6], p[3], p[4], p[5]]).apply([0.0, 0.0, 1.0])    # the cylinder axis
            assert abs(axis[2]) == pytest.approx(axis_z, abs=1e-6)


def test_ex1_random_bodies_and_frames(mod, rng):
    for _ in range(20):
        bodies = [{"pos": rng.normal(size=3), "rot": random_quat(rng), "scale": rng.uniform(0.2, 3.0, size=3)}
                  for _ in range(2)]
        joint = {"pos": rng.normal(size=3), "rot": random_quat(rng)}
        frames = mod.local_frames(bodies[0], bodies[1], joint)
        angle, dist = mod.frame_gap(bodies[0], bodies[1], frames)
        assert angle == pytest.approx(0.0, abs=1e-6) and dist == pytest.approx(0.0, abs=1e-9)
        r0 = scipy_rot(bodies[0]["rot"])
        world0 = bodies[0]["pos"] + r0.apply(bodies[0]["scale"] * frames[0])
        assert np.allclose(world0, joint["pos"], atol=1e-9)
        assert np.allclose((r0 * scipy_rot(frames[1])).as_matrix(), scipy_rot(joint["rot"]).as_matrix(), atol=1e-9)


# ---------------------------------------------------------------- Ex 2: a URDF joint as USD values
def test_ex2_joint_values_of_a_simple_robot_wheel(mod):
    robot = helpers.parse_urdf(helpers.simple_robot_urdf())
    spec = mod.usd_joint(next(j for j in robot["joints"] if j["name"] == "Front_Left_Joint"))
    assert spec["type"] == "revolute" and spec["axis"] == "X"
    assert spec["lower"] is None and spec["upper"] is None and spec["mimic"] is None
    assert np.allclose(scipy_rot(spec["local_rot1"]).apply([1, 0, 0]), [0, 1, 0], atol=1e-12)
    assert np.allclose(spec["local_pos0"], [0.5, 0.75, 0.0]) and np.allclose(spec["local_pos1"], 0.0)


def test_ex2_limits_in_degrees_and_metres(mod):
    def joint(kind, lower, upper, axis=(0, 0, 1)):
        return {"name": "j", "type": kind, "parent": "a", "child": "b", "xyz": np.zeros(3), "rpy": np.zeros(3),
                "axis": np.array(axis, float), "limit": {"lower": lower, "upper": upper, "effort": 1, "velocity": 1},
                "mimic": None}
    rev = mod.usd_joint(joint("revolute", -math.pi / 2, 1.0))
    assert rev["lower"] == pytest.approx(-90.0) and rev["upper"] == pytest.approx(math.degrees(1.0))
    pri = mod.usd_joint(joint("prismatic", -0.01, 0.04))
    assert (pri["type"], pri["lower"], pri["upper"]) == ("prismatic", pytest.approx(-0.01), pytest.approx(0.04))
    assert mod.usd_joint(joint("continuous", -1, 1))["lower"] is None
    fixed = mod.usd_joint(joint("fixed", -1, 1))
    assert fixed["type"] == "fixed" and fixed["lower"] is None
    for kind in ("floating", "planar"):
        with pytest.raises(ValueError):
            mod.usd_joint(joint(kind, -1, 1))


def test_ex2_any_axis_becomes_the_x_axis_of_the_joint_frame(mod, rng):
    axes = [np.array(a, float) for a in ((1, 0, 0), (-1, 0, 0), (0, -1, 0), (0, 0, 1))] + \
        [v / np.linalg.norm(v) for v in rng.normal(size=(6, 3))]
    for axis in axes:
        rpy = rng.uniform(-math.pi, math.pi, size=3)
        j = {"name": "j", "type": "revolute", "parent": "a", "child": "b", "xyz": rng.normal(size=3), "rpy": rpy,
             "axis": axis, "limit": None, "mimic": None}
        spec = mod.usd_joint(j)
        assert np.allclose(scipy_rot(spec["local_rot1"]).apply([1, 0, 0]), axis, atol=1e-9)
        origin = Rotation.from_euler("xyz", rpy)                   # URDF rpy: fixed axes X, Y, Z
        assert np.allclose(scipy_rot(spec["local_rot0"]).as_matrix(),
                           (origin * scipy_rot(spec["local_rot1"])).as_matrix(), atol=1e-9)


def test_ex2_mimic_uses_the_physx_sign(mod):
    j = {"name": "f", "type": "prismatic", "parent": "a", "child": "b", "xyz": np.zeros(3), "rpy": np.zeros(3),
         "axis": np.array([0.0, 1.0, 0.0]), "limit": None, "mimic": {"joint": "lead", "multiplier": 0.5,
                                                                      "offset": 0.1}}
    assert mod.usd_joint(j)["mimic"] == {"joint": "lead", "gearing": -0.5, "offset": -0.1}


def test_ex2_mass_spec_keeps_the_tensor(mod, rng):
    for _ in range(10):
        a = rng.normal(size=(3, 3))
        tensor = a @ a.T + 0.1 * np.eye(3)
        rpy = rng.uniform(-math.pi, math.pi, size=3)
        spec = mod.mass_spec({"mass": 2.5, "xyz": np.array([0.1, 0.2, 0.3]), "rpy": rpy, "inertia": tensor})
        r = scipy_rot(spec["principal_axes"]).as_matrix()
        origin = Rotation.from_euler("xyz", rpy).as_matrix()
        assert np.allclose(r @ np.diag(spec["diagonal"]) @ r.T, origin @ tensor @ origin.T, atol=1e-9)
        assert np.linalg.det(r) == pytest.approx(1.0) and spec["mass"] == 2.5
        assert np.allclose(spec["com"], [0.1, 0.2, 0.3])


def compare_newton(urdf_path, usd_source, floating, rng, samples=50):
    """The independent comparison of Ex 2: Newton's URDF importer against Newton's USD importer."""
    model_a = helpers.newton_model(urdf_path, urdf=True, floating=floating)
    a = helpers.model_table(model_a)
    model_b = helpers.newton_model(usd_source, urdf=False)
    b = helpers.model_table(model_b)
    assert set(a["bodies"]) == set(b["bodies"]) and a["dof"] == b["dof"] and a["colliders"] == b["colliders"]
    for name, ja in a["joints"].items():
        if ja["type"] == "free":
            continue
        jb = b["joints"][name]
        assert (ja["type"], ja["dof"], ja["parent"], ja["child"]) == (jb["type"], jb["dof"], jb["parent"], jb["child"])
        for x, y in zip(ja["lower"] + ja["upper"], jb["lower"] + jb["upper"]):
            assert (abs(x) >= 1e9 and abs(y) >= 1e9 and np.sign(x) == np.sign(y)) or x == pytest.approx(y, abs=1e-6)
        if ja["mimic"] is None:
            assert jb["mimic"] is None
        else:
            assert jb["mimic"][0] == ja["mimic"][0] and np.allclose(jb["mimic"][1:], ja["mimic"][1:], atol=1e-6)
    for name, ba in a["bodies"].items():
        bb = b["bodies"][name]
        assert bb["mass"] == pytest.approx(ba["mass"], rel=1e-6, abs=1e-12)
        assert np.allclose(bb["inertia"], ba["inertia"], rtol=1e-5, atol=1e-6 * max(1e-9, np.abs(ba["inertia"]).max()))
        assert np.allclose(bb["com"], ba["com"], atol=1e-6)
    worst = 0.0
    for _ in range(samples):
        q = helpers.random_q(a, rng)
        pa, pb = helpers.newton_fk(model_a, q), helpers.newton_fk(model_b, q)
        for name in a["bodies"]:
            worst = max(worst, float(np.linalg.norm(pa[name][:3] - pb[name][:3])))
            qa, qb = pa[name][[6, 3, 4, 5]], pb[name][[6, 3, 4, 5]]          # Newton stores x, y, z, w
            assert angle_between(qa, qb) < 1e-5
    assert worst < 2e-6
    return a, b


@pytest.mark.parametrize("which", ["simple_robot", "arm", "cartpole"])
def test_ex2_newton_reads_our_usd_like_the_urdf(mod, rng, tmp_path, which):
    import newton.examples
    if which == "cartpole":
        urdf, floating = newton.examples.get_asset("cartpole.urdf"), False
    else:
        urdf, floating = tmp_path / f"{which}.urdf", which == "simple_robot"
        urdf.write_text(helpers.simple_robot_urdf() if which == "simple_robot" else helpers.arm_urdf())
    out = tmp_path / f"{which}.usda"
    helpers.convert(helpers.parse_urdf(urdf), out, mod.usd_joint, mod.mass_spec, floating=floating)
    a, b = compare_newton(urdf, str(out), floating, rng)
    if which == "arm":
        assert b["joints"]["slide"]["mimic"] == pytest.approx(("pitch", 0.005, 0.02))


@pytest.mark.slow
def test_ex2_the_lime_robot(mod, rng, tmp_path):
    """The TurtleBot3 Lime: 30 links, 2 continuous wheels, 19 fixed joints, a mimic gripper, mesh colliders."""
    robot = helpers.parse_urdf(helpers.LIME_URDF)
    out = tmp_path / "lime.usdc"
    helpers.convert(robot, out, mod.usd_joint, mod.mass_spec, floating=True)
    a, b = compare_newton(helpers.LIME_URDF, str(out), True, rng, samples=10)
    kinds = [j["type"] for j in robot["joints"]]
    assert (kinds.count("continuous"), kinds.count("fixed"), len(robot["links"])) == (2, 19, 30)
    assert b["dof"] == 16 and b["joints"]["gripper_right_joint"]["mimic"][0] == "gripper_left_joint"


def test_ex2_source_pitfall_a_joint_inside_a_link_is_no_joint(tmp_path):
    """SIM ingesting/01 calls joints children of links. URDF puts each joint under <robot>; a nested one is lost."""
    text = helpers.arm_urdf().replace('</link>\n  <joint name="mount_joint"', '<joint name="mount_joint"', 1)
    text = text.replace("</joint>\n  <joint name=\"yaw\"", "</joint></link>\n  <joint name=\"yaw\"", 1)
    path = tmp_path / "nested.urdf"
    path.write_text(text)
    robot = helpers.parse_urdf(path)
    assert "mount_joint" not in [j["name"] for j in robot["joints"]] and len(robot["roots"]) == 2
    table = helpers.model_table(helpers.newton_model(path, urdf=True, floating=False))
    assert "mount_joint" not in table["joints"]


# ---------------------------------------------------------------- Ex 3: the audit
CHECKS = ["bodies", "degrees of freedom", "collision shapes", "joint types", "joint limits", "masses", "inertias",
          "body positions", "body rotations", "mimic"]


def audit_case(mod, rng, tmp_path, *, joint_fn=None, mass_fn=None, floating=False, root_on="robot"):
    urdf = tmp_path / "arm.urdf"
    urdf.write_text(helpers.arm_urdf())
    stage = helpers.convert(helpers.parse_urdf(urdf), None, joint_fn or mod.usd_joint, mass_fn or mod.mass_spec,
                            floating=floating, root_on=root_on)
    ma, mb = helpers.newton_model(urdf, urdf=True, floating=False), helpers.newton_model(stage, urdf=False)
    ta, tb = helpers.model_table(ma), helpers.model_table(mb)
    qs = [helpers.random_q(ta, rng) for _ in range(20)]
    return mod.audit(ta, tb, [helpers.newton_fk(ma, q) for q in qs], [helpers.newton_fk(mb, q) for q in qs])


def failing(rows) -> set:
    return {r["check"] for r in rows if not r["ok"]}


def test_ex3_audit_passes_a_correct_conversion(mod, rng, tmp_path):
    rows = audit_case(mod, rng, tmp_path)
    assert [r["check"] for r in rows] == CHECKS
    assert failing(rows) == set()


def test_ex3_audit_finds_each_broken_conversion(mod, rng, tmp_path):
    """Five conversions with one known fault each. The audit must name exactly the checks that the fault breaks."""
    solution = course.load(course.lesson_dir(__file__), "solution")

    def frames_identity(j):
        spec = solution.usd_joint(j)
        return dict(spec, local_rot1=np.array([1.0, 0, 0, 0]))

    def radians(j):
        spec = solution.usd_joint(j)
        if spec["type"] == "revolute" and spec["lower"] is not None:
            spec = dict(spec, lower=math.radians(spec["lower"]), upper=math.radians(spec["upper"]))
        return spec

    def no_tilt(inertial):
        return solution.mass_spec(dict(inertial, rpy=np.zeros(3)))

    def gearing_sign(j):
        spec = solution.usd_joint(j)
        if spec["mimic"] is not None:
            spec = dict(spec, mimic=dict(spec["mimic"], gearing=-spec["mimic"]["gearing"]))
        return spec

    cases = {"frames": dict(joint_fn=frames_identity), "radians": dict(joint_fn=radians),
             "inertia frame": dict(mass_fn=no_tilt), "floating": dict(floating=True),
             "mimic sign": dict(joint_fn=gearing_sign)}
    expected = {"frames": {"body positions", "body rotations"}, "radians": {"joint limits"},
                "inertia frame": {"inertias"}, "floating": {"degrees of freedom", "joint types"},
                "mimic sign": {"mimic"}}
    for name, kw in cases.items():
        assert failing(audit_case(mod, rng, tmp_path, **kw)) == expected[name], name


def test_ex3_source_pitfall_both_places_of_the_articulation_root_work(mod, rng, tmp_path):
    """SIM ingesting/02 calls an articulation root on the root link incorrect. Newton reads one articulation from
    either place. The schema doc of usd-core 26.8 names the root body for a floating base; this test uses a fixed
    arm."""
    for root_on in ("robot", "link"):
        assert failing(audit_case(mod, rng, tmp_path, root_on=root_on)) == set(), root_on
