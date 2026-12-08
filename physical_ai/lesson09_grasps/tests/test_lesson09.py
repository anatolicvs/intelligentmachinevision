"""Tests of lesson 09 (ours). They run against solution.py, or against exercise.py with PAI_TARGET=exercise.

Oracles: MuJoCo (site poses of a free body, forward kinematics of the Menagerie SO-101, contact forces of the
jaws), numpy.linalg.inv, a closed form (the Coulomb limit mu * sum N / g), and Isaac Lab's
DifferentialIKController (method "dls"), run in the Isaac Lab interpreter.
"""

import math

import numpy as np
import pytest

from physical_ai import course

helpers = course.sibling(__file__, "helpers")
GRASPS = helpers.grasp_set()
FRAMES = [helpers.grasp_matrix(g) for g in GRASPS]


def random_transform(rng):
    from scipy.spatial.transform import Rotation
    return helpers.pose(rng.uniform(-1, 1, 3), Rotation.random(random_state=int(rng.integers(1 << 31))).as_matrix())


# ---------------------------------------------------------------- facts and the gripper
def test_fact_five_arm_joints_and_a_rotating_jaw():
    """The facts test of this lesson: the Menagerie SO-101 has five arm joints and one gripper joint (LAB
    train-a-robot-arm/02). The gripper joint is a hinge: the moving jaw turns, so its face is parallel to the
    fixed jaw at one opening only. This is the source pitfall of S2R 04, which calls it a parallel jaw gripper."""
    import mujoco
    m = mujoco.MjModel.from_xml_path(str(helpers.MENAGERIE / "so101.xml"))
    names = [m.joint(j).name for j in range(m.njnt)]
    assert names == list(helpers.ARM) + ["gripper"]
    assert m.jnt_type[m.joint("gripper").id] == mujoco.mjtJoint.mjJNT_HINGE
    d = mujoco.MjData(m)
    axes = []
    for opening in (0.1, 0.5):
        d.qpos[:] = 0.0
        d.qpos[m.joint("gripper").qposadr[0]] = opening
        mujoco.mj_kinematics(m, d)
        axes.append(d.xmat[m.body("moving_jaw_so101_v1").id].reshape(3, 3).copy())
    assert helpers.angle_deg(axes[0], axes[1]) == pytest.approx(math.degrees(0.4), abs=1e-6)


# ---------------------------------------------------------------- Ex 1: a grasp is a transform
def test_ex1_invert_equals_numpy(mod, rng):
    for _ in range(100):
        t = random_transform(rng)
        inv = mod.invert(t)
        assert np.allclose(inv, np.linalg.inv(t), rtol=0, atol=1e-12)
        assert np.allclose(inv @ t, np.eye(4), rtol=0, atol=1e-12)


def site_scene(t_world_obj, frames):
    """A MuJoCo model: the robot base (vial-task pose) and a free box with one site per tool frame."""
    t_wb = helpers.base_pose()
    q_base = helpers.matrix_to_quat_wxyz(t_wb[:3, :3])
    q_obj = helpers.matrix_to_quat_wxyz(t_world_obj[:3, :3])
    sites = "\n".join(
        f'<site name="s{i}" pos="{" ".join(repr(float(v)) for v in f[:3, 3])}" '
        f'quat="{" ".join(repr(float(v)) for v in helpers.matrix_to_quat_wxyz(f[:3, :3]))}"/>'
        for i, f in enumerate(frames))
    return f"""<mujoco><worldbody>
      <body name="base" pos="{" ".join(repr(float(v)) for v in t_wb[:3, 3])}"
            quat="{" ".join(repr(float(v)) for v in q_base)}"/>
      <body name="box" pos="{" ".join(repr(float(v)) for v in t_world_obj[:3, 3])}"
            quat="{" ".join(repr(float(v)) for v in q_obj)}">
        <freejoint/><geom type="box" size="0.015 0.03 0.025" mass="0.1"/>{sites}
      </body></worldbody></mujoco>"""


def test_ex1_grasp_in_base_equals_mujoco_sites(mod):
    """MuJoCo composes body and site frames itself; the base frame comes from MuJoCo's base body."""
    import mujoco
    t_wb = helpers.base_pose()
    for t_wo in helpers.box_poses(5, seed=3):
        pre = [f @ helpers.pose([0.0, 0.0, -helpers.BACK]) for f in FRAMES]
        model = mujoco.MjModel.from_xml_string(site_scene(t_wo, FRAMES + pre))
        data = mujoco.MjData(model)
        mujoco.mj_kinematics(model, data)
        b = model.body("base").id
        t_wb_mj = helpers.pose(data.xpos[b], data.xmat[b].reshape(3, 3))
        assert np.allclose(t_wb_mj, t_wb, atol=1e-7)
        for i, f in enumerate(FRAMES):
            for k, expected in ((i, mod.grasp_in_base(t_wb, t_wo, f)),
                                (i + len(FRAMES), mod.pregrasp(mod.grasp_in_base(t_wb, t_wo, f), helpers.BACK))):
                s = model.site(f"s{k}").id
                t_ws = helpers.pose(data.site_xpos[s], data.site_xmat[s].reshape(3, 3))
                assert np.allclose(np.linalg.inv(t_wb_mj) @ t_ws, expected, rtol=0, atol=1e-6)


def test_ex1_pregrasp_moves_along_the_tool_axis(mod):
    """For the end grasp the approach is horizontal: a back-off along world z would put the gripper above the
    box, not on the approach line."""
    t = helpers.box_poses(1, seed=4)[0] @ FRAMES[3]
    pre = mod.pregrasp(t, 0.05)
    assert np.allclose(pre[:3, :3], t[:3, :3], atol=0)
    assert np.allclose(pre[:3, 3], t[:3, 3] - 0.05 * t[:3, 2], atol=1e-15)
    assert abs(t[2, 2]) < 1e-9                                       # the approach is horizontal
    assert np.linalg.norm(pre[:3, 3] - (t[:3, 3] + [0.0, 0.0, 0.05])) == pytest.approx(0.05 * math.sqrt(2), rel=1e-9)


def test_ex1_the_direction_of_a_stored_grasp_matters(mod):
    """ROS lab/03 names the pose of the object relative to the gripper and the gripper relative to the object.
    They are inverses. A file that stores one of them and a planner that reads the other put the gripper more than
    2 cm away from the end grasp (2.7 cm for this box pose)."""
    t_wb, t_wo = helpers.base_pose(), helpers.box_poses(1, seed=5)[0]
    right = mod.grasp_in_base(t_wb, t_wo, FRAMES[3])
    wrong = mod.grasp_in_base(t_wb, t_wo, mod.invert(FRAMES[3]))
    assert np.linalg.norm(right[:3, 3] - wrong[:3, 3]) > 0.02


# ---------------------------------------------------------------- Ex 2: a 5-joint arm reaches only some poses
def test_ex2_every_frame_of_the_arm_has_no_gap(mod):
    """MuJoCo as the oracle: for 300 random joint vectors the tool frame has approach_gap below 0.2 degrees
    (tool point more than 5 cm from the pan axis; the model's arm plane is 0.2 mm off the pan axis)."""
    pan = helpers.pan_axis_xy()
    gaps = [mod.approach_gap(t, pan) for _, t in helpers.random_reachable_frames(300, seed=1)
            if np.hypot(*(t[:2, 3] - pan)) > 0.05]
    assert len(gaps) > 200 and max(gaps) < 0.2


def test_ex2_no_joint_vector_beats_the_gap(mod, rng):
    """Targets that tilt the approach sideways: the best inverse-kinematics result keeps at least the gap."""
    pan = helpers.pan_axis_xy()
    for _ in range(12):
        r, phi = rng.uniform(0.15, 0.3), rng.uniform(-0.8, 0.8)
        p = np.array([pan[0] + r * math.cos(phi), pan[1] + r * math.sin(phi), 0.05])
        side = np.array([-math.sin(phi), math.cos(phi), 0.0])
        tilt = math.radians(rng.uniform(10, 50))
        a = math.cos(tilt) * np.array([0.0, 0.0, -1.0]) + math.sin(tilt) * side
        t = helpers.pose(p, helpers.tcp_frame(a, np.cross(a, side)))
        gap = mod.approach_gap(t, pan)
        assert gap == pytest.approx(math.degrees(tilt), abs=1e-9)
        best = helpers.reach(t)
        achieved = helpers.fk(best["q"])
        err = math.degrees(math.acos(np.clip(achieved[:3, 2] @ a, -1, 1)))
        assert err >= gap - 0.5 and not best["ok"]


def test_helper_reach_finds_task_frames_that_the_arm_can_take():
    """The inverse kinematics of the helpers is not complete. On 60 reachable frames low in front of the robot
    with a downward approach, it finds every one, and MuJoCo confirms each result within the tolerances."""
    frames = [(q, t) for q, t in helpers.random_reachable_frames(3000, seed=5)
              if 0.0 < t[2, 3] < 0.12 and t[0, 3] > 0.1 and t[2, 2] < -0.5][:60]
    assert len(frames) == 60
    for _, t in frames:
        r = helpers.reach(t)
        assert r["ok"]
        got = helpers.fk(r["q"])
        assert np.linalg.norm(got[:3, 3] - t[:3, 3]) < helpers.POS_TOL
        assert helpers.angle_deg(got[:3, :3], t[:3, :3]) < helpers.ANG_TOL


def test_ex2_pickable_skips_frames_with_a_gap(mod):
    """A box whose long axis is tangential: the end grasp approaches sideways (gap near 90 degrees), and pickable
    must return None without one call of the inverse kinematics."""
    pan = helpers.pan_axis_xy()
    t_wb = helpers.base_pose()
    p_base = np.array([pan[0] + 0.25, pan[1], 0.025])
    t_bo = helpers.pose(p_base, helpers.rot_z(0.0))                # box y axis = base y: tangential at azimuth 0
    t_wo = t_wb @ t_bo
    calls = []

    def spy(t):
        calls.append(t)
        return {"ok": True}

    assert mod.pickable(t_wb, t_wo, [FRAMES[3], FRAMES[4]], spy, pan) is None and calls == []
    assert mod.pickable(t_wb, t_wo, [FRAMES[0]], spy, pan) == 0 and len(calls) == 2


def test_ex2_a_bigger_set_picks_more_boxes(mod):
    """Nested sets on 40 box poses: the share never falls with the set size, and the set of 5 picks more boxes
    than the single top grasp. Each returned grasp is reached, pre-grasp included."""
    pan, t_wb = helpers.pan_axis_xy(), helpers.base_pose()
    first = [mod.pickable(t_wb, t_wo, FRAMES, helpers.reach, pan) for t_wo in helpers.box_poses(40, seed=0)]
    share = {k: float(np.mean([i is not None and i < k for i in first])) for k in (1, 3, 5)}
    assert share[5] >= share[3] >= share[1] and share[5] > share[1]
    for t_wo, i in zip(helpers.box_poses(40, seed=0), first):
        if i is not None:
            t = mod.grasp_in_base(t_wb, t_wo, FRAMES[i])
            assert helpers.reach(t)["ok"] and helpers.reach(mod.pregrasp(t, helpers.BACK))["ok"]
            if i > 0:                                             # the earlier grasps of the list fail
                assert mod.pickable(t_wb, t_wo, FRAMES[:i], helpers.reach, pan) is None


@pytest.mark.oracle("isaaclab")
def test_helper_dls_step_equals_isaac_lab():
    """The oracle: Isaac Lab's DifferentialIKController, method "dls", on the same Jacobian and pose error. The
    controller keeps its command in float32 buffers: agreement to 1e-6 rad."""
    q = np.array([0.3, -0.4, 0.7, 0.9, 0.2])
    t_cur = helpers.fk(q)
    t_des = helpers.fk(q + np.array([0.05, -0.04, 0.03, -0.02, 0.06]))
    jac = helpers.jacobian(q)
    out = helpers.isaac_lab_dls(q, t_cur, t_des, jac, 0.05)
    e_pos = t_des[:3, 3] - t_cur[:3, 3]
    e_rot = helpers.rotation_error(t_des[:3, :3], t_cur[:3, :3])
    assert np.allclose(out["position"], q + helpers.dls_step(jac[:3], e_pos, 0.05), rtol=0, atol=1e-6)
    assert np.allclose(out["pose"], q + helpers.dls_step(jac, np.r_[e_pos, e_rot], 0.05), rtol=0, atol=1e-6)
    assert np.abs(out["pose"] - q).max() > 0.01                     # the step is not trivially zero


# ---------------------------------------------------------------- Ex 3: friction must carry the weight
def test_ex3_friction_limit_and_verdict(mod):
    assert mod.friction_limit([2.5, 2.5], 0.6) == pytest.approx(0.6 * 5.0 / 9.81, rel=1e-12)
    assert mod.friction_limit(np.array([1.0, 2.0, 3.0]), 0.5, g=10.0) == pytest.approx(0.3, rel=1e-12)
    assert mod.held({"lift_m": 0.049, "slip_m": 0.001})
    assert not mod.held({"lift_m": 0.044, "slip_m": 0.001})
    assert not mod.held({"lift_m": 0.049, "slip_m": 0.0021})


def test_ex3_bisection_finds_the_step(mod):
    calls = []

    def step(mass):
        calls.append(mass)
        return mass <= 0.237

    best = mod.heaviest(step, 0.0, 1.0, tol=0.001)
    assert 0.236 <= best <= 0.237 and len(calls) <= 14
    with pytest.raises(ValueError):
        mod.heaviest(step, 0.3, 1.0)
    with pytest.raises(ValueError):
        mod.heaviest(step, 0.0, 0.2)


def test_ex3_the_heaviest_box_is_the_friction_limit(mod):
    """MuJoCo against the closed form: squeeze 0.2 N m, mu 0.3 and 0.6. The normal forces come from a light box in
    the air. Measured ratios: 0.97 and 0.95 (results.json, hold.limits). The bound of 15 % leaves room for the soft
    contacts, the 2 mm slip tolerance and the jaw faces, which are not parallel."""
    out = {}
    for mu in (0.3, 0.6):
        light = helpers.hold_trial(0.02, mu)
        limit = mod.friction_limit(light["normal_end_N"], mu)
        best = mod.heaviest(lambda mass: mod.held(helpers.hold_trial(mass, mu)), 0.02, 1.0, tol=0.01)
        out[mu] = (best, limit)
        assert 0.85 < best / limit < 1.15, (mu, best, limit)
    assert out[0.6][0] > out[0.3][0]


def test_ex3_with_gravity_off_every_box_is_held(mod):
    """The source pitfall of ROS lab/03: the grasp editor needed gravity on as a workaround. Without gravity the
    test holds a 0.4 kg box at mu 0.3, which slips out as soon as gravity acts."""
    on = helpers.hold_trial(0.4, 0.3, gravity=True)
    off = helpers.hold_trial(0.4, 0.3, gravity=False)
    assert not mod.held(on) and mod.held(off)


# ---------------------------------------------------------------- Extension: move a body by force, not by its pose
def test_ext_a_critically_damped_drag_follows_the_closed_form(mod):
    """MuJoCo moves a free 0.1 kg box under drag_force with c = critical_damping(k, m). Closed form:
    x(t) = x_T - x_T (1 + w t) exp(-w t), w = sqrt(k / m). The semi-implicit Euler step of 1 ms stays within 1 %."""
    assert mod.critical_damping(20.0, 0.1) == pytest.approx(2.0 * math.sqrt(2.0), rel=1e-12)
    run = helpers.drag_run(mod.drag_force, 0.05, k=20.0, c=mod.critical_damping(20.0, 0.1))
    w = math.sqrt(20.0 / run["mass"])
    closed = 0.05 - 0.05 * (1 + w * run["t"]) * np.exp(-w * run["t"])
    assert np.abs(run["x"] - closed).max() < 0.01 * 0.05
    assert run["x"].max() <= 0.05 + 1e-6                              # no overshoot


def test_ext_a_teleport_into_a_wall_launches_the_box(mod):
    """The bootcamp rule: move bodies by force, never by writing their pose. A drag towards a target behind the
    wall stops at the wall. A teleport puts the box 2 cm into the wall, and the contact solver throws it out."""
    drag = helpers.drag_run(mod.drag_force, 0.2)
    jump = helpers.drag_run(None, 0.12, teleport=True)
    assert abs(drag["x"][-1] - helpers.WALL_STOP) < 0.001 and drag["final_speed_m_s"] < 1e-3
    assert drag["penetration_m"] < 0.01
    assert jump["penetration_m"] == pytest.approx(0.02, abs=1e-6)
    assert jump["x"][-1] < helpers.WALL_STOP - 0.1 and jump["final_speed_m_s"] > 0.2
