"""Tests of the TurtleBot3 Lime lesson.

Run from the repository root:

    pixi run --frozen -e pora python -m pytest -q integrations/turtlebot3_lime/tests

Three kinds of tests: the formulas alone, the simulated robot, and the numbers of the lesson
against the upstream files. The third kind needs the submodule and skips without it.
"""

import dataclasses
import math

import numpy as np
import pytest

from integrations.turtlebot3_lime import (arm, bt, diffdrive, mapping, mission, navigation, perception, room, sensors,
                                          upstream_check, urdf)
from integrations.turtlebot3_lime.model import ARM_HOME, AS_IMPORTED, TUNED
from integrations.turtlebot3_lime.sim import GRIPPER_CLOSED, GRIPPER_OPEN, LimeSim
from integrations.turtlebot3_lime.skills import Skills

needs_upstream = pytest.mark.skipif(not urdf.upstream_available(), reason="the upstream submodule is not there")


def can_render():
    try:
        sim = LimeSim()
        sim.camera()
        sim.close()
        return True
    except Exception:
        return False


needs_camera = pytest.mark.skipif(not can_render(), reason="no OpenGL for the simulated camera")


# ------------------------------------------------------------------ formulas
def test_wheel_speeds_and_body_velocity_are_inverse():
    for v, w in ((0.2, 0.0), (0.0, 0.5), (0.13, -0.8)):
        assert diffdrive.body_velocity(*diffdrive.wheel_speeds(v, w)) == pytest.approx((v, w))
    left, right = diffdrive.wheel_speeds(0.2, 0.0)
    assert left == right == pytest.approx(0.2 / 0.06)


def test_limit_keeps_the_curvature():
    left, right = diffdrive.limit_wheel_speeds(10.0, 20.0)
    assert right == pytest.approx(diffdrive.MAX_WHEEL_SPEED) and left / right == pytest.approx(0.5)


def test_odometry_on_a_full_circle_comes_back():
    pose, radius = (0.0, 0.0, 0.0), 0.5
    left = (radius - diffdrive.WHEEL_BASE / 2) * 2 * math.pi / diffdrive.WHEEL_RADIUS
    right = (radius + diffdrive.WHEEL_BASE / 2) * 2 * math.pi / diffdrive.WHEEL_RADIUS
    for _ in range(100):
        pose = diffdrive.integrate(pose, left / 100, right / 100)
    assert pose[:2] == pytest.approx((0.0, 0.0), abs=1e-9) and pose[2] == pytest.approx(2 * math.pi)
    assert diffdrive.integrate((0, 0, 0), 1.0, 1.0) == pytest.approx((0.06, 0.0, 0.0))


def test_scan_fix_turns_no_return_into_inf():
    ranges = np.array([1.0, -1.0, 0.05, 3.0])
    fixed = sensors.scan_fix(ranges)
    assert fixed.tolist() == [1.0, math.inf, math.inf, 3.0]
    naive = sensors.scan_points(np.array([-1.0] + [np.inf] * 359), (0.0, 0.0, 0.0), naive=True)
    assert naive[0] == pytest.approx((-1.0, 0.0))  # a ghost point 1 m behind the sensor
    assert len(sensors.scan_points(sensors.scan_fix(np.array([-1.0] * 360)), (0, 0, 0))) == 0


def test_camera_matrix_and_unprojection():
    K = sensors.intrinsics()
    assert K[0, 0] == pytest.approx(320.0 / math.tan(1.211 / 2)) and K[0, 0] == K[1, 1]
    depth = np.full((480, 640), np.inf)
    depth[100, 500], depth[400, 20] = 1.5, 0.4
    points = sensors.unproject(depth, K)
    assert sensors.project(points, K) == pytest.approx(np.array([[500, 100], [20, 400]]))
    assert points[0, 2] == 1.5 and points[0, 0] > 0 and points[0, 1] < 0  # right of the center, above it


def test_long_object_finds_axis_and_middle():
    along = np.linspace(-0.1, 0.08, 400)  # more points at one end would move the mean, not the middle
    axis = np.array([math.cos(0.5), math.sin(0.5)])
    points = np.c_[np.outer(along, axis) + [1.0, 2.0], np.full(400, 0.02)]
    points = np.vstack([points, points[:100]])
    center, yaw = perception.long_object(points)
    assert center == pytest.approx(np.array([1.0, 2.0]) - 0.01 * axis, abs=2e-3)
    assert abs(math.sin(yaw - 0.5)) < 1e-6


def test_round_object_adds_one_radius_behind_the_front():
    camera, true_center, radius = np.array([0.0, 0.0]), np.array([1.0, 0.0]), 0.1
    angles = np.linspace(math.pi / 2 + 0.1, 3 * math.pi / 2 - 0.1, 400)  # the half that faces the camera
    points = np.c_[true_center + radius * np.c_[np.cos(angles), np.sin(angles)], np.full(400, 0.03)]
    center, found = perception.round_object(points, camera)
    assert center == pytest.approx(true_center, abs=0.01) and found == pytest.approx(radius, abs=0.01)


def test_ik_and_forward_kinematics_agree():
    count = 0
    for x in np.arange(0.08, 0.20, 0.02):
        for y in (-0.05, 0.0, 0.05):
            for z in (0.03, 0.10, 0.15):
                q = arm.top_down_ik(float(x), y, z, 0.3)
                if q is None:
                    continue
                count += 1
                position, rotation = arm.forward(q)
                assert position == pytest.approx([x, y, z], abs=1e-9)
                assert rotation[:, 2] == pytest.approx([0, 0, -1], abs=1e-9)  # the gripper points down
                assert all(lo <= a <= hi for a, (lo, hi) in zip(q, arm.LIMITS))
    assert count > 30
    assert arm.top_down_ik(0.5, 0.0, 0.03) is None


def test_ik_turns_the_fingers_across_the_object():
    for yaw in (0.0, 0.4, 1.2, -0.9):
        q = arm.top_down_ik(0.16, 0.02, 0.03, yaw)
        _, rotation = arm.forward(q)
        closing = rotation[:, 1]  # the fingers move along the y axis of the gripper
        assert abs(closing[0] * math.cos(yaw) + closing[1] * math.sin(yaw)) < 1e-9


def test_room_map_spot_checks():
    grid = room.occupancy()
    assert grid.shape == (108, 128)
    assert grid[room.cell_of(1.0, 2.55)] and grid[room.cell_of(2.0, -1.2)]  # the checks of upstream 11_make_map.py:110-111
    assert not grid[room.cell_of(0.0, 0.0)] and not grid[room.cell_of(3.2, -1.8)]


def test_astar_goes_around_a_wall():
    lethal = np.zeros((20, 20), dtype=bool)
    lethal[10, 0:15] = True
    path = navigation.astar(lethal, np.zeros((20, 20)), (2, 2), (18, 2))
    assert path[0] == (2, 2) and path[-1] == (18, 2) and not any(lethal[c] for c in path)
    assert max(c[1] for c in path) >= 15
    lethal[10, :] = True
    assert navigation.astar(lethal, np.zeros((20, 20)), (2, 2), (18, 2)) is None


def test_costmap_grows_obstacles_and_marks_lidar_points():
    costmap = navigation.Costmap(room.occupancy())
    assert costmap.lookup(np.array([0.0, 0.0])) == (False, 0.0)
    assert costmap.lookup(np.array([-1.8, 0.0]))[0]  # 0.2 m from the wall: too near for the robot center
    assert costmap.lookup(np.array([9.0, 9.0]))[0]  # outside the map
    assert costmap.mark(np.array([[1.2, -0.3]])) and not costmap.mark(np.array([[1.2, -0.3]]))
    assert costmap.lookup(np.array([1.2, -0.1]))[0]
    path = navigation.plan_path(costmap, (0.0, 0.0), (3.2, -1.8))
    assert not costmap.lookup(path)[0].any() and navigation.path_length(path) < 5.0


def test_mppi_rollout_respects_the_limits():
    tries = np.full((4, 10, 2), 9.0)
    states, applied = navigation.unicycle_rollout((0.0, 0.0, 0.0), tries, (0.0, 0.0))
    assert applied[:, 0, 0] == pytest.approx(navigation.A_MAX * navigation.CONTROL_DT)
    assert applied[..., 0].max() <= navigation.V_MAX and applied[..., 1].max() <= navigation.W_MAX
    assert states.shape == (4, 11, 3)


def test_tree_selector_takes_the_tick_from_a_running_action():
    events = []

    def long_action(board):
        try:
            while True:
                events.append("work")
                yield
        finally:
            events.append("stopped")

    tree = bt.Selector("root", [
        bt.Sequence("urgent", [bt.Condition("alarm?", lambda b: b["alarm"]), bt.Action("react", lambda b: iter(()))]),
        bt.Action("work", long_action),
    ])
    board = {"alarm": False}
    assert tree.tick(board) is bt.Status.RUNNING and tree.tick(board) is bt.Status.RUNNING
    board["alarm"] = True
    assert tree.tick(board) is bt.Status.SUCCESS
    assert events == ["work", "work", "stopped"]


def test_tree_sequence_memory_and_foreach():
    calls = []

    def step(board):
        calls.append(board["item"])
        yield
        return True

    tree = bt.ForEach("all", bt.Sequence("one", [bt.Action("step", step)]), source="items", target="item")
    board = {"items": ["a", "b"]}
    statuses = [tree.tick(board) for _ in range(3)]
    assert statuses == [bt.Status.RUNNING, bt.Status.RUNNING, bt.Status.SUCCESS] and calls == ["a", "b"]
    failing = bt.Sequence("s", [bt.Condition("no", lambda b: False), bt.Action("never", step)])
    assert failing.tick(board) is bt.Status.FAILURE and calls == ["a", "b"]
    assert bt.SuccessIsRunning("again", bt.Condition("yes", lambda b: True)).tick(board) is bt.Status.RUNNING


def test_map_comparison_rule():
    truth = room.occupancy()
    assert mapping.compare_maps(truth, truth, ~truth) == (1.0, 1.0)
    shifted = np.roll(truth, 6, axis=1)  # 0.30 m to the side
    precision, recall = mapping.compare_maps(shifted, truth, ~truth)
    assert precision < 0.8 and recall < 0.8


# ------------------------------------------------------------------ the numbers against the upstream files
@needs_upstream
def test_facts_file_is_the_urdf():
    import json

    assert json.loads(json.dumps(urdf.extract_facts())) == urdf.load_facts()


@needs_upstream
def test_lesson_constants_are_the_upstream_constants():
    lime = urdf.UPSTREAM / "isaac" / "common" / "lime.py"
    scene = urdf.UPSTREAM / "isaac" / "common" / "scene.py"
    value = upstream_check.constant
    assert value(lime, "WHEEL_RADIUS") == diffdrive.WHEEL_RADIUS
    assert value(lime, "WHEEL_BASE") == pytest.approx(diffdrive.WHEEL_BASE)
    assert value(lime, "MAX_WHEEL_SPEED") == diffdrive.MAX_WHEEL_SPEED
    assert (value(lime, "GRIPPER_OPEN"), value(lime, "GRIPPER_CLOSED")) == (GRIPPER_OPEN, GRIPPER_CLOSED)
    assert tuple(value(lime, "ARM_HOME")) == tuple(ARM_HOME)
    assert (value(scene, "ROOM_X"), value(scene, "ROOM_Y")) == (room.ROOM_X, room.ROOM_Y)
    def flat(entry):
        return [x for part in entry for x in (part if isinstance(part, (tuple, list)) else [part])]

    assert [flat(o) for o in value(scene, "OBSTACLES")] == [list(o) for o in room.OBSTACLES]
    assert value(scene, "CONE_XY") == (room.CONE["x"], room.CONE["y"])
    script = urdf.UPSTREAM / "ros2_ws" / "src" / "lime_isaac_bringup" / "scripts" / "mission.py"
    for name, ours in (("SHOULDER_X", arm.SHOULDER_X), ("SHOULDER_Z", arm.SHOULDER_Z), ("L1", arm.L1), ("L2", arm.L2), ("L3", arm.L3)):
        assert value(script, name) == pytest.approx(ours, abs=1e-9)
    assert tuple(value(script, "CARRY")) == tuple(arm.CARRY)
    patrol = urdf.UPSTREAM / "ros2_ws" / "src" / "lime_isaac_bringup" / "scripts" / "patrol.py"
    assert (value(patrol, "DRAIN"), value(patrol, "LOW")) == (mission.DRAIN, mission.LOW)


@needs_upstream
def test_room_map_against_the_upstream_map():
    ours = room.occupancy()
    theirs, free = room.read_pgm()
    assert not (ours & ~theirs).any()  # each box cell is occupied in the upstream map
    assert mapping.compare_maps(ours, theirs, free) == (1.0, 1.0)
    assert (ours == theirs).mean() > 0.94


@needs_upstream
def test_static_checks_of_upstream(tmp_path, monkeypatch):
    monkeypatch.setattr(upstream_check, "RESULTS", tmp_path)
    monkeypatch.setattr(upstream_check, "CHECKS", [])
    assert upstream_check.main([]) == 0
    differ = [c["claim"] for c in upstream_check.CHECKS if c["ok"] is False]
    assert len(differ) == 4 and all(c["group"] in ("audit", "commands") for c in upstream_check.CHECKS if c["ok"] is False)


# ------------------------------------------------------------------ the simulated robot
def test_model_has_the_mass_and_the_joints_of_the_urdf():
    facts, sim = urdf.load_facts(), LimeSim()
    assert sim.model.body_mass.sum() == pytest.approx(sum(l.get("mass", 0.0) for l in facts["links"].values()))
    assert sim.model.nu == 10 and sim.model.njnt == 11  # 10 moving joints and the free joint of the base
    for name in ("joint2", "gripper_left_joint"):
        limit = facts["joints"][name]["limit"]
        assert tuple(sim.model.joint(name).range) == pytest.approx((limit["lower"], limit["upper"]))


def test_frames_of_the_model_are_the_frames_of_the_urdf():
    sim = LimeSim()
    rng = np.random.default_rng(1)
    import mujoco

    for _ in range(10):
        q = [rng.uniform(lo, hi) for lo, hi in arm.LIMITS]
        sim.data.qpos[sim.arm_q] = q
        mujoco.mj_forward(sim.model, sim.data)
        foot, rot = sim.data.site_xpos[sim.foot_site], sim.data.site_xmat[sim.foot_site].reshape(3, 3)
        for link in ("end_effector_link", "base_scan", "camera_color_optical_frame"):
            assert rot.T @ (sim.data.site(link).xpos - foot) == pytest.approx(arm.forward(q, link)[0], abs=1e-6)


def test_tuned_robot_stands_holds_and_drives():
    sim = LimeSim()
    start = sim.arm()
    sim.step(120)
    assert sim.tilt() < 0.5 and np.max(np.abs(sim.arm() - start)) < 0.05  # upstream check: 03_tune_robot.py:221
    sim.set_wheel_speeds(5.0, 5.0)
    sim.step(180)
    x, y, yaw = sim.pose()
    assert abs(x - 0.9) < 0.18 and abs(y) < 0.01 and abs(yaw) < 0.01  # 03_tune_robot.py:222
    assert sim.body_velocity()[0] == pytest.approx(0.30, abs=0.005)
    sim.gripper(GRIPPER_OPEN)
    sim.step(120)
    assert abs(sim.fingers()[0] - 0.019) < 0.003  # 03_tune_robot.py:223


def test_as_imported_robot_drops_its_arm():
    sim = LimeSim(tuning=AS_IMPORTED)
    start = sim.arm()
    sim.step(120)
    assert np.max(np.abs(sim.arm() - start)) > 0.5  # 03_before_after.py:161
    sim.gripper(GRIPPER_OPEN)
    sim.step(60)
    assert abs(sim.fingers()[0]) < 0.005  # 03_before_after.py:162


def test_turn_rate_and_the_caster_rule():
    rates = {}
    for name, tune in (("tuned", TUNED), ("no priority", dataclasses.replace(TUNED, caster_wins=False)),
                       ("friction 1", dataclasses.replace(TUNED, caster_friction=1.0, caster_wins=False))):
        sim = LimeSim(tuning=tune)
        sim.step(60)
        sim.cmd_vel(0.0, 0.5)
        sim.step(180)
        rates[name] = sim.body_velocity()[1]
    assert rates["tuned"] == pytest.approx(0.5, abs=0.01)
    assert rates["no priority"] == pytest.approx(rates["friction 1"], abs=1e-6)  # MuJoCo takes the larger friction
    assert rates["friction 1"] < 0.47


def test_smooth_arm_motion_keeps_the_base_level():
    tilt = {}
    for mode in ("jump", "smooth"):
        sim = LimeSim()
        sim.step(60)
        sim.max_tilt = 0.0
        sim.set_arm(arm.REACH) if mode == "jump" else sim.move_arm(arm.REACH, 1.5)
        sim.step(180)
        tilt[mode] = sim.max_tilt
        assert np.max(np.abs(sim.arm() - np.array(arm.REACH))) < 0.05  # 04_hello_robot.py:145
    assert tilt["smooth"] < 2.0 < tilt["jump"]  # 04_hello_robot.py:147


def test_odometry_follows_the_program_of_tutorial_04():
    sim = LimeSim()
    sim.step(60)
    sim.cmd_vel(0.2, 0.0)
    sim.step(180)
    sim.cmd_vel(0.0, math.pi / 4)
    sim.step(120)
    sim.cmd_vel(0.0, 0.0)
    sim.step(30)
    x, y, yaw = sim.pose()
    assert abs(math.hypot(x, y) - 0.6) < 0.06 and abs(math.degrees(yaw) - 90.0) < 8.0  # 04_hello_robot.py:143-144
    ox, oy, oyaw = sim.odom()
    assert math.hypot(ox - x, oy - y) < 0.01 and abs(oyaw - yaw) < 0.03  # the turn starts with no stop: the wheels slip a little


def test_lidar_sees_the_walls_of_the_room():
    sim = LimeSim(world=room.world_xml(objects=False))
    sim.step(30)
    scan = sim.scan()
    x, y, _ = sim.lidar_pose()
    assert len(scan) == 360
    assert scan[90] == pytest.approx(room.ROOM_Y[1] - y, abs=0.01) and scan[270] == pytest.approx(y - room.ROOM_Y[0], abs=0.01)
    assert scan[180] == pytest.approx(x - room.ROOM_X[0], abs=0.01)
    assert scan[0] == sensors.NO_RETURN  # the east wall is 3.97 m away, the lidar reaches 3.5 m
    gyro, accel = sim.imu()
    assert accel[2] == pytest.approx(9.81, abs=0.05) and np.abs(gyro).max() < 0.01


@needs_camera
def test_camera_finds_the_objects_on_the_floor():
    sim = LimeSim(world=room.world_xml())
    sim.step(60)
    for name, spec in (("mug", room.MUG), ("bottle", room.BOTTLE)):
        found = perception.locate(sim, name)
        center, radius = perception.round_object(found["points"], found["camera"])
        assert math.hypot(center[0] - spec["x"], center[1] - spec["y"]) < 0.01
        assert radius == pytest.approx(spec["radius"], abs=0.006)
    assert perception.locate(sim, "banana")["pixels"] > 500
    sim.close()


def test_gripper_lifts_the_banana():
    sim = LimeSim(world=room.banana_xml("banana", 0.16, 0.0, 70.0))
    lime = Skills(sim)
    lime.gripper(GRIPPER_OPEN)
    above, grasp, lifted = (arm.top_down_ik(0.16, 0.0, z, math.radians(70.0)) for z in mission.GRASP_HEIGHTS)
    assert lime.move_arm(above) and lime.move_arm(grasp)
    lime.gripper(GRIPPER_CLOSED, 1.5)
    assert lime.move_arm(lifted) and lime.move_arm(arm.CARRY)
    assert sim.body_position("banana")[2] > 0.25
    lime.drive_to(0.3, 0.0)
    assert sim.body_position("banana")[2] > 0.25 and sim.max_tilt < 5.0


def test_navigator_reaches_the_goal_and_leaves_the_cone_alone():
    sim = LimeSim(world=room.world_xml(objects=False, cone=True))
    lime = Skills(sim)
    assert lime.navigate((3.2, -1.8), 0.0, timeout=60.0)
    x, y, yaw = sim.pose()
    assert math.hypot(x - 3.2, y + 1.8) < 0.25 and abs(yaw) < 0.2  # the goal checker of upstream: nav2_params.yaml:76
    assert np.linalg.norm(sim.body_position("cone")[:2] - [room.CONE["x"], room.CONE["y"]]) < 0.01


@needs_camera
def test_pick_and_place_mission():
    result = mission.pick_and_place(log=lambda text: None)
    assert result["ok"], result.get("failed")
    assert result["place"]["distance_to_bowl_center"] < 0.07  # upstream check: 13_all_together.py:121
    assert result["park"]["distance_to_goal"] < 0.3  # upstream check: 13_all_together.py:123


def test_patrol_visits_all_lookouts_and_charges_once():
    result = mission.patrol(log=lambda text: None)
    assert result["ok"] and len(result["visited"]) == 4
    assert result["charges"] == 1 and mission.LOW - 10.0 < result["battery_min"] < mission.LOW
    assert result["home_distance"] < 0.25
