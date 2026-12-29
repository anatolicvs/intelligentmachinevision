"""Two missions with the whole robot: put the banana into the bowl, and patrol the room.

`pick_and_place` follows the mission of upstream tutorial 13, step by step
(`ros2_ws/src/lime_isaac_bringup/scripts/mission.py:361-436`). `patrol` runs the behavior tree
of upstream tutorial 15 (`scripts/patrol.py:105-135`). The differences from upstream: the
pixels of an object come from the simulator and not from a detector, the arm moves on a joint
interpolation and not on a MoveIt plan, and the navigator knows the true pose.
"""

import math

import numpy as np

from . import arm, bt, perception, room
from .diffdrive import wrap
from .navigation import Navigator
from .sim import GRIPPER_CLOSED, GRIPPER_OPEN, LimeSim
from .skills import NAV_TICK, Skills

PARK = (2.8, -1.8)  # mission.py:40
VIEW_DISTANCE, VIEW_ANGLE = 0.45, math.radians(55.0)  # mission.py:373-375: look again from here
GRASP_DISTANCE = 0.16  # m in front of the robot (mission.py:384)
GRASP_HEIGHTS = (0.10, 0.03, 0.15)  # m: above the object, at the object, lifted (mission.py:391)
BOWL_APPROACH, BOWL_DISTANCE, RELEASE_HEIGHT = 0.42, 0.20, 0.13  # m (mission.py:402, 409, 414)


def pick_and_place(sim=None, log=print):
    """Finds the banana and the bowl, puts the banana into the bowl and parks. Returns a dict of results."""
    sim = sim or LimeSim(world=room.world_xml())
    lime = Skills(sim, log)
    result = {"steps": [], "ok": False}

    def done(step, **values):
        result["steps"].append({"step": step, "t": round(sim.time, 2), **values})
        log(f"[{sim.time:6.1f} s] {step}: " + ", ".join(f"{k} {v}" for k, v in values.items()))

    def fail(reason):
        result["failed"] = reason
        log(f"FAILED: {reason}")
        return result

    lime.wait(1.0)
    # 1. Find the banana and the bowl from the start.
    found, found_bowl = lime.locate("banana"), lime.locate("bowl")
    if found is None or found_bowl is None:
        return fail("the camera must see the banana and the bowl")
    banana, _ = perception.long_object(found["points"])
    bowl, _ = perception.round_object(found_bowl["points"], found_bowl["camera"])
    result["first_look"] = {"banana": banana.tolist(), "bowl": bowl.tolist(), "banana_pixels": found["pixels"]}
    done("first look", banana=np.round(banana, 3).tolist(), bowl=np.round(bowl, 3).tolist())

    # 2. From the start the banana is seen along its length. Look again from the side, 45 cm away.
    x, y, _ = sim.pose()
    look = math.atan2(banana[1] - y, banana[0] - x) + VIEW_ANGLE
    toward = np.array([math.cos(look), math.sin(look)])
    lime.drive_to(*(banana - VIEW_DISTANCE * toward))
    lime.turn_to(look)
    found = lime.locate("banana")
    if found is None:
        return fail("lost the banana")
    banana, banana_yaw = perception.long_object(found["points"])
    true = sim.body_position("banana")[:2]
    result["second_look"] = {"banana": banana.tolist(), "yaw_deg": math.degrees(banana_yaw) % 180.0,
                             "error_m": float(np.linalg.norm(banana - true)), "pixels": found["pixels"]}
    done("second look", banana=np.round(banana, 3).tolist(), yaw_deg=round(math.degrees(banana_yaw) % 180.0, 1),
         error_mm=round(1000 * float(np.linalg.norm(banana - true)), 1))

    # 3. Stop with the banana 16 cm in front of the robot: in the reach of the arm for a grasp from above.
    lime.drive_to(*(banana - GRASP_DISTANCE * toward))
    lime.turn_to(look)

    # 4. Pick it up.
    lime.gripper(GRIPPER_OPEN)
    bx, by = lime.to_base(*banana)
    yaw = wrap(banana_yaw - sim.pose()[2])
    above, grasp, lifted = (arm.top_down_ik(bx, by, z, yaw) for z in GRASP_HEIGHTS)
    if above is None or grasp is None or lifted is None:
        return fail(f"the banana at ({bx:.3f}, {by:.3f}) in the robot frame is out of reach")
    if not (lime.move_arm(above) and lime.move_arm(grasp)):
        return fail("the arm did not reach the grasp pose")
    lime.gripper(GRIPPER_CLOSED, 1.5)
    if not (lime.move_arm(lifted) and lime.move_arm(arm.CARRY)):
        return fail("the arm did not lift")
    height = float(sim.body_position("banana")[2])
    result["grasp"] = {"banana_in_robot_frame": [bx, by], "fingers": list(sim.fingers()), "banana_height": height}
    done("lifted", banana_height=round(height, 3), fingers=np.round(sim.fingers(), 4).tolist())
    if height < 0.10:
        return fail("the banana is not in the gripper")

    # 5. Go to the open side of the bowl, look again, and drive up until the bowl is 20 cm ahead.
    lime.drive_to(bowl[0], bowl[1] - BOWL_APPROACH)
    lime.turn_to(math.pi / 2.0)
    found = lime.locate("bowl")
    if found is None:
        return fail("lost the bowl")
    bowl, radius = perception.round_object(found["points"], found["camera"])
    true_bowl = sim.body_position("bowl")[:2]
    result["bowl_look"] = {"bowl": bowl.tolist(), "radius": radius, "error_m": float(np.linalg.norm(bowl - true_bowl))}
    done("bowl seen", bowl=np.round(bowl, 3).tolist(), radius=round(radius, 3),
         error_mm=round(1000 * float(np.linalg.norm(bowl - true_bowl)), 1))
    lime.drive_to(bowl[0], bowl[1] - BOWL_DISTANCE)
    lime.turn_to(math.pi / 2.0)

    # 6. Put the banana in: above the bowl center, or as near to it as the arm reaches.
    bx, by = lime.to_base(*bowl)
    release = next((q for x in np.arange(bx, 0.10, -0.005)
                    if (q := arm.top_down_ik(float(x), by, RELEASE_HEIGHT, math.pi / 2.0))), None)
    if release is None or not lime.move_arm(release):
        return fail("the arm did not reach the bowl")
    lime.gripper(GRIPPER_OPEN)
    lime.wait(1.0)
    lime.move_arm(sim.tuning.arm_start)
    banana_now = sim.body_position("banana")
    in_bowl = float(np.linalg.norm(banana_now[:2] - true_bowl))
    result["place"] = {"banana": banana_now.tolist(), "distance_to_bowl_center": in_bowl, "bowl_radius": room.BOWL["radius"]}
    done("released", distance_to_bowl_center=round(in_bowl, 3))

    # 7. Back away from the bowl, drive into the open room, then let the navigator park the robot.
    x, y, yaw = sim.pose()
    lime.drive_to(x - 0.12 * math.cos(yaw), y - 0.12 * math.sin(yaw), backwards=True)
    lime.drive_to(bowl[0] + 0.6, bowl[1] - 0.45)
    parked = lime.navigate(PARK)
    x, y, _ = sim.pose()
    result["park"] = {"reached": parked, "pose": [x, y], "distance_to_goal": math.hypot(x - PARK[0], y - PARK[1])}
    done("parked", reached=parked, distance=round(result["park"]["distance_to_goal"], 3))
    result["time_s"], result["max_tilt_deg"] = sim.time, sim.max_tilt
    result["ok"] = bool(in_bowl < room.BOWL["radius"] and parked)
    return result


# ------------------------------------------------------------------------------------ the patrol
LOOKOUTS = ((3.2, -1.8, 0.0), (3.3, 1.9, math.pi / 2), (0.5, 1.9, math.pi), (-1.3, -1.8, -math.pi / 2))  # patrol.py:26
CHARGER, HOME = (-1.5, 0.0, math.pi), (0.0, 0.0, 0.0)  # patrol.py:27-28
DRAIN, LOW = 5.0, 30.0  # percent for each meter, percent (patrol.py:29-30)
CHARGE_STEP = 2.0  # percent for each tick of 0.1 s (patrol.py:64)


def navigate_action(name, navigator, pose=None, key=None):
    """A tree action that drives to a pose. The pose is fixed, or it comes from the blackboard."""

    def start(board):
        goal = pose if pose is not None else board[key]
        navigator.set_goal(goal[:2], goal[2])
        try:
            while True:
                status = navigator.tick()
                if status != "running":
                    return status == "reached"
                yield
        finally:
            navigator.stop()  # also when the tree takes the tick away

    return bt.Action(name, start)


def turn_around_action(name, sim, rate=0.5):
    """Turns one full circle on the spot."""

    def start(board):
        turned, last = 0.0, sim.pose()[2]
        try:
            while turned < 2.0 * math.pi:
                sim.cmd_vel(0.0, rate)
                yield
                yaw = sim.pose()[2]
                turned, last = turned + abs(wrap(yaw - last)), yaw
            return True
        finally:
            sim.cmd_vel(0.0, 0.0)

    return bt.Action(name, start)


def build_patrol_tree(sim, navigator, log=print):
    """The tree of upstream patrol.py:105-135, node for node."""

    def battery(board):
        x, y, _ = sim.pose()
        if board.get("last") is not None:
            board["battery"] = max(0.0, board["battery"] - DRAIN * math.hypot(x - board["last"][0], y - board["last"][1]))
        board["last"] = (x, y)
        return True

    def charge(board):
        log(f"[{sim.time:6.1f} s] at the charger, battery {board['battery']:.0f} %")
        board["charges"] += 1
        while True:
            board["battery"] = min(100.0, board["battery"] + CHARGE_STEP)
            if board["battery"] >= 100.0:
                return True
            yield

    def check_off(board):
        board["visited"] = board["visited"] + [board["lookout"]]
        board["visit_log"].append((sim.time, board["lookout"], board["battery"]))
        log(f"[{sim.time:6.1f} s] lookout {board['lookout'][:2]} checked, battery {board['battery']:.0f} %")
        return True

    recharge = bt.Sequence("Recharge", memory=True, children=[
        bt.Condition("Battery low?", lambda board: board["battery"] < LOW),
        navigate_action("Go to the charger", navigator, pose=CHARGER),
        bt.Action("Charge", charge),
    ])
    visit = bt.Selector("Visit it", memory=False, children=[
        bt.Condition("Been there?", lambda board: board["lookout"] in board["visited"]),
        bt.Sequence("Go there", memory=True, children=[
            navigate_action("Go to the lookout", navigator, key="lookout"),
            turn_around_action("Look around", sim),
            bt.Condition("Check it off", check_off),
        ]),
    ])
    patrol_all = bt.Sequence("Patrol", memory=True, children=[
        bt.ForEach("Each lookout", visit, source="lookouts", target="lookout"),
        navigate_action("Go home", navigator, pose=HOME),
    ])
    what_now = bt.Selector("What now?", memory=False, children=[
        bt.SuccessIsRunning("Then go on", recharge),
        patrol_all,
    ])
    return bt.Sequence("Lime patrol", memory=False, children=[bt.Condition("Battery", battery), what_now])


def patrol(sim=None, log=print, timeout=900.0, low=LOW):
    """Visits the four lookouts and comes home. Goes to the charger when the battery is low."""
    sim = sim or LimeSim(world=room.world_xml(objects=False))
    navigator = Navigator(sim)
    board = {"battery": 100.0, "lookouts": list(LOOKOUTS), "visited": [], "visit_log": [], "charges": 0, "active": ""}
    tree = build_patrol_tree(sim, navigator, log)
    if low != LOW:
        tree.children[1].children[0].child.children[0].check = lambda b: b["battery"] < low
    ticks, status = [], bt.Status.RUNNING
    sim.step(30)
    while status is bt.Status.RUNNING and sim.time < timeout:
        board["active"] = ""
        status = tree.tick(board)
        ticks.append((sim.time, board["battery"], board["active"], *sim.pose()[:2]))
        sim.step(NAV_TICK)
    sim.cmd_vel(0.0, 0.0)
    x, y, _ = sim.pose()
    return {"status": status.value, "time_s": sim.time, "visited": [list(v) for v in board["visited"]],
            "visit_log": [[t, list(p), b] for t, p, b in board["visit_log"]], "charges": board["charges"],
            "battery_min": min(t[1] for t in ticks), "battery_end": board["battery"],
            "home_distance": math.hypot(x - HOME[0], y - HOME[1]), "replans": navigator.replans,
            "max_tilt_deg": sim.max_tilt, "ticks": ticks,
            "ok": bool(status is bt.Status.SUCCESS and len(board["visited"]) == len(LOOKOUTS))}
