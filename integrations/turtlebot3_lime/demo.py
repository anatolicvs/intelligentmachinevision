"""Demo of the TurtleBot3 Lime lesson: one mission in the terminal, about 10 seconds.

Run from the repository root:

    pixi run --frozen -e pora python -m integrations.turtlebot3_lime.demo            # pick and place
    pixi run --frozen -e pora python -m integrations.turtlebot3_lime.demo patrol     # the behavior tree
    pixi run --frozen -e pora python -m integrations.turtlebot3_lime.demo drive      # tutorial 04: drive, turn, reach

Each line of the output is one step of the mission with the simulated time.
"""

import argparse
import math

from . import arm, mission
from .sim import GRIPPER_CLOSED, GRIPPER_OPEN, LimeSim


def drive():
    """The program of upstream tutorial 04: forward 3 s, turn 2 s, reach, open and close the gripper."""
    sim = LimeSim()
    sim.step(60)
    for label, command, seconds in (("drive 0.2 m/s", (0.2, 0.0), 3.0), ("turn 45 deg/s", (0.0, math.pi / 4), 2.0)):
        sim.cmd_vel(*command)
        sim.step(round(seconds * 60))
        sim.cmd_vel(0.0, 0.0)
        sim.step(30)
        x, y, yaw = sim.pose()
        print(f"[{sim.time:5.1f} s] {label}: x {x:.3f} m, y {y:.3f} m, yaw {math.degrees(yaw):.1f} deg, tilt {sim.tilt():.2f} deg")
    for label, action in (("reach", lambda: sim.move_arm(arm.REACH, 1.5)), ("open", lambda: sim.gripper(GRIPPER_OPEN)),
                          ("close", lambda: sim.gripper(GRIPPER_CLOSED)), ("home", lambda: sim.move_arm(sim.tuning.arm_start, 1.5))):
        action()
        sim.step(120)
        print(f"[{sim.time:5.1f} s] {label}: gripper at {[round(float(v), 3) for v in sim.site_position('end_effector_link')]}, "
              f"finger {sim.fingers()[0]:+.3f} m, largest tilt so far {sim.max_tilt:.2f} deg")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("what", nargs="?", default="pick", choices=("pick", "patrol", "drive"))
    args = parser.parse_args(argv)
    if args.what == "drive":
        return drive()
    result = mission.pick_and_place() if args.what == "pick" else mission.patrol()
    print("mission ok" if result["ok"] else f"mission failed: {result.get('failed', result.get('status'))}")
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
