"""What the robot can do, as calls that return when the motion is over.

    lime = Skills(LimeSim(world=room.world_xml()))
    lime.drive_to(0.5, 0.0)
    lime.move_arm(arm.CARRY)

The two drive laws are the laws of upstream `scripts/mission.py`, lines 188 to 218. They run 20
times each second, as upstream does.
"""

import math

import numpy as np

from . import perception
from .diffdrive import wrap
from .model import ARM_JOINTS
from .navigation import Navigator
from .urdf import load_facts

TICK = 3  # control cycles of the simulation for one command: 20 Hz
ARM_SPEED = 0.3 * load_facts()["joints"]["joint1"]["limit"]["velocity"]  # rad/s: 30 % of the limit (mission.py:233)
NAV_TICK = 6  # 10 Hz for the navigator


class Skills:
    def __init__(self, sim, log=None):
        self.sim, self.log = sim, log or (lambda text: None)
        self.navigator = None

    def wait(self, seconds):
        self.sim.step(max(1, round(seconds * 60)))

    def stop(self):
        self.sim.cmd_vel(0.0, 0.0)
        self.wait(0.3)

    def turn_to(self, yaw, timeout=30.0):
        """Turns on the spot until the robot looks along `yaw`. The turn rate falls with the error."""
        w, end = 0.0, self.sim.time + timeout
        while self.sim.time < end:
            error = wrap(yaw - self.sim.pose()[2])
            if abs(error) < 0.01:
                break
            target = math.copysign(min(0.5, max(0.08, 1.5 * abs(error))), error)
            w += max(-0.03, min(0.03, target - w))  # the command changes by 0.6 rad/s^2 at most
            self.sim.cmd_vel(0.0, w)
            self.sim.step(TICK)
        self.stop()
        return abs(wrap(yaw - self.sim.pose()[2])) < 0.03

    def drive_to(self, x, y, backwards=False, timeout=60.0):
        """Turns toward the point (x, y), then drives to it on a straight line. Stops within 1 cm."""
        sign = -1.0 if backwards else 1.0
        px, py, _ = self.sim.pose()
        self.turn_to(math.atan2(y - py, x - px) + (math.pi if backwards else 0.0))
        v, end = 0.0, self.sim.time + timeout
        while self.sim.time < end:
            px, py, yaw = self.sim.pose()
            dx, dy = x - px, y - py
            ahead = sign * (dx * math.cos(yaw) + dy * math.sin(yaw))
            side = -dx * math.sin(yaw) + dy * math.cos(yaw)
            if ahead < 0.008:
                break
            target = min(0.12, max(0.02, 0.8 * ahead))
            v += max(-0.01, min(0.01, target - v))  # 0.2 m/s^2 at most
            w = max(-0.3, min(0.3, 2.0 * side * sign)) if ahead > 0.05 else 0.0
            self.sim.cmd_vel(sign * v, w)
            self.sim.step(TICK)
        self.stop()
        px, py, _ = self.sim.pose()
        return math.hypot(x - px, y - py) < 0.03

    def to_base(self, x, y):
        """A world point in the frame of the robot: (ahead, to the left)."""
        px, py, yaw = self.sim.pose()
        dx, dy = x - px, y - py
        return dx * math.cos(yaw) + dy * math.sin(yaw), -dx * math.sin(yaw) + dy * math.cos(yaw)

    def move_arm(self, target, settle=0.4):
        """Moves the arm to the joint angles `target`. The fastest joint peaks at 30 % of its speed limit."""
        change = float(np.max(np.abs(np.asarray(target) - self.sim.arm())))
        seconds = max(1.0, (math.pi / 2.0) * change / ARM_SPEED)  # the cosine profile peaks at pi/2 times the mean speed
        self.sim.move_arm(target, seconds)
        self.wait(seconds + settle)
        return float(np.max(np.abs(np.asarray(target) - self.sim.arm()))) < 0.05

    def gripper(self, position, seconds=1.0):
        self.sim.gripper(position)
        self.wait(seconds)

    def locate(self, name):
        return perception.locate(self.sim, name)

    def follow_route(self, route, on_tick=None, v_max=0.2, w_max=0.2, radius=0.15, timeout=600.0):
        """Drives through the points of `route`: turn toward the next point, then drive.

        The law of upstream `isaac/14_slam.py:88-95`. `on_tick(sim)` runs 20 times each second.
        """
        end = self.sim.time + timeout
        for goal in route:
            while self.sim.time < end:
                x, y, yaw = self.sim.pose()
                dx, dy = goal[0] - x, goal[1] - y
                if math.hypot(dx, dy) < radius:
                    break
                error = wrap(math.atan2(dy, dx) - yaw)
                w = max(-w_max, min(w_max, 1.5 * error))
                v = 0.0 if abs(error) > 0.35 else min(v_max, 0.6 * math.hypot(dx, dy) + 0.05)
                self.sim.cmd_vel(v, w)
                self.sim.step(TICK)
                if on_tick is not None:
                    on_tick(self.sim)
        self.stop()

    def navigate(self, xy, yaw=None, timeout=120.0, occupied=None):
        """Drives to a goal on the map with the planner and the MPPI controller. True when it got there."""
        if self.navigator is None:
            self.navigator = Navigator(self.sim, occupied)
        self.navigator.set_goal(xy, yaw)
        status, end = "running", self.sim.time + timeout
        while status == "running" and self.sim.time < end:
            status = self.navigator.tick()
            self.sim.step(NAV_TICK)
        self.stop()
        return status == "reached"


class Recorder:
    """Keeps the pose of the robot (and pictures, when asked) while the simulation runs."""

    def __init__(self, sim, every=6, view=None, frame_every=30, size=(480, 360)):
        self.rows, self.frames, self.every, self.view, self.frame_every, self.size = [], [], every, view, frame_every, size
        self.count = 0
        sim.hooks.append(self)

    def __call__(self, sim):
        self.count += 1
        if self.count % self.every == 0:
            self.rows.append((sim.time, *sim.pose(), *sim.odom(), sim.tilt()))
        if self.view is not None and self.count % self.frame_every == 0:
            eye, target = self.view(sim) if callable(self.view) else self.view
            self.frames.append(sim.render(eye, target, *self.size))

    def array(self):
        return np.array(self.rows)

    def save_gif(self, path, fps=10, colors=64):
        from PIL import Image

        images = [Image.fromarray(f).quantize(colors=colors, method=Image.Quantize.MEDIANCUT) for f in self.frames]
        images[0].save(path, save_all=True, append_images=images[1:], duration=int(1000 / fps), loop=0, optimize=True)
