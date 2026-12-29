"""The simulated robot: one object that takes the commands of the tutorials and gives their sensor data.

    sim = LimeSim(world=room.world_xml())
    sim.cmd_vel(0.2, 0.0)        # forward speed in m/s, turn rate in rad/s, like the ROS topic /cmd_vel
    sim.move_arm(REACH, 1.5)     # joint angles in rad, reached smoothly in 1.5 s
    sim.gripper(GRIPPER_OPEN)
    sim.step()                   # one control cycle of 1/60 s

One call of `step` runs 10 physics steps. Upstream steps Isaac Sim at the same 60 Hz.
"""

import math
import os

import mujoco
import numpy as np

from . import diffdrive, sensors
from .model import (ARM_JOINTS, CAMERA_HEIGHT, CAMERA_WIDTH, FRAME, GRIPPER_JOINT, GRIPPER_MIMIC_JOINT, LIDAR_SAMPLES,
                    STEP, TUNED, WHEEL_JOINTS, build_model, reset)

GRIPPER_OPEN, GRIPPER_CLOSED = 0.019, -0.010  # m, the joint limits (upstream isaac/common/lime.py:17-18)
DT = STEP * FRAME  # s, one control cycle


class LimeSim:
    def __init__(self, tuning=TUNED, world="", xy=(0.0, 0.0), yaw=0.0):
        self.tuning = tuning
        self.model, self.data = build_model(tuning, world)
        m = self.model
        self.wheel_act = [m.actuator(j).id for j in WHEEL_JOINTS]
        self.arm_act = [m.actuator(j).id for j in ARM_JOINTS]
        self.grip_act = [m.actuator(j).id for j in (GRIPPER_JOINT, GRIPPER_MIMIC_JOINT)]
        self.wheel_q = [m.joint(j).qposadr[0] for j in WHEEL_JOINTS]
        self.wheel_v = [m.joint(j).dofadr[0] for j in WHEEL_JOINTS]
        self.arm_q = [m.joint(j).qposadr[0] for j in ARM_JOINTS]
        self.grip_q = [m.joint(j).qposadr[0] for j in (GRIPPER_JOINT, GRIPPER_MIMIC_JOINT)]
        self.base_site, self.foot_site = m.site("base_link").id, m.site("base_footprint").id
        self.lidar_site, self.optical_site = m.site("base_scan").id, m.site("camera_color_optical_frame").id
        self._renderer, self._free_renderers = None, {}
        self.hooks = []  # functions f(sim) that run after each control cycle, for example a recorder
        self.reset(xy, yaw)

    def reset(self, xy=(0.0, 0.0), yaw=0.0):
        reset(self.model, self.data, self.tuning, xy, yaw)
        self.odometry = diffdrive.Odometry((xy[0], xy[1], yaw))
        self.odometry.update(*self.wheel_angles())
        self._arm_motion = None
        self.max_tilt = 0.0

    # ----------------------------------------------------------------------------------- commands
    def set_wheel_speeds(self, left, right):
        """Target speed of each wheel in rad/s."""
        self.data.ctrl[self.wheel_act] = diffdrive.limit_wheel_speeds(left, right)

    def cmd_vel(self, v, w):
        """Body velocity command: v in m/s, w in rad/s (left turn positive)."""
        self.set_wheel_speeds(*diffdrive.wheel_speeds(v, w))

    def set_arm(self, angles):
        """Jumps the position targets of the six arm joints. Prefer `move_arm`."""
        self._arm_motion = None
        self.data.ctrl[self.arm_act] = angles

    def move_arm(self, target, seconds=1.5):
        """Moves the arm targets to `target` in `seconds`, with a smooth start and stop.

        Same rule as upstream `04_hello_robot.py:87-102`: a = 0.5 - 0.5 cos(pi t / T).
        """
        self._arm_motion = (self.time, seconds, self.data.ctrl[self.arm_act].copy(), np.asarray(target, float))

    def arm_busy(self):
        return self._arm_motion is not None

    def gripper(self, position):
        """Target of both finger joints in m. Positive opens the gripper."""
        self.data.ctrl[self.grip_act] = position

    def step(self, cycles=1):
        """Runs `cycles` control cycles of 1/60 s."""
        for _ in range(cycles):
            if self._arm_motion is not None:
                t0, duration, start, target = self._arm_motion
                a = min(1.0, (self.time - t0 + DT) / duration)
                self.data.ctrl[self.arm_act] = start + (0.5 - 0.5 * math.cos(math.pi * a)) * (target - start)
                if a >= 1.0:
                    self._arm_motion = None
            for _ in range(FRAME):
                mujoco.mj_step(self.model, self.data)
            self.odometry.update(*self.wheel_angles())
            self.max_tilt = max(self.max_tilt, self.tilt())
            for hook in self.hooks:
                hook(self)

    # ------------------------------------------------------------------------------------- state
    @property
    def time(self):
        return float(self.data.time)

    def pose(self):
        """True pose (x, y, yaw) of the frame base_footprint."""
        x, y, _ = self.data.site_xpos[self.foot_site]
        r = self.data.site_xmat[self.foot_site].reshape(3, 3)
        return float(x), float(y), math.atan2(r[1, 0], r[0, 0])

    def odom(self):
        """Pose (x, y, yaw) from the wheel angles alone."""
        return self.odometry.pose

    def tilt(self):
        """Angle between the up axis of the base and the vertical, in degrees."""
        return math.degrees(math.acos(max(-1.0, min(1.0, self.data.site_xmat[self.base_site][8]))))

    def wheel_angles(self):
        return tuple(float(v) for v in self.data.qpos[self.wheel_q])

    def wheel_speeds(self):
        return tuple(float(v) for v in self.data.qvel[self.wheel_v])

    def body_velocity(self):
        """True (v, w): forward speed of the base in m/s and yaw rate in rad/s."""
        r = self.data.site_xmat[self.base_site].reshape(3, 3)
        vel = np.zeros(6)
        mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_SITE, self.base_site, vel, 0)
        return float(vel[3:] @ r[:, 0]), float(vel[2])

    def arm(self):
        return self.data.qpos[self.arm_q].copy()

    def fingers(self):
        return tuple(float(v) for v in self.data.qpos[self.grip_q])

    def body_position(self, name):
        return self.data.body(name).xpos.copy()

    def site_position(self, name):
        return self.data.site(name).xpos.copy()

    # ----------------------------------------------------------------------------------- sensors
    def imu(self):
        """(gyro in rad/s, accelerometer in m/s^2) in the frame imu_link."""
        return self.data.sensor("gyro").data.copy(), self.data.sensor("accelerometer").data.copy()

    def lidar_pose(self):
        x, y, _ = self.data.site_xpos[self.lidar_site]
        r = self.data.site_xmat[self.lidar_site].reshape(3, 3)
        return float(x), float(y), math.atan2(r[1, 0], r[0, 0])

    def scan(self, samples=LIDAR_SAMPLES):
        """One turn of the 2D lidar as upstream publishes it: -1 where a beam has no return.

        All beams leave at the same time. The robot itself is not in the scan.
        """
        origin = self.data.site_xpos[self.lidar_site].copy()
        r = self.data.site_xmat[self.lidar_site].reshape(3, 3)
        angles = sensors.beam_angles(samples)
        directions = np.outer(np.cos(angles), r[:, 0]) + np.outer(np.sin(angles), r[:, 1])
        distance = np.empty(samples)
        group = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)  # the world only; the robot is in group 1
        geom = np.zeros(1, dtype=np.int32)
        for k in range(samples):
            distance[k] = mujoco.mj_ray(self.model, self.data, origin, directions[k], group, 1, -1, geom)
        return sensors.to_scan(distance)

    def camera(self):
        """One frame of the camera: (rgb uint8, depth in m along the view axis, body id of each pixel)."""
        os.environ.setdefault("MUJOCO_GL", "egl")
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, height=CAMERA_HEIGHT, width=CAMERA_WIDTH)
            self._options = mujoco.MjvOption()
            self._options.sitegroup[:] = 0
        ren = self._renderer
        ren.update_scene(self.data, camera="d435", scene_option=self._options)
        rgb = ren.render().copy()
        ren.enable_depth_rendering()
        depth = ren.render().copy()
        ren.disable_depth_rendering()
        ren.enable_segmentation_rendering()
        seg = ren.render()[..., 0].copy()
        ren.disable_segmentation_rendering()
        body = np.where(seg >= 0, self.model.geom_bodyid[np.clip(seg, 0, None)], -1)
        return rgb, depth, body

    def camera_frame(self):
        """(rotation, position) of the optical frame in the world. The columns are x right, y down, z forward."""
        return (self.data.site_xmat[self.optical_site].reshape(3, 3).copy(),
                self.data.site_xpos[self.optical_site].copy())

    def render(self, eye, target, width=960, height=720):
        """A picture of the scene from a free camera at `eye` that looks at `target`."""
        os.environ.setdefault("MUJOCO_GL", "egl")
        if (width, height) not in self._free_renderers:
            self._free_renderers[(width, height)] = mujoco.Renderer(self.model, height=height, width=width)
        renderer = self._free_renderers[(width, height)]
        camera = mujoco.MjvCamera()
        eye, target = np.asarray(eye, float), np.asarray(target, float)
        offset = eye - target
        camera.lookat[:] = target
        camera.distance = float(np.linalg.norm(offset))
        camera.azimuth = math.degrees(math.atan2(-offset[1], -offset[0]))
        camera.elevation = -math.degrees(math.asin(offset[2] / camera.distance))
        options = mujoco.MjvOption()
        options.sitegroup[:] = 0
        renderer.update_scene(self.data, camera=camera, scene_option=options)
        return renderer.render().copy()

    def close(self):
        for renderer in [self._renderer, *self._free_renderers.values()]:
            if renderer is not None:
                renderer.close()
        self._renderer, self._free_renderers = None, {}
