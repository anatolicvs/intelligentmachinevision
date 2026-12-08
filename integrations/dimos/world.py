"""The robot of this lesson: the SO-101 of MuJoCo Menagerie beside one box.

DimOS gives an agent tools. A tool needs a robot that does work. This module is that
robot: one arm, one box, and four scripted motions (home, pick, place, sweep). It knows
nothing of DimOS and nothing of agents.

Sources:
  third_party/mujoco_menagerie/robotstudio_so101/scene_box.xml (Apache-2.0): the arm, the
    box of 96 g and the keyframe `pickup`, which holds the joint angles of one grasp.
  The motions, the grasp circle and the sweep are ours.

The grasp is a script, not a planner. It works for a box that lies on the grasp circle:
the circle around the pan axis that goes through the box of the keyframe. To pick a box
at the azimuth `a`, the script turns the keyframe grasp about the pan axis by `a`.
"""

import math
import threading
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
SCENE = REPO / "third_party/mujoco_menagerie/robotstudio_so101/scene_box.xml"

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
PAN, LIFT, GRIPPER = 0, 1, 5
TOOL_SITE = "gripperframe"
HOME = (0.0, -1.0, 1.0, 0.5, 0.0, 0.0)  # rad; the arm in the air, clear of the box
GRIPPER_CLOSED = 0.3  # rad; the target of the jaw for a grasp. The box stops the jaw before it.
RAISE = 0.6  # rad; how far the shoulder lifts the grasp pose above the table
AZIMUTH_LIMIT_DEG = 100.0  # the pan joint reaches 110 degrees to each side (so101.xml)
RADIUS_TOLERANCE = 0.01  # m; how far the box may lie off the grasp circle
HELD_HEIGHT = 0.05  # m; the box counts as held when its center is above this height
HELD_DISTANCE = 0.05  # m; and when the tool point is this near to the box center
SWEEP_AMPLITUDE = 0.5  # rad; the sweep turns the pan joint by this angle to each side
SWEEP_PERIOD = 2.0  # s of simulated time for one sweep cycle
SECONDS = {"reach": 1.5, "lower": 1.5, "grip": 1.0, "raise": 1.5, "settle": 0.3}


def rotate_z(xy, angle):
    """Turns one planar point about the origin by `angle` radians, counter-clockwise."""
    c, s = math.cos(angle), math.sin(angle)
    return np.array([c * xy[0] - s * xy[1], s * xy[0] + c * xy[1]])


def quat_z(angle):
    """The unit quaternion (w, x, y, z) of a turn about the vertical axis."""
    return np.array([math.cos(angle / 2.0), 0.0, 0.0, math.sin(angle / 2.0)])


def quat_mul(a, b):
    """The product of two quaternions (w, x, y, z): first `b`, then `a`."""
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ])


class TableWorld:
    """One SO-101, one box, one clock. Each motion steps the physics and then returns."""

    def __init__(self, box_azimuth_deg=0.0, scene=SCENE):
        import mujoco

        self.mj = mujoco
        self.model = mujoco.MjModel.from_xml_path(str(scene))
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.act = [int(m.actuator(j).id) for j in JOINTS]
        self.qpos = [int(m.joint(j).qposadr[0]) for j in JOINTS]
        self.qvel = [int(m.joint(j).dofadr[0]) for j in JOINTS]
        self.box = int(m.joint(int(m.body("box").jntadr[0])).qposadr[0])
        self.site = int(m.site(TOOL_SITE).id)
        key = m.key("pickup")
        self.grasp = np.array(key.ctrl[self.act], dtype=float)  # the joint angles of the keyframe grasp
        self.gripper_open = float(m.actuator_ctrlrange[self.act[GRIPPER], 1])
        self.pan_anchor = self._pan_anchor()
        self.box_reference = np.array(key.qpos[self.box:self.box + 7], dtype=float)
        offset = self.box_reference[:2] - self.pan_anchor
        self.grasp_radius = float(np.hypot(*offset))
        self.reference_angle = float(np.arctan2(offset[1], offset[0]))
        self.sweeping = False  # True while the sweep adds its motion to the pan target
        self.sweep_start = 0.0
        self.trace = []  # one row for each recorded instant: time, box height, phase
        self.phase = "idle"
        self.lock = threading.RLock()
        self.on_step = None  # optional callback(world), called about 20 times in one simulated second
        self.reset(box_azimuth_deg)

    # ------------------------------------------------------------ geometry

    def _pan_anchor(self):
        """The world position (x, y) of the pan axis. The axis is vertical."""
        self.mj.mj_forward(self.model, self.data)
        return np.array(self.data.xanchor[int(self.model.joint(JOINTS[PAN]).id)][:2], dtype=float)

    def box_pose_at(self, azimuth_deg):
        """The pose (position, quaternion) of the box on the grasp circle at one azimuth."""
        turn = math.radians(azimuth_deg)
        xy = self.pan_anchor + rotate_z(self.box_reference[:2] - self.pan_anchor, turn)
        quat = quat_mul(quat_z(turn), self.box_reference[3:7])
        return np.concatenate([xy, [self.box_reference[2]], quat])

    def grasp_pose(self, azimuth_deg, gripper):
        """The joint targets that put the open or closed jaw around a box at one azimuth.

        The pan axis of the model points down, so a turn of the world by +a needs the
        joint angle -a (measured: `xaxis` of the pan joint is 0, 0, -1).
        """
        target = self.grasp.copy()
        target[PAN] = self.grasp[PAN] - math.radians(azimuth_deg)
        target[GRIPPER] = gripper
        return target

    # ------------------------------------------------------------ state

    def reset(self, box_azimuth_deg=0.0):
        """Puts the arm at home and the box on the grasp circle, then lets both settle."""
        with self.lock:
            self.mj.mj_resetData(self.model, self.data)
            self.data.qpos[self.box:self.box + 7] = self.box_pose_at(box_azimuth_deg)
            self.data.qpos[self.qpos] = HOME
            self.data.ctrl[self.act] = HOME
            self.target = np.array(HOME, dtype=float)
            self.sweeping = False
            self.trace = []
            self.phase = "idle"
            self.mj.mj_forward(self.model, self.data)
            self.advance(0.5)

    @property
    def time(self):
        return float(self.data.time)

    def box_position(self):
        return np.array(self.data.qpos[self.box:self.box + 3], dtype=float)

    def box_azimuth_deg(self):
        """The azimuth of the box about the pan axis, measured from the keyframe box."""
        offset = self.box_position()[:2] - self.pan_anchor
        angle = math.atan2(offset[1], offset[0]) - self.reference_angle
        return math.degrees((angle + math.pi) % (2.0 * math.pi) - math.pi)

    def box_radius(self):
        return float(np.hypot(*(self.box_position()[:2] - self.pan_anchor)))

    def tool_position(self):
        return np.array(self.data.site_xpos[self.site], dtype=float)

    def holding(self):
        """True when the box is in the air and the tool point is at the box."""
        box = self.box_position()
        return bool(box[2] > HELD_HEIGHT and np.linalg.norm(box - self.tool_position()) < HELD_DISTANCE)

    def joint_positions(self):
        return [float(v) for v in self.data.qpos[self.qpos]]

    def joint_velocities(self):
        return [float(v) for v in self.data.qvel[self.qvel]]

    def observe(self):
        """What a camera and the joint sensors would tell: plain numbers, rounded."""
        with self.lock:
            box = self.box_position()
            return {
                "time_s": round(self.time, 3),
                "box_azimuth_deg": round(self.box_azimuth_deg(), 1),
                "box_height_m": round(float(box[2]), 3),
                "box_on_grasp_circle": bool(abs(self.box_radius() - self.grasp_radius) < RADIUS_TOLERANCE),
                "holding": self.holding(),
                "sweeping": bool(self.sweeping),
                "pan_deg": round(math.degrees(self.joint_positions()[PAN]), 1),
            }

    # ------------------------------------------------------------ physics

    def _step(self):
        """One physics step. A running sweep adds its motion to the pan target."""
        ctrl = self.target.copy()
        if self.sweeping:
            phase = 2.0 * math.pi * (self.time - self.sweep_start) / SWEEP_PERIOD
            ctrl[PAN] += SWEEP_AMPLITUDE * math.sin(phase)
        self.data.ctrl[self.act] = ctrl
        self.mj.mj_step(self.model, self.data)

    def advance(self, seconds):
        """Steps the physics for `seconds` of simulated time with the present targets."""
        steps = max(1, round(seconds / self.model.opt.timestep))
        every = max(1, round(0.05 / self.model.opt.timestep))
        for i in range(steps):
            with self.lock:
                self._step()
                if i % every == 0:
                    self.trace.append((round(self.time, 3), float(self.box_position()[2]), self.phase))
            if self.on_step is not None and i % every == 0:
                self.on_step(self)

    def move(self, target, seconds, phase):
        """Moves the joint targets on a straight line to `target` in `seconds`, then settles."""
        start = self.target.copy()
        goal = np.asarray(target, dtype=float)
        steps = max(1, round(seconds / self.model.opt.timestep))
        chunk = max(1, round(0.05 / self.model.opt.timestep))
        self.phase = phase
        for first in range(0, steps, chunk):
            last = min(steps, first + chunk)
            with self.lock:
                self.target = start + (goal - start) * (last / steps)
            self.advance((last - first) * self.model.opt.timestep)
        self.advance(SECONDS["settle"])

    # ------------------------------------------------------------ the four motions

    def home(self):
        """Moves the arm to the home pose. The jaw keeps its state: a held box stays held."""
        target = np.array(HOME, dtype=float)
        target[GRIPPER] = self.target[GRIPPER]
        self.move(target, SECONDS["reach"], "home")
        self.phase = "idle"
        return {"ok": True, "holding": self.holding()}

    def pick(self):
        """Grasps the box and lifts it. Returns what the world measured after the motion."""
        azimuth = self.box_azimuth_deg()
        off_circle = abs(self.box_radius() - self.grasp_radius)
        if self.holding():
            return {"ok": False, "reason": "the jaw holds the box already"}
        if abs(azimuth) > AZIMUTH_LIMIT_DEG or off_circle > RADIUS_TOLERANCE:
            return {"ok": False, "reason": "the box is not on the grasp circle", "box_azimuth_deg": round(azimuth, 1),
                    "off_circle_m": round(off_circle, 3)}
        above = self.grasp_pose(azimuth, self.gripper_open)
        above[LIFT] -= RAISE
        self.move(above, SECONDS["reach"], "reach")
        self.move(self.grasp_pose(azimuth, self.gripper_open), SECONDS["lower"], "lower")
        closed = self.grasp_pose(azimuth, GRIPPER_CLOSED)
        self.move(closed, SECONDS["grip"], "grip")
        closed[LIFT] -= RAISE
        self.move(closed, SECONDS["raise"], "raise")
        self.advance(0.7)
        self.phase = "idle"
        return {"ok": self.holding(), "box_azimuth_deg": round(azimuth, 1),
                "box_height_m": round(float(self.box_position()[2]), 3)}

    def place(self, azimuth_deg):
        """Carries the held box to one azimuth, puts it down and opens the jaw."""
        if not self.holding():
            return {"ok": False, "reason": "the jaw holds no box"}
        if abs(azimuth_deg) > AZIMUTH_LIMIT_DEG:
            return {"ok": False, "reason": f"the azimuth must be between -{AZIMUTH_LIMIT_DEG:.0f} and {AZIMUTH_LIMIT_DEG:.0f} degrees"}
        carry = self.grasp_pose(azimuth_deg, GRIPPER_CLOSED)
        carry[LIFT] -= RAISE
        self.move(carry, SECONDS["reach"], "carry")
        self.move(self.grasp_pose(azimuth_deg, GRIPPER_CLOSED), SECONDS["lower"], "lower")
        self.move(self.grasp_pose(azimuth_deg, self.gripper_open), SECONDS["grip"], "release")
        away = self.grasp_pose(azimuth_deg, self.gripper_open)
        away[LIFT] -= RAISE
        self.move(away, SECONDS["raise"], "raise")
        self.phase = "idle"
        error = self.box_azimuth_deg() - azimuth_deg
        on_table = float(self.box_position()[2]) < HELD_HEIGHT
        return {"ok": bool(on_table and abs(error) < 5.0), "box_azimuth_deg": round(self.box_azimuth_deg(), 1),
                "azimuth_error_deg": round(error, 1), "box_height_m": round(float(self.box_position()[2]), 3)}

    def start_sweep(self):
        """Starts the sweep: from now on each physics step adds a slow turn to the pan target."""
        with self.lock:
            self.sweeping = True
            self.sweep_start = self.time

    def stop_sweep(self):
        with self.lock:
            self.sweeping = False

    def render(self, width=320, height=240, distance=0.8, azimuth=180.0, elevation=-35.0):
        """One image of the scene as an array (height, width, 3). Needs a GL back end.

        The camera looks at the table in front of the arm from the side of the box.
        """
        camera = self.mj.MjvCamera()
        camera.lookat[:] = (self.pan_anchor[0] + 0.08, 0.0, 0.05)
        camera.distance, camera.azimuth, camera.elevation = distance, azimuth, elevation
        with self.lock:
            renderer = self.mj.Renderer(self.model, height, width)
            try:
                renderer.update_scene(self.data, camera)
                return renderer.render().copy()
            finally:
                renderer.close()
