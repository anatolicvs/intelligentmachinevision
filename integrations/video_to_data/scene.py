"""The two MuJoCo scenes of the lesson: one for the demonstrator, one for the robot.

Both scenes hold the same table and the same box. The demonstrator scene adds a "human" hand with three
fingertips and a camera. The robot scene adds a gripper with two flat pads. The two hands differ on
purpose: the lesson is about the gap between them.

All lengths are in meters, all angles in radians, all masses in kilograms.
"""

from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------------------------------------- the object

BOX_HALF = np.array([0.03, 0.03, 0.05])  # half sizes of the box
BOX_MASS = 0.15
BOX_START = np.array([0.0, 0.0, BOX_HALF[2]])  # the box stands on the table
BOX_RADIUS = float(np.linalg.norm(BOX_HALF))  # radius of the bounding ball: the torque scale r_c

# ---------------------------------------------------------------------------------------------- the camera

CAMERA_POS = np.array([0.62, 0.075, 0.26])
CAMERA_TARGET = np.array([0.0, 0.075, 0.10])
CAMERA_FOVY_DEG = 45.0
IMAGE_HEIGHT, IMAGE_WIDTH = 240, 320

# ---------------------------------------------------------------------------------------------- the markers
#
# A marker is a flat square that glows in one color. Its center is one keypoint. Upstream finds keypoints
# with neural networks (hand tracker, object pose tracker). Here a color test does that work.

MARKER_HALF = 0.005
MARKER_COLORS = {
    "thumb": (1.0, 0.0, 0.0),
    "index": (0.0, 1.0, 0.0),
    "middle": (0.0, 0.0, 1.0),
    "wrist": (1.0, 1.0, 0.0),
    "box_a": (0.0, 1.0, 1.0),
    "box_b": (1.0, 0.0, 1.0),
    "box_c": (1.0, 1.0, 1.0),
}
HAND_MARKERS = ("thumb", "index", "middle", "wrist")
BOX_MARKERS = ("box_a", "box_b", "box_c")
# Marker centers in the frame of the box. They lie on the face that looks at the camera (+x).
BOX_MARKER_LOCAL = {
    "box_a": np.array([BOX_HALF[0], -0.018, 0.035]),
    "box_b": np.array([BOX_HALF[0], 0.018, 0.035]),
    "box_c": np.array([BOX_HALF[0], 0.0, -0.030]),
}

# ---------------------------------------------------------------------------------------------- the human hand

TIP_RADIUS = 0.009
FINGER_X = {"thumb": 0.0, "index": 0.018, "middle": -0.018}  # x of each fingertip in the frame of the hand
FINGER_SIDE = {"thumb": -1.0, "index": 1.0, "middle": 1.0}  # the thumb is on the -y side of the box
HAND_OPEN = 0.055  # distance of a fingertip center from the pinch axis when the hand is open
HAND_PALM_Z = 0.075  # the palm is this far above the fingertips

# ---------------------------------------------------------------------------------------------- the robot gripper

PAD_HALF = np.array([0.012, 0.004, 0.020])  # a flat pad: wide and thin
GRIPPER_OPEN = 0.055
GRIPPER_PALM_Z = 0.095  # the gripper is longer than the hand
GRIPPER_JOINTS = ("gx", "gy", "gz", "gyaw", "pad_l", "pad_r")
GRIPPER_LOWER = np.array([-0.30, -0.30, 0.00, -1.2, 0.000, 0.000])
GRIPPER_UPPER = np.array([0.30, 0.40, 0.40, 1.2, 0.060, 0.060])
GRIPPER_MAX_SPEED = np.array([0.5, 0.5, 0.5, 2.0, 0.25, 0.25])  # m/s or rad/s


def _common(extra_assets: str = "") -> str:
    half = BOX_HALF
    markers = "".join(
        f'<geom name="mk_{name}" type="box" size="0.0004 {MARKER_HALF} {MARKER_HALF}" '
        f'pos="{p[0] + 0.0004:.4f} {p[1]:.4f} {p[2]:.4f}" material="mk_{name}" contype="0" conaffinity="0" '
        f'mass="0"/><site name="kp_{name}" pos="{p[0] + 0.0008:.4f} {p[1]:.4f} {p[2]:.4f}" size="0.001"/>'
        for name, p in BOX_MARKER_LOCAL.items()
    )
    materials = "".join(
        f'<material name="mk_{name}" rgba="{c[0]} {c[1]} {c[2]} 1" emission="1" specular="0" shininess="0"/>'
        for name, c in MARKER_COLORS.items()
    )
    return f"""
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="10"/>
  <visual><headlight ambient="0.5 0.5 0.5" diffuse="0.4 0.4 0.4" specular="0 0 0"/>
    <global offwidth="{IMAGE_WIDTH}" offheight="{IMAGE_HEIGHT}"/></visual>
  <asset>{materials}
    <material name="table" rgba="0.55 0.55 0.58 1" specular="0"/>
    <material name="box" rgba="0.80 0.72 0.60 1" specular="0"/>
    <material name="skin" rgba="0.45 0.40 0.38 1" specular="0"/>
    <material name="steel" rgba="0.30 0.33 0.38 1" specular="0"/>{extra_assets}
  </asset>
  <worldbody>
    <geom name="table" type="plane" size="1 1 0.05" material="table" friction="1.0 0.005 0.0001"/>
    <camera name="cam" pos="{CAMERA_POS[0]} {CAMERA_POS[1]} {CAMERA_POS[2]}" fovy="{CAMERA_FOVY_DEG}"
            mode="targetbody" target="cam_target"/>
    <body name="cam_target" pos="{CAMERA_TARGET[0]} {CAMERA_TARGET[1]} {CAMERA_TARGET[2]}"/>
    <body name="box" pos="{BOX_START[0]} {BOX_START[1]} {BOX_START[2]}">
      <freejoint name="box_free"/>
      <geom name="box" type="box" size="{half[0]} {half[1]} {half[2]}" mass="{BOX_MASS}" material="box"
            friction="1.5 0.02 0.0001" condim="4"/>
      {markers}
    </body>
"""


def demonstrator_xml() -> str:
    """The scene with the "human" hand: a palm on three slides and three fingertips that pinch along y."""
    fingers = ""
    actuators = ""
    for name, x in FINGER_X.items():
        side = FINGER_SIDE[name]
        fingers += f"""
      <body name="{name}" pos="{x} {side * HAND_OPEN} 0">
        <joint name="{name}" type="slide" axis="0 {-side} 0" range="0 0.05" damping="4"/>
        <geom name="{name}_shaft" type="capsule" fromto="0 0 0 0 0 {HAND_PALM_Z}" size="0.004" material="skin"
              contype="0" conaffinity="0" mass="0.01"/>
        <geom name="{name}_tip" type="sphere" size="{TIP_RADIUS}" material="skin" mass="0.02"
              friction="1.5 0.02 0.0001" condim="4"/>
        <geom name="mk_{name}" type="box" size="0.0004 {MARKER_HALF} {MARKER_HALF}" pos="{TIP_RADIUS + 0.0004} 0 0"
              material="mk_{name}" contype="0" conaffinity="0" mass="0"/>
        <site name="kp_{name}" pos="{TIP_RADIUS + 0.0008} 0 0" size="0.001"/>
        <site name="tip_{name}" pos="0 0 0" size="0.001"/>
      </body>"""
        actuators += f'<position name="a_{name}" joint="{name}" kp="500" ctrlrange="0 0.05"/>'
    return f"""<mujoco model="v2d_demonstrator">{_common()}
    <body name="hand" pos="0 0 {BOX_START[2] + 0.01}" gravcomp="1">
      <joint name="hx" type="slide" axis="1 0 0" range="-0.3 0.3" damping="40"/>
      <joint name="hy" type="slide" axis="0 1 0" range="-0.3 0.4" damping="40"/>
      <joint name="hz" type="slide" axis="0 0 1" range="-0.1 0.4" damping="40"/>
      <geom name="palm" type="box" size="0.03 0.065 0.006" pos="0 0 {HAND_PALM_Z}" material="skin" mass="0.25"
            contype="0" conaffinity="0"/>
      <geom name="mk_wrist" type="box" size="0.0004 {MARKER_HALF} {MARKER_HALF}" pos="0.0304 0 {HAND_PALM_Z}"
            material="mk_wrist" contype="0" conaffinity="0" mass="0"/>
      <site name="kp_wrist" pos="0.0308 0 {HAND_PALM_Z}" size="0.001"/>{fingers}
    </body>
  </worldbody>
  <actuator>
    <position name="a_hx" joint="hx" kp="3000"/><position name="a_hy" joint="hy" kp="3000"/>
    <position name="a_hz" joint="hz" kp="3000"/>{actuators}
  </actuator>
</mujoco>"""


def robot_xml() -> str:
    """The scene with the robot: a gripper on three slides and one yaw hinge, with two flat pads."""
    pads = ""
    for name, side in (("pad_l", -1.0), ("pad_r", 1.0)):
        pads += f"""
      <body name="{name}" pos="0 {side * GRIPPER_OPEN} 0">
        <joint name="{name}" type="slide" axis="0 {-side} 0" range="0 0.06" damping="6"/>
        <geom name="{name}_shaft" type="box" size="0.006 0.003 {GRIPPER_PALM_Z / 2}" pos="0 {side * 0.007} {GRIPPER_PALM_Z / 2}"
              material="steel" contype="0" conaffinity="0" mass="0.02"/>
        <geom name="{name}" type="box" size="{PAD_HALF[0]} {PAD_HALF[1]} {PAD_HALF[2]}" pos="0 {side * PAD_HALF[1]} 0"
              material="steel" mass="0.03" friction="1.5 0.02 0.0001" condim="4"/>
        <site name="tip_{name}" pos="0 0 0" size="0.001"/>
      </body>"""
    return f"""<mujoco model="v2d_robot">{_common()}
    <body name="gripper" pos="0 0 {BOX_START[2] + 0.01}" gravcomp="1">
      <joint name="gx" type="slide" axis="1 0 0" range="-0.30 0.30" damping="60"/>
      <joint name="gy" type="slide" axis="0 1 0" range="-0.30 0.40" damping="60"/>
      <joint name="gz" type="slide" axis="0 0 1" range="-0.05 0.40" damping="60"/>
      <joint name="gyaw" type="hinge" axis="0 0 1" range="-1.2 1.2" damping="2"/>
      <geom name="gpalm" type="box" size="0.02 0.07 0.008" pos="0 0 {GRIPPER_PALM_Z}" material="steel" mass="0.4"
            contype="0" conaffinity="0"/>
      <site name="wrist" pos="0 0 {GRIPPER_PALM_Z}" size="0.001"/>{pads}
    </body>
  </worldbody>
  <actuator>
    <position name="a_gx" joint="gx" kp="4000"/><position name="a_gy" joint="gy" kp="4000"/>
    <position name="a_gz" joint="gz" kp="4000"/><position name="a_gyaw" joint="gyaw" kp="60"/>
    <position name="a_pad_l" joint="pad_l" kp="600" ctrlrange="0 0.06"/>
    <position name="a_pad_r" joint="pad_r" kp="600" ctrlrange="0 0.06"/>
  </actuator>
</mujoco>"""


def load(xml: str):
    """Compile a scene. Returns (model, data)."""
    import mujoco

    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


def camera_intrinsics(height: int = IMAGE_HEIGHT, width: int = IMAGE_WIDTH, fovy_deg: float = CAMERA_FOVY_DEG):
    """The pinhole matrix K of the camera. MuJoCo gives the vertical field of view; pixels are square."""
    f = 0.5 * height / np.tan(0.5 * np.radians(fovy_deg))
    return np.array([[f, 0.0, 0.5 * width], [0.0, f, 0.5 * height], [0.0, 0.0, 1.0]])


def camera_pose(model, data, name: str = "cam"):
    """Camera position and rotation in the world, in the computer-vision frame: x right, y down, z forward."""
    import mujoco

    cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, name)
    rot = data.cam_xmat[cid].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])  # MuJoCo cameras look along -z, y up
    return data.cam_xpos[cid].copy(), rot
