"""Scenes of the perception lesson: the gate course of `scene/course.py` with extras, and a checkerboard.

The course comes from `integrations.drone_mujoco.scene.course` (owner: the drone RL lesson). This file only
adds to its MjSpec: corner markers, clutter, textures. It never edits course.py.
"""

from __future__ import annotations

import os

import mujoco
import numpy as np

from integrations.drone_mujoco.scene import course

GATE = course.GATE_SPEC
# Outer corners of the gate face that looks toward +x of the gate frame (the side the drone comes from).
# Order as the drone sees them (image right = gate +y): top-left, top-right, bottom-right, bottom-left.
_D = GATE["half_thickness"]  # face at x = +0.05
_W = GATE["post_y"] + GATE["half_thickness"]  # 0.65
_H = GATE["bar_z"] + GATE["half_thickness"]  # 0.70
GATE_CORNERS_LOCAL = np.array([[_D, -_W, _H], [_D, _W, _H], [_D, _W, -_H], [_D, -_W, -_H]])
CORNER_NAMES = ("top_left", "top_right", "bottom_right", "bottom_left")
MARKER_GROUP = 4  # geom group of the corner markers; a normal render hides it


def gate_pose(model: mujoco.MjModel, data: mujoco.MjData, gate: str) -> np.ndarray:
    """T_WG of a gate (4 x 4) from its mocap body (after mj_forward)."""
    bid = model.body(gate).id
    T = np.eye(4)
    T[:3, :3] = data.xmat[bid].reshape(3, 3)
    T[:3, 3] = data.xpos[bid]
    return T


def gate_corners_world(model: mujoco.MjModel, data: mujoco.MjData, gate: str) -> np.ndarray:
    """World coordinates (4, 3) of the outer face corners of one gate."""
    T = gate_pose(model, data, gate)
    return GATE_CORNERS_LOCAL @ T[:3, :3].T + T[:3, 3]


def add_corner_markers(spec: mujoco.MjSpec, radius: float = 0.02) -> None:
    """Small spheres at the 4 outer face corners of each gate, in geom group MARKER_GROUP, no collision."""
    for gname in course.GATE_NAMES:
        body = spec.body(gname)
        for k, p in enumerate(GATE_CORNERS_LOCAL):
            g = body.add_geom()
            g.name = f"{gname}_marker_{k}"
            g.type = mujoco.mjtGeom.mjGEOM_SPHERE
            g.size = [radius, 0.0, 0.0]
            g.pos = list(p)
            g.group = MARKER_GROUP
            g.contype = 0
            g.conaffinity = 0
            g.rgba = [1.0, 1.0, 0.0, 1.0]


def course_spec(**kwargs) -> mujoco.MjSpec:
    """The course MjSpec of the drone RL lesson (same keyword arguments as course.build_course_spec)."""
    return course.build_course_spec(**kwargs)


def offscreen(spec: mujoco.MjSpec, width: int, height: int) -> None:
    """Make the offscreen buffer large enough for width x height renders."""
    spec.visual.global_.offwidth = max(int(spec.visual.global_.offwidth), width)
    spec.visual.global_.offheight = max(int(spec.visual.global_.offheight), height)


def set_drone_pose(model: mujoco.MjModel, data: mujoco.MjData, qpos7: np.ndarray) -> None:
    """Put the free joint of the X2 at qpos7 (x, y, z, qw, qx, qy, qz) and run mj_forward."""
    jid = model.body("x2").jntadr[0]
    adr = model.jnt_qposadr[jid]
    data.qpos[adr : adr + 7] = qpos7
    mujoco.mj_forward(model, data)


# ----------------------------------------------------------------------------------------------- checkerboard

BOARD_COLS, BOARD_ROWS = 9, 6  # inner corners (OpenCV pattern size)
BOARD_SQUARE = 0.03  # m


def board_points(cols: int = BOARD_COLS, rows: int = BOARD_ROWS, square: float = BOARD_SQUARE) -> np.ndarray:
    """Inner corners (rows * cols, 3) in the board frame, row-major, z = 0 on the top face of the squares."""
    xs = (np.arange(cols) - (cols - 1) / 2.0) * square
    ys = (np.arange(rows) - (rows - 1) / 2.0) * square
    X, Y = np.meshgrid(xs, ys)
    return np.stack([X.ravel(), Y.ravel(), np.zeros(X.size)], -1)


def checkerboard_xml(cols: int = BOARD_COLS, rows: int = BOARD_ROWS, square: float = BOARD_SQUARE,
                     width: int = 640, height: int = 480) -> str:
    """A board of (cols + 1) x (rows + 1) squares made of boxes, centred at the world origin, normal +z.

    The black squares are boxes whose top faces lie in z = 0; the white plate lies 1 mm lower, so the
    two never share a plane (no z-fighting). A world camera "calib" is moved by setting cam_pos/cam_quat.
    """
    nx, ny = cols + 1, rows + 1
    geoms = []
    for i in range(nx):
        for j in range(ny):
            if (i + j) % 2:
                continue
            cx = (i - (nx - 1) / 2.0) * square
            cy = (j - (ny - 1) / 2.0) * square
            geoms.append(
                f'<geom type="box" pos="{cx:.6f} {cy:.6f} -0.0005" size="{square / 2:.6f} {square / 2:.6f} 0.0005" '
                f'material="black"/>'
            )
    plate_x, plate_y = (nx + 2) * square / 2.0, (ny + 2) * square / 2.0
    return f"""<mujoco model="checkerboard">
  <visual><global offwidth="{width}" offheight="{height}"/>
    <headlight ambient="0.5 0.5 0.5" diffuse="0.5 0.5 0.5" specular="0 0 0"/>
    <quality offsamples="4"/></visual>
  <asset>
    <material name="black" rgba="0.02 0.02 0.02 1" specular="0" shininess="0"/>
    <material name="white" rgba="0.95 0.95 0.95 1" specular="0" shininess="0"/>
    <texture type="skybox" builtin="gradient" rgb1="0.6 0.6 0.6" rgb2="0.3 0.3 0.3" width="64" height="64"/>
  </asset>
  <worldbody>
    <camera name="calib" pos="0 0 0.6" quat="1 0 0 0" fovy="90"/>
    <geom type="box" pos="0 0 -0.0020" size="{plate_x:.6f} {plate_y:.6f} 0.001" material="white"/>
    {''.join(geoms)}
  </worldbody>
</mujoco>"""


def egl_ok() -> bool:
    """True when MuJoCo can render offscreen here (MUJOCO_GL=egl and a GPU, or osmesa)."""
    return os.environ.get("MUJOCO_GL", "") in ("egl", "osmesa", "glfw")


# ----------------------------------------------------------------------------------------- textures and variants


def noise_image(rng: np.random.Generator, size: int, shapes: int = 400) -> np.ndarray:
    """A colour image without repeats: noise at 5 scales plus random rectangles and discs (corners and blobs)."""
    import cv2

    img = np.zeros((size, size, 3), np.float32)
    for k in range(2, 7):
        n = 2**k
        layer = rng.random((n, n, 3)).astype(np.float32)
        img += cv2.resize(layer, (size, size), interpolation=cv2.INTER_CUBIC) * 0.5 ** ((6 - k) / 2)  # fine scales weigh more
    img = (img - img.min()) / (np.ptp(img) + 1e-9)
    img = (img * 255).astype(np.uint8)
    for _ in range(shapes):
        c = tuple(int(v) for v in rng.integers(0, 256, 3))
        x, y = (int(v) for v in rng.integers(0, size, 2))
        r = int(rng.integers(2, size // 120 + 4))
        if rng.random() < 0.5:
            cv2.rectangle(img, (x - r, y - r), (x + r, y + int(r * rng.uniform(0.3, 1.5))), c, -1)
        else:
            cv2.circle(img, (x, y), r, c, -1)
    return img


def _texture(spec: mujoco.MjSpec, name: str, img: np.ndarray):
    t = spec.add_texture()
    t.name = name
    t.type = mujoco.mjtTexture.mjTEXTURE_2D
    t.height, t.width = img.shape[:2]
    t.nchannel = 3
    t.data = np.ascontiguousarray(img).tobytes()
    return t


def _material(spec: mujoco.MjSpec, name: str, texture: str, repeat=(1.0, 1.0), uniform=False):
    m = spec.add_material()
    m.name = name
    tex = [""] * 10
    tex[int(mujoco.mjtTextureRole.mjTEXROLE_RGB)] = texture
    m.textures = tex
    m.texrepeat = list(repeat)
    m.texuniform = uniform
    m.specular = 0.1
    return m


def add_textured_world(spec: mujoco.MjSpec, seed: int = 0, floor_px: int = 2048, floor_m: float = 16.0) -> None:
    """Floor without repeats (one tile of floor_m metres) and textured walls around the course.

    Feature matching needs texture; the plain course floor repeats a 0.2 m checker (see features.py).
    """
    rng = np.random.default_rng(seed)
    _texture(spec, "floor_noise", noise_image(rng, floor_px, shapes=20000))
    floor_mat = spec.material("groundplane")
    tex = [""] * 10
    tex[int(mujoco.mjtTextureRole.mjTEXROLE_RGB)] = "floor_noise"
    floor_mat.textures = tex
    floor_mat.texrepeat = [1.0 / floor_m, 1.0 / floor_m]
    floor_mat.texuniform = True
    floor_mat.reflectance = 0.0
    walls = [((-14.0, 0.0, 2.5), (0.2, 8.0, 2.5)), ((-6.0, 7.0, 2.5), (9.0, 0.2, 2.5)),
             ((-6.0, -7.0, 2.5), (9.0, 0.2, 2.5)), ((4.0, 0.0, 2.5), (0.2, 8.0, 2.5))]
    for i, (pos, size) in enumerate(walls):
        _texture(spec, f"wall_noise{i}", noise_image(rng, 1024, shapes=5000))
        _material(spec, f"wall_mat{i}", f"wall_noise{i}")
        g = spec.worldbody.add_geom()
        g.name = f"wall{i}"
        g.type = mujoco.mjtGeom.mjGEOM_BOX
        g.pos = list(pos)
        g.size = list(size)
        g.material = f"wall_mat{i}"
        g.contype = 0
        g.conaffinity = 0


def make_textureless(spec: mujoco.MjSpec) -> None:
    """Grey floor without texture and a flat grey sky: almost nothing for a feature detector."""
    floor_mat = spec.material("groundplane")
    floor_mat.textures = [""] * 10
    floor_mat.rgba = [0.45, 0.45, 0.45, 1.0]
    floor_mat.reflectance = 0.0
    for t in spec.textures:
        if t.type == mujoco.mjtTexture.mjTEXTURE_SKYBOX:
            t.builtin = mujoco.mjtBuiltin.mjBUILTIN_FLAT
            t.rgb1 = [0.7, 0.7, 0.7]
            t.rgb2 = [0.7, 0.7, 0.7]
