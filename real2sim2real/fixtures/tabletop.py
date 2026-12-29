"""A synthetic tabletop capture with exact ground truth: the oracle for every stage of the pipeline.

A MuJoCo room holds a table with textured objects. A hand-held phone path (orbit with jitter)
renders colour, metric depth and instance masks. The poses go out the way ARKit gives them with
gravity alignment: a +Y-up world with its origin at the first camera and an unknown turn about
the vertical. So the metric stage has a real job: find +Z up, the floor and the table.

Ground truth: object names, shapes, poses, masses, friction, simulation roles and task roles.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..core import frames as F

# Objects on the table. Sizes in metres (MuJoCo half sizes / radius + half height), masses in kg.
OBJECTS = [
    # name, type, size, xy on the table, rgba, mass, friction, task role
    ("tea_tin", "cylinder", (0.035, 0.06), (0.10, -0.05), (0.75, 0.15, 0.10, 1), 0.25, 0.8, "target"),
    ("mug", "cylinder", (0.04, 0.05), (-0.15, 0.10), (0.15, 0.35, 0.75, 1), 0.30, 0.9, "distractor"),
    ("box", "box", (0.05, 0.035, 0.03), (-0.05, -0.20), (0.20, 0.60, 0.25, 1), 0.20, 0.7, "distractor"),
    ("block", "box", (0.025, 0.025, 0.025), (0.22, 0.15), (0.90, 0.75, 0.10, 1), 0.08, 0.8, "distractor"),
]
TABLE = {"half": (0.45, 0.35, 0.02), "height": 0.74, "pos": (0.0, 0.0)}


def _texture_block() -> str:
    return """
    <texture name="floor" type="2d" builtin="checker" rgb1=".55 .5 .45" rgb2=".3 .28 .25" width="512" height="512" mark="random" random="0.05" markrgb=".8 .8 .8"/>
    <material name="floor" texture="floor" texrepeat="8 8"/>
    <texture name="wall" type="2d" builtin="flat" rgb1=".75 .78 .8" width="512" height="512" mark="random" random="0.08" markrgb=".3 .3 .35"/>
    <material name="wall" texture="wall" texrepeat="4 4"/>
    <texture name="wood" type="2d" builtin="gradient" rgb1=".55 .38 .22" rgb2=".42 .28 .15" width="256" height="256" mark="random" random="0.15" markrgb=".25 .15 .08"/>
    <material name="wood" texture="wood" texrepeat="3 3"/>
    <material name="picture" texture="speckle" texrepeat="2 2"/>
    <texture name="speckle" type="2d" builtin="checker" rgb1="1 1 1" rgb2=".7 .7 .7" width="128" height="128" mark="random" random="0.2" markrgb="0 0 0"/>
    """


def _wall_pictures(per_wall: int = 14) -> str:
    """Flat gray pictures on the walls, different on each wall.

    Without them the four walls look the same, and a camera pose method can confuse the sides of the room.
    They are gray because the objects are found by color words: a yellow picture becomes part of the "yellow block".
    """
    rng = np.random.default_rng(7)
    out = []
    for wall, axis, side in (("n", 1, 1), ("s", 1, -1), ("e", 0, 1), ("w", 0, -1)):
        for i in range(per_wall):
            along, z = rng.uniform(-2.2, 2.2), rng.uniform(0.3, 2.3)
            half_w, half_h = rng.uniform(0.08, 0.35), rng.uniform(0.08, 0.28)
            depth = 2.475 - 0.001 * i  # the wall surface is at 2.48 m; one depth per picture, so none flicker
            pos = (along, side * depth, z) if axis == 1 else (side * depth, along, z)
            size = (half_w, 0.002, half_h) if axis == 1 else (0.002, half_w, half_h)
            rgba = (*[rng.uniform(0.1, 0.95)] * 3, 1)
            out.append(f'<geom name="picture_{wall}{i}" type="box" contype="0" conaffinity="0" '
                       f'pos="{" ".join(f"{v:.4f}" for v in pos)}" size="{" ".join(f"{v:.4f}" for v in size)}" '
                       f'rgba="{" ".join(f"{v:.3f}" for v in rgba)}" material="picture"/>')
    return "\n    ".join(out)


def scene_xml() -> str:
    """MJCF of the room, the table and the objects. Floor at z = 0, +Z up."""
    hx, hy, hz = TABLE["half"]
    top = TABLE["height"]
    legs = "".join(
        f'<geom name="leg{i}" type="box" size="0.025 0.025 {(top - 2 * hz) / 2:.4f}" '
        f'pos="{sx * (hx - 0.05):.3f} {sy * (hy - 0.05):.3f} {(top - 2 * hz) / 2:.4f}" material="wood"/>'
        for i, (sx, sy) in enumerate([(1, 1), (1, -1), (-1, 1), (-1, -1)]))
    mats, bodies = [], []
    for name, typ, size, (x, y), rgba, mass, mu, _ in OBJECTS:
        z = top + (size[1] if typ == "cylinder" else size[-1] if typ == "box" else size[0])
        mats.append(f'<material name="m_{name}" texture="speckle" rgba="{" ".join(map(str, rgba))}" texrepeat="2 2"/>')
        bodies.append(
            f'<body name="{name}" pos="{x} {y} {z:.4f}"><freejoint name="{name}_joint"/>'
            f'<geom name="{name}" type="{typ}" size="{" ".join(map(str, size))}" mass="{mass}" '
            f'friction="{mu} 0.005 0.0001" condim="4" material="m_{name}"/></body>')
    return f"""<mujoco model="synthetic_tabletop">
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <visual><headlight ambient=".35 .35 .35" diffuse=".5 .5 .5"/><quality shadowsize="2048"/></visual>
  <asset>{_texture_block()}{''.join(mats)}</asset>
  <worldbody>
    <light pos="0.5 -0.5 2.6" dir="-0.2 0.2 -1" diffuse=".6 .6 .6" castshadow="true"/>
    <camera name="phone" pos="0 -1 1.4" fovy="54.4"/>
    <geom name="floor" type="plane" size="3 3 0.1" material="floor"/>
    <geom name="wall_n" type="box" size="3 0.02 1.3" pos="0 2.5 1.3" material="wall"/>
    <geom name="wall_s" type="box" size="3 0.02 1.3" pos="0 -2.5 1.3" material="wall"/>
    <geom name="wall_e" type="box" size="0.02 3 1.3" pos="2.5 0 1.3" material="wall"/>
    <geom name="wall_w" type="box" size="0.02 3 1.3" pos="-2.5 0 1.3" material="wall"/>
    {_wall_pictures()}
    <body name="table" pos="{TABLE['pos'][0]} {TABLE['pos'][1]} 0">
      <geom name="table_top" type="box" size="{hx} {hy} {hz}" pos="0 0 {top - hz:.4f}" material="wood"/>
      {legs}
    </body>
    {''.join(bodies)}
  </worldbody>
</mujoco>"""


def ground_truth(model, data) -> dict:
    """Objects with pose, shape and physics, plus the roles that the curation stage must find."""
    import mujoco
    objs = []
    for name, typ, size, _, rgba, mass, mu, task in OBJECTS:
        b = model.body(name)
        objs.append({"name": name, "shape": typ, "size": list(size), "mass_kg": mass, "friction": mu, "rgba": list(rgba),
                     "position": data.xpos[b.id].tolist(), "quaternion_wxyz": data.xquat[b.id].tolist(),
                     "sim_role": "Movable", "task_role": task})
    hx, hy, hz = TABLE["half"]
    objs.append({"name": "table", "shape": "table", "size": [hx, hy, hz], "top_height_m": TABLE["height"],
                 "position": [*TABLE["pos"], 0.0], "rgba": [0.5, 0.34, 0.19, 1.0], "sim_role": "Support", "task_role": None})
    objs.append({"name": "room", "shape": "plane+walls", "sim_role": "Fixed", "task_role": None})
    names = {model.geom(i).name: i for i in range(model.ngeom)}
    instance_of_geom = {}
    for k, o in enumerate(objs[:-1], start=1):  # 0 = background (room)
        for gname, gid in names.items():
            if gname == o["name"] or (o["name"] == "table" and (gname == "table_top" or gname.startswith("leg"))):
                instance_of_geom[gid] = k
        o["instance_id"] = k
    return {"objects": objs, "instance_of_geom": {str(k): v for k, v in instance_of_geom.items()},
            "mujoco_version": mujoco.__version__}


def handheld_path(n: int, center=(0.0, 0.0, 0.8), radius=1.25, height=1.45, sweep_deg=220.0,
                  seed: int = 0) -> np.ndarray:
    """T_world_from_camera (OpenCV) along an arc around the table, with hand shake. Shape (n, 4, 4)."""
    rng = np.random.default_rng(seed)
    a0 = np.radians(-90.0 - sweep_deg / 2)
    poses = []
    for i in range(n):
        a = a0 + np.radians(sweep_deg) * i / max(n - 1, 1)
        eye = np.array([center[0] + radius * np.cos(a), center[1] + radius * np.sin(a),
                        height + 0.12 * np.sin(3 * a)]) + rng.normal(scale=0.01, size=3)
        target = np.asarray(center) + rng.normal(scale=0.03, size=3)
        T = F.look_at_opencv(eye, target)
        roll = np.radians(rng.normal(scale=2.0))  # the hand turns the phone a little about its axis
        Rz = np.array([[np.cos(roll), -np.sin(roll), 0], [np.sin(roll), np.cos(roll), 0], [0, 0, 1]])
        T[:3, :3] = T[:3, :3] @ Rz
        poses.append(T)
    return np.stack(poses)


def arkit_world_from_zup(T_first: np.ndarray, yaw_deg: float) -> np.ndarray:
    """Rigid map from the MuJoCo world into an ARKit gravity world (+Y up, origin at the first camera)."""
    yaw = np.radians(yaw_deg)
    Rz = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
    M = F.homogeneous(Rz, -Rz @ T_first[:3, 3])  # origin at the first camera, unknown heading
    return F.homogeneous(F.world_rotation("z_up", "y_up")) @ M


@dataclass
class SyntheticCapture:
    images: np.ndarray                 # (n, h, w, 3) uint8
    depth: np.ndarray                  # (n, h, w) float32, metres along the optical axis
    instances: np.ndarray              # (n, h, w) uint8, 0 = room
    K: np.ndarray                      # (3, 3)
    T_world_from_cam_zup: np.ndarray   # (n, 4, 4) OpenCV axes, MuJoCo world
    T_arkit_from_zup: np.ndarray       # (4, 4)
    truth: dict = field(default_factory=dict)

    @property
    def camera_from_world_arkit(self) -> np.ndarray:
        """What an ARKit capture stores: camera_from_world, OpenCV camera axes, +Y-up world, metres."""
        T_aw = np.einsum("ij,njk->nik", self.T_arkit_from_zup, self.T_world_from_cam_zup)
        return F.invert_rigid(T_aw)


def render(n_frames: int = 48, width: int = 640, height: int = 480, fovy_deg: float = 54.4,
           yaw_deg: float = 37.0, seed: int = 0) -> SyntheticCapture:
    """Render the capture. fovy 54.4 deg matches fy = 1400 px at 1440 px height (a phone main camera)."""
    import mujoco
    model = mujoco.MjModel.from_xml_string(scene_xml())
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    fy = 0.5 * height / np.tan(np.radians(fovy_deg) / 2)
    K = F.intrinsics_matrix(fy, fy, (width - 1) / 2, (height - 1) / 2)
    poses = handheld_path(n_frames, seed=seed)
    truth = ground_truth(model, data)
    inst_lut = np.zeros(model.ngeom + 1, np.uint8)
    for gid, k in truth["instance_of_geom"].items():
        inst_lut[int(gid)] = k
    rgb, dep, ins = [], [], []
    with mujoco.Renderer(model, height, width) as r:
        model.vis.global_.fovy = fovy_deg
        for T in poses:
            rgb.append(_render_at(r, model, data, T, "rgb"))
            dep.append(_render_at(r, model, data, T, "depth"))
            seg = _render_at(r, model, data, T, "seg")
            ids = np.where(seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM), seg[..., 0], -1)
            ins.append(np.where(ids >= 0, inst_lut[np.clip(ids, 0, model.ngeom)], 0).astype(np.uint8))
    return SyntheticCapture(np.stack(rgb), np.stack(dep).astype(np.float32), np.stack(ins), K, poses,
                            arkit_world_from_zup(poses[0], yaw_deg), truth)


def _render_at(r, model, data, T_wc_cv: np.ndarray, kind: str) -> np.ndarray:
    """Render from an OpenCV pose with a model camera moved to that pose."""
    import mujoco
    cam_id = _ensure_camera(model)
    R_gl = T_wc_cv[:3, :3] @ F.camera_axes("opengl", "opencv")
    model.cam_pos[cam_id] = T_wc_cv[:3, 3]
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, R_gl.reshape(-1))
    model.cam_quat[cam_id] = q
    model.cam_fovy[cam_id] = model.vis.global_.fovy
    mujoco.mj_forward(model, data)
    r.disable_depth_rendering()
    r.disable_segmentation_rendering()
    if kind == "depth":
        r.enable_depth_rendering()
    elif kind == "seg":
        r.enable_segmentation_rendering()
    r.update_scene(data, camera=cam_id)
    out = r.render()
    r.disable_depth_rendering()
    r.disable_segmentation_rendering()
    return out.copy()


def _ensure_camera(model) -> int:
    if model.ncam == 0:
        raise RuntimeError("scene has no camera to move")
    return 0


def write_truth(cap: SyntheticCapture, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "scene.xml").write_text(scene_xml())
    np.savez_compressed(out / "truth_frames.npz", depth=cap.depth, instances=cap.instances, K=cap.K,
                        T_world_from_cam_zup=cap.T_world_from_cam_zup, T_arkit_from_zup=cap.T_arkit_from_zup)
    (out / "truth.json").write_text(json.dumps(cap.truth, indent=2) + "\n")
