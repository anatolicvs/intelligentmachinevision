"""Lesson 03 helpers (ours): code that is not a task. The numbers of the pages, the Isaac Lab oracle, the figures.

NumPy at import time. pxr, Matplotlib and Pillow load inside the functions.
"""

from __future__ import annotations

import json
import pathlib

import numpy as np

from physical_ai import course
from physical_ai.common import plots

# The robot yaw tuple of LAB train-a-robot-arm/02-so101-robot (a comment there names the order XYZW).
YAW_TUPLE = (0.0, 0.0, 0.7071068, 0.7071068)

# The place orientation of ROS lab/04-pick-and-place-simulation: named fields, printed in the order w, x, y, z.
PLACE_PRINTED = (0.034, 0.996, 0.066, 0.042)          # the four numbers in the order of the command line
PLACE_FIELDS = dict(zip("wxyz", PLACE_PRINTED))       # the same numbers by field name

# Camera rotations of the Isaac Sim course, in degrees about X, Y, Z (a value of a USD rotate op).
CAMERAS = {"building/03: Y -90": (0.0, -90.0, 0.0), "ingesting/03: (90, -90, 0)": (90.0, -90.0, 0.0)}
ORDERS = ("XYZ", "XZY", "YXZ", "YZX", "ZXY", "ZYX")

# The rotation offsets of the external camera in S2R 09 (roll, pitch and yaw each in this range, radians).
S2R_ROT_RANGE = 0.05

# The named poses of the bootcamp: LEFT and RIGHT are HOME with X -15 and +15 in the parent frame (scene units).
NAMED_OFFSET = 15.0


def newton_asset(name: str) -> pathlib.Path:
    """A USD file of the installed Newton package (Apache-2.0), for example tests/assets/cube_cylinder.usda."""
    import newton
    return pathlib.Path(newton.__file__).parent / name


KIT_CAMERA_FILE = "tests/assets/cube_cylinder.usda"     # a camera that Kit wrote, in Newton's test assets
KIT_CAMERA_PRIM = "/World/Camera"


def kit_camera() -> dict:
    """The rotate op of the Kit camera in Newton's test asset, and its world matrix from OpenUSD (row vectors)."""
    from pxr import Usd, UsdGeom
    stage = Usd.Stage.Open(str(newton_asset(KIT_CAMERA_FILE)), Usd.Stage.LoadNone)
    cam = stage.GetPrimAtPath(KIT_CAMERA_PRIM)
    ops = UsdGeom.Xformable(cam).GetOrderedXformOps()
    rotate = next(op for op in ops if op.GetOpName().startswith("xformOp:rotate"))
    world = np.array(UsdGeom.Xformable(cam).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
    return {"op": rotate.GetOpName(), "value": [float(v) for v in rotate.Get()],
            "op_order": [op.GetOpName() for op in ops], "world_row_major": world}


def usd_rotation(order: str, angles_deg) -> np.ndarray:
    """Oracle: the 3 x 3 rotation (column vectors) of a USD rotate op of this order, computed by OpenUSD."""
    from pxr import Gf, Usd, UsdGeom
    stage = Usd.Stage.CreateInMemory()
    xf = UsdGeom.Xform.Define(stage, "/X")
    op = getattr(xf, f"AddRotate{order}Op")(UsdGeom.XformOp.PrecisionDouble)
    op.Set(Gf.Vec3d(*[float(a) for a in angles_deg]))
    m = np.array(xf.ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
    return m[:3, :3].T                                   # OpenUSD multiplies row vectors: transpose


def random_quats(rng, n: int) -> np.ndarray:
    q = rng.normal(size=(n, 4))
    return q / np.linalg.norm(q, axis=1, keepdims=True)


# ---------------------------------------------------------------- the Isaac Lab oracle (Isaac Lab 3.0, no Kit)
ISAACLAB_CODE = r"""
import json, torch
import isaaclab.utils.math as m
data = json.loads(%r)
qa = torch.tensor(data["a_xyzw"], dtype=torch.float64)
qb = torch.tensor(data["b_xyzw"], dtype=torch.float64)
v = torch.tensor(data["v"], dtype=torch.float64)
e = torch.tensor(data["euler_rad"], dtype=torch.float64)
t01 = torch.tensor(data["t01"], dtype=torch.float64)
t12 = torch.tensor(data["t12"], dtype=torch.float64)
q_euler = m.quat_from_euler_xyz(e[:, 0], e[:, 1], e[:, 2])
t02, q02 = m.combine_frame_transforms(t01, qa, t12, qb)
print(json.dumps({"quat_mul": m.quat_mul(qa, qb).tolist(), "quat_apply": m.quat_apply(qa, v).tolist(),
                  "quat_from_euler_xyz": q_euler.tolist(), "matrix_from_quat": m.matrix_from_quat(q_euler).tolist(),
                  "t02": t02.tolist(), "q02": q02.tolist(),
                  "version": __import__("importlib.metadata").metadata.version("isaaclab")}))
"""


def isaaclab_oracle(a_xyzw, b_xyzw, v, euler_rad, t01, t12, timeout: float = 600) -> dict:
    """Run quat_mul, quat_apply, quat_from_euler_xyz and combine_frame_transforms of Isaac Lab on the inputs."""
    payload = json.dumps({"a_xyzw": np.asarray(a_xyzw).tolist(), "b_xyzw": np.asarray(b_xyzw).tolist(),
                          "v": np.asarray(v).tolist(), "euler_rad": np.asarray(euler_rad).tolist(),
                          "t01": np.asarray(t01).tolist(), "t12": np.asarray(t12).tolist()})
    return course.run_json("isaaclab", ISAACLAB_CODE % payload, timeout=timeout)


def same_rotation(p, q, atol: float = 1e-12) -> bool:
    """q and -q are the same rotation."""
    p, q = np.asarray(p), np.asarray(q)
    return bool(np.allclose(p, q, atol=atol) or np.allclose(p, -q, atol=atol))


# ---------------------------------------------------------------- figures
def _frame(ax, R, origin=(0, 0, 0), scale=1.0, alpha=1.0, labels=True, lw=2.0):
    colors = (plots.COLORS["uncertainty"], plots.COLORS["data"], plots.COLORS["state"])
    o = np.asarray(origin, dtype=float)
    for i, (c, name) in enumerate(zip(colors, "xyz")):
        d = np.asarray(R)[:, i] * scale
        ax.quiver(*o, *d, color=c, alpha=alpha, linewidth=lw, arrow_length_ratio=0.15)
        if labels:
            ax.text(*(o + d * 1.12), name, color=c, fontsize=9)


def _box3d(ax, lim=1.2):
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_zlim(-lim, lim)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=22, azim=-58)


def plot_quaternion_order(frames: list[tuple[str, np.ndarray]], path: pathlib.Path) -> None:
    """One 3D panel for each reading of four numbers: the turned x, y, z axes (faint: the parent axes)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(3.3 * len(frames), 3.6))
    for k, (title, R) in enumerate(frames):
        ax = fig.add_subplot(1, len(frames), k + 1, projection="3d")
        _frame(ax, np.eye(3), alpha=0.18, labels=False, lw=1.0)
        _frame(ax, R)
        _box3d(ax)
        ax.set_title(title, fontsize=8)
    plots.save(fig, path)


def _frustum(ax, R, color, origin=(0, 0, 0), depth=1.0, half=0.35):
    """A camera frustum of a USD camera (looks along local -Z, up +Y) and a tick on its top edge."""
    o = np.asarray(origin, dtype=float)
    corners = [np.array([sx * half, sy * half * 0.75, -depth]) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    world = [o + R @ c for c in corners]
    for c in world:
        ax.plot(*zip(o, c), color=color, lw=1.2)
    loop = world + [world[0]]
    ax.plot(*zip(*loop), color=color, lw=1.5)
    top = (world[2] + world[3]) / 2
    ax.plot(*zip(top, top + R @ np.array([0, 0.25, 0])), color=color, lw=2.5)
    ax.text(*(top + R @ np.array([0, 0.35, 0])), "up", color=color, fontsize=8)


def plot_camera_orders(cases: list[tuple[str, np.ndarray, bool]], path: pathlib.Path) -> None:
    """One 3D panel for each camera rotation and order. The black arrow is the forward axis +X of the robot."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(3.2 * len(cases), 3.6))
    for k, (title, R, good) in enumerate(cases):
        ax = fig.add_subplot(1, len(cases), k + 1, projection="3d")
        ax.quiver(0, 0, 0, 1.1, 0, 0, color="black", linewidth=2, arrow_length_ratio=0.12)
        ax.text(1.2, 0, 0, "robot +X", fontsize=7)
        ax.quiver(0, 0, 0, 0, 0, 0.9, color="#777777", linewidth=1, arrow_length_ratio=0.12)
        ax.text(0, 0, 1.0, "world up", fontsize=7, color="#777777")
        _frustum(ax, np.asarray(R), plots.COLORS["state"] if good else plots.COLORS["uncertainty"])
        _box3d(ax, lim=1.1)
        ax.set_title(title, fontsize=8)
    plots.save(fig, path)


TOOL_SHAPE = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.6], [0.2, 0.0, 0.6]])     # TCP at the origin, wrist above


def turn_x(deg: float) -> np.ndarray:
    """The 4 x 4 pose of a turn about X by `deg` degrees."""
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    D = np.eye(4)
    D[1:3, 1:3] = [[c, -s], [s, c]]
    return D


def gif_local_world(m, path: pathlib.Path, start, n_frames: int = 30, step_deg: float = 6.0,
                    fps: float = 10.0) -> dict:
    """Two panels: a tool pose turned again and again about X, once in its own frame and once in the world frame.
    The tool frame sits at the tool center point (TCP)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    D = turn_x(step_deg)
    local, world = np.array(start, dtype=float), np.array(start, dtype=float)
    path_local, path_world, frames = [local[:3, 3].copy()], [world[:3, 3].copy()], []
    for _ in range(n_frames):
        local = m.compose_local(local, D)
        world = m.compose_world(world, D)
        path_local.append(local[:3, 3].copy())
        path_world.append(world[:3, 3].copy())
        fig = plt.figure(figsize=(7.6, 3.8))
        for k, (title, T, trail) in enumerate((("turn about X of the tool frame", local, path_local),
                                               ("turn about X of the world frame", world, path_world))):
            ax = fig.add_subplot(1, 2, k + 1, projection="3d")
            pts = (T[:3, :3] @ TOOL_SHAPE.T).T + T[:3, 3]
            ax.plot(*pts.T, color="black", lw=3)
            _frame(ax, np.eye(3), alpha=0.25, labels=False, lw=1.0, scale=0.4)
            _frame(ax, T[:3, :3], origin=T[:3, 3], scale=0.35, labels=False)
            trail_a = np.array(trail)
            ax.plot(*trail_a.T, color=plots.COLORS["uncertainty"], lw=1.5)
            ax.scatter(*trail_a[-1], color=plots.COLORS["uncertainty"], s=14)
            ax.set_xlim(-1.0, 1.0)
            ax.set_ylim(-1.0, 1.0)
            ax.set_zlim(-1.0, 1.0)
            ax.set_box_aspect((1, 1, 1))
            ax.view_init(elev=20, azim=-35)
            ax.set_title(title + "\n(red: path of the TCP)", fontsize=8)
        frames.append(plots.frame_of(fig))
    plots.gif(frames, path, fps=fps)
    still = path.with_suffix(".png")
    from PIL import Image
    Image.fromarray(frames[n_frames // 4]).save(still)
    steps_local = np.linalg.norm(np.diff(np.array(path_local), axis=0), axis=1)
    steps_world = np.linalg.norm(np.diff(np.array(path_world), axis=0), axis=1)
    return {"frames": n_frames, "step_deg": step_deg,
            "tcp_step_local_m": float(steps_local.max()), "tcp_step_world_m": float(steps_world.mean())}
