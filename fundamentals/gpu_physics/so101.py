"""The SO-101 arm model for the labs: one loader for MuJoCo, MuJoCo Warp and Newton.

The model file is the MuJoCo Menagerie scene `robotstudio_so101/scene_box.xml`:
the arm, a floor and one green box. The arm has six position actuators (servo model).
Source of all numbers: third_party/mujoco_menagerie/robotstudio_so101/so101.xml and scene_box.xml.

This module needs only `mujoco` and `numpy`. It also holds the pinhole camera helpers and a
depth camera that works by ray casting on the CPU (`mujoco.mj_multiRay`): no GPU, no OpenGL.
"""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SCENE = ROOT / "third_party" / "mujoco_menagerie" / "robotstudio_so101" / "scene_box.xml"
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
OVERVIEW_CAMERA = "overview"


def look_at(position, target) -> np.ndarray:
    """Quaternion of a MuJoCo camera at `position` that looks at `target`. A camera looks along its -z axis."""
    position, target = np.asarray(position, dtype=float), np.asarray(target, dtype=float)
    z = position - target
    z /= np.linalg.norm(z)
    x = np.cross([0.0, 0.0, 1.0], z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, np.stack([x, y, z], axis=1).ravel())
    return quat


def load(overview_camera: bool = True) -> mujoco.MjModel:
    """Load the scene. With `overview_camera` the model gets a second camera that sees the arm and the box."""
    if not SCENE.exists():
        raise FileNotFoundError(
            f"{SCENE} is missing. Run: git submodule update --init --depth 1 third_party/mujoco_menagerie"
        )
    if not overview_camera:
        return mujoco.MjModel.from_xml_path(str(SCENE))
    spec = mujoco.MjSpec.from_file(str(SCENE))
    camera = spec.worldbody.add_camera()
    camera.name = OVERVIEW_CAMERA
    camera.pos = [0.55, -0.45, 0.45]
    camera.quat = look_at(camera.pos, [0.2, 0.0, 0.1])
    return spec.compile()


def home(model: mujoco.MjModel) -> tuple[np.ndarray, np.ndarray]:
    """The keyframe `pickup`: joint positions (13 numbers: 6 arm joints, 7 for the free box) and 6 servo targets."""
    key = model.key("pickup")
    return key.qpos.copy(), key.ctrl.copy()


def random_targets(model: mujoco.MjModel, nworld: int, spread: float = 0.5, seed: int = 0) -> np.ndarray:
    """One servo target vector for each world: the home target plus a random offset, inside the control range."""
    _, ctrl = home(model)
    rng = np.random.default_rng(seed)
    targets = ctrl[None, :] + rng.uniform(-spread, spread, size=(nworld, model.nu))
    return np.clip(targets, model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1])


# --------------------------------------------------------------------------- cameras and depth by ray casting


def pinhole(fovy_deg: float, resolution: tuple[int, int]) -> tuple[float, float, float, float]:
    """Pinhole numbers (fx, fy, cx, cy) in pixels for a vertical field of view and an image size (width, height)."""
    width, height = resolution
    f = 0.5 * height / np.tan(0.5 * np.deg2rad(fovy_deg))
    return f, f, 0.5 * width, 0.5 * height


def intrinsics(model: mujoco.MjModel, camera: str, resolution: tuple[int, int]) -> tuple[float, float, float, float]:
    """Pinhole numbers of a camera of the model, from its vertical field of view `fovy`."""
    return pinhole(float(model.cam_fovy[model.camera(camera).id]), resolution)


def camera_pose(model: mujoco.MjModel, qpos: np.ndarray, camera: str) -> tuple[np.ndarray, np.ndarray]:
    """Rotation (camera axes in world coordinates) and position of a model camera for one joint state.

    MuJoCo camera axes: x to the right, y up, the view direction is -z.
    """
    data = mujoco.MjData(model)
    data.qpos[:] = qpos
    mujoco.mj_forward(model, data)
    cam = model.camera(camera).id
    return data.cam_xmat[cam].reshape(3, 3).copy(), data.cam_xpos[cam].copy()


def look_at_rotation(position, target) -> np.ndarray:
    """Rotation matrix (camera axes as columns, in world coordinates) of a camera at `position` that looks at `target`."""
    quat = look_at(position, target)
    matrix = np.zeros(9)
    mujoco.mju_quat2Mat(matrix, quat)
    return matrix.reshape(3, 3)


def ray_cast_depth(model: mujoco.MjModel, data: mujoco.MjData, rotation: np.ndarray, position: np.ndarray,
                   intrinsic: tuple[float, float, float, float], resolution: tuple[int, int], max_depth: float = 2.0,
                   exclude_body: int = -1, return_geom: bool = False):
    """A depth image from any camera pose. One ray for each pixel, first surface wins.

    Depth is the distance along the optical axis in meters (the usual depth-camera convention).
    A pixel with no surface before `max_depth` gets 0, like the "no return" value of a real sensor.
    Geom groups 0 to 2 are visible (the visual geometry of the arm, the floor, the box).
    With `return_geom` the function also returns the id of the geom that each pixel sees (-1: none).
    """
    width, height = resolution
    fx, fy, cx, cy = intrinsic
    u, v = np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5)
    rays_cam = np.stack([(u - cx) / fx, -(v - cy) / fy, -np.ones_like(u)], axis=-1)  # z = -1: one unit of depth
    scale = np.linalg.norm(rays_cam, axis=-1)  # ray length for one unit of depth
    rays_world = (rays_cam / scale[..., None]).reshape(-1, 3) @ np.asarray(rotation).T
    geom_id = np.full(height * width, -1, dtype=np.int32)
    distance = np.zeros(height * width, dtype=np.float64)
    groups = np.array([1, 1, 1, 0, 0, 0], dtype=np.uint8)
    mujoco.mj_multiRay(model, data, np.asarray(position, dtype=np.float64), rays_world.ravel(), groups, 1,
                       exclude_body, geom_id, distance, None, height * width, max_depth * 4.0)
    depth = np.where(distance >= 0.0, distance / scale.ravel(), 0.0)
    depth = np.where(depth <= max_depth, depth, 0.0).reshape(height, width)
    if return_geom:
        geom = np.where(depth.ravel() > 0.0, geom_id, -1).reshape(height, width)
        return depth, geom
    return depth


def depth_by_ray_casting(model: mujoco.MjModel, qpos: np.ndarray, camera: str, resolution: tuple[int, int],
                         max_depth: float = 2.0) -> np.ndarray:
    """The depth image of a model camera, on the CPU. "No surface" is `max_depth`, like the GPU renderer."""
    data = mujoco.MjData(model)
    data.qpos[:] = qpos
    mujoco.mj_forward(model, data)
    cam = model.camera(camera).id
    # A camera on the arm sits inside its own mount (the wrist camera: 0.5 mm behind its circuit board).
    # The GPU renderer does not show surfaces before its near plane. Here we leave out the body of the camera.
    body = int(model.cam_bodyid[cam])
    exclude = body if body != 0 else -1  # body 0 is the world: it holds the floor
    depth = ray_cast_depth(model, data, data.cam_xmat[cam].reshape(3, 3), data.cam_xpos[cam],
                           intrinsics(model, camera, resolution), resolution, max_depth, exclude)
    return np.where(depth > 0.0, depth, max_depth)
