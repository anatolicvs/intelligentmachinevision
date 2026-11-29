"""Stage 1, the world: a table with known objects, a moving camera, depth and segmentation by ray casting.

Plain words. The simulator knows where each object is. That is the TRUTH.
A camera flies around the table. For each pixel one ray leaves the camera.
The ray returns two numbers: the distance to the first surface, and the id of the object it hit.
The distance image is the depth image. The id image is a perfect segmentation.

The ray casting is `fundamentals/gpu_physics/so101.py: ray_cast_depth(..., return_geom=True)` (MuJoCo `mj_multiRay`).
The scene, the camera path and the events are ours.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import numpy as np

from fundamentals.gpu_physics import so101

CLASS_NAMES = {1: "box", 2: "ball", 3: "can"}  # the class id table of the lab; 0 means "no object"
TABLE_HEIGHT = 0.40  # height of the table top [m]
TABLE_HALF_SIZE = (0.60, 0.40, 0.02)  # half extents of the table plate [m]
PARKED = (0.0, 0.0, -10.0)  # an absent object waits here, far below the floor
# The workspace: the table plate and 0.2 m above it [m]. The surface map and the object map cover this box only.
WORKSPACE = ((-TABLE_HALF_SIZE[0] - 0.12, -TABLE_HALF_SIZE[1] - 0.12, TABLE_HEIGHT - 0.10),
             (TABLE_HALF_SIZE[0] + 0.12, TABLE_HALF_SIZE[1] + 0.12, TABLE_HEIGHT + 0.20))


@dataclass(frozen=True)
class SceneObject:
    """One object of the truth. `half_size` is half of its axis-aligned bounding box, in meters."""

    name: str
    class_id: int
    position: tuple[float, float, float]
    half_size: tuple[float, float, float]
    first_frame: int = 0  # the object enters the scene in this frame
    last_frame: int | None = None  # the object is present up to and including this frame; None: to the end

    def present(self, frame: int) -> bool:
        return frame >= self.first_frame and (self.last_frame is None or frame <= self.last_frame)


def _on_table(name: str, class_id: int, x: float, y: float, half_size, **events) -> SceneObject:
    return SceneObject(name, class_id, (x, y, TABLE_HEIGHT + half_size[2]), tuple(half_size), **events)


def default_objects(add_frame: int = 40, remove_frame: int = 55) -> list[SceneObject]:
    """Eight objects of three classes. `can_b` arrives late. `box_c` leaves. The camera looks at both events."""
    return [
        _on_table("box_a", 1, -0.35, -0.20, (0.040, 0.030, 0.050)),
        _on_table("box_b", 1, 0.05, -0.22, (0.060, 0.040, 0.030)),
        _on_table("box_c", 1, 0.38, 0.18, (0.035, 0.035, 0.035), last_frame=remove_frame - 1),
        _on_table("ball_a", 2, -0.10, 0.05, (0.040, 0.040, 0.040)),
        _on_table("ball_b", 2, 0.30, -0.15, (0.030, 0.030, 0.030)),
        _on_table("ball_c", 2, -0.38, 0.22, (0.045, 0.045, 0.045)),
        _on_table("can_a", 3, 0.12, 0.20, (0.033, 0.033, 0.060)),
        _on_table("can_b", 3, -0.22, -0.03, (0.030, 0.030, 0.050), first_frame=add_frame),
    ]


@dataclass
class SceneConfig:
    frames: int = 120
    dt: float = 0.1  # seconds between two frames: a 10 Hz camera
    resolution: tuple[int, int] = (240, 180)  # width, height
    fovy: float = 45.0  # vertical field of view [degrees]
    max_depth: float = 3.0  # the depth camera returns 0 beyond this range [m]
    orbit_radius: float = 0.70  # horizontal distance of the camera from the table center [m]
    orbit_height: float = 0.45  # height of the camera above the table top [m]
    orbit_turns: float = 1.25  # the camera goes around the table this many times
    sweep: float = 0.22  # the point that the camera looks at moves this far from the table center [m]
    objects: list[SceneObject] = field(default_factory=default_objects)


@dataclass
class Observation:
    """What the camera gives in one frame. Camera axes follow MuJoCo: x right, y up, the view is along -z."""

    frame: int
    time: float  # seconds since frame 0
    rotation: np.ndarray  # (3, 3): camera axes as columns, in map coordinates
    position: np.ndarray  # (3,): camera center in map coordinates [m]
    intrinsic: tuple[float, float, float, float]  # fx, fy, cx, cy in pixels
    depth: np.ndarray  # (height, width): distance along the optical axis [m]; 0 means "no return"
    object_index: np.ndarray  # (height, width): index into `Scene.objects`; -1 for table, floor and sky


def _geom_xml(obj: SceneObject) -> str:
    hx, hy, hz = obj.half_size
    if obj.class_id == 1:
        return f'<geom name="{obj.name}" type="box" size="{hx} {hy} {hz}"/>'
    if obj.class_id == 2:
        return f'<geom name="{obj.name}" type="sphere" size="{hx}"/>'
    return f'<geom name="{obj.name}" type="cylinder" size="{hx} {hz}"/>'  # the axis of the can is z


def scene_xml(objects: list[SceneObject]) -> str:
    """The MJCF text. Each object is a mocap body: the code can move it, physics does not."""
    bodies = "\n".join(
        f'    <body name="{o.name}" mocap="true" pos="{o.position[0]} {o.position[1]} {o.position[2]}">'
        f"{_geom_xml(o)}</body>"
        for o in objects
    )
    tx, ty, tz = TABLE_HALF_SIZE
    return f"""
<mujoco model="object_map_table">
  <worldbody>
    <geom name="floor" type="plane" size="3 3 0.05"/>
    <geom name="table" type="box" size="{tx} {ty} {tz}" pos="0 0 {TABLE_HEIGHT - tz}"/>
{bodies}
  </worldbody>
</mujoco>
"""


def optical_rotation(rotation: np.ndarray) -> np.ndarray:
    """A MuJoCo camera rotation (x right, y up, view along -z) as an optical-frame rotation (x right, y down, z forward).

    Rerun expects the optical frame for a `Pinhole` by default ("RDF"):
    third_party/rerun/docs/content/logging-and-ingestion/data-model/transforms.md:191-192.
    """
    return np.asarray(rotation) @ np.diag([1.0, -1.0, -1.0])


def project(points: np.ndarray, intrinsic, rotation: np.ndarray, position: np.ndarray):
    """Map points to pixels. Returns (column u, row v, depth z). Depth is below zero behind the camera."""
    fx, fy, cx, cy = intrinsic
    p_cam = (np.atleast_2d(points) - np.asarray(position)) @ np.asarray(rotation)
    z = -p_cam[:, 2]
    safe = np.where(np.abs(z) > 1e-9, z, 1e-9)
    return fx * p_cam[:, 0] / safe + cx, cy - fy * p_cam[:, 1] / safe, z


def back_project(u: np.ndarray, v: np.ndarray, depth: np.ndarray, intrinsic, rotation: np.ndarray,
                 position: np.ndarray) -> np.ndarray:
    """Pixels with a depth to points in map coordinates. The inverse of `project`."""
    fx, fy, cx, cy = intrinsic
    p_cam = np.stack([(u - cx) / fx * depth, -(v - cy) / fy * depth, -depth], axis=-1)
    return p_cam @ np.asarray(rotation).T + np.asarray(position)


class Scene:
    """The truth and the sensor. `observe(frame)` moves the objects to their place in that frame and takes a picture."""

    def __init__(self, config: SceneConfig | None = None) -> None:
        self.config = config or SceneConfig()
        self.objects = list(self.config.objects)
        self.model = mujoco.MjModel.from_xml_string(scene_xml(self.objects))
        self.data = mujoco.MjData(self.model)
        self.intrinsic = so101.pinhole(self.config.fovy, self.config.resolution)
        # geom id -> index into self.objects; -1 for the table and the floor
        self._object_of_geom = np.full(self.model.ngeom, -1, dtype=np.int32)
        self._mocap = []
        for index, obj in enumerate(self.objects):
            self._object_of_geom[self.model.geom(obj.name).id] = index
            self._mocap.append(int(self.model.body_mocapid[self.model.body(obj.name).id]))

    def present(self, frame: int) -> list[SceneObject]:
        return [o for o in self.objects if o.present(frame)]

    def camera_pose(self, frame: int) -> tuple[np.ndarray, np.ndarray]:
        """The camera goes around the table. The point that it looks at sweeps over the table."""
        c = self.config
        angle = 2.0 * np.pi * c.orbit_turns * frame / max(c.frames - 1, 1)
        center = np.array([0.0, 0.0, TABLE_HEIGHT])
        position = center + np.array([c.orbit_radius * np.cos(angle), c.orbit_radius * np.sin(angle), c.orbit_height])
        target = center + c.sweep * np.array([np.cos(3.0 * angle + 1.0), np.sin(2.0 * angle), 0.0])
        return so101.look_at_rotation(position, target), position

    def observe(self, frame: int) -> Observation:
        for obj, mocap in zip(self.objects, self._mocap):
            self.data.mocap_pos[mocap] = obj.position if obj.present(frame) else PARKED
        mujoco.mj_forward(self.model, self.data)
        rotation, position = self.camera_pose(frame)
        depth, geom = so101.ray_cast_depth(self.model, self.data, rotation, position, self.intrinsic,
                                           self.config.resolution, self.config.max_depth, return_geom=True)
        object_index = np.where(geom >= 0, self._object_of_geom[np.maximum(geom, 0)], -1)
        return Observation(frame, frame * self.config.dt, rotation, position, self.intrinsic, depth, object_index)
