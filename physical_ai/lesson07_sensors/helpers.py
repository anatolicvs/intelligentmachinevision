"""Lesson 07 helpers (ours): the scene format, two independent ray casters (Newton, MuJoCo) and the plots. No task.

The module imports only NumPy at import time. Lesson 08 loads it in the pixi environment pora, which has no Newton
and no pxr. Newton, Warp, MuJoCo and Matplotlib load inside the functions that need them.

A scene is a list of Shape objects. Three kinds, the same in our caster, in Newton and in MuJoCo:
  plane   the plane z = 0 of its own frame. Rays hit it only from the side of +z (its normal), as in MuJoCo.
          size = (half length along x, half length along y); 0 means no limit on that axis.
  sphere  size = (radius,)
  box     size = (hx, hy, hz): half lengths along the box axes
Each shape has two flags. `visual`: a camera can see it. `collision`: a physics query (a PhysX lidar) can hit it.
Camera frame (USD and Newton): the camera looks along its -Z axis, +Y is up in the image, +X is right.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

SURFACES = ("visual", "collision", "all")
NO_HIT_ID = 0xFFFFFFFF                     # Newton's shape-index value for a pixel without a hit (ClearData)
USD_DEFAULT_APERTURE = (20.955, 15.2908)   # UsdGeom.Camera fallbacks: horizontalAperture, verticalAperture
MUJOCO_GROUP = {(True, True): 0, (True, False): 2, (False, True): 3}   # geom group of each (visual, collision)
MUJOCO_MASK = {"visual": (1, 0, 1, 0, 0, 0), "collision": (1, 0, 0, 1, 0, 0), "all": (1, 0, 1, 1, 0, 0)}


@dataclass(eq=False)
class Shape:
    """One primitive of a scene. rot: 3 x 3 rotation; its columns are the axes of the shape in world coordinates."""

    kind: str
    pos: np.ndarray
    size: tuple = ()
    rot: np.ndarray = field(default_factory=lambda: np.eye(3))
    visual: bool = True
    collision: bool = True
    label: str = ""

    def __post_init__(self):
        if self.kind not in ("plane", "sphere", "box"):
            raise ValueError(f"unknown shape kind {self.kind!r}")
        self.pos = np.asarray(self.pos, dtype=float).reshape(3)
        self.rot = np.asarray(self.rot, dtype=float).reshape(3, 3)
        self.size = tuple(float(s) for s in self.size)
        if not (self.visual or self.collision):
            raise ValueError("a shape must be visual, collision or both")


@dataclass(eq=False)
class Camera:
    """A USD pinhole camera: lens and film in tenths of a scene unit, image size in pixels, pose in the world.

    rot: 3 x 3, columns = camera axes (x right, y up, z backward) in world coordinates. pos: camera center.
    """

    focal_length: float
    horizontal_aperture: float
    vertical_aperture: float
    width: int
    height: int
    rot: np.ndarray = field(default_factory=lambda: np.eye(3))
    pos: np.ndarray = field(default_factory=lambda: np.zeros(3))
    h_offset: float = 0.0
    v_offset: float = 0.0

    def __post_init__(self):
        self.rot = np.asarray(self.rot, dtype=float).reshape(3, 3)
        self.pos = np.asarray(self.pos, dtype=float).reshape(3)


# ----------------------------------------------------------------------------------------------- geometry


def rot_axis(axis, angle: float) -> np.ndarray:
    """Rotation matrix of `angle` radians about a unit axis (Rodrigues)."""
    a = np.asarray(axis, dtype=float)
    a = a / np.linalg.norm(a)
    k = np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])
    return np.eye(3) + math.sin(angle) * k + (1.0 - math.cos(angle)) * (k @ k)


def rot_z(angle: float) -> np.ndarray:
    return rot_axis((0.0, 0.0, 1.0), angle)


def look_at(position, target, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    """Camera rotation (columns x right, y up, z backward in world coordinates) that looks from position at target."""
    p, t = np.asarray(position, float), np.asarray(target, float)
    back = p - t
    back /= np.linalg.norm(back)
    right = np.cross(np.asarray(up, float), back)
    right /= np.linalg.norm(right)
    return np.stack([right, np.cross(back, right), back], axis=1)


def quat_xyzw(rot: np.ndarray) -> tuple[float, float, float, float]:
    """A rotation matrix as a unit quaternion (x, y, z, w), the order of Warp and Newton."""
    m = np.asarray(rot, float)
    w = math.sqrt(max(0.0, 1.0 + m[0, 0] + m[1, 1] + m[2, 2])) / 2.0
    x = math.sqrt(max(0.0, 1.0 + m[0, 0] - m[1, 1] - m[2, 2])) / 2.0
    y = math.sqrt(max(0.0, 1.0 - m[0, 0] + m[1, 1] - m[2, 2])) / 2.0
    z = math.sqrt(max(0.0, 1.0 - m[0, 0] - m[1, 1] + m[2, 2])) / 2.0
    x = math.copysign(x, m[2, 1] - m[1, 2])
    y = math.copysign(y, m[0, 2] - m[2, 0])
    z = math.copysign(z, m[1, 0] - m[0, 1])
    q = np.array([x, y, z, w])
    q /= np.linalg.norm(q)
    return tuple(float(v) for v in q)


def surface_normals(scene: list[Shape], points: np.ndarray, ids: np.ndarray) -> np.ndarray:
    """The outward unit normal of shape ids[k] at points[k], from the shape formulas. NaN rows where ids < 0."""
    p = np.asarray(points, float).reshape(-1, 3)
    ids = np.asarray(ids).ravel()
    out = np.full(p.shape, np.nan)
    for k, s in enumerate(scene):
        m = ids == k
        if not m.any():
            continue
        if s.kind == "plane":
            out[m] = s.rot[:, 2]
        elif s.kind == "sphere":
            n = p[m] - s.pos
            out[m] = n / np.linalg.norm(n, axis=1, keepdims=True)
        else:
            local = (p[m] - s.pos) @ s.rot
            axis = np.argmax(np.abs(local) / np.asarray(s.size), axis=1)
            n = np.zeros_like(local)
            rows = np.arange(len(axis))
            n[rows, axis] = np.sign(local[rows, axis])
            out[m] = n @ s.rot.T
    return out


def mask_of(scene: list[Shape], surfaces: str) -> np.ndarray:
    """Which shapes a sensor of this kind can hit: "visual" (cameras, RTX lidar), "collision" (PhysX lidar), "all"."""
    if surfaces not in SURFACES:
        raise ValueError(f"surfaces must be one of {SURFACES}, not {surfaces!r}")
    if surfaces == "visual":
        return np.array([s.visual for s in scene], bool)
    if surfaces == "collision":
        return np.array([s.collision for s in scene], bool)
    return np.ones(len(scene), bool)


# ----------------------------------------------------------------------------------------------- scenes


def room_scene() -> list[Shape]:
    """The scene of lesson 07: a floor, four solid objects, a poster without a collider, a barrier without a look.

    The poster is a thin box that has a visual but no collider, like a mesh added without a collider preset.
    It stands in front of the cabinet. The barrier is a collider without a visual, like a safety wall.
    The robot of Ex 3 is not part of the room.
    """
    return [
        Shape("plane", (0.0, 0.0, 0.0), (5.0, 5.0), label="floor"),
        Shape("box", (2.4, 0.2, 0.4), (0.4, 0.3, 0.4), rot_z(0.35), label="crate"),
        Shape("box", (2.6, -2.6, 1.0), (0.25, 0.25, 1.0), label="pillar"),
        Shape("sphere", (1.8, -0.6, 0.3), (0.3,), label="ball"),
        Shape("box", (4.3, 2.6, 0.6), (0.5, 0.35, 0.6), rot_z(-0.6), label="cabinet"),
        Shape("box", (3.0, 1.75, 0.9), (0.6, 0.02, 0.9), rot_z(-0.6), collision=False, label="poster"),
        Shape("box", (-1.8, 0.0, 0.5), (0.05, 1.5, 0.5), visual=False, label="barrier"),
    ]


def room_camera(width: int = 160, height: int = 120) -> Camera:
    """The camera of lesson 07: focal length 50 and horizontal aperture 36 (BOOT lab 1), square pixels."""
    pos = np.array([-1.5, -0.8, 1.4])
    return Camera(50.0, 36.0, 36.0 * height / width, width, height, look_at(pos, (2.8, 0.5, 0.6)), pos)


def robot_parts(mount_height: float, wheel_radius: float = 0.1) -> tuple[np.ndarray, list[Shape]]:
    """A small robot at the origin, facing +x: a body box and four spherical wheels. Returns (lidar origin, shapes).

    The lidar sits on a mast at the center of the body, at `mount_height` above the floor. The body top is at
    2 * wheel_radius + 0.05, so a lidar below the wheel top (2 * wheel_radius) sees the wheels.
    """
    r = wheel_radius
    parts = [Shape("box", (0.0, 0.0, 2 * r + 0.025), (0.12, 0.08, 0.025), label="robot_body")]
    for x in (0.22, -0.22):
        for y in (0.16, -0.16):
            parts.append(Shape("sphere", (x, y, r), (r,), label="robot_wheel"))
    return np.array([0.0, 0.0, mount_height]), parts


def wheel_beams(h: float, n: int, wheels: list, r: float) -> int:
    """Closed form: how many beams of a 360-degree scan from (0, 0, h) hit sphere wheels of radius r at height r.

    The plane z = h cuts a wheel in a circle of radius rho = sqrt(r^2 - (h - r)^2). Seen from the lidar at the
    distance D, the circle spans the angles phi +- asin(rho / D). Beam k has the angle -pi + k * 2 pi / n.
    """
    count = 0
    theta = -math.pi + np.arange(n) * 2.0 * math.pi / n
    for x, y in wheels:
        rho2 = r * r - (h - r) ** 2
        if rho2 <= 0.0:
            continue
        half = math.asin(math.sqrt(rho2) / math.hypot(x, y))
        diff = np.angle(np.exp(1j * (theta - math.atan2(y, x))))
        count += int(np.sum(np.abs(diff) < half))
    return count


# ----------------------------------------------------------------------------------------------- pxr (oracle of Ex 1)


def usd_camera(cam: Camera):
    """An in-memory USD stage with one UsdGeom.Camera that carries the lens and film numbers of `cam`."""
    from pxr import Usd, UsdGeom
    stage = Usd.Stage.CreateInMemory()
    prim = UsdGeom.Camera.Define(stage, "/Camera")
    prim.GetFocalLengthAttr().Set(float(cam.focal_length))
    prim.GetHorizontalApertureAttr().Set(float(cam.horizontal_aperture))
    prim.GetVerticalApertureAttr().Set(float(cam.vertical_aperture))
    prim.GetHorizontalApertureOffsetAttr().Set(float(cam.h_offset))
    prim.GetVerticalApertureOffsetAttr().Set(float(cam.v_offset))
    return stage, prim


def gf_field_of_view(focal_length: float, horizontal_aperture: float, vertical_aperture: float) -> tuple:
    """(horizontal, vertical) field of view in degrees from pxr's Gf.Camera."""
    from pxr import Gf
    c = Gf.Camera()
    c.focalLength = focal_length
    c.horizontalAperture = horizontal_aperture
    c.verticalAperture = vertical_aperture
    return c.GetFieldOfView(Gf.Camera.FOVHorizontal), c.GetFieldOfView(Gf.Camera.FOVVertical)


def newton_usd_rays(cam: Camera, device: str = "cpu") -> np.ndarray:
    """Newton's own ray of each pixel, read from a USD camera prim (compute_camera_rays_pinhole_usd): (H, W, 3)."""
    import warp as wp
    from newton.sensors import SensorCamera
    wp.config.quiet = True
    _, prim = usd_camera(cam)
    rays = SensorCamera.compute_camera_rays_pinhole_usd(cam.width, cam.height, prim, device=device)
    return rays.numpy()[:, :, 0, 1].astype(float)


# ----------------------------------------------------------------------------------------------- Newton (oracle 1)


def newton_model(scene: list[Shape], device: str = "cpu", worlds: int = 1):
    """A Newton model with the static shapes of the scene, `worlds` copies. Returns (model, shapes per world).

    Each shape keeps its two flags: is_visible (the camera sees it) and has_shape_collision.
    """
    import warp as wp
    import newton
    wp.config.quiet = True
    one = newton.ModelBuilder()
    for s in scene:
        cfg = newton.ModelBuilder.ShapeConfig(is_visible=s.visual, has_shape_collision=s.collision,
                                              has_particle_collision=s.collision)
        xform = wp.transform(wp.vec3(*s.pos), wp.quat(*quat_xyzw(s.rot)))
        if s.kind == "plane":
            hx, hy = (s.size + (0.0, 0.0))[:2]
            one.add_shape_plane(xform=xform, width=2 * hx, length=2 * hy, cfg=cfg, label=s.label or None)
        elif s.kind == "sphere":
            one.add_shape_sphere(-1, xform=xform, radius=s.size[0], cfg=cfg)
        else:
            one.add_shape_box(-1, xform=xform, hx=s.size[0], hy=s.size[1], hz=s.size[2], cfg=cfg)
    if worlds == 1:
        return one.finalize(device=device), len(scene)
    many = newton.ModelBuilder()
    many.replicate(one, worlds)
    return many.finalize(device=device), len(scene)


def newton_render(scene: list[Shape], cam: Camera, device: str = "cpu", worlds: int = 1, repeat: int = 1) -> dict:
    """Render depth (ray length), forward depth and shape index with Newton's SensorCamera, one view per world.

    Newton builds its own rays from the lens and film numbers (compute_camera_rays_pinhole with apertures).
    Returns {"depth", "forward", "ids", "seconds"}: arrays (worlds, H, W); ids -1 where nothing is hit,
    depths +inf there (Newton itself writes 0). seconds: the time of the last of `repeat` renders.
    """
    import time

    import warp as wp
    from newton.sensors import SensorCamera
    model, n = newton_model(scene, device, worlds)
    state = model.state()
    sensor = SensorCamera(model, load_textures=False)
    rays = SensorCamera.compute_camera_rays_pinhole(
        cam.width, cam.height, focal_length=cam.focal_length, horizontal_aperture=cam.horizontal_aperture,
        vertical_aperture=cam.vertical_aperture, horizontal_aperture_offset=cam.h_offset,
        vertical_aperture_offset=cam.v_offset, device=device)
    pose = wp.transform(wp.vec3(*cam.pos), wp.quat(*quat_xyzw(cam.rot)))
    tf = wp.array([pose] * worlds, dtype=wp.transformf, device=device)
    depth = sensor.allocate_image_depth(worlds, cam.width, cam.height)
    forward = sensor.allocate_image_depth_forward(worlds, cam.width, cam.height)
    index = sensor.allocate_image_shape_index(worlds, cam.width, cam.height)
    seconds = 0.0
    for _ in range(max(1, repeat)):
        start = time.perf_counter()
        sensor.update(state, tf, rays, depth_image=depth, forward_depth_image=forward, shape_index_image=index)
        wp.synchronize_device(device)
        seconds = time.perf_counter() - start
    raw = index.numpy().astype(np.int64)
    hit = raw != NO_HIT_ID
    ids = np.where(hit, raw % n, -1)                      # shape k of world w has the index w * n + k
    return {"depth": np.where(hit, depth.numpy(), np.inf), "forward": np.where(hit, forward.numpy(), np.inf),
            "ids": ids, "seconds": seconds}


# ----------------------------------------------------------------------------------------------- MuJoCo (oracle 2)


def mujoco_model(scene: list[Shape]):
    """A MuJoCo model with one static geom per shape, in scene order. The geom group encodes the two flags."""
    import mujoco
    spec = mujoco.MjSpec()
    for s in scene:
        g = spec.worldbody.add_geom()
        g.type = {"plane": mujoco.mjtGeom.mjGEOM_PLANE, "sphere": mujoco.mjtGeom.mjGEOM_SPHERE,
                  "box": mujoco.mjtGeom.mjGEOM_BOX}[s.kind]
        g.pos = s.pos
        x, y, z, w = quat_xyzw(s.rot)
        g.quat = [w, x, y, z]
        if s.kind == "plane":
            hx, hy = (s.size + (0.0, 0.0))[:2]
            g.size = [hx, hy, 0.1]
        elif s.kind == "sphere":
            g.size = [s.size[0], 0.0, 0.0]
        else:
            g.size = list(s.size)
        g.group = MUJOCO_GROUP[(s.visual, s.collision)]
        if not s.collision:
            g.contype, g.conaffinity = 0, 0
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


def mujoco_cast(scene: list[Shape], origin, directions, surfaces: str = "visual") -> tuple[np.ndarray, np.ndarray]:
    """mj_multiRay from one origin: distance (+inf without a hit) and shape index (-1) of each direction."""
    import mujoco
    model, data = mujoco_model(scene)
    dirs = np.ascontiguousarray(np.asarray(directions, float).reshape(-1, 3))
    n = dirs.shape[0]
    geom = np.full(n, -1, dtype=np.int32)
    dist = np.full(n, -1.0)
    mujoco.mj_multiRay(model, data, np.asarray(origin, float).reshape(3), dirs.ravel(),
                       np.array(MUJOCO_MASK[surfaces], np.uint8), 1, -1, geom, dist, None, n, 1.0e6)
    hit = dist >= 0.0
    return np.where(hit, dist, np.inf), np.where(hit, geom, -1)


# ----------------------------------------------------------------------------------------------- plots


def plot_images(depth: np.ndarray, ids: np.ndarray, scene: list[Shape], path, title: str = "") -> None:
    """Depth image and shape-index image side by side."""
    from physical_ai.common import plots
    import matplotlib.colors as mcolors
    fig, ax = plots.figure(9.6, 3.6, ncols=2)
    finite = np.where(np.isfinite(depth), depth, np.nan)
    im = ax[0].imshow(finite, cmap="viridis")
    ax[0].set_title("depth along the ray [m]; no hit: white")
    fig.colorbar(im, ax=ax[0], fraction=0.035)
    names = [s.label for s in scene]
    palette = ["#3078db", "#bd601c", "#168874", "#c05192", "#7d6cc4", "#e0b000", "#606060", "#2a9df4"]
    cmap = mcolors.ListedColormap(["#ffffff"] + [palette[i % len(palette)] for i in range(len(scene))])
    ax[1].imshow(ids + 1, cmap=cmap, vmin=0, vmax=len(scene), interpolation="nearest")
    ax[1].set_title("shape index of the first surface")
    for k in np.unique(ids[ids >= 0]):
        rr, cc = np.nonzero(ids == k)
        ax[1].text(cc.mean(), rr.mean(), names[k], ha="center", va="center", fontsize=7, color="white",
                   bbox={"facecolor": "black", "alpha": 0.4, "pad": 1, "linewidth": 0})
    for a in ax:
        a.set_xticks([])
        a.set_yticks([])
    if title:
        fig.suptitle(title, fontsize=9)
    plots.save(fig, path)


def _draw_scene_top(ax, scene: list[Shape], extra: list[Shape] = ()) -> None:
    from matplotlib.patches import Circle, Polygon
    for s in list(scene) + list(extra):
        if s.kind == "plane":
            continue
        style = {"fill": s.visual, "alpha": 0.35 if s.visual else 1.0, "linewidth": 1.2,
                 "edgecolor": "#606060" if s.collision else "#c05192",
                 "facecolor": "#9aa7b8", "linestyle": "-" if s.collision else "--"}
        if s.kind == "sphere":
            ax.add_patch(Circle(s.pos[:2], s.size[0], **style))
        else:
            hx, hy = s.size[0], s.size[1]
            corners = np.array([[hx, hy], [-hx, hy], [-hx, -hy], [hx, -hy]])
            xy = corners @ s.rot[:2, :2].T + s.pos[:2]
            ax.add_patch(Polygon(xy, closed=True, **style))
        if s.label and not s.label.startswith("robot"):
            ax.text(s.pos[0], s.pos[1], s.label, fontsize=6, ha="center", va="center")


def plot_scan_top(scene: list[Shape], origin, scans: dict, path, robot: list[Shape] = (), title: str = "") -> None:
    """Top view: the shapes (dashed outline: no collider; no fill: no visual) and the beams of each scan."""
    from physical_ai.common import plots
    colors = {"collision": plots.COLORS["data"], "visual": plots.COLORS["weight"]}
    fig, axes = plots.figure(4.4 * len(scans), 4.2, ncols=len(scans))
    axes = np.atleast_1d(axes)
    for ax, (name, (angles, ranges)) in zip(axes, scans.items()):
        _draw_scene_top(ax, scene, robot)
        o = np.asarray(origin, float)
        for a, r in zip(angles, ranges):
            d = np.array([math.cos(a), math.sin(a)])
            if np.isfinite(r) and r > 0:
                ax.plot([o[0], o[0] + r * d[0]], [o[1], o[1] + r * d[1]], color=colors.get(name, "#3078db"),
                        linewidth=0.4, alpha=0.6)
                ax.plot(o[0] + r * d[0], o[1] + r * d[1], ".", color=colors.get(name, "#3078db"), markersize=2)
            elif r == math.inf:
                ax.plot([o[0], o[0] + 1.2 * d[0]], [o[1], o[1] + 1.2 * d[1]], color="#bbbbbb", linewidth=0.3)
        ax.set_title(f"{name} surfaces", fontsize=9)
        ax.set_aspect("equal")
        ax.set_xlim(-2.6, 5.2)
        ax.set_ylim(-3.2, 3.2)
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
    if title:
        fig.suptitle(title, fontsize=9)
    plots.save(fig, path)
