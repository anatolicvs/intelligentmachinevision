"""Small CPU cameras for the Kaggle notebooks of physical_ai/ (ours, Apache-2.0).

A Kaggle CPU machine has no OpenGL context, so these cameras trace rays instead:

  MujocoCamera  one mj_multiRay call for the camera rays and one for the shadow rays, Lambert shading, a checker floor
  NewtonCamera  Newton's ray-traced SensorCamera with a directional light, shadows and a checker ground
  caption       a text line on top of a frame
  side_by_side  frames of equal height next to each other

Camera frame: the camera looks along its -Z axis, +Y is up in the image, +X is right (USD and Newton).
NumPy loads at import time; MuJoCo, Warp, Newton and Pillow load inside the functions that need them.
"""

from __future__ import annotations

import math

import numpy as np

SKY_TOP, SKY_BOTTOM = np.array([0.80, 0.87, 0.95]), np.array([0.97, 0.97, 0.98])
CHECKER = (np.array([0.82, 0.82, 0.80]), np.array([0.70, 0.71, 0.70]))


def look_at(eye, target, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    """The rotation of a camera at `eye` that looks at `target`: columns are its right, up and back axes."""
    eye, target, up = (np.asarray(v, float) for v in (eye, target, up))
    back = eye - target
    back /= np.linalg.norm(back)
    right = np.cross(up, back)
    if np.linalg.norm(right) < 1e-9:                      # looking straight along `up`
        right = np.cross((0.0, 1.0, 0.0), back)
    right /= np.linalg.norm(right)
    return np.stack([right, np.cross(back, right), back], axis=1)


def quat_xyzw(rot: np.ndarray) -> tuple[float, float, float, float]:
    """The unit quaternion (x, y, z, w) of a 3 x 3 rotation matrix (Shepperd's method)."""
    m = np.asarray(rot, float)
    t = np.trace(m)
    if t > 0.0:
        s = 2.0 * math.sqrt(1.0 + t)
        q = ((m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, 0.25 * s)
    else:
        i = int(np.argmax(np.diag(m)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2.0 * math.sqrt(1.0 + m[i, i] - m[j, j] - m[k, k])
        v = [0.0, 0.0, 0.0]
        v[i] = 0.25 * s
        v[j] = (m[j, i] + m[i, j]) / s
        v[k] = (m[k, i] + m[i, k]) / s
        q = (v[0], v[1], v[2], (m[k, j] - m[j, k]) / s)
    q = np.asarray(q)
    return tuple(float(x) for x in q / np.linalg.norm(q))


def pinhole_dirs(width: int, height: int, fov_deg: float, rot: np.ndarray) -> np.ndarray:
    """Unit ray directions in world coordinates, one row per pixel (row-major, top row first). fov: horizontal."""
    half = math.tan(math.radians(fov_deg) / 2.0)
    xs = ((np.arange(width) + 0.5) / width * 2.0 - 1.0) * half
    ys = (1.0 - (np.arange(height) + 0.5) / height * 2.0) * half * height / width
    x, y = np.meshgrid(xs, ys)
    local = np.stack([x, y, -np.ones_like(x)], axis=-1).reshape(-1, 3)
    world = local @ np.asarray(rot, float).T
    return world / np.linalg.norm(world, axis=1, keepdims=True)


def _sky(height: int, width: int) -> np.ndarray:
    t = np.linspace(0.0, 1.0, height)[:, None, None]
    return np.broadcast_to(SKY_TOP * (1 - t) + SKY_BOTTOM * t, (height, width, 3)).reshape(-1, 3)


def _to_uint8(rgb: np.ndarray) -> np.ndarray:
    return (np.clip(rgb, 0.0, 1.0) ** (1 / 1.15) * 255.0 + 0.5).astype(np.uint8)


class MujocoCamera:
    """A ray-traced camera for a MuJoCo model: no OpenGL, one C call for all camera rays of a frame.

    groups   the geom groups that the camera sees (MuJoCo's geomgroup flags; Menagerie puts visual meshes in 2)
    light    direction from the scene towards the light; the shadow rays start at a point far along it
    checker  the square size of the checker pattern on plane geoms, in metres
    """

    def __init__(self, model, width: int = 320, height: int = 240, fov_deg: float = 45.0,
                 groups=(1, 1, 1, 0, 0, 0), light=(0.35, -0.55, 1.0), checker: float = 0.05,
                 shadows: bool = True) -> None:
        import mujoco
        self.mujoco, self.model = mujoco, model
        self.width, self.height, self.fov = width, height, fov_deg
        self.groups = np.asarray(groups, np.uint8)
        light = np.asarray(light, float)
        self.light = light / np.linalg.norm(light)
        self.checker, self.shadows = checker, shadows
        rgba = model.geom_rgba.copy()
        mat = model.geom_matid
        rgba[mat >= 0] = model.mat_rgba[mat[mat >= 0]]
        self.albedo = rgba[:, :3]
        self.plane = model.geom_type == mujoco.mjtGeom.mjGEOM_PLANE

    def _cast(self, data, origin, dirs, cutoff=50.0):
        n = len(dirs)
        gid, dist, normal = np.zeros(n, np.int32), np.zeros(n), np.zeros(3 * n)
        self.mujoco.mj_multiRay(self.model, data, np.asarray(origin, float), np.ascontiguousarray(dirs).ravel(),
                                self.groups, 1, -1, gid, dist, normal, n, cutoff)
        return gid, dist, normal.reshape(n, 3)

    def render(self, data, eye, target, up=(0.0, 0.0, 1.0)) -> np.ndarray:
        """An RGB frame (height x width x 3, uint8) of the current state of `data` (call mj_forward first)."""
        eye = np.asarray(eye, float)
        dirs = pinhole_dirs(self.width, self.height, self.fov, look_at(eye, target, up))
        gid, dist, normal = self._cast(data, eye, dirs)
        rgb = _sky(self.height, self.width).copy()
        hit = gid >= 0
        if hit.any():
            g, d, n = gid[hit], dist[hit], normal[hit]
            n = np.where((n * dirs[hit]).sum(1, keepdims=True) > 0, -n, n)
            points = eye + dirs[hit] * d[:, None]
            albedo = self.albedo[g].copy()
            floor = self.plane[g]
            if floor.any():
                cell = np.floor(points[floor, :2] / self.checker).astype(int).sum(1) % 2
                albedo[floor] = np.where(cell[:, None] == 0, CHECKER[0], CHECKER[1])
            lit = np.clip(n @ self.light, 0.0, 1.0)
            if self.shadows:                              # shadow rays on every second row and column
                lamp = np.asarray(target, float) + self.light * 4.0
                pixel = np.flatnonzero(hit)
                row, col = pixel // self.width, pixel % self.width
                sample = (row - row % 2) * self.width + (col - col % 2)
                where = np.full(hit.size, -1)
                where[pixel] = np.arange(pixel.size)
                probe = np.unique(sample[where[sample] >= 0])
                to_point = points[where[probe]] - lamp
                length = np.linalg.norm(to_point, axis=1)
                _, blocked, _ = self._cast(data, lamp, to_point / length[:, None], cutoff=10.0)
                dark = np.zeros(hit.size, bool)
                dark[probe] = (blocked >= 0) & (blocked < length - 2e-3)
                lit = np.where(dark[sample], 0.0, lit)
            rgb[hit] = albedo * (0.38 + 0.62 * lit[:, None])
        return _to_uint8(rgb.reshape(self.height, self.width, 3))


class NewtonCamera:
    """Newton's ray-traced SensorCamera on the CPU, with a light, shadows and a checker ground.

    model    a finalized Newton model; checker_shapes: the shape indices that get the checker texture
    """

    def __init__(self, model, width: int = 320, height: int = 240, fov_deg: float = 45.0, shadows: bool = True,
                 checker_shapes=(), light=(-0.45, 0.35, -1.0), device: str = "cpu") -> None:
        import warp as wp
        from newton.sensors import SensorCamera
        wp.config.quiet = True
        self.wp, self.device, self.model = wp, device, model
        self.width, self.height = width, height
        self.sensor = SensorCamera(model, load_textures=False)
        light = np.asarray(light, float)
        self.sensor.create_default_light(enable_shadows=shadows, direction=wp.vec3f(*(light / np.linalg.norm(light))))
        self.sensor.set_ambient_light((0.45, 0.47, 0.52), (0.18, 0.17, 0.16))
        if len(checker_shapes):
            self.sensor.assign_checkerboard_material(shape_indices=list(checker_shapes), resolution=64, checker_size=32)
        self.config = SensorCamera.RenderConfig(enable_shadows=shadows, enable_textures=bool(len(checker_shapes)),
                                                enable_ambient_lighting=True)
        aperture = 20.955
        focal = aperture / (2.0 * math.tan(math.radians(fov_deg) / 2.0))
        self.rays = SensorCamera.compute_camera_rays_pinhole(width, height, focal_length=focal,
                                                             horizontal_aperture=aperture,
                                                             vertical_aperture=aperture * height / width,
                                                             device=device)
        self.image = self.sensor.allocate_image_color(1, width, height)
        sky = (SKY_TOP * 255).astype(int)
        self.clear = SensorCamera.ClearData(clear_color=int(sky[0] | sky[1] << 8 | sky[2] << 16 | 255 << 24))

    def render(self, state, eye, target, up=(0.0, 0.0, 1.0)) -> np.ndarray:
        """An RGB frame (height x width x 3, uint8) of a Newton state."""
        wp = self.wp
        self.model.bvh_refit_shapes(state)                # the bodies moved: shape bounds from state.body_q
        pose = wp.transform(wp.vec3(*np.asarray(eye, float)), wp.quat(*quat_xyzw(look_at(eye, target, up))))
        transforms = wp.array([pose], dtype=wp.transformf, device=self.device)
        self.sensor.update(state, transforms, self.rays, color_image=self.image, clear_data=self.clear,
                           render_config=self.config)
        wp.synchronize_device(self.device)
        pixels = self.image.numpy()[0].view(np.uint8).reshape(self.height, self.width, 4)
        return pixels[..., :3].copy()


def caption(frame: np.ndarray, text: str, size: int = 14, color=(25, 25, 25)) -> np.ndarray:
    """The frame with one line of text in its top left corner, on a light band."""
    from PIL import Image, ImageDraw, ImageFont
    image = Image.fromarray(np.asarray(frame, np.uint8)).convert("RGB")
    draw = ImageDraw.Draw(image, "RGBA")
    try:
        font = ImageFont.load_default(size=size)
    except TypeError:                                     # Pillow older than 10.1 has one fixed size
        font = ImageFont.load_default()
    box = draw.textbbox((6, 4), text, font=font)
    draw.rectangle((box[0] - 4, box[1] - 3, box[2] + 4, box[3] + 3), fill=(255, 255, 255, 190))
    draw.text((6, 4), text, fill=color, font=font)
    return np.asarray(image)


def side_by_side(*frames: np.ndarray, gap: int = 4) -> np.ndarray:
    """Frames of equal height next to each other, with a white gap."""
    height = frames[0].shape[0]
    parts = []
    for i, frame in enumerate(frames):
        if i:
            parts.append(np.full((height, gap, 3), 255, np.uint8))
        parts.append(np.asarray(frame, np.uint8)[..., :3])
    return np.concatenate(parts, axis=1)
