"""The two looks of the drone course for the ViPE ground-truth test: "plain" and "textured".

Own code. Both variants use the gate course of integrations/drone_mujoco/scene/course.py (read only):
the Skydio X2 of MuJoCo Menagerie, three gates and the forward camera "front" (fovy 90 degrees).

* plain: the course as the drone lessons render it. A checker floor with a mirror reflection of 0.2, a
  gradient sky and three gates of one colour each (third_party/mujoco_menagerie/skydio_x2/scene.xml).
* textured: the same course in a hall. Floor and four walls carry a random noise texture without repeats
  inside 4 m, and the floor has no reflection. The gates stay the same.

The render hides the X2 itself (geom group 2, its visual mesh) and all sites. Without this, two propeller
blades show at the left and right image edge. They move with the camera, as the robot of Task 7 does.
"""

from __future__ import annotations

import mujoco
import numpy as np

from integrations.drone_mujoco.scene import course as C

VARIANTS = ("plain", "textured")
HALL_LO = np.array([-12.0, -4.5, 0.0])  # hall interior, m: the course runs from x = 0 to x = -8
HALL_HI = np.array([4.0, 4.5, 5.0])
ZNEAR_M = 0.05  # near clip plane in metres, the same for both variants
TEXTURE_SIZE = 1024  # texels on one side
TEXTURE_TILE_M = 4.0  # one texture tile covers 4 m x 4 m
X2_VISUAL_GROUP = 2  # the Menagerie X2 puts its visual mesh in group 2 (x2.xml, class "visual")


def noise_texture(size: int = TEXTURE_SIZE, seed: int = 0, tint=(1.0, 1.0, 1.0)) -> np.ndarray:
    """An RGB texture (size, size, 3) uint8: grey noise at four scales, a weak colour noise, small dots.

    The scales are 1/2, 1/8, 1/32 and 1/128 of the tile. On a tile of 4 m, that gives blobs from 2 m down to 3 cm.
    The dark and bright dots give corners for a feature tracker. The noise wraps around, so tiles join without a seam.
    """
    rng = np.random.default_rng(seed)
    grey = np.zeros((size, size, 1))
    for cells, amp in ((2, 0.35), (8, 0.3), (32, 0.25), (128, 0.2)):
        grey += amp * _upsample_periodic(rng.uniform(-1.0, 1.0, (cells, cells, 1)), size)
    colour = _upsample_periodic(rng.uniform(-1.0, 1.0, (8, 8, 3)), size)
    img = 0.5 + 0.4 * grey / np.max(np.abs(grey)) + 0.1 * colour
    n_dots = size * size // 400
    ys, xs = rng.integers(0, size, n_dots), rng.integers(0, size, n_dots)
    r = rng.integers(1, 4, n_dots)
    val = rng.choice([0.05, 0.95], n_dots)
    for y, x, rr, v in zip(ys, xs, r, val):
        img[max(0, y - rr) : y + rr, max(0, x - rr) : x + rr] = v
    img = np.clip(img * np.asarray(tint)[None, None, :], 0.0, 1.0)
    return (img * 255).astype(np.uint8)


def _upsample_periodic(grid: np.ndarray, size: int) -> np.ndarray:
    """Bilinear upsampling of a periodic grid (c, c, 3) to (size, size, 3)."""
    c = grid.shape[0]
    pos = np.arange(size) * c / size
    i0 = np.floor(pos).astype(int) % c
    i1 = (i0 + 1) % c
    w = (pos - np.floor(pos))[:, None]
    rows = grid[i0] * (1 - w)[:, :, None] + grid[i1] * w[:, :, None]  # (size, c, 3)
    cols = rows[:, i0] * (1 - w.T)[:, :, None] + rows[:, i1] * w.T[:, :, None]
    return cols


def _add_texture(spec, name: str, rgb: np.ndarray) -> None:
    tex = spec.add_texture()
    tex.name = name
    tex.type = mujoco.mjtTexture.mjTEXTURE_2D
    tex.width, tex.height = rgb.shape[1], rgb.shape[0]
    tex.nchannel = 3
    tex.data = rgb.tobytes()


def _add_material(spec, name: str, texture: str, repeat: float) -> None:
    mat = spec.add_material()
    mat.name = name
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = texture
    mat.texuniform = True
    mat.texrepeat = [repeat, repeat]
    mat.reflectance = 0.0


def _add_walls(spec, material: str) -> None:
    """Four textured planes around the hall, each facing inwards. A plane takes the 2D texture without stretch."""
    lo, hi = HALL_LO, HALL_HI
    mid, half = (lo + hi) / 2.0, (hi - lo) / 2.0
    up = (0.0, 0.0, 1.0)
    walls = {  # name: (centre, local x axis, half size along local x)
        "wall_xneg": ((lo[0], mid[1], mid[2]), (0.0, 1.0, 0.0), half[1]),
        "wall_xpos": ((hi[0], mid[1], mid[2]), (0.0, -1.0, 0.0), half[1]),
        "wall_yneg": ((mid[0], lo[1], mid[2]), (-1.0, 0.0, 0.0), half[0]),
        "wall_ypos": ((mid[0], hi[1], mid[2]), (1.0, 0.0, 0.0), half[0]),
    }
    for name, (pos, x_axis, half_x) in walls.items():
        g = spec.worldbody.add_geom()
        g.name = name
        g.type = mujoco.mjtGeom.mjGEOM_PLANE
        g.pos = list(pos)
        g.quat = list(C.xyaxes_to_quat((*x_axis, *up)))  # normal = x_axis cross up: into the hall
        g.size = [half_x, half[2], 0.5]
        g.material = material
        g.contype = 0
        g.conaffinity = 0


def build_render_model(variant: str, layout: list[dict]) -> mujoco.MjModel:
    """The course with the gates of `layout` and the look of `variant`. For rendering only (no physics change)."""
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}, not {variant!r}")
    spec = C.build_course_spec(layout=layout)
    if variant == "textured":
        repeat = 1.0 / TEXTURE_TILE_M  # texuniform: repeats per metre
        _add_texture(spec, "floor_noise", noise_texture(seed=1, tint=(0.95, 0.85, 0.7)))
        _add_texture(spec, "wall_noise", noise_texture(seed=2, tint=(0.7, 0.85, 1.0)))
        _add_material(spec, "floor_noise", "floor_noise", repeat)
        _add_material(spec, "wall_noise", "wall_noise", repeat)
        floor = spec.geom("floor") if hasattr(spec, "geom") else spec.find_geom("floor")
        floor.material = "floor_noise"
        _add_walls(spec, "wall_noise")
    model = spec.compile()
    model.vis.map.znear = ZNEAR_M / model.stat.extent  # the walls enlarge the extent, and znear scales with it
    return model


def zfar_m(model: mujoco.MjModel) -> float:
    """Far clip plane in metres. The depth render returns this value for the sky."""
    return float(model.vis.map.zfar * model.stat.extent)


def scene_option() -> mujoco.MjvOption:
    """Render option: hide the X2 visual mesh (group 2) and all sites."""
    opt = mujoco.MjvOption()
    opt.geomgroup[X2_VISUAL_GROUP] = 0
    opt.sitegroup[:] = 0
    return opt
