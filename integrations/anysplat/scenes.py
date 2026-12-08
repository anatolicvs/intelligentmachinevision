"""Ground-truth scenes for the AnySplat lesson: the X2 gate course, rendered in MuJoCo with known K, poses and depth.

Runs in the pixi environment `pora` (MuJoCo 4.0.1). Writes one .npz for each scene and camera path:
rgb (V, H, W, 3) uint8, depth (V, H, W) float32 in metres (planar z), T_wc (V, 4, 4) OpenCV camera-to-world,
K (3, 3) in pixels, plus the scene settings. The AnySplat environment reads these files; it needs no MuJoCo.

Scene parts:
* The course of the drone RL lesson (`integrations/drone_mujoco/scene/course.py`, public API
  `build_course_spec`): Skydio X2, three gates, Menagerie floor and sky.
* Optional texture (own procedural images): a floor without repeats and four walls. The plain Menagerie
  floor is a 0.2 m checker, a repetitive pattern.

Camera paths (all cameras look at the course, intrinsics from one fovy):
* `orbit`: a ring of cameras around the middle gate, looking at it (object-centric, wide baseline).
* `flythrough`: cameras along the track from the start to the finish, looking forward (-x) with small
  random turns; the view of the drone front camera.

Usage (from the repository root):
    pixi run --frozen -e pora python -m integrations.anysplat.scenes --out $IMV_DATA/anysplat/scenes --seeds 0 1
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco  # noqa: E402

from integrations.anysplat.geometry import MJ_TO_CV, look_at_cv  # noqa: E402
from integrations.drone_mujoco.scene import course  # noqa: E402

N_VIEWS = 40  # views per path; the experiment holds out 8 of them
HELD_OUT_EVERY = 5  # view i is held out when i % 5 == 2


def blob_texture(rng: np.random.Generator, size: int, n: int, r_min: float = 1 / 200, r_max: float = 1 / 25) -> np.ndarray:
    """An RGB image of random coloured ellipses on a random background: texture without a repeat.

    r_min, r_max: ellipse half axes as fractions of the image size.
    """
    img = np.empty((size, size, 3), np.uint8)
    img[:] = rng.integers(60, 200, 3)
    yy, xx = np.mgrid[0:size, 0:size]
    for _ in range(n):
        cx, cy = rng.uniform(0, size, 2)
        rx, ry = rng.uniform(size * r_min, size * r_max, 2)
        ang = rng.uniform(0, math.pi)
        c, s = math.cos(ang), math.sin(ang)
        x0, x1 = int(max(cx - 2 * max(rx, ry), 0)), int(min(cx + 2 * max(rx, ry), size))
        y0, y1 = int(max(cy - 2 * max(rx, ry), 0)), int(min(cy + 2 * max(rx, ry), size))
        if x1 <= x0 or y1 <= y0:
            continue
        dx, dy = xx[y0:y1, x0:x1] - cx, yy[y0:y1, x0:x1] - cy
        inside = ((c * dx + s * dy) / rx) ** 2 + ((-s * dx + c * dy) / ry) ** 2 <= 1.0
        img[y0:y1, x0:x1][inside] = rng.integers(0, 256, 3)
    return img


def _add_texture(spec: mujoco.MjSpec, name: str, img: np.ndarray) -> None:
    t = spec.add_texture()
    t.name = name
    t.type = mujoco.mjtTexture.mjTEXTURE_2D
    t.width, t.height = img.shape[1], img.shape[0]
    t.nchannel = 3
    t.data = img.tobytes()


def _add_material(spec: mujoco.MjSpec, name: str, texture: str, repeat=(1.0, 1.0)) -> None:
    m = spec.add_material()
    m.name = name
    tex = [""] * 10
    tex[int(mujoco.mjtTextureRole.mjTEXROLE_RGB)] = texture
    m.textures = tex
    m.texrepeat = list(repeat)
    m.texuniform = False
    m.specular = 0.1
    m.reflectance = 0.0


TEXTURES = {  # floor blobs (count, min and max radius as a fraction of the 16 m tile), wall blobs (count)
    "fine": ((30000, 1 / 500, 1 / 60), 2500),  # radius 3 cm to 27 cm
    "coarse": ((1500, 1 / 100, 1 / 20), 250),  # radius 16 cm to 80 cm
}
TAGS = {"fine": "tex", "coarse": "coarse", "none": "plain"}


def add_texture(spec: mujoco.MjSpec, seed: int, kind: str = "fine") -> None:
    """Replace the checker floor by one 16 m tile of blobs and add four textured walls around the course."""
    rng = np.random.default_rng(10_000 + seed)
    (n_floor, r_min, r_max), n_wall = TEXTURES[kind]
    _add_texture(spec, "imv_floor", blob_texture(rng, 2048, n_floor, r_min, r_max))
    floor = spec.material("groundplane")
    tex = [""] * 10
    tex[int(mujoco.mjtTextureRole.mjTEXROLE_RGB)] = "imv_floor"
    floor.textures = tex
    floor.texrepeat = [1.0 / 16.0, 1.0 / 16.0]
    floor.texuniform = True
    floor.reflectance = 0.0
    walls = [((-12.0, 0.0, 2.0), (0.1, 6.0, 2.0)), ((-4.0, 6.0, 2.0), (8.0, 0.1, 2.0)),
             ((-4.0, -6.0, 2.0), (8.0, 0.1, 2.0)), ((4.0, 0.0, 2.0), (0.1, 6.0, 2.0))]
    for i, (pos, size) in enumerate(walls):
        _add_texture(spec, f"imv_wall{i}", blob_texture(rng, 1024, n_wall, 1 / 200 * 2500 ** 0.5 / n_wall ** 0.5,
                                                         1 / 25 * 2500 ** 0.5 / n_wall ** 0.5))
        _add_material(spec, f"imv_wall_mat{i}", f"imv_wall{i}")
        g = spec.worldbody.add_geom()
        g.name = f"imv_wall{i}"
        g.type = mujoco.mjtGeom.mjGEOM_BOX
        g.pos = list(pos)
        g.size = list(size)
        g.material = f"imv_wall_mat{i}"
        g.contype = 0
        g.conaffinity = 0


def camera_path(kind: str, rng: np.random.Generator, layout: list[dict], n: int = N_VIEWS) -> np.ndarray:
    """OpenCV camera-to-world poses (n, 4, 4) of one path."""
    gates = np.array([g["pos"] for g in layout], float)
    poses = []
    if kind == "orbit":
        centre = gates[1]
        r = rng.uniform(2.6, 3.4)
        a0 = rng.uniform(0, 2 * math.pi)
        span = rng.uniform(0.75, 1.0) * 2 * math.pi  # most of a full circle
        for k in range(n):
            a = a0 + span * k / (n - 1)
            eye = centre + np.array([r * math.cos(a), r * math.sin(a), rng.uniform(0.4, 1.2)])
            target = centre + rng.normal(0, 0.15, 3)
            poses.append(look_at_cv(eye, target))
    elif kind == "flythrough":
        xs = np.linspace(-0.6, -9.5, n)  # starts in front of the X2 nose (x = -0.155 m)
        for x in xs:
            # Track centre line: piecewise linear through the gates, start (0, 0, 1) and finish (-8, 0, 1).
            way = np.vstack([[2.0, 0.0, 1.0], [0.0, 0.0, 1.0], gates, [-8.0, 0.0, 1.0], [-10.0, 0.0, 1.0]])
            order = np.argsort(-way[:, 0])
            way = way[order]
            y = np.interp(-x, -way[:, 0], way[:, 1])
            z = np.interp(-x, -way[:, 0], way[:, 2])
            eye = np.array([x, y, z]) + rng.normal(0, [0.0, 0.25, 0.15])
            yaw = math.radians(rng.normal(0, 12.0))
            pitch = math.radians(rng.normal(-5.0, 5.0))
            d = np.array([-math.cos(yaw) * math.cos(pitch), math.sin(yaw) * math.cos(pitch), math.sin(pitch)])
            poses.append(look_at_cv(eye, eye + d))
    else:
        raise ValueError(kind)
    return np.stack(poses)


def render_views(spec: mujoco.MjSpec, poses: np.ndarray, fovy: float, width: int, height: int):
    """RGB and depth for each pose; one MuJoCo camera per pose (world body, fixed)."""
    spec.visual.global_.offwidth = max(int(spec.visual.global_.offwidth), width)
    spec.visual.global_.offheight = max(int(spec.visual.global_.offheight), height)
    for i, T in enumerate(poses):
        cam = spec.worldbody.add_camera()
        cam.name = f"imv_view{i}"
        cam.pos = list(T[:3, 3])
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, (T[:3, :3] @ MJ_TO_CV).reshape(-1))
        cam.quat = list(q)
        cam.fovy = fovy
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    rgb = np.zeros((len(poses), height, width, 3), np.uint8)
    depth = np.zeros((len(poses), height, width), np.float32)
    check = np.zeros((len(poses), 4, 4))
    with mujoco.Renderer(model, height=height, width=width) as r:
        for i in range(len(poses)):
            cid = model.camera(f"imv_view{i}").id
            r.update_scene(data, camera=cid)
            rgb[i] = r.render()
            r.enable_depth_rendering()
            r.update_scene(data, camera=cid)
            depth[i] = r.render()
            r.disable_depth_rendering()
            check[i, :3, :3] = data.cam_xmat[cid].reshape(3, 3) @ MJ_TO_CV
            check[i, :3, 3] = data.cam_xpos[cid]
            check[i, 3, 3] = 1.0
    assert np.allclose(check, poses, atol=1e-6), "MuJoCo camera pose differs from the requested pose"
    return rgb, depth


def intrinsics(fovy: float, width: int, height: int) -> np.ndarray:
    """Pinhole K of a MuJoCo camera: square pixels, f = (H / 2) / tan(fovy / 2), centre (W / 2, H / 2)."""
    f = (height / 2.0) / math.tan(math.radians(fovy) / 2.0)
    return np.array([[f, 0.0, width / 2.0], [0.0, f, height / 2.0], [0.0, 0.0, 1.0]])


def make_scene(seed: int, path: str, texture: str, fovy: float, size: int, crop: tuple[int, int] | None = None,
               views: int = N_VIEWS) -> dict:
    """One scene: random gate layout (seed), one camera path of `views` cameras, texture "fine", "coarse" or
    "none". crop = (dx, dy) shifts the principal point."""
    rng = np.random.default_rng(seed)
    layout = course.gate_layout("random", True, seed)
    spec = course.build_course_spec(layout=layout)
    if texture != "none":
        add_texture(spec, seed, texture)
    poses = camera_path(path, rng, layout, views)
    if crop is None:
        rgb, depth = render_views(spec, poses, fovy, size, size)
        K = intrinsics(fovy, size, size)
    else:
        big = size + 2 * max(abs(crop[0]), abs(crop[1]))
        rgb, depth = render_views(spec, poses, fovy, big, big)
        K = intrinsics(fovy, big, big)
        x0 = (big - size) // 2 + crop[0]
        y0 = (big - size) // 2 + crop[1]
        rgb = rgb[:, y0:y0 + size, x0:x0 + size].copy()
        depth = depth[:, y0:y0 + size, x0:x0 + size].copy()
        K[0, 2] -= x0
        K[1, 2] -= y0
    return {"rgb": rgb, "depth": depth, "T_wc": poses, "K": K, "layout": json.dumps(layout, default=float),
            "seed": seed, "path": path, "textured": texture != "none", "texture": texture, "fovy": fovy,
            "crop": json.dumps(crop)}


def scene_name(seed: int, path: str, texture: str, crop) -> str:
    c = "" if crop is None else f"_pp{crop[0]}_{crop[1]}"
    return f"{path}_{TAGS[texture]}_s{seed}{c}"


def _job(args) -> str:
    out, seed, path, texture, fovy, size, crop, views = args
    name = scene_name(seed, path, texture, crop)
    f = Path(out) / f"{name}.npz"
    if not f.exists():
        np.savez_compressed(f, **make_scene(seed, path, texture, fovy, size, crop, views))
    return str(f)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(8)))
    ap.add_argument("--paths", nargs="+", default=["orbit", "flythrough"])
    ap.add_argument("--size", type=int, default=448)
    ap.add_argument("--plain", action="store_true", help="also render the untextured course")
    ap.add_argument("--coarse", action="store_true", help="also render the course with a coarse texture")
    ap.add_argument("--pp-shift", action="store_true", help="also render a crop with a shifted principal point")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--views", type=int, default=N_VIEWS, help="cameras per path; view i is held out if i % 5 == 2")
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    jobs = []
    for seed in a.seeds:
        for path in a.paths:
            fovy = 60.0 if path == "orbit" else 90.0
            jobs.append((a.out, seed, path, "fine", fovy, a.size, None, a.views))
            if a.coarse:
                jobs.append((a.out, seed, path, "coarse", fovy, a.size, None, a.views))
            if a.plain:
                jobs.append((a.out, seed, path, "none", fovy, a.size, None, a.views))
            if a.pp_shift and path == "orbit":
                jobs.append((a.out, seed, path, "fine", fovy, a.size, (40, -24), a.views))
    from multiprocessing import get_context

    with get_context("spawn").Pool(min(a.workers, len(jobs))) as pool:
        for f in pool.imap_unordered(_job, jobs):
            print(f, flush=True)


if __name__ == "__main__":
    main()
