"""A small textured MuJoCo room with exact cameras. Own geometry and own textures, no downloads.

The textures have the spectrum of natural pictures (amplitude 1 / frequency^1.2), and objects hide one another. The
file has the layout of integrations/anysplat/scenes.py (rgb, depth, T_wc, K), so `views.load_views` reads it.

    python -m perception.recosplat.room --out DIR --seeds 0 1 2 --views 80
"""

from __future__ import annotations

import argparse
import io
import math
import os
from pathlib import Path

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")

from integrations.anysplat.geometry import look_at_cv  # noqa: E402
from perception.recosplat.pose_gap import texture  # noqa: E402

FOVY = 60.0


def picture(seed: int, size: int, tint) -> bytes:
    """A PNG of smooth random colours. No part repeats, so a camera can find its place."""
    from PIL import Image

    img = np.stack([texture(size, seed=10 * seed + c, power=1.2) for c in range(3)], -1)
    img = np.clip(0.55 * img + 0.45 * np.asarray(tint) * (0.5 + img.mean(-1, keepdims=True)), 0, 1)
    buf = io.BytesIO()
    Image.fromarray((img * 255).round().astype(np.uint8)).save(buf, "PNG")
    return buf.getvalue()


def room(seed: int):
    """A floor of 8 m x 8 m, four walls and seven objects at random places around the centre."""
    import mujoco

    rng = np.random.default_rng(seed)
    tints = rng.uniform(0.1, 1.0, (12, 3))
    assets = {f"t{i}.png": picture(100 * seed + i, 1024 if i == 0 else 512, c) for i, c in enumerate(tints)}
    kind = ["2d"] * 5 + ["cube"] * 7
    tex = "".join(f'<texture name="t{i}" type="{k}" file="t{i}.png"/><material name="m{i}" texture="t{i}" '
                  f'specular="0.1" shininess="0.1"/>' for i, k in enumerate(kind))
    geoms = ['<geom type="box" size="4 4 .05" pos="0 0 -.05" material="m0"/>']
    for i, (x, y, sx, sy) in enumerate([(4, 0, .05, 4), (-4, 0, .05, 4), (0, 4, 4, .05), (0, -4, 4, .05)]):
        geoms.append(f'<geom type="box" size="{sx} {sy} 1.2" pos="{x} {y} 1.2" material="m{i + 1}"/>')
    for i in range(7):
        a, r = 2 * math.pi * i / 7 + rng.uniform(-0.2, 0.2), rng.uniform(0.3, 1.0)
        size = rng.uniform(0.12, 0.28, 3)
        shape = ("box", "cylinder", "sphere")[i % 3]
        h = size[2] if shape == "box" else size[1] if shape == "cylinder" else size[0]
        geoms.append(f'<geom type="{shape}" size="{size[0]:.3f} {size[1]:.3f} {size[2]:.3f}" '
                     f'pos="{r * math.cos(a):.3f} {r * math.sin(a):.3f} {h:.3f}" euler="0 0 {rng.uniform(0, 90):.1f}" '
                     f'material="m{i + 5}"/>')
    xml = (f'<mujoco><visual><global offwidth="448" offheight="448"/><quality offsamples="8"/></visual>'
           f'<asset>{tex}</asset><worldbody><light pos="0 0 4" directional="true" diffuse=".6 .6 .6"/>'
           f'<light pos="2 -2 3" diffuse=".3 .3 .3"/>{"".join(geoms)}<camera name="c" mode="fixed" fovy="{FOVY}"/>'
           f'</worldbody></mujoco>')
    return mujoco.MjModel.from_xml_string(xml, assets)


def orbit(views: int, seed: int) -> np.ndarray:
    """Camera-to-world poses on three quarters of a circle, with small height and aim noise."""
    rng = np.random.default_rng(1000 + seed)
    out = []
    for a in rng.uniform(0, 2 * math.pi) + 1.5 * math.pi * np.arange(views) / (views - 1):
        eye = [2.4 * math.cos(a), 2.4 * math.sin(a), 1.1 + 0.15 * math.sin(3 * a)]
        out.append(look_at_cv(eye, [0, 0, 0.2] + rng.normal(0, 0.03, 3)))
    return np.stack(out)


def render(model, poses: np.ndarray, side: int = 448) -> tuple[np.ndarray, np.ndarray]:
    """Colour (V, side, side, 3) and depth (V, side, side) of the room from camera-to-world poses (OpenCV axes)."""
    import mujoco

    data = mujoco.MjData(model)
    rgb = np.zeros((len(poses), side, side, 3), np.uint8)
    depth = np.zeros((len(poses), side, side), np.float32)
    with mujoco.Renderer(model, side, side) as r:
        for i, T in enumerate(poses):
            q = np.zeros(4)
            mujoco.mju_mat2Quat(q, (T[:3, :3] @ np.diag([1.0, -1.0, -1.0])).reshape(-1))
            model.cam_pos[0], model.cam_quat[0] = T[:3, 3], q
            mujoco.mj_forward(model, data)
            r.update_scene(data, camera="c")
            rgb[i] = r.render()
            r.enable_depth_rendering()
            depth[i] = r.render()
            r.disable_depth_rendering()
    return rgb, depth


def make(seed: int, views: int, side: int = 448) -> dict:
    poses = orbit(views, seed)
    rgb, depth = render(room(seed), poses, side)
    f = side / 2 / math.tan(math.radians(FOVY / 2))
    K = np.array([[f, 0, side / 2], [0, f, side / 2], [0, 0, 1.0]])
    return {"rgb": rgb, "depth": depth, "T_wc": poses, "K": K, "seed": seed, "path": "room", "texture": "natural"}


def write(job: tuple) -> str:
    out, seed, views = job
    f = Path(out) / f"room_s{seed}.npz"
    if not f.exists():
        np.savez_compressed(f, **make(seed, views))
    return f"{f.name}: {views} views, {f.stat().st_size / 1e6:.0f} MB"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--views", type=int, default=80)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    jobs = [(a.out, s, a.views) for s in a.seeds]
    if a.workers == 1:
        for job in jobs:
            print(write(job), flush=True)
        return
    from multiprocessing import get_context

    with get_context("spawn").Pool(min(a.workers, len(jobs))) as pool:
        for line in pool.imap(write, jobs):
            print(line, flush=True)


if __name__ == "__main__":
    main()
