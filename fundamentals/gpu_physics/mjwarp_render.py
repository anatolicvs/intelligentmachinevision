"""Lab 4: look at the worlds. MuJoCo Warp renders color and depth for all worlds on the GPU.

Plain words. A training run on a cluster has no screen. MuJoCo Warp has its own renderer:
it shoots one ray for each pixel and finds the first surface (ray casting). It needs no OpenGL.
The vision policy of the SO-101 gets its camera image from this renderer.

Three calls (source: third_party/mujoco_warp/mujoco_warp/_src/render_util.py:320, bvh.py, render.py:1493):

    rc = mjw.create_render_context(mjm, nworld=N, cam_res=(W, H), render_rgb=True, render_depth=True)
    mjw.refit_bvh(m, d, rc)    # update the search tree of the geometry after the state changed
    mjw.render(m, d, rc)       # all pixels of all cameras of all worlds

Depth is the distance along the optical axis of the camera, in meters (render.py:1288).

Run (from the repository root):

    pixi run -e gpusim python -m fundamentals.gpu_physics.mjwarp_render
"""

from __future__ import annotations

from pathlib import Path

import mujoco
import mujoco_warp as mjw
import numpy as np
import warp as wp

from fundamentals.gpu_physics import mjwarp_lab, so101
from fundamentals.gpu_physics.so101 import camera_pose, depth_by_ray_casting, intrinsics  # noqa: F401  (used by the labs)

FIGURES = Path(__file__).parent / "figures"


def render(model: mujoco.MjModel, qpos: np.ndarray, camera: str = so101.OVERVIEW_CAMERA,
           resolution: tuple[int, int] = (160, 120), device: str | None = None, max_depth: float = 2.0):
    """Render one camera in each world.

    `qpos` has one row for each world. Returns (rgb, depth):
    rgb has shape (nworld, height, width, 3) with values from 0 to 1;
    depth has shape (nworld, height, width) in meters. A value of 0 or `max_depth` is "no surface in range".
    """
    qpos = np.atleast_2d(np.asarray(qpos, dtype=np.float32))
    nworld = qpos.shape[0]
    width, height = resolution
    device = device or mjwarp_lab.default_device()
    cam = model.camera(camera).id
    with wp.ScopedDevice(device):
        m = mjw.put_model(model)
        d = mjw.make_data(model, nworld=nworld)
        d.qpos.assign(qpos)
        mjw.forward(m, d)  # positions of all bodies and cameras from the joint state
        rc = mjw.create_render_context(model, nworld=nworld, cam_res=resolution, render_rgb=True, render_depth=True)
        mjw.refit_bvh(m, d, rc)
        mjw.render(m, d, rc)
        rgb = wp.zeros((nworld, height, width), dtype=wp.vec3)
        depth = wp.zeros((nworld, height, width), dtype=float)
        mjw.get_rgb(rc, camera_index=cam, rgb_out=rgb)
        mjw.get_depth(rc, camera_index=cam, depth_scale=max_depth, depth_out=depth)  # values are depth / max_depth
        return np.clip(rgb.numpy(), 0.0, 1.0), depth.numpy() * max_depth


def tile(images: np.ndarray, columns: int) -> np.ndarray:
    """Put the images of all worlds into one grid image."""
    n = images.shape[0]
    rows = int(np.ceil(n / columns))
    pad = rows * columns - n
    if pad:
        images = np.concatenate([images, np.zeros((pad, *images.shape[1:]), dtype=images.dtype)])
    grid = images.reshape(rows, columns, *images.shape[1:])
    grid = np.swapaxes(grid, 1, 2)
    return grid.reshape(rows * images.shape[1], columns * images.shape[2], *images.shape[3:])


def animate_worlds(model: mujoco.MjModel, nworld: int = 16, steps: int = 240, every: int = 6,
                   resolution: tuple[int, int] = (160, 120), device: str | None = None, seed: int = 0) -> list[np.ndarray]:
    """Simulate `nworld` arms, each with its own command, and render a grid frame every `every` steps."""
    width, height = resolution
    device = device or mjwarp_lab.default_device()
    targets = so101.random_targets(model, nworld, spread=0.6, seed=seed).astype(np.float32)
    cam = model.camera(so101.OVERVIEW_CAMERA).id
    columns = int(np.ceil(np.sqrt(nworld)))
    frames = []
    with wp.ScopedDevice(device):
        m = mjw.put_model(model)
        d = mjw.put_data(model, mjwarp_lab.start_data(model, "free"), nworld=nworld, njmax=mjwarp_lab.PLAYGROUND_NJMAX)
        d.ctrl.assign(targets)
        rc = mjw.create_render_context(model, nworld=nworld, cam_res=resolution, render_rgb=True, render_depth=False)
        rgb = wp.zeros((nworld, height, width), dtype=wp.vec3)
        for step in range(steps + 1):
            if step % every == 0:
                mjw.refit_bvh(m, d, rc)
                mjw.render(m, d, rc)
                mjw.get_rgb(rc, camera_index=cam, rgb_out=rgb)
                frames.append((np.clip(tile(rgb.numpy(), columns), 0.0, 1.0) * 255).astype(np.uint8))
            mjw.step(m, d)
    return frames


def save_gif(frames: list[np.ndarray], path: Path, frame_ms: int = 60) -> None:
    from PIL import Image

    images = [Image.fromarray(frame).convert("P", palette=Image.ADAPTIVE, colors=96) for frame in frames]
    path.parent.mkdir(parents=True, exist_ok=True)
    images[0].save(path, save_all=True, append_images=images[1:], duration=frame_ms, loop=0, optimize=True)


def main() -> None:
    model = so101.load()
    device = mjwarp_lab.default_device()
    qpos0, _ = so101.home(model)
    resolution = (160, 120)

    rgb, depth = render(model, qpos0, so101.OVERVIEW_CAMERA, resolution, device)
    print(f"device {device}: rgb {rgb.shape}, depth {depth.shape}, depth from {depth[depth > 0].min():.3f} to {depth.max():.3f} m")

    cpu_depth = depth_by_ray_casting(model, qpos0, so101.OVERVIEW_CAMERA, resolution)
    difference = np.abs(cpu_depth - depth[0])
    print(f"GPU renderer against CPU ray casting: median difference {np.median(difference) * 1000:.3f} mm, "
          f"{(difference < 0.002).mean() * 100:.1f} % of the pixels agree within 2 mm")

    frames = animate_worlds(model, 16, 240, 6, resolution, device)
    save_gif(frames, FIGURES / "03_sixteen_worlds.gif")
    print(f"wrote {FIGURES / '03_sixteen_worlds.gif'} ({len(frames)} frames, {(FIGURES / '03_sixteen_worlds.gif').stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
