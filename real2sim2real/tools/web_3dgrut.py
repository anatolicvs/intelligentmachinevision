"""The Interactive Playground of 3DGRUT (threedgrut_playground) in the browser, on a splat of the testbed.

Upstream ships two front ends for one ray-tracing engine: a desktop window with all controls (playground.py, it needs
a screen on the GPU machine) and a bare web viewer. This tool adds the main controls to the web viewer: put a glass,
mirror or solid object into the scan, drag it, change its size and glass index, and swap the lens for a fisheye.

Runs in the environment `artifixer` (container), with the packages of envs/artifixer_notebook.sh:

    python -m real2sim2real.tools.web_3dgrut SCENE/recon/recon.3dgrut/ckpt_last.pt --view view.json --shots OUT --port 8081

view.json: {"camera_to_world": 4 x 4 (OpenCV axes), "fov_y": radians, "width", "height", "ball": [x, y, z], "ball_size",
"up": "+z"}. --shots writes OUT/plain.png, mirror.png, glass.png and fisheye.png. --meshes adds the .obj and .glb files of a folder. --port then serves the viewer until the process ends.

The GPU needs ray-tracing cores (RTX and L cards). Without them the ray tracer draws black pictures, so the tool stops.
Upstream detail: the engine expects the matrix from world to camera in OpenGL axes, but the viewer passes the
opposite one. `view_matrix` below replaces that one function (threedgrut_playground/viser_gui.py, get_c2w).
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
GRUT = REPO / "third_party" / "3DGRUT-ArtiFixer"
TO_GL = np.diag([1.0, -1.0, -1.0, 1.0])  # OpenCV camera axes to OpenGL camera axes
NEAR = 0.05  # metres: rays start here. Large faint Gaussians can hang right in front of a camera; the rasterizer that trained the room skips near ones too


def view_matrix(camera_to_world: np.ndarray) -> np.ndarray:
    return np.linalg.inv(np.asarray(camera_to_world, float) @ TO_GL).astype(np.float32)


def bend(o, d, centre, radius: float, index: float | None):
    """Rays o + t d against one ball. Glass (INDEX) bends them twice by Snell's law, a mirror (None) throws them back.

    Returns: distance to the ball (infinite: missed), and origin and direction of the ray that goes on.
    """
    import torch
    dot = lambda a, b: (a * b).sum(-1, keepdim=True)

    def snell(d, n, ratio):                                    # n points against d
        c = -dot(d, n)
        k = 1 - ratio ** 2 * (1 - c ** 2)
        return ratio * d + (ratio * c - k.clamp_min(0).sqrt()) * n
    d = torch.nn.functional.normalize(d, dim=-1)
    m = o - centre
    b = dot(m, d)
    root = b ** 2 - dot(m, m) + radius ** 2
    t = -b - root.clamp_min(0).sqrt()
    hit = (root > 0) & (t > 0)
    p = o + t * d
    n = (p - centre) / radius
    if index is None:
        p2, d2 = p, d - 2 * dot(d, n) * n
    else:
        inside = snell(d, n, 1 / index)
        p2 = p - 2 * dot(p - centre, inside) * inside          # the chord through the ball
        d2 = snell(inside, -(p2 - centre) / radius, index)
    return torch.where(hit, t, torch.inf), torch.where(hit, p2, o), torch.where(hit, d2, d)


def trace_balls(engine, kinds) -> None:
    """Draw glass and mirror balls with `bend` and two passes of the ray tracer of the 3D Gaussians.

    Upstream adds the light of the Gaussians again at every bounce, so its glass ball is a white disc.
    Scenes with other objects keep the renderer of upstream. All rays start NEAR in front of the camera.
    """
    upstream = engine._render_playground_hybrid

    def render(o, d):
        import torch
        d = torch.nn.functional.normalize(d, dim=-1)
        o = o + NEAR * d
        balls = list(engine.primitives.objects.values())
        plain = lambda x: x.geometry_type == "Sphere" and x.primitive_type in (kinds.GLASS, kinds.MIRROR)
        if not balls or not all(plain(x) for x in balls):
            return upstream(o, d)
        first = engine.scene_mog.trace(rays_o=o, rays_d=d)
        near, o2, d2 = torch.full_like(o[..., :1], torch.inf), o, d
        for x in balls:
            t = x.transform
            r = float(t.sx) * float(x.vertices.norm(dim=-1).max())        # the mesh of the ball, before its size
            far, p, q = bend(o, d, torch.tensor([t.tx, t.ty, t.tz], dtype=o.dtype, device=o.device).float(), r,
                             float(x.refractive_index) if x.primitive_type == kinds.GLASS else None)
            closer = far < near
            near, o2, d2 = torch.where(closer, far, near), torch.where(closer, p, o2), torch.where(closer, q, d2)
        front = torch.isfinite(near) & (near < first["pred_dist"].reshape(near.shape) + 0.02)
        second = engine.scene_mog.trace(rays_o=o2.contiguous(), rays_d=d2.contiguous())
        return {**first, **{k: torch.where(front, second[k], first[k]) for k in ("pred_rgb", "pred_opacity")}}
    engine._render_playground_hybrid = render


def add_controls(viewer, engine, kinds, ball: list[float], size: float):
    """The Playground panel. A click only notes the work; the loop of the main thread does it, because OptiX runs there."""
    gui, todo, handles = viewer.server.gui, queue.Queue(), {}

    def changed():
        engine.primitives.recompute_stacked_buffers()
        engine.primitives.rebuild_bvh_if_needed(True, True)
        viewer.need_update = True

    def add(shape: str, material: str, place=ball):
        before = set(engine.primitives.objects)
        engine.primitives.add_primitive(shape, kinds[material.upper()], "cuda")
        name = (set(engine.primitives.objects) - before).pop()
        t = engine.primitives.objects[name].transform
        t.tx, t.ty, t.tz = place
        if shape == "Sphere":
            t.sx = t.sy = t.sz = size
        handles[name] = handle = viewer.server.scene.add_transform_controls(f"/{name}", scale=2 * size, position=place, disable_rotations=True)

        def move():
            t.tx, t.ty, t.tz = (float(x) for x in handle.position)
            changed()
        handle.on_update(lambda _: todo.put(move))
        changed()

    def resize(factor: float):
        for o in list(engine.primitives.objects.values())[-1:]:
            o.transform.sx, o.transform.sy, o.transform.sz = (factor * s for s in (o.transform.sx, o.transform.sy, o.transform.sz))
        changed()

    def bend(index: float):
        for o in engine.primitives.objects.values():
            o.refractive_index = index
            o.refractive_index_tensor[:] = index
        changed()

    def remove():
        if handles:
            name, handle = handles.popitem()
            handle.remove()
            engine.primitives.remove_primitive(name)
            viewer.need_update = True

    def lens(kind: str):
        engine.camera_type = kind
        viewer.need_update = True

    with gui.add_folder("Playground"):
        shape = gui.add_dropdown("Object", sorted(engine.primitives.assets), initial_value="Sphere")
        material = gui.add_dropdown("Material", ["Mirror", "Glass", "Diffuse"])
        gui.add_button("Add object").on_click(lambda _: todo.put(lambda: add(shape.value, material.value)))
        gui.add_button("Larger").on_click(lambda _: todo.put(lambda: resize(1.25)))
        gui.add_button("Smaller").on_click(lambda _: todo.put(lambda: resize(0.8)))
        gui.add_button("Remove last").on_click(lambda _: todo.put(remove))
        glass = gui.add_slider("Glass index", 1.0, 2.0, 0.01, 1.5)
        glass.on_update(lambda _: todo.put(lambda: bend(glass.value)))
        camera = gui.add_dropdown("Lens", ["Pinhole", "Fisheye"])
        camera.on_update(lambda _: todo.put(lambda: lens(camera.value)))
    add("Sphere", "Mirror")
    return todo


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--view", type=Path, required=True)
    ap.add_argument("--shots", type=Path)
    ap.add_argument("--meshes", type=Path, help="folder with .obj or .glb files to choose from")
    ap.add_argument("--port", type=int, help="serve the web viewer on this port of the local machine")
    a = ap.parse_args(argv)
    a.checkpoint, a.shots = a.checkpoint.resolve(), a.shots.resolve() if a.shots else None  # the tool changes its folder below
    view = json.loads(a.view.read_text())
    T, w, h = np.array(view["camera_to_world"], float), int(view["width"]), int(view["height"])
    sys.path[:0] = [str(GRUT)]
    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    for name in ("WARP_CACHE_PATH", "XDG_CACHE_HOME", "MPLCONFIGDIR"):  # the container has no home folder
        os.environ.setdefault(name, str(a.view.resolve().parent / "viewer_cache"))
    import slangtorch  # the ray tracer compiles with the slangc of this package, not with the newer one of the container
    os.environ["PATH"] = f"{Path(slangtorch.__file__).parent / 'bin'}:{os.environ['PATH']}"
    meshes = {p.stem.replace("_", " ").capitalize(): str(p.resolve()) for p in sorted(a.meshes.glob("*.[og][bl][jb]"))} if a.meshes else {}
    os.chdir(GRUT)
    import torch
    from kaolin.render.camera import Camera
    from PIL import Image
    from threedgrut_playground.engine import Engine3DGRUT, OptixPrimitiveTypes
    assets = str(GRUT / "threedgrut_playground" / "assets")
    engine = Engine3DGRUT(gs_object=str(a.checkpoint), mesh_assets_folder=assets, envmap_assets_folder=assets,
                          default_config="apps/colmap_3dgrt.yaml")
    engine.primitives.assets.update(meshes)
    fisheye = engine._raygen_fisheye

    def turned_fisheye(camera, jitter=None):
        """Upstream leaves the fisheye rays in the axes of the camera; turn them into the world."""
        rays = fisheye(camera, jitter)
        to_world = torch.linalg.inv(camera.view_matrix()[0])[:3, :3] @ torch.diag(torch.tensor([1.0, -1.0, -1.0], device=camera.device))
        rays.rays_dir = rays.rays_dir @ to_world.T.to(rays.rays_dir)
        return rays
    engine._raygen_fisheye = turned_fisheye
    trace_balls(engine, OptixPrimitiveTypes)

    def put_ball(kind: str | None) -> None:
        for name in list(engine.primitives.objects):
            engine.primitives.remove_primitive(name)
        if kind:
            engine.primitives.add_primitive("Sphere", getattr(OptixPrimitiveTypes, kind), "cuda")
            t = next(iter(engine.primitives.objects.values())).transform
            t.tx, t.ty, t.tz = view["ball"]
            t.sx = t.sy = t.sz = view["ball_size"]
            engine.primitives.recompute_stacked_buffers()
        engine.primitives.rebuild_bvh_if_needed(True, True)

    def trace(fov: float = view["fov_y"]) -> np.ndarray:
        cam = Camera.from_args(view_matrix=view_matrix(T), fov=fov, width=w, height=h, near=0.02, far=100.0,
                               dtype=torch.float32, device="cuda")
        with torch.no_grad():
            return (engine.render_pass(cam, is_first_pass=True)["rgb"][0].clamp(0, 1) * 255).byte().cpu().numpy()

    pictures = {}
    for kind in (None, "GLASS", "MIRROR"):
        put_ball(kind)
        pictures[(kind or "plain").lower()] = trace()
    put_ball(None)
    engine.camera_type = "Fisheye"
    pictures["fisheye"] = trace(np.radians(150))
    engine.camera_type = "Pinhole"
    if pictures["plain"].mean() < 2:
        raise SystemExit(f"The ray tracer draws black pictures on {torch.cuda.get_device_name(0)}. "
                         "It needs a GPU with ray-tracing cores, for example an RTX A6000 or an L40S.")
    if a.shots:
        a.shots.mkdir(parents=True, exist_ok=True)
        for name, rgb in pictures.items():
            Image.fromarray(rgb).save(a.shots / f"{name}.png")
    print(f"[web_3dgrut] pictures ready, rays traced on {torch.cuda.get_device_name(0)}", flush=True)
    if not a.port:
        return 0

    from threedgrut_playground import viser_gui
    from viser import transforms as vtf

    def from_viser(camera):
        c2w = np.eye(4)
        c2w[:3, :3], c2w[:3, 3] = vtf.SO3(np.asarray(camera.wxyz)).as_matrix(), camera.position
        return view_matrix(c2w)

    viser_gui.get_c2w = from_viser
    open_server = viser_gui.viser.ViserServer
    viser_gui.viser.ViserServer = lambda **kw: open_server(host="127.0.0.1", **kw)  # upstream listens on every network
    viewer = viser_gui.ViserViewer(viewer_ip_port=a.port, engine=engine, target_fps=20.0)  # it removes the ball
    todo = add_controls(viewer, engine, OptixPrimitiveTypes, view["ball"], view["ball_size"])
    viewer.server.scene.set_up_direction(view.get("up", "+z"))

    @viewer.server.on_client_connect
    def begin_at_the_view(client):
        with client.atomic():
            client.camera.wxyz = vtf.SO3.from_matrix(T[:3, :3]).wxyz
            client.camera.position = T[:3, 3]
            client.camera.fov = view["fov_y"]
        for wait in (0.5, 2.0):  # the first pose of a new browser arrives late
            threading.Timer(wait, lambda: setattr(viewer, "need_update", True)).start()

    print(f"[web_3dgrut] open http://localhost:{a.port}", flush=True)
    while True:
        while not todo.empty():
            todo.get()()
        viewer.update()
        time.sleep(0.02)


if __name__ == "__main__":
    sys.exit(main())
