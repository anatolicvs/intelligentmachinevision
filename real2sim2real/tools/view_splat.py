"""Web viewer for the splats of the testbed: a viser server that renders the splat at the browser camera.

It opens a gsplat PLY (recon.gsplat), a 3DGRUT checkpoint (`ckpt_last.pt`), an npz of
core/gaussian_data.py, or a scene folder (the splat of its selected recon plugin and the recon cameras).
The browser needs no GPU: the server renders each frame and sends it as a JPEG. On a cluster, forward the
port from your laptop: `ssh -L 8080:GPU_NODE:8080 LOGIN_HOST`, then open http://localhost:8080.

    # gsplat renderer (viewer environment, real2sim2real/envs/viewer.sh)
    $IMV_DATA/real2sim2real/envs/viewer/bin/python -m real2sim2real.tools.view_splat \
        $IMV_DATA/real2sim2real/scenes/kitchen_vggt --port 8080
    # watch a file that a training run rewrites: reload when it changes
    ... -m real2sim2real.tools.view_splat RUN/ckpt_last.pt --watch 5

Backends: `gsplat` (EWA splatting, any splat; a 3DGRT checkpoint with kernel degree 4 is drawn as Gaussians)
and `3dgrut` (the renderer of the checkpoint itself; needs the 3DGRUT environment, for example the
ArtiFixer container). Camera conventions: viser and gsplat use OpenCV camera axes (x right, y down,
z forward); the scene world of the testbed is +Z up.
"""
from __future__ import annotations

import argparse
import math
import threading
import time
from pathlib import Path

import numpy as np

from real2sim2real.core import gaussian_data as GD


def quat_wxyz_from_matrix(R: np.ndarray) -> np.ndarray:
    from real2sim2real.plugins.export_isaac import quat_wxyz_from_matrix as q
    return q(R)


def intrinsics_from_fov(fov_y: float, width: int, height: int) -> np.ndarray:
    """Pinhole K with vertical field of view fov_y (radians), principal point at the image centre.

    gsplat convention: pixel j covers [j, j + 1) in K coordinates, so the centre is (width / 2, height / 2).
    """
    f = 0.5 * height / math.tan(0.5 * fov_y)
    return np.array([[f, 0.0, 0.5 * width], [0.0, f, 0.5 * height], [0.0, 0.0, 1.0]])


def camera_to_world(wxyz, position) -> np.ndarray:
    """4 x 4 world-from-camera matrix of a viser camera (OpenCV axes)."""
    w, x, y, z = np.asarray(wxyz, float) / np.linalg.norm(wxyz)
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                  [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                  [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, np.asarray(position, float)
    return T


class GsplatRenderer:
    """EWA splatting with gsplat. Keeps the activated tensors on the GPU."""

    name = "gsplat"

    def __init__(self, device: str = "cuda"):
        import torch
        self.torch, self.device, self.data = torch, torch.device(device), None

    def load(self, g: GD.GaussianData) -> None:
        t = lambda x: self.torch.as_tensor(np.ascontiguousarray(x), dtype=self.torch.float32, device=self.device)  # noqa: E731
        self.data = (t(g.means), t(g.unit_quats()), t(g.scales()), t(g.opacities()), t(g.sh), g.sh_degree)

    def render(self, T_wc: np.ndarray, K: np.ndarray, width: int, height: int, sh_degree: int | None = None) -> np.ndarray:
        from gsplat import rasterization
        means, quats, scales, opac, sh, deg = self.data
        view = self.torch.as_tensor(np.linalg.inv(T_wc)[None], dtype=self.torch.float32, device=self.device)
        Ks = self.torch.as_tensor(K[None], dtype=self.torch.float32, device=self.device)
        with self.torch.no_grad():
            rgb, _, _ = rasterization(means, quats, scales, opac, sh, view, Ks, width, height,
                                      sh_degree=deg if sh_degree is None else min(sh_degree, deg), packed=False)
        return (rgb[0].clamp(0, 1) * 255).to(self.torch.uint8).cpu().numpy()


class ThreeDGRUTRenderer:
    """The renderer of a 3DGRUT model (3DGUT or 3DGRT), as the polyscope GUI calls it (threedgrut/utils/gui.py:147-196)."""

    name = "3dgrut"

    def __init__(self, model=None, checkpoint: str | Path | None = None):
        import torch
        self.torch, self.model, self.checkpoint = torch, model, checkpoint

    def load(self, g=None) -> None:
        """Read the checkpoint from the disk. The live model of a training run stays as it is."""
        if self.checkpoint is None:
            return
        from threedgrut.model.model import MixtureOfGaussians
        ck = self.torch.load(str(self.checkpoint), weights_only=False)
        self.model = MixtureOfGaussians(ck["config"])
        self.model.init_from_checkpoint(ck, setup_optimizer=False)
        self.model.build_acc()

    def render(self, T_wc: np.ndarray, K: np.ndarray, width: int, height: int, sh_degree: int | None = None) -> np.ndarray:
        from threedgrut.datasets.protocols import Batch
        from threedgrut.datasets.utils import DEFAULT_DEVICE
        torch = self.torch
        u, v = torch.meshgrid(torch.arange(width, device=DEFAULT_DEVICE, dtype=torch.float32),
                              torch.arange(height, device=DEFAULT_DEVICE, dtype=torch.float32), indexing="xy")
        # Pixel centres at u + 0.5, as gui.py:166-167 builds the rays (gsplat convention of K).
        d = torch.stack(((u + 0.5 - float(K[0, 2])) / float(K[0, 0]), (v + 0.5 - float(K[1, 2])) / float(K[1, 1]),
                         torch.ones_like(u)), -1)
        d = torch.nn.functional.normalize(d, dim=-1)[None]
        batch = Batch(intrinsics=[float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])],
                      T_to_world=torch.as_tensor(T_wc[None], dtype=torch.float32),
                      rays_ori=torch.zeros_like(d), rays_dir=d)
        with torch.no_grad():
            out = self.model(batch, train=False)
        return (out["pred_rgb"][0].clamp(0, 1) * 255).to(torch.uint8).cpu().numpy()


def scene_splat_and_cameras(path: Path) -> tuple[Path, dict | None]:
    """A splat file, or the splat and the cameras of the selected recon plugin of a scene folder."""
    if path.is_dir() and (path / "manifest.json").exists():
        from real2sim2real.core.bundle import SceneBundle
        from real2sim2real.plugins.poses import read_cameras
        recon = SceneBundle(path).stage_dir("recon")
        splat = GD.find_splat(recon)
        if splat is None:
            raise FileNotFoundError(f"no splat in {recon}")
        cams = read_cameras(recon / "cameras.json") if (recon / "cameras.json").exists() else None
        return splat, cams
    if path.is_dir():
        splat = GD.find_splat(path)
        if splat is None:
            raise FileNotFoundError(f"no splat in {path}")
        return splat, None
    return path, None


class SplatViewer:
    """viser server: one render for each changed client camera, a file watch, the recon cameras as frustums."""

    def __init__(self, renderer, port: int = 8080, host: str = "0.0.0.0", title: str = "splat",
                 cameras: dict | None = None, up: str = "+z", max_side: int = 1280):
        import viser
        self.viser, self.renderer, self.cameras = viser, renderer, cameras
        self.server = viser.ViserServer(host=host, port=port, label=title)
        self.server.scene.set_up_direction(up)
        self.lock = threading.Lock()
        self.dirty: set[int] = set()
        self.last_ms = float("nan")
        gui = self.server.gui
        self.res = gui.add_slider("Long side (px)", min=256, max=max_side, step=32, initial_value=min(960, max_side))
        self.sh = gui.add_slider("SH degree", min=0, max=3, step=1, initial_value=3, disabled=renderer.name == "3dgrut")  # 3DGRUT draws with the degree of its model
        self.info = gui.add_markdown("loading")
        self.res.on_update(lambda _: self.mark_all())
        self.sh.on_update(lambda _: self.mark_all())
        if cameras is not None:
            names = [f["image"] for f in cameras["frames"]]
            self.view = gui.add_dropdown("Go to recon camera", options=["(free)"] + names, initial_value="(free)")
            self.view.on_update(lambda _: self.goto_camera(self.view.value))
            self.add_frustums()
        self.server.on_client_connect(self.on_connect)

    def add_frustums(self) -> None:
        self.frustums = {}
        for i, f in enumerate(self.cameras["frames"]):
            T = np.linalg.inv(np.asarray(f["camera_from_world"], float))
            fov = 2 * math.atan(0.5 * f["height"] / f["fy"])
            self.frustums[f["image"]] = self.server.scene.add_camera_frustum(
                f"/recon_cameras/{i:03d}", fov=fov, aspect=f["width"] / f["height"], scale=0.03, line_width=1.0,
                wxyz=quat_wxyz_from_matrix(T[:3, :3]), position=T[:3, 3], color=(219, 106, 42), visible=False)
        show = self.server.gui.add_checkbox("Show recon cameras", initial_value=False)

        def toggle(_):
            for handle in self.frustums.values():
                handle.visible = show.value
        show.on_update(toggle)

    def _place(self, client, f: dict, back_m: float = 0.0) -> None:
        """Put a client camera at a recon camera, moved back_m metres backwards along its view axis."""
        T = np.linalg.inv(np.asarray(f["camera_from_world"], float))
        with client.atomic():
            client.camera.wxyz = quat_wxyz_from_matrix(T[:3, :3])
            client.camera.position = T[:3, 3] - back_m * T[:3, 2]
            client.camera.fov = 2 * math.atan(0.5 * f["height"] / f["fy"])

    def goto_camera(self, image: str) -> None:
        f = next((f for f in self.cameras["frames"] if f["image"] == image), None)
        for name, handle in self.frustums.items():      # the frustum of the chosen camera would fill the view
            if name == image:
                handle.visible = False
        if f is None:
            return
        for client in self.server.get_clients().values():
            self._place(client, f)
        self.mark_all()

    def on_connect(self, client) -> None:
        if self.cameras is not None and self.cameras["frames"]:
            self._place(client, self.cameras["frames"][0], back_m=0.4)
        client.camera.on_update(lambda _: self.mark(client.client_id))
        self.mark(client.client_id)

    def mark(self, cid: int) -> None:
        with self.lock:
            self.dirty.add(cid)

    def mark_all(self) -> None:
        with self.lock:
            self.dirty.update(self.server.get_clients().keys())

    def set_info(self, text: str) -> None:
        self.info.content = text

    def render_pending(self) -> int:
        """Render every client whose camera changed. Returns the number of frames sent."""
        with self.lock:
            todo, self.dirty = self.dirty, set()
        clients = self.server.get_clients()
        sent = 0
        for cid in todo:
            client = clients.get(cid)
            if client is None:
                continue
            cam = client.camera
            long_side = int(self.res.value)
            w, h = (long_side, max(16, int(long_side / cam.aspect))) if cam.aspect >= 1 else \
                (max(16, int(long_side * cam.aspect)), long_side)
            K = intrinsics_from_fov(cam.fov, w, h)
            t = time.perf_counter()
            img = self.renderer.render(camera_to_world(cam.wxyz, cam.position), K, w, h, int(self.sh.value))
            self.last_ms = 1000 * (time.perf_counter() - t)
            client.scene.set_background_image(img, format="jpeg", jpeg_quality=90)
            sent += 1
        return sent


def bench(renderer, splat: Path, cams: dict, out: Path, repeats: int = 5) -> int:
    """Frame time of the viewer renderer at the recon cameras (median of `repeats` after one warm-up render)."""
    import json
    import subprocess

    from real2sim2real.core.registry import REPO_DIR
    g = GD.load(splat)
    renderer.load(g)
    rows = []
    for f in cams["frames"]:
        T = np.linalg.inv(np.asarray(f["camera_from_world"], float))
        K = np.array([[f["fx"], 0, f["cx"]], [0, f["fy"], f["cy"]], [0, 0, 1.0]])
        renderer.render(T, K, f["width"], f["height"])
        times = []
        for _ in range(repeats):
            renderer.torch.cuda.synchronize()
            t = time.perf_counter()
            renderer.render(T, K, f["width"], f["height"])
            renderer.torch.cuda.synchronize()
            times.append(1000 * (time.perf_counter() - t))
        rows.append({"image": f["image"], "size": [f["width"], f["height"]], "ms": float(np.median(times))})
    ms = [r["ms"] for r in rows]
    commit = subprocess.run(["git", "-C", str(REPO_DIR), "rev-parse", "--short=12", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    result = {"kind": "view_splat_bench", "splat": splat.name, "backend": renderer.name, "gaussians": g.n,
              "sh_degree": g.sh_degree, "gpu": renderer.torch.cuda.get_device_name(0), "commit": commit,
              "frames": len(rows), "ms_median": float(np.median(ms)), "ms_max": float(np.max(ms)),
              "note": "frame time includes the copy of the image to the host; not the JPEG encoding", "rows": rows}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({k: result[k] for k in ("gpu", "gaussians", "frames", "ms_median", "ms_max")}))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("path", type=Path, help="splat file (.ply, .pt, .npz) or scene folder")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--backend", choices=["gsplat", "3dgrut"], default="gsplat")
    ap.add_argument("--watch", type=float, default=0.0, help="seconds between checks for a changed file; 0: off")
    ap.add_argument("--up", default="+z", help="world up direction of the splat, for example +z or -y")
    ap.add_argument("--bench", type=Path, default=None,
                    help="no server: time one render at each recon camera and write this JSON file")
    args = ap.parse_args(argv)
    splat, cams = scene_splat_and_cameras(args.path)
    renderer = GsplatRenderer() if args.backend == "gsplat" else ThreeDGRUTRenderer(checkpoint=splat)
    if args.bench is not None:
        return bench(renderer, splat, cams, args.bench)

    def load():
        g = GD.load(splat)
        renderer.load(g)
        return g, splat.stat().st_mtime

    g, mtime = load()
    viewer = SplatViewer(renderer, args.port, args.host, splat.name, cams, args.up)
    print(f"[view_splat] {splat} ({g.n} Gaussians, SH degree {g.sh_degree}) on port {args.port}", flush=True)
    last_check, loads = time.time(), 1
    while True:
        if args.watch > 0 and time.time() - last_check > args.watch:
            last_check = time.time()
            if splat.exists() and splat.stat().st_mtime != mtime:
                time.sleep(1.0)   # let the writer finish the file
                g, mtime = load()
                loads += 1
                viewer.mark_all()
        if viewer.render_pending():
            viewer.set_info(f"**{splat.name}**: {g.n:,} Gaussians, SH {g.sh_degree}, "
                            f"{renderer.name} {viewer.last_ms:.1f} ms, loads {loads}")
        time.sleep(0.01)


if __name__ == "__main__":
    raise SystemExit(main())
