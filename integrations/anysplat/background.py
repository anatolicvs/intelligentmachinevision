"""AnySplat as a background provider: a short image set in, a Gaussian scene out, renders at chosen camera poses.

Two parts:

* `AnySplatScene` (GPU, AnySplat venv). `from_images` runs one AnySplat forward pass on 2 to 64 images of one
  scene. The scene keeps the Gaussians, the predicted cameras (OpenCV convention, camera-to-world, first camera
  at the origin) and K. `render` draws the scene at any camera poses and any K with gsplat, with the settings
  of the upstream decoder (third_party/AnySplat src/model/decoder/decoder_splatting_cuda.py:78-86 at 5f5e208).
  `sample_poses` draws cameras near the input cameras, where the scene is sharp. `save` and `load` keep the
  Gaussians in an .npz file, so later renders need no AnySplat model.
* `BankBackground` (CPU, numpy only). A picklable callable `(rng, height, width) -> uint8 (H, W, 3)` that
  draws from a bank of pre-rendered images. It has the signature of the background providers of
  integrations/drone_mujoco/perception/keypoint_data.py, so the gate-corner data can use it in its CPU
  worker pool. `build_bank` makes the bank on the GPU.

Usage (AnySplat venv, GPU with bfloat16):

    python -m integrations.anysplat.background --images DIR [DIR ...] --out bank.npz --n 2000
    python -m integrations.anysplat.background --eyeful DIR --scenes apartment kitchen --out bank.npz

The units of the AnySplat world are not metres (no metric scale from images alone). `sample_poses` therefore
moves cameras by a fraction of the spread of the input cameras.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

UPSTREAM_BACKGROUND = (1.0, 1.0, 1.0)  # upstream decoder config: white background


def _rodrigues(w: np.ndarray) -> np.ndarray:
    th = float(np.linalg.norm(w))
    if th < 1e-12:
        return np.eye(3)
    k = w / th
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * Kx + (1 - math.cos(th)) * Kx @ Kx


def intrinsics_for_fov(fovy_deg: float, width: int, height: int) -> np.ndarray:
    f = (height / 2) / math.tan(math.radians(fovy_deg) / 2)
    return np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1.0]])


class AnySplatScene:
    """Gaussians of one AnySplat forward pass, plus the predicted input cameras."""

    def __init__(self, gauss: dict, T_wc: np.ndarray, K: np.ndarray, image_size: int, info: dict | None = None,
                 device: str = "cuda"):
        import torch

        self.device = torch.device(device)
        self.g = {k: torch.as_tensor(v, dtype=torch.float32, device=self.device) for k, v in gauss.items()}
        self.T_wc = np.asarray(T_wc, float)
        self.K = np.asarray(K, float)
        self.image_size = int(image_size)
        self.info = info or {}

    # ------------------------------------------------------------------ build, save, load
    @classmethod
    def from_images(cls, images, model=None, device: str = "cuda") -> "AnySplatScene":
        """images: list of uint8 (H, W, 3) arrays or of file paths. Preprocessing as upstream (448 px crop)."""
        import torch
        from PIL import Image

        from integrations.anysplat import upstream as U

        if model is None:
            model, _ = U.load_model(device)
        arr = [np.asarray(Image.open(p).convert("RGB")) if isinstance(p, (str, Path)) else np.asarray(p)
               for p in images]
        x = torch.stack([U.preprocess(a)[0] for a in arr]).to(device)
        rec = U.reconstruct(model, x)
        g = rec.gaussians
        gauss = {"means": g.means[0], "covars": g.covariances[0], "opacities": g.opacities[0],
                 "sh": g.harmonics[0].permute(0, 2, 1)}  # (N, d_sh, 3) as gsplat wants
        gauss = {k: v.float().detach() for k, v in gauss.items()}
        info = {"n_views": len(arr), "seconds": rec.seconds, "peak_mem_gb": rec.peak_mem_gb,
                "n_gaussians": rec.n_gaussians, "n_pixels": rec.n_pixels}
        return cls(gauss, rec.T_wc, rec.K, x.shape[-1], info, device)

    def save(self, path: Path) -> None:
        np.savez_compressed(path, T_wc=self.T_wc, K=self.K, image_size=self.image_size, info=json.dumps(self.info),
                            **{k: v.cpu().numpy().astype(np.float16 if k == "sh" else np.float32)
                               for k, v in self.g.items()})

    @classmethod
    def load(cls, path: Path, device: str = "cuda") -> "AnySplatScene":
        z = np.load(path)
        gauss = {k: z[k].astype(np.float32) for k in ("means", "covars", "opacities", "sh")}
        return cls(gauss, z["T_wc"], z["K"], int(z["image_size"]), json.loads(str(z["info"])), device)

    # ------------------------------------------------------------------ render
    def render(self, T_wc: np.ndarray, K: np.ndarray, width: int, height: int, chunk: int = 32,
               background=UPSTREAM_BACKGROUND):
        """Camera-to-world poses (C, 4, 4) and K (3, 3) or (C, 3, 3) in pixels of (width, height).

        Returns rgb (C, H, W, 3) float in [0, 1], depth (C, H, W) (expected depth, AnySplat units) and alpha.
        """
        import torch
        from gsplat import rasterization

        T_wc = np.asarray(T_wc, float).reshape(-1, 4, 4)
        K = np.asarray(K, float)
        K = np.repeat(K[None], len(T_wc), 0) if K.ndim == 2 else K
        # world-to-camera as the upstream decoder makes it: float32 inverse on the GPU (decoder_splatting_cuda.py:66)
        V = torch.linalg.inv(torch.as_tensor(T_wc, dtype=torch.float32, device=self.device))
        Kt = torch.as_tensor(K, dtype=torch.float32, device=self.device)
        bg = torch.tensor(background, dtype=torch.float32, device=self.device)
        sh_degree = int(round(math.sqrt(self.g["sh"].shape[1]))) - 1
        rgbs, deps, alps = [], [], []
        with torch.no_grad():
            for a in range(0, len(V), chunk):
                v, k = V[a:a + chunk], Kt[a:a + chunk]
                c = len(v)
                quats = torch.zeros(len(self.g["means"]), 4, device=self.device)
                quats[:, 0] = 1  # ignored: covars given
                out, alpha, _ = rasterization(
                    self.g["means"], quats, torch.ones_like(self.g["means"]), self.g["opacities"], self.g["sh"],
                    v, k, width, height, sh_degree=sh_degree, render_mode="RGB+D", packed=False,
                    near_plane=1e-10, radius_clip=0.1, covars=self.g["covars"], rasterize_mode="classic",
                    backgrounds=bg.expand(c, 3))
                rgb, dep = out[..., :3].clamp(0, 1), out[..., 3]
                a_ = alpha[..., 0]
                rgbs.append(rgb.cpu().numpy())
                deps.append((dep / a_.clamp_min(1e-6)).cpu().numpy())
                alps.append(a_.cpu().numpy())
        return np.concatenate(rgbs), np.concatenate(deps), np.concatenate(alps)

    # ------------------------------------------------------------------ cameras
    def camera_spread(self) -> float:
        c = self.T_wc[:, :3, 3]
        return float(np.median(np.linalg.norm(c - c.mean(0), axis=1)) + 1e-9)

    def sample_poses(self, rng: np.random.Generator, n: int, shift: float = 0.15, max_rot_deg: float = 10.0,
                     max_roll_deg: float = 20.0) -> np.ndarray:
        """n cameras: a random input camera, moved by up to `shift` x camera spread and turned by up to
        max_rot_deg about its x and y axes and max_roll_deg about its optical axis."""
        out = np.tile(np.eye(4), (n, 1, 1))
        s = self.camera_spread()
        for i in range(n):
            T = self.T_wc[int(rng.integers(len(self.T_wc)))].copy()
            w = np.radians(np.array([rng.uniform(-max_rot_deg, max_rot_deg), rng.uniform(-max_rot_deg, max_rot_deg),
                                     rng.uniform(-max_roll_deg, max_roll_deg)]))
            T[:3, :3] = T[:3, :3] @ _rodrigues(w)
            T[:3, 3] = T[:3, 3] + T[:3, :3] @ rng.uniform(-shift, shift, 3) * s
            out[i] = T
        return out


def build_bank(scenes: list[AnySplatScene], n: int, width: int, height: int, fovy_deg: float, seed: int = 0,
               min_alpha: float = 0.9) -> dict:
    """n background images (uint8), spread evenly over the scenes, rendered at sampled poses with the given fov.

    A render whose mean alpha is below min_alpha (it looks out of the reconstructed part) is drawn again.
    """
    rng = np.random.default_rng(seed)
    K = intrinsics_for_fov(fovy_deg, width, height)
    imgs, src, tries = [], [], 0
    per = [n // len(scenes) + (1 if i < n % len(scenes) else 0) for i in range(len(scenes))]
    t0 = time.perf_counter()
    for si, (sc, m) in enumerate(zip(scenes, per)):
        got = 0
        while got < m:
            T = sc.sample_poses(rng, 64)
            rgb, _, alpha = sc.render(T, K, width, height)
            tries += len(T)
            ok = alpha.mean(axis=(1, 2)) >= min_alpha
            take = rgb[ok][: m - got]
            imgs.append((take * 255 + 0.5).astype(np.uint8))
            src += [si] * len(take)
            got += len(take)
    return {"images": np.concatenate(imgs), "scene": np.array(src), "K": K, "tries": tries,
            "seconds": time.perf_counter() - t0}


class BankBackground:
    """Background provider for keypoint_data.py: a random image of a pre-rendered bank, random horizontal flip.

    Picklable: it stores the path and loads the bank on first use in each worker process.
    """

    def __init__(self, path: str | Path, name: str | None = None, scenes: list[int] | None = None):
        self.path = str(path)
        self.name = name or f"anysplat_{Path(path).stem}"
        self.scenes = scenes
        self._images = None

    def __getstate__(self):
        return {"path": self.path, "name": self.name, "scenes": self.scenes, "_images": None}

    def _load(self) -> np.ndarray:
        if self._images is None:
            z = np.load(self.path)
            imgs = z["images"]
            if self.scenes is not None:
                imgs = imgs[np.isin(z["scene"], self.scenes)]
            self._images = imgs
        return self._images

    def __call__(self, rng: np.random.Generator, height: int, width: int) -> np.ndarray:
        imgs = self._load()
        img = imgs[int(rng.integers(len(imgs)))]
        if img.shape[:2] != (height, width):
            import cv2

            img = cv2.resize(img, (width, height), interpolation=cv2.INTER_AREA)
        if rng.random() < 0.5:
            img = img[:, ::-1]
        return np.ascontiguousarray(img)


def eyeful_files(eyeful: Path, scene: str, n_views: int = 32, seed: str = "0") -> list[Path]:
    """n_views images of one Eyeful Tower selection (fetch_eyeful.py): every second of the 72, then evenly spaced."""
    sel = json.loads((eyeful / "selection.json").read_text())[scene][seed]
    names = sorted(sel)[::2]
    idx = np.round(np.linspace(0, len(names) - 1, min(n_views, len(names)))).astype(int)
    return [eyeful / scene / "images_8" / f"{names[i]}.jpg" for i in idx]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--images", nargs="+", help="one folder of images per scene")
    src.add_argument("--eyeful", type=Path, help="the fetch_eyeful.py folder; use with --scenes")
    ap.add_argument("--scenes", nargs="+", default=[])
    ap.add_argument("--max-views", type=int, default=32)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--height", type=int, default=192)
    ap.add_argument("--fovy", type=float, default=90.0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    from integrations.anysplat import upstream as U

    if a.eyeful:
        sets = [(s, eyeful_files(a.eyeful, s, a.max_views)) for s in a.scenes]
    else:
        sets = []
        for d in a.images:
            files = sorted(Path(d).glob("*.jpg")) + sorted(Path(d).glob("*.png"))
            idx = np.round(np.linspace(0, len(files) - 1, min(a.max_views, len(files)))).astype(int)
            sets.append((Path(d).name, [files[i] for i in idx]))
    model, _ = U.load_model("cuda")
    scenes, meta = [], []
    for name, files in sets:
        sc = AnySplatScene.from_images(files, model)
        sc.save(Path(a.out).with_name(Path(a.out).stem + f"_{name}.npz"))
        scenes.append(sc)
        meta.append({"scene": name, **sc.info})
        print(json.dumps(meta[-1]), flush=True)
    bank = build_bank(scenes, a.n, a.width, a.height, a.fovy, seed=a.seed)
    np.savez_compressed(a.out, images=bank["images"], scene=bank["scene"], K=bank["K"])
    print(json.dumps({"bank": str(a.out), "n": len(bank["images"]), "tries": bank["tries"],
                      "seconds": bank["seconds"], "scenes": meta}), flush=True)


if __name__ == "__main__":
    main()
