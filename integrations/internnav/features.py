"""Frozen image features for the InternData-N1 lesson (ours).

A pretrained ResNet-18 (torchvision, ImageNet weights) turns each RGB frame into 512 numbers.
A depth frame becomes a 16 x 16 grid of mean depths in metres, clipped to [0, 5]: 256 numbers.
The script writes one .npz file per scene, so training reads small arrays instead of images.

Usage (from the repository root, lesson environment):
  python -m integrations.internnav.features ce --src $IMV_DATA/interndata_n1/extracted/vln_ce_r2r \
      --out $IMV_DATA/internnav/features/ce --settings 125cm_0deg 60cm_30deg
  python -m integrations.internnav.features n1 --src $IMV_DATA/interndata_n1/extracted/vln_n1_replica_zed \
      --out $IMV_DATA/internnav/features/n1
"""

from __future__ import annotations

import argparse
import pathlib
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

try:
    from . import data
except ImportError:  # run as a script
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    import data  # type: ignore

DEPTH_GRID = 16
DEPTH_MAX_M = 5.0
IMG = 224


def depth_grid(depth_m: np.ndarray, grid: int = DEPTH_GRID) -> np.ndarray:
    """Mean of each cell of a grid x grid split of a depth image (metres, clipped to [0, DEPTH_MAX_M])."""
    d = np.clip(np.asarray(depth_m, dtype=np.float32), 0.0, DEPTH_MAX_M)
    h, w = d.shape
    hs, ws = h // grid, w // grid
    d = d[: hs * grid, : ws * grid].reshape(grid, hs, grid, ws)
    return d.mean(axis=(1, 3)).reshape(-1)


class Encoder:
    """ResNet-18 without its last layer: (N, 3, 224, 224) uint8 RGB -> (N, 512) float16."""

    def __init__(self, device: str):
        import torch
        import torchvision

        self.torch = torch
        weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1
        net = torchvision.models.resnet18(weights=weights)
        net.fc = torch.nn.Identity()
        self.net = net.eval().to(device)
        self.device = device
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    def __call__(self, rgb_uint8: np.ndarray, batch: int = 256) -> np.ndarray:
        torch = self.torch
        out = []
        with torch.inference_mode():
            for i in range(0, len(rgb_uint8), batch):
                x = torch.from_numpy(rgb_uint8[i : i + batch]).to(self.device).permute(0, 3, 1, 2).float() / 255.0
                x = torch.nn.functional.interpolate(x, size=(IMG, IMG), mode="bilinear", antialias=True, align_corners=False)
                with torch.autocast(self.device.split(":")[0], dtype=torch.bfloat16, enabled=self.device.startswith("cuda")):
                    f = self.net((x - self.mean) / self.std)
                out.append(f.float().cpu().numpy().astype(np.float16))
        return np.concatenate(out) if out else np.zeros((0, 512), np.float16)


CLIP_ID = "openai/clip-vit-base-patch32"
CLIP_REV = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"  # Hub commit; weights of github.com/openai/CLIP (MIT)


class ClipEncoder:
    """CLIP ViT-B/32: images -> (N, 512) image embeddings; a sentence -> (L, 512) token states (L <= 77).

    Image and text live in one space: CLIP was trained to match pictures with their captions.
    """

    def __init__(self, device: str):
        import torch
        from transformers import CLIPModel, CLIPTokenizer

        self.torch = torch
        self.model = CLIPModel.from_pretrained(CLIP_ID, revision=CLIP_REV).eval().to(device)
        self.tok = CLIPTokenizer.from_pretrained(CLIP_ID, revision=CLIP_REV)
        self.device = device
        self.mean = torch.tensor([0.4815, 0.4578, 0.4082], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.2686, 0.2613, 0.2758], device=device).view(1, 3, 1, 1)

    def __call__(self, rgb_uint8: np.ndarray, batch: int = 256) -> np.ndarray:
        torch = self.torch
        out = []
        with torch.inference_mode():
            for i in range(0, len(rgb_uint8), batch):
                x = torch.from_numpy(rgb_uint8[i : i + batch]).to(self.device).permute(0, 3, 1, 2).float() / 255.0
                x = torch.nn.functional.interpolate(x, size=(IMG, IMG), mode="bicubic", antialias=True, align_corners=False)
                f = self.model.get_image_features(pixel_values=(x - self.mean) / self.std)
                out.append(f.float().cpu().numpy().astype(np.float16))
        return np.concatenate(out) if out else np.zeros((0, 512), np.float16)

    def text(self, sentence: str) -> np.ndarray:
        torch = self.torch
        t = self.tok([sentence], truncation=True, max_length=77, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            h = self.model.text_model(**t).last_hidden_state[0]  # (L, 512)
        return h.float().cpu().numpy().astype(np.float16)


def make_encoder(backbone: str, device: str):
    return ClipEncoder(device) if backbone == "clip" else Encoder(device)


def _load_ce_frames(ep: data.CEEpisode, setting: str):
    from PIL import Image

    rgb, dep = [], []
    for t in range(ep.length):
        im = Image.open(ep.rgb_path(t, setting)).convert("RGB").resize((IMG, IMG), Image.BILINEAR)
        rgb.append(np.asarray(im))
        dep.append(depth_grid(np.asarray(Image.open(ep.depth_path(t, setting)), dtype=np.float32) / 1000.0))
    return np.stack(rgb), np.stack(dep).astype(np.float16)


def _decode(path) -> np.ndarray:
    import av

    with av.open(str(path)) as c:
        return np.stack([f.to_ndarray(format="rgb24") for f in c.decode(video=0)])


def _load_n1_frames(ep: data.N1Episode):
    from PIL import Image

    rgb = _decode(ep.video_path("rgb"))
    rgb = np.stack([np.asarray(Image.fromarray(f).resize((IMG, IMG), Image.BILINEAR)) for f in rgb])
    # The depth video is 8-bit h264. Its scale is not documented, so the lesson stores the grey level / 255 as a
    # relative depth and says so. depth_grid then clips at DEPTH_MAX_M, which a value in [0, 1] never reaches.
    dep = _decode(ep.video_path("depth"))[..., 0].astype(np.float32) / 255.0
    dep = np.stack([depth_grid(d) for d in dep]).astype(np.float16)
    n = min(len(rgb), len(dep), ep.length)
    return rgb[:n], dep[:n]


def _shard(items, shard):
    k, n = shard
    return [x for i, x in enumerate(items) if i % n == k]


def run_ce(src, out, settings, device, workers, shard=(0, 1), backbone="resnet18"):
    enc = make_encoder(backbone, device)
    out = pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for scene in _shard(data.ce_scenes(src), shard):
        for setting in settings:
            dst = out / f"{scene.name}.{setting}.npz"
            if dst.exists():
                continue
            t0 = time.time()
            eps = {e.index: e for e in data.load_ce_scene(scene, setting)}  # one entry per path for the images
            with ThreadPoolExecutor(workers) as pool:
                frames = list(pool.map(lambda e: _load_ce_frames(e, setting), eps.values()))
            arrays = {}
            for (i, e), (rgb, dep) in zip(eps.items(), frames):
                arrays[f"rgb_{i}"] = enc(rgb)
                arrays[f"depth_{i}"] = dep
                if backbone == "clip":
                    arrays[f"text_{i}"] = enc.text(e.instruction)
            np.savez(dst.with_suffix(".part.npz"), **arrays)
            dst.with_suffix(".part.npz").rename(dst)
            print(f"[features] {scene.name} {setting}: {len(eps)} episodes, {time.time() - t0:.1f} s", flush=True)


def run_n1(src, out, device, workers, shard=(0, 1), backbone="resnet18"):
    enc = make_encoder(backbone, device)
    out = pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for scene in _shard(sorted(p for p in pathlib.Path(src).iterdir() if (p / "meta").is_dir()), shard):
        dst = out / f"{scene.name}.npz"
        if dst.exists():
            continue
        t0 = time.time()
        eps = data.load_n1_scene(scene)
        with ThreadPoolExecutor(workers) as pool:
            frames = list(pool.map(_load_n1_frames, eps))
        arrays = {}
        for e, (rgb, dep) in zip(eps, frames):
            arrays[f"rgb_{e.index}"] = enc(rgb)
            arrays[f"depth_{e.index}"] = dep
            if backbone == "clip":
                arrays[f"text_{e.index}"] = enc.text(e.instruction)
        np.savez(dst.with_suffix(".part.npz"), **arrays)
        dst.with_suffix(".part.npz").rename(dst)
        print(f"[features] {scene.name}: {len(eps)} episodes, {time.time() - t0:.1f} s", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("subset", choices=["ce", "n1"])
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--settings", nargs="+", default=["125cm_0deg", "60cm_30deg"])
    ap.add_argument("--device", default=None)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--shard", default="0/1", help="K/N: this process takes every N-th scene, starting at K")
    ap.add_argument("--backbone", choices=["resnet18", "clip"], default="resnet18")
    a = ap.parse_args(argv)
    import torch

    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    shard = tuple(int(x) for x in a.shard.split("/"))
    if a.subset == "ce":
        run_ce(a.src, a.out, a.settings, device, a.workers, shard, a.backbone)
    else:
        run_n1(a.src, a.out, device, a.workers, shard, a.backbone)


if __name__ == "__main__":
    main()
