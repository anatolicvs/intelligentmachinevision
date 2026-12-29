"""Run the upstream AnySplat model, read at run time from the pinned clone. No upstream code lives here.

Upstream: third_party/AnySplat (https://github.com/InternRobotics/AnySplat), commit 5f5e208.
Weights: Hugging Face lhjiang/anysplat, revision d2e8c343 (model card: MIT).

Why the clone is not copied: parts of the inference path carry other licenses. For example
src/model/encoder/heads/vggt_dpt_gs_head.py and src/utils/image.py say "CC BY-NC-SA 4.0 (non-commercial
use only)" (Naver), and the VGGT files say "Meta ... license found in the LICENSE file" (VGGT was CC BY-NC
4.0 before 2025-07-29). See README.md section 2.

One change at run time, on purpose: the encoder constructor calls VGGT.from_pretrained("facebook/VGGT-1B")
(upstream src/model/encoder/anysplat.py:133), a 5 GB download of a CC BY-NC 4.0 checkpoint. The AnySplat
checkpoint overwrites every one of those weights (load_model checks this), so this module builds an empty
VGGT instead. Set ANYSPLAT_ALLOW_VGGT_DOWNLOAD=1 to keep the upstream behaviour.
"""

from __future__ import annotations

import contextlib
import io
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
ANYSPLAT_DIR = Path(os.environ.get("ANYSPLAT_SRC", REPO / "third_party" / "AnySplat"))
ANYSPLAT_COMMIT = "5f5e208"
HF_REPO = "lhjiang/anysplat"
HF_REVISION = "d2e8c343672646041ad4ea518184968f94362f01"
IMAGE_SIZE = 448  # upstream src/utils/image.py:168-183 resizes and centre-crops to 448 x 448


def upstream_commit() -> str:
    """Short commit of the clone; raises if the clone is missing."""
    out = subprocess.run(["git", "-C", str(ANYSPLAT_DIR), "rev-parse", "--short=7", "HEAD"],
                         capture_output=True, text=True, check=True)
    return out.stdout.strip()


def add_upstream_to_path() -> None:
    if not (ANYSPLAT_DIR / "src" / "model" / "model" / "anysplat.py").exists():
        raise FileNotFoundError(f"AnySplat clone not found at {ANYSPLAT_DIR} (see README.md, section 4)")
    if str(ANYSPLAT_DIR) not in sys.path:
        sys.path.insert(0, str(ANYSPLAT_DIR))


@contextlib.contextmanager
def quiet():
    """Hide the print() calls of the upstream encoder (src/model/encoder/anysplat.py:551-560)."""
    with contextlib.redirect_stdout(io.StringIO()):
        yield


def load_model(device: str | torch.device = "cuda"):
    """AnySplat from the Hub, with a key check. Returns (model, info dict)."""
    add_upstream_to_path()
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open

    from src.model.encoder.vggt.models import vggt as vggt_module

    allow = os.environ.get("ANYSPLAT_ALLOW_VGGT_DOWNLOAD") == "1"
    vggt_cls = vggt_module.VGGT
    original = vggt_cls.__dict__.get("from_pretrained")  # None: inherited from the Hub mixin
    if not allow:
        vggt_module.VGGT.from_pretrained = classmethod(lambda cls, *a, **k: cls())
    try:
        from src.model.model.anysplat import AnySplat

        t0 = time.perf_counter()
        model = AnySplat.from_pretrained(HF_REPO, revision=HF_REVISION)
        load_s = time.perf_counter() - t0
    finally:
        if original is not None:
            vggt_cls.from_pretrained = original
        elif "from_pretrained" in vggt_cls.__dict__:
            del vggt_cls.from_pretrained
    ckpt = hf_hub_download(HF_REPO, "model.safetensors", revision=HF_REVISION)
    with safe_open(ckpt, "pt") as f:
        ckpt_keys = set(f.keys())
    model_keys = set(model.state_dict().keys())
    missing = sorted(model_keys - ckpt_keys)
    unexpected = sorted(ckpt_keys - model_keys)
    if missing and not allow:
        raise RuntimeError(f"{len(missing)} model weights are not in the checkpoint, e.g. {missing[:5]}")
    model = model.to(device).eval()
    for p in model.parameters():
        p.requires_grad = False
    n_all = sum(p.numel() for p in model.parameters())
    n_patch = sum(p.numel() for n, p in model.named_parameters() if "aggregator.patch_embed" in n)
    info = {
        "hf_repo": HF_REPO,
        "hf_revision": HF_REVISION,
        "upstream_commit": upstream_commit(),
        "vggt_1b_downloaded": allow,
        "missing_keys": len(missing),
        "unexpected_keys": len(unexpected),
        "params_total": n_all,
        "params_patch_embed": n_patch,
        "params_without_patch_embed": n_all - n_patch,
        "load_seconds": load_s,
    }
    return model, info


def preprocess(rgb: np.ndarray, size: int = IMAGE_SIZE) -> tuple[torch.Tensor, np.ndarray]:
    """An (H, W, 3) uint8 image to a (3, size, size) tensor in [0, 1], as the upstream preprocessing does.

    Shorter side to `size` (bicubic), then a centre crop. Returns the tensor and the 3 x 3 matrix A that
    maps pixel coordinates of the input to the output, so that K_out = A K_in.
    """
    from PIL import Image

    h, w = rgb.shape[:2]
    if w > h:
        nh, nw = size, int(w * size / h)
    else:
        nw, nh = size, int(h * size / w)
    img = Image.fromarray(rgb).resize((nw, nh), Image.BICUBIC)
    left, top = (nw - size) // 2, (nh - size) // 2
    img = img.crop((left, top, left + size, top + size))
    t = torch.from_numpy(np.asarray(img, np.float32) / 255.0).permute(2, 0, 1).contiguous()
    # Continuous pixel coordinates (pixel i covers [i, i + 1]), as gsplat and MuJoCo use: u' = s u - left.
    A = np.array([[nw / w, 0.0, -left], [0.0, nh / h, -top], [0.0, 0.0, 1.0]])
    return t, A


@dataclass
class Reconstruction:
    gaussians: object  # upstream src/model/types.py Gaussians (batch of 1)
    T_wc: np.ndarray  # (V, 4, 4) camera-to-world, OpenCV frame, world = first camera
    K: np.ndarray  # (V, 3, 3) in pixels of the 448 x 448 input
    depth: np.ndarray  # (V, H, W) depth of the DPT depth head
    depth_conf: np.ndarray  # (V, H, W)
    n_gaussians: int
    n_pixels: int
    seconds: float
    peak_mem_gb: float


@torch.no_grad()
def reconstruct(model, images: torch.Tensor) -> Reconstruction:
    """One forward pass. images: (V, 3, H, W) in [0, 1] on the model device."""
    v, _, h, w = images.shape
    dev = images.device
    torch.cuda.synchronize(dev)
    torch.cuda.reset_peak_memory_stats(dev)
    t0 = time.perf_counter()
    with quiet():
        out = model.encoder(images[None], global_step=0, visualization_dump={})
    torch.cuda.synchronize(dev)
    sec = time.perf_counter() - t0
    pose = out.pred_context_pose
    T_wc = pose["extrinsic"][0].double().cpu().numpy()
    Kn = pose["intrinsic"][0].double().cpu().numpy()
    K = Kn.copy()
    K[:, 0] *= w
    K[:, 1] *= h
    depth = out.depth_dict["depth"][0].float().cpu().numpy()
    if depth.ndim == 4:
        depth = depth[..., 0]
    conf = out.depth_dict["conf_valid_mask"][0].float().cpu().numpy()
    n_g = int(out.gaussians.means.shape[1])
    return Reconstruction(out.gaussians, T_wc, K, depth, conf, n_g, v * h * w, sec,
                          torch.cuda.max_memory_allocated(dev) / 1e9)


@torch.no_grad()
def predict_extra_poses(model, ctx_images: torch.Tensor, tgt_images: torch.Tensor, ctx_T_wc: np.ndarray):
    """The upstream test-time pose alignment (src/eval_nvs.py:69-88): poses of target views.

    The aggregator sees context and target images together; the translations are scaled by the ratio of
    the mean translation components of the context cameras in the two runs.
    Returns T_wc and K of the target views, and that ratio.
    """
    add_upstream_to_path()
    from src.model.encoder.vggt.utils.pose_enc import pose_encoding_to_extri_intri

    enc = model.encoder
    imgs = torch.cat([ctx_images, tgt_images], 0)[None].to(torch.bfloat16)
    h, w = imgs.shape[-2:]
    with torch.amp.autocast("cuda", enabled=False):
        tokens, _ = enc.aggregator(imgs, intermediate_layer_idx=enc.cfg.intermediate_layer_idx)
        enc_list = enc.camera_head([t.float() for t in tokens])
        E, K = pose_encoding_to_extri_intri(enc_list[-1], (h, w))
    E = E[0].double().cpu().numpy()
    K = K[0].double().cpu().numpy()
    T = np.tile(np.eye(4), (len(E), 1, 1))
    T[:, :3, :4] = E
    T = np.linalg.inv(T)
    nc = len(ctx_images)
    scale = ctx_T_wc[:, :3, 3].mean() / T[:nc, :3, 3].mean()
    T[:, :3, 3] *= scale
    return T[nc:], K[nc:], float(scale)


@torch.no_grad()
def render(model, gaussians, T_wc: np.ndarray, K: np.ndarray, h: int, w: int, near: float = 0.01, far: float = 100.0):
    """Render with the upstream decoder (gsplat 1.4.0). Returns colour (V, 3, H, W), depth and alpha (V, H, W)."""
    dev = gaussians.means.device
    Tw = torch.as_tensor(T_wc, dtype=torch.float32, device=dev)[None]
    Kn = torch.as_tensor(K, dtype=torch.float32, device=dev).clone()
    Kn[:, 0] /= w
    Kn[:, 1] /= h
    v = Tw.shape[1]
    out = model.decoder.forward(gaussians, Tw, Kn[None], torch.full((1, v), near, device=dev),
                                torch.full((1, v), far, device=dev), (h, w))
    depth = out.depth[0]
    alpha = out.alpha[0] if getattr(out, "alpha", None) is not None else None
    if depth.ndim == 2:
        depth = depth[None]
    if alpha is not None and alpha.ndim == 2:
        alpha = alpha[None]
    return out.color[0], depth, alpha
