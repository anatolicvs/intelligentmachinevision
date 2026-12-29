"""Run the released ReCoSplat model from a copy of the pinned commit. No upstream code lives here.

Upstream: https://github.com/peelstnac/ReCoSplat, commit 2aed81e. The repository states no license, so this lesson
only calls it: install_env.sh puts a `git archive` copy into $RECOSPLAT_ROOT/src, and this module imports it there.
Weights: Hugging Face chfrn/ReCoSplat, commit 5d0da4d (model card: MIT).

Conventions: images (V, 3, 224, 224) in [0, 1]; K normalized by the image size; poses T_wc are 4 x 4 camera-to-world
matrices with OpenCV axes. The world of every result is the frame of the first camera.
"""

from __future__ import annotations

import contextlib
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

ROOT = Path(os.environ.get("RECOSPLAT_ROOT") or
            Path(os.environ.get("IMV_DATA", Path.home() / "imv_data")) / "recosplat")
SRC = Path(os.environ.get("RECOSPLAT_SRC", ROOT / "src"))
WEIGHTS = Path(os.environ.get("RECOSPLAT_WEIGHTS", ROOT / "weights" / "recosplat.safetensors"))
COMMIT = "2aed81e3c4a591b487eb2a8630df12124521e229"
SIDE = 224
MODES = ("unposed_uncalibrated", "unposed_calibrated", "posed_calibrated")
GLOBAL_LAYERS = tuple(range(1, 36, 2))  # every second block of the 36-block decoder is global
SKIPPED = GLOBAL_LAYERS[:10]
POLICIES = ("no compression", "early-layer truncation", "selective retention", "both")
OPACITY_MIN = 0.005  # upstream configs/model/recosplat.yaml, prune_opacity_threshold
SH_C0 = 0.28209479177387814


def attention_without_flash() -> None:
    """Let the model run on a GPU below compute capability 8.0, for example a T4 (7.5) or a V100 (7.0).

    Upstream asks PyTorch for the flash kernel when the numbers are bfloat16. These GPUs do not have this kernel.
    This function removes the request and computes each attention call in float32. The model runs under bfloat16
    autocast, and autocast would turn the inputs of scaled_dot_product_attention back into bfloat16, so the call
    switches autocast off. On a newer GPU the same function shows what this change does to the results. It changes
    three names at run time; the upstream files stay as they are.
    """
    import torch.nn.functional as F
    from recosplat.model.backbone.dinov2.layers import attention as vit
    from recosplat.model.layers import attention as rope
    from torch.nn.attention import SDPBackend, sdpa_kernel

    def attend(q, k, v):
        with torch.autocast("cuda", enabled=False), sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
            return F.scaled_dot_product_attention(q.float(), k.float(), v.float()).to(q.dtype)

    torch.nn.attention.sdpa_kernel = lambda *args, **kwargs: contextlib.nullcontext()
    vit.scaled_dot_product_attention = rope.scaled_dot_product_attention = attend


def load_model(device: str | torch.device = "cuda"):
    """The encoder with the released weights; mode posed_calibrated and the released cache policy."""
    if not (SRC / "recosplat").is_dir():
        raise FileNotFoundError(f"no ReCoSplat copy at {SRC}: run perception/recosplat/install_env.sh")
    if str(SRC) not in sys.path:
        sys.path.insert(0, str(SRC))
    from omegaconf import OmegaConf
    from recosplat.checkpoints import load_encoder_weights
    from recosplat.config.loading import load_typed_config
    from recosplat.config.root import ModelCfg
    from recosplat.model.encoder import ReCoSplatEncoder

    if torch.cuda.get_device_capability(device)[0] < 8 or os.environ.get("RECOSPLAT_NO_FLASH") == "1":
        attention_without_flash()
    raw = OmegaConf.create({"input_mode": OmegaConf.load(SRC / "configs/input_mode/posed_calibrated.yaml"),
                            "model": OmegaConf.load(SRC / "configs/model/recosplat.yaml")})
    OmegaConf.resolve(raw)
    encoder = ReCoSplatEncoder(load_typed_config(raw.model, ModelCfg).encoder)
    load_encoder_weights(encoder, WEIGHTS)
    encoder = encoder.to(device).eval().requires_grad_(False)
    set_mode(encoder, "posed_calibrated")
    return encoder


def set_mode(encoder, mode: str) -> None:
    """The three input modes differ in two switches: who gives the poses, and who gives the focal lengths."""
    if mode not in MODES:
        raise ValueError(mode)
    encoder.pose_free = mode != "posed_calibrated"
    encoder.backbone.use_pred_intrinsics_for_embed = mode == "unposed_uncalibrated"


def set_policy(encoder, policy: str) -> None:
    """Choose the cache policy of the global layers. "both" is the released setting."""
    skip = policy in ("early-layer truncation", "both")
    retain = policy in ("selective retention", "both")
    if policy not in POLICIES:
        raise ValueError(policy)
    for i in GLOBAL_LAYERS:
        if skip and i in SKIPPED:
            kind = "ignore_kv_cache"
        else:
            kind = "global_prev_last_view_plus_current" if retain else "default"
        encoder.backbone.decoder[i].block_layer_type = kind


@dataclass
class StreamResult:
    gaussians: object  # upstream Gaussians, batch of 1
    T_wc: np.ndarray  # (V, 4, 4) predicted poses, first camera = identity
    focal: np.ndarray  # (V, 2) predicted focal lengths, normalized by the image size
    depth: np.ndarray  # (V, 224, 224) predicted z in the camera frame
    scale: float  # predicted unit / input unit of the poses, from the first chunk
    chunk_views: list[int] = field(default_factory=list)
    chunk_seconds: list[float] = field(default_factory=list)
    cache_used_bytes: list[int] = field(default_factory=list)  # after each chunk
    cache_allocated_bytes: int = 0
    seconds: float = 0.0
    peak_bytes: int = 0


@contextlib.contextmanager
def _probe(encoder, log: dict, device):
    """Record the start of each chunk and the key/value caches. Restores the two wrapped methods."""
    net = encoder.backbone
    forward, make = net.forward_inference, net.make_streaming_kv_caches

    def used() -> int:
        n = 0
        for c in log["caches"]:
            if c is not None:
                b, h, _, d = c.k_cache.shape
                n += 2 * b * h * c.pos * d * c.k_cache.element_size()
        return n

    def timed(imgs, *args, **kwargs):
        torch.cuda.synchronize(device)
        log["start"].append(time.perf_counter())
        log["views"].append(imgs.shape[1])
        out = forward(imgs, *args, **kwargs)
        log["used"].append(used())
        return out

    def kept(*args, **kwargs):
        log["caches"] = make(*args, **kwargs)
        return log["caches"]

    net.forward_inference, net.make_streaming_kv_caches = timed, kept
    try:
        yield
    finally:
        del net.forward_inference, net.make_streaming_kv_caches


@torch.no_grad()
def run_stream(encoder, images: torch.Tensor, K: np.ndarray, T_wc: np.ndarray | None = None,
               first: int = 8, chunk: int = 8) -> StreamResult:
    """One pass over the stream. K: (3, 3) or (V, 3, 3), normalized. T_wc: true poses, only for the posed mode."""
    dev, v = images.device, len(images)
    if v < first:
        raise ValueError(f"the first chunk needs {first} views, the stream has {v}")
    if T_wc is None:
        if not encoder.pose_free:
            raise ValueError("posed mode needs T_wc")
        T_wc = np.tile(np.eye(4), (v, 1, 1))  # not read by the network; only its first-chunk extent is
        T_wc[:, 0, 3] = np.arange(v)
    rel = np.linalg.inv(T_wc[0]) @ T_wc
    K = np.broadcast_to(np.asarray(K, float), (v, 3, 3))
    context = {"image": images[None], "intrinsics": torch.tensor(K, dtype=torch.float32, device=dev)[None],
               "extrinsics": torch.tensor(rel, dtype=torch.float32, device=dev)[None]}
    log = {"start": [], "views": [], "used": [], "caches": []}
    torch.cuda.synchronize(dev)
    torch.cuda.reset_peak_memory_stats(dev)
    with _probe(encoder, log, dev):
        out = encoder.forward_streaming(context, chunk_size_f=first, chunk_size_s=chunk)
    torch.cuda.synchronize(dev)
    end = time.perf_counter()
    marks = [*log["start"], end]
    allocated = sum(2 * c.k_cache.numel() * c.k_cache.element_size() for c in log["caches"] if c is not None)
    return StreamResult(
        gaussians=out.gaussians, T_wc=out.pred_camera_poses[0].double().cpu().numpy(),
        focal=out.pred_intrinsics[0].double().cpu().numpy(),
        depth=out.depths[0].reshape(v, SIDE, SIDE).float().cpu().numpy(), scale=float(out.gt_scale_factor[0]),
        chunk_views=log["views"], chunk_seconds=[b - a for a, b in zip(marks, marks[1:])],
        cache_used_bytes=log["used"], cache_allocated_bytes=allocated, seconds=end - marks[0],
        peak_bytes=torch.cuda.max_memory_allocated(dev))


def prune(g) -> dict:
    """The Gaussians that the renderer keeps (opacity above 0.005), as plain tensors."""
    keep = g.opacities[0] > OPACITY_MIN
    return {"means": g.means[0, keep], "covars": g.covariances[0, keep], "opacities": g.opacities[0, keep],
            "colors": g.harmonics[0, keep][..., 0] * SH_C0 + 0.5}


def render(scene: dict, T_wc: torch.Tensor, K: torch.Tensor, side: int = SIDE):
    """Colour (V, 3, H, W) and alpha (V, H, W) with gsplat on a black background. Differentiable in T_wc."""
    from gsplat import rasterization

    Kp = K.to(scene["means"]).clone()
    Kp = Kp.expand(len(T_wc), 3, 3).clone()
    Kp[:, :2] *= side
    rgb, alpha, _ = rasterization(
        scene["means"], None, None, scene["opacities"], scene["colors"].clamp_min(0.0),
        torch.linalg.inv(T_wc.to(scene["means"])), Kp, side, side, sh_degree=None, covars=scene["covars"],
        radius_clip=0.1, rasterize_mode="classic", packed=False)
    return rgb.permute(0, 3, 1, 2), alpha[..., 0]
