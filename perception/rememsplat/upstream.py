"""Run the released ReMemSplat model from a copy of the pinned commit. No upstream code lives here.

Upstream: https://github.com/cvlab-kaist/ReMemSplat, commit 329e0a9 (Apache-2.0). The refiner calls the update module
of https://github.com/cvg/resplat, commit cae7ddc (MIT). install_env.sh puts both copies under $REMEMSPLAT_ROOT.
Weights: Hugging Face honggyuAn/ReMemSplat, commit c89744f, CC BY-NC 4.0: non-commercial use only. They contain the
Depth Anything 3 Giant weights.

Conventions: pictures (V, H, W, 3) uint8; K in pixels of these pictures; poses T_wc are 4 x 4 camera-to-world matrices
with OpenCV axes; depth (V, H, W) is z in metres. The map of every result lives in the same world as T_wc.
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

ROOT = Path(os.environ.get("REMEMSPLAT_ROOT") or
            Path(os.environ.get("IMV_DATA", Path.home() / "imv_data")) / "rememsplat")
SRC = Path(os.environ.get("REMEMSPLAT_SRC", ROOT / "src"))
WEIGHTS = Path(os.environ.get("REMEMSPLAT_WEIGHTS", ROOT / "weights"))
COMMIT = "329e0a91199395a889de1aa59a562baf6b5a6d0b"
SIDE = 252  # pixels of one model input
CHUNK = 24  # views of one chunk, the value of the paper
GAUSSIANS_PER_TOKEN = 32
SPATIAL, TOKENS = "streaming.novel_region.enabled", "streaming.retrieved_memory.enabled"
HISTORY, STEPS = "joint_refiner.eval_history_views", "joint_refiner.iterations"
VARIANTS = {  # name: (uses the refiner, changed options). All other options keep the released values.
    "chunks": (False, {SPATIAL: False, TOKENS: False}),
    "spatial": (False, {TOKENS: False}),
    "generator": (False, {}),
    "chunks_refined": (True, {SPATIAL: False, TOKENS: False}),
    "full": (True, {}),
    "full_history48": (True, {HISTORY: 48}),  # the number of the paper; the released file says 1000
    "full_history96": (True, {HISTORY: 96}),  # configs/rememsplat_refiner_long.yaml, for more than 1000 views
    "full_steps1": (True, {STEPS: 1}),
    "full_steps2": (True, {STEPS: 2}),
}


def evaluator():
    """The module scripts/eval_sequence.py of the pinned commit: data, scale, forward pass and metrics of the paper."""
    if not (SRC / "splatfactory").is_dir():
        raise FileNotFoundError(f"no ReMemSplat copy at {SRC}: run perception/rememsplat/install_env.sh")
    os.environ.setdefault("RESPLAT_ROOT", str(ROOT / "resplat"))
    for p in (str(SRC), str(SRC / "scripts")):
        if p not in sys.path:
            sys.path.insert(0, p)
    import eval_sequence

    return eval_sequence


def load_model(refiner: bool, device: str | torch.device = "cuda"):
    """The released generator, with or without the released refiner. Use set_variant to switch the memories."""
    E = evaluator()
    from omegaconf import open_dict
    from splatfactory import models
    from splatfactory.utils import experiments

    _, conf = experiments.compose_config("rememsplat_refiner" if refiner else "rememsplat_noref")
    with open_dict(conf.model):
        conf.model.streaming.chunk_size = CHUNK
        conf.model.skip_head_render = True
        conf.model.use_checkpoint = False
        conf.model.weights = str(WEIGHTS / "rememsplat_generator.tar")
        conf.model.backbone.weights = None
        if refiner:
            conf.model.joint_refiner.init = str(WEIGHTS / "rememsplat_refiner.pt")
    model = models.get_model(conf.model.name)(conf.model).to(device).eval().requires_grad_(False)
    # the four settings of E.build_model: true cameras as input, one token per patch in chunk 1, no extra renders
    model.query_sample_ratio = [1.0, 1.0]
    model._use_priors = lambda: True
    model.gaussian_head._render_results = lambda scenes, data: {}
    model.has_refiner = refiner
    model.evaluator = E
    return model


def set_variant(model, name: str) -> None:
    """Choose a row of VARIANTS at inference. The weights stay the released ones: this is no retrained ablation."""
    from omegaconf import OmegaConf

    refiner, changed = VARIANTS[name]
    if refiner != model.has_refiner:
        raise ValueError(f"variant {name} needs load_model(refiner={refiner})")
    released = {SPATIAL: True, TOKENS: True} | ({HISTORY: 1000, STEPS: 4} if refiner else {})
    OmegaConf.set_readonly(model.conf, False)
    for path, value in (released | changed).items():
        OmegaConf.update(model.conf, path, value)
    OmegaConf.set_readonly(model.conf, True)


@dataclass
class StreamResult:
    maps: list  # the map after each chunk, upstream Gaussians (1, N, D) in the world of T_wc, on the CPU
    chunk_views: list[int]
    chunk_tokens: list[int] = field(default_factory=list)  # new tokens of each chunk
    chunk_retrieved: list[int] = field(default_factory=list)  # old tokens that the decoder of each chunk reads
    chunk_seconds: list[float] = field(default_factory=list)
    chunk_gb: list[float] = field(default_factory=list)  # allocated GPU memory at the start of each chunk
    scale: float = 1.0  # metres for one unit of the model
    seconds: float = 0.0
    peak_gb: float = 0.0

    @property
    def map_sizes(self) -> list[int]:
        return [m.num_gaussians for m in self.maps]


@contextlib.contextmanager
def _probe(model, log: dict, device):
    """Record the start, the size and the memory of each chunk. Restores the wrapped method."""
    forward = model._forward_chunk_tokens

    def timed(data, *args, **kwargs):
        torch.cuda.synchronize(device)
        memory = kwargs.get("memory_context")
        log["start"].append(time.perf_counter())
        log["gb"].append(torch.cuda.memory_allocated(device) / 1e9)
        log["retrieved"].append(0 if memory is None else memory.shape[1])
        out = forward(data, *args, **kwargs)
        log["tokens"].append(out[0].shape[1])
        return out

    model._forward_chunk_tokens = timed
    try:
        yield
    finally:
        del model._forward_chunk_tokens


def prepare(model, rgb: np.ndarray, K: np.ndarray, T_wc: np.ndarray, depth: np.ndarray | None = None) -> dict:
    """The input dictionary of the upstream evaluation for pictures in memory: 252 x 252 pixels, cameras, poses."""
    E = model.evaluator
    pre = E.ImagePreprocessor({"resize": SIDE, "edge_divisible_by": 14})
    h, w = rgb.shape[1:3]
    size = torch.tensor([w, h, K[0, 0], K[1, 1], K[0, 2], K[1, 2]], dtype=torch.float32)
    items = [pre(x, aspect_ratio=1.0) if depth is None else pre(x, depth=d, aspect_ratio=1.0)
             for x, d in zip(rgb, rgb if depth is None else depth)]
    data = {"image": torch.stack([i["image"] for i in items]),
            "camera": E.Camera(torch.stack([E.Camera(size).compose_image_transform(i["transform"]).data_
                                            for i in items])),
            "pose": E.Pose.from_4x4mat(torch.tensor(T_wc, dtype=torch.float32)),
            "index": torch.arange(len(rgb), dtype=torch.float32)[:, None]}
    if depth is not None:
        data["depth"] = torch.stack([i["depth"] for i in items])
        data["depth_mask"] = torch.stack([i["depth_mask"] for i in items])
    return data


def run_stream(model, data: dict, scale_factor: float = 1.0, unit_views: int | None = None, seed: int = 0,
               keep_maps: bool = True) -> StreamResult:
    """One pass over all views of `data` in chunks of 24.

    The protocol sets the unit of the model to the median distance of the visible surface from the first camera, over
    all views of the stream. `unit_views` uses only the first views, as a live stream must do. `scale_factor` then
    multiplies the unit."""
    E = model.evaluator
    dev = next(model.parameters()).device
    E.seed_all(seed)
    context = E.slice_views(data, list(range(len(data["image"]))), dev)
    if scale_factor == 1.0 and unit_views is None:
        normalized, scale, anchor = E.normalize_chunk(context, "depth")
    else:
        first = list(range(len(data["image"])))[:unit_views]
        _, scale, anchor = E.normalize_chunk(E.slice_views(data, first, dev), "depth")
        scale = scale * scale_factor
        local = torch.linalg.inv(anchor)[:, None] @ context["pose"].Rt.float()
        local[:, :, :3, 3] /= scale[:, None, None]
        normalized = {**context, "scene_scale": scale, "pose": E.Pose.from_4x4mat(local)}
    # The refiner model gives its chunk maps to the CPU; the generator prunes its map and keeps each copy on the GPU.
    model.light_chunk_predictions = not model.conf.streaming.prune_opacity
    model.novelty_render_views = 4
    log = {"start": [], "gb": [], "tokens": [], "retrieved": []}
    with _probe(model, log, dev):
        pred, seconds, memory = E.forward_with_memory(model, normalized, dev)
    marks = [*log["start"], log["start"][0] + seconds]
    maps = [p["gaussians"] for p in pred["streaming_chunk_predictions"]]
    if not keep_maps:
        maps = maps[-1:]
    world = []
    for m in maps:
        g = model._transform_gaussians(E.Gaussians(m.data_.to(dev).float()), anchor, scale=scale)
        world.append(E.Gaussians(g.data_.detach().cpu()))
    return StreamResult(
        maps=world, chunk_views=[int(b - a) for a, b in pred["streaming_chunk_ranges"]], chunk_tokens=log["tokens"],
        chunk_retrieved=log["retrieved"], chunk_seconds=[b - a for a, b in zip(marks, marks[1:])], chunk_gb=log["gb"],
        scale=float(scale[0]), seconds=seconds, peak_gb=memory["peak_inference_allocated_gib"] * 2**30 / 1e9)


@torch.no_grad()
def render(model, gaussians, T_wc: torch.Tensor, K: torch.Tensor, side: int) -> torch.Tensor:
    """Colour (V, 3, side, side) of a map. K is normalized by the picture size."""
    E = model.evaluator
    dev = next(model.parameters()).device
    cam = torch.tensor([side, side, K[0, 0] * side, K[1, 1] * side, K[0, 2] * side, K[1, 2] * side], device=dev)
    scene = gaussians[0] if len(gaussians.shape) == 2 else gaussians
    scene = E.Gaussians(scene.data_.to(dev).float())
    pose = E.Pose.from_4x4mat(T_wc.to(dev).float())
    out = scene.render_view(E.Camera(cam.float().expand(len(T_wc), 6)), pose)["rendering"]
    return out.clamp(0, 1)
