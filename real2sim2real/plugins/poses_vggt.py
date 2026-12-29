"""Poses stage with VGGT: cameras and depth of a set of photos in one forward pass, then an optional refinement.

poses.colmap needs many photos that overlap, poses.lingbot needs a video in time order. VGGT (Wang et al., CVPR 2025)
takes 1 to some hundred photos in any order and looks at all of them together. So this plugin is for small photo sets.

1. Network: all photos go through VGGT in one pass. The first photo is the reference: its camera is the world.
2. Second look: the photos go through VGGT again with another reference. If the two camera paths contradict each other,
   the stage stops. The reprojection error of step 4 cannot see this: a wrong path can fit its own points well.
3. Partners: the predicted depth and poses tell which photos see the same surface (covisibility). The order of the
   photos plays no role.
4. Refinement (refine: true): the step of poses.lingbot. SIFT matches of the partner pairs are triangulated at the
   network poses, bundle adjustment moves the cameras, and accept_refinement decides between the two results.

Output: the layout of poses.colmap. cameras.json (world "unknown", not metric, OpenCV camera axes) and points.npz (xyz,
rgb, error in pixels, track length). Without a refinement the points come from the predicted depth: `track` counts the
photos that agree on a point, `error` is the forward-backward distance in pixels. The metric stage reads both.

The unit is free: VGGT learned to put the mean distance of the points from the reference camera near 1.

License: the plugin is own code. It calls the submodule third_party/vggt (VGGT License v1, with an acceptable use
policy) and downloads facebook/VGGT-1B (CC BY-NC 4.0): research and teaching only. The gated checkpoint
facebook/VGGT-1B-Commercial has other terms; give a local copy of its weights with `checkpoint`.
"""
from __future__ import annotations

import json
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..core import capture as C
from ..core import frames as F
from ..core.bundle import SceneBundle
from . import poses_lingbot as L
from .poses import write_cameras
from .poses_colmap import cameras_from_reconstruction

HF_REPO, HF_REVISION = "facebook/VGGT-1B", "860abec7937da0a4c03c41d3c269c366e82abdf9"
UPSTREAM = Path(__file__).resolve().parents[2] / "third_party/vggt"


@lru_cache(maxsize=1)
def load_model(checkpoint: str | None = None, revision: str = HF_REVISION):
    """VGGT from the submodule without the track head, on the GPU. A second call returns the same model."""
    import torch
    if not (UPSTREAM / "vggt").is_dir():
        raise FileNotFoundError("third_party/vggt is empty: git submodule update --init third_party/vggt")
    if str(UPSTREAM) not in sys.path:
        sys.path.insert(0, str(UPSTREAM))
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    from vggt.models.vggt import VGGT
    path = checkpoint or hf_hub_download(HF_REPO, "model.safetensors", revision=revision)
    state = load_file(path) if str(path).endswith(".safetensors") else torch.load(path, map_location="cpu", weights_only=True)
    with torch.device("cuda"):  # the 1.2 billion weights get their start values on the GPU, not on the CPU
        model = VGGT(enable_track=False)
    missing, extra = model.load_state_dict(state, strict=False)
    if missing or any(not k.startswith("track_head.") for k in extra):
        raise RuntimeError(f"checkpoint does not fit: missing {missing[:3]}, extra {extra[:3]}")
    return model.cuda().eval()  # upstream keeps two constants on the CPU


def network_images(frames: list[np.ndarray]) -> np.ndarray:
    """Photos of one size -> (n, h, 518, 3) uint8, resized as upstream does it (mode "crop" of its loader)."""
    from PIL import Image
    H, W = frames[0].shape[:2]
    resized, top, h = L.network_size(W, H)
    return np.stack([np.asarray(Image.fromarray(f).resize((L.NET_WIDTH, resized), Image.BICUBIC))[top:top + h] for f in frames])


def forward(model, images: np.ndarray) -> dict:
    """One pass. Returns T_wc (n, 4, 4), fov (n, 2: vertical, horizontal), depth, conf and point_map as NumPy arrays."""
    import torch
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri
    x = torch.from_numpy(images).permute(0, 3, 1, 2).float().cuda() / 255.0
    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.time()
    with torch.inference_mode(), torch.autocast("cuda", dtype=dtype):
        pred = model(x[None])
    torch.cuda.synchronize()
    seconds = time.time() - t0
    enc = pred["pose_enc"].float()
    T_cw = np.tile(np.eye(4), (len(images), 1, 1))
    T_cw[:, :3, :] = pose_encoding_to_extri_intri(enc, x.shape[-2:])[0][0].double().cpu().numpy()
    U, _, Vt = np.linalg.svd(T_cw[:, :3, :3])  # float32 rotations to exact ones
    T_cw[:, :3, :3] = U @ Vt
    out = {"T_wc": F.invert_rigid(T_cw), "fov": enc[0, :, 7:9].double().cpu().numpy(),
           "depth": pred["depth"][0, ..., 0].float().cpu().numpy(), "conf": pred["depth_conf"][0].float().cpu().numpy(),
           "point_map": pred["world_points"][0].float().cpu().numpy() if "world_points" in pred else None,
           "seconds": seconds, "peak_gpu_gib": torch.cuda.max_memory_allocated() / 2**30, "gpu": torch.cuda.get_device_name()}
    if not all(np.isfinite(out[k]).all() for k in ("T_wc", "fov", "depth")):
        raise RuntimeError("the network returned values that are not finite")
    return out


def partners(share: np.ndarray, count: int = 8, min_share: float = 0.05) -> list[np.ndarray]:
    """The photos that see most of the surface of each photo (both ways), best first."""
    s = np.minimum(share, share.T).copy()
    np.fill_diagonal(s, 0.0)
    return [np.array([j for j in np.argsort(-row, kind="stable")[:count] if row[j] >= min_share], int) for row in s]


def agreement(T_a: np.ndarray, T_b: np.ndarray, within_deg: float = 15.0) -> float:
    """Share of the photo pairs with the same relative pose in two results: rotation and direction of the second camera
    differ by less than `within_deg`. World and unit of the two results play no role."""
    i, j = np.triu_indices(len(T_a), 1)

    def relative(T):
        R = np.einsum("nji,njk->nik", T[i, :3, :3], T[j, :3, :3])
        t = np.einsum("nji,nj->ni", T[i, :3, :3], T[j, :3, 3] - T[i, :3, 3])
        return R, t / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)
    (Ra, ta), (Rb, tb) = relative(np.asarray(T_a)), relative(np.asarray(T_b))
    turn = np.degrees(np.arccos(np.clip((np.einsum("nij,nij->n", Ra, Rb) - 1) / 2, -1, 1)))
    direction = np.degrees(np.arccos(np.clip((ta * tb).sum(1), -1, 1)))
    return float(np.mean((turn < within_deg) & (direction < within_deg)))


def second_look(model, images: np.ndarray, T_wc: np.ndarray) -> float:
    """The same photos again with the middle one as the reference. A path that the network knows does not change with
    the reference. A path that it guesses (a table that looks the same from all sides) does."""
    n = len(images)
    order = np.r_[n // 2, np.delete(np.arange(n), n // 2)]
    again = np.empty_like(T_wc)
    again[order] = forward(model, images[order])["T_wc"]
    return agreement(T_wc, again)


def run(scene: Path, out: Path, params: dict) -> dict:
    cap = C.read(SceneBundle(scene).capture_dir)
    if cap.n < 2:
        raise ValueError("poses.vggt needs at least two photos")
    if cap.n > params.get("max_frames", 300):
        raise ValueError(f"{cap.n} photos in one pass; take fewer in the capture stage, or use poses.lingbot for a video")
    out = Path(out)
    t0 = time.time()
    images = network_images([cap.image(i) for i in range(cap.n)])
    model = load_model(params.get("checkpoint"), params.get("revision", HF_REVISION))
    net = forward(model, images)
    T_wc = net["T_wc"]
    agree = second_look(model, images, T_wc) if params.get("second_look", True) else None
    doubt = agree is not None and agree < params.get("min_agreement", 0.5)
    if doubt and params.get("on_doubt", "stop") == "stop":
        raise RuntimeError(f"two passes with different reference photos agree on only {agree:.0%} of the photo pairs, so the "
                           "camera path is a guess. Take more photos and use poses.colmap, or set on_doubt: keep")
    Ks = np.stack([L.capture_intrinsics(v, h, cap.width, cap.height) for v, h in net["fov"]])
    if params.get("shared_intrinsics", True):  # one lens for the whole capture, as in poses.colmap
        Ks = np.tile(np.median(Ks, axis=0), (cap.n, 1, 1))
    K_net = np.stack([L.network_intrinsics(K, cap.width, cap.height) for K in Ks])
    np.savez_compressed(out / "network.npz", T_wc=T_wc, K=Ks, fov=net["fov"])
    share = L.covisibility(net["depth"], K_net, T_wc)
    seen_by = partners(share)
    stats = {"frames": cap.n, "registered": cap.n, "network": {k: net[k] for k in ("seconds", "peak_gpu_gib", "gpu")},
             "weights": params.get("checkpoint") or f"{HF_REPO}@{params.get('revision', HF_REVISION)}",
             "agreement": agree, "in_doubt": bool(doubt), "confidence": float(np.median(net["conf"])),
             "photos_without_partner": [i for i, p in enumerate(seen_by) if not len(p)]}
    refined, reason, extra = False, "not requested", {}
    if params.get("refine", True):
        pairs = L.covisible_pairs(share, min_share=0.05, per_frame=int(params.get("pairs_per_frame", 20)), neighbours=0)
        if pairs:
            rec, good, extra = L.refine(cap, np.median(Ks, axis=0), T_wc, pairs, out / "colmap", params)
            error = extra["error_px_rounds"][-1] if extra["error_px_rounds"] else float("inf")
            refined, reason = L.accept_refinement(cap.n, len(good), error)
        else:
            reason = "no two photos share a surface"
    if refined:
        _, T_cw, K_list = cameras_from_reconstruction(rec, {p.name: i for i, p in enumerate(cap.image_paths)})
        T_cw, Ks = np.stack(T_cw), np.stack(K_list)
        points = list(rec.points3D.values())
        pts = {"xyz": np.array([p.xyz for p in points]), "rgb": np.array([p.color for p in points]),
               "error": np.array([p.error for p in points]), "track": np.array([p.track.length() for p in points])}
    else:
        T_cw = F.invert_rigid(T_wc)
        pts = L.consistent_points(net["depth"], net["conf"], K_net, T_wc, images, partners=seen_by)
    write_cameras(out / "cameras.json", cap, T_cw, world="unknown", metric=False,
                  source="poses.vggt" + (" + refinement" if refined else ""), K_override=Ks)
    np.savez_compressed(out / "points.npz", **pts)
    stats |= {"refined": refined, "refinement": {"reason": reason, **extra}, "points": int(len(pts["xyz"])),
              "median_error_px": float(np.median(pts["error"])) if len(pts["error"]) else None,
              "focal_px": float(Ks[0][0, 0]), "seconds": time.time() - t0}
    (out / "vggt_report.json").write_text(json.dumps(stats, indent=1) + "\n")
    return stats
