"""Poses stage with a feed-forward network: LingBot-Map 1.0 (Apache-2.0), then an optional COLMAP refinement.

poses.colmap needs matching image details. On a video with plain walls or fast turns it can lose frames or
break into pieces. A feed-forward network predicts one pose, one field of view and one depth map for every
frame in a single pass, so no frame gets lost. Its poses are less exact than a good COLMAP solution.
This plugin takes both strengths:

1. Network: the frames go through LingBot-Map in capture order. The first `scale_frames` frames are read
   together and fix the size of the world; each later frame is read alone, with a memory of the earlier ones.
2. Pairs: the predicted depth and poses tell which frames see the same surface (covisible_pairs). Only these
   pairs are matched, not all n (n - 1) / 2.
3. Refinement (refine: true): SIFT matches of those pairs are triangulated at the network poses, and bundle
   adjustment moves the cameras. Frames with too few observations keep the network pose.
4. Check (accept_refinement): the refined poses replace the network poses only when enough frames have
   observations and the reprojection error is small. Otherwise the network poses stay, and the report says why.

Output: the layout of poses.colmap. cameras.json (world "unknown", not metric, OpenCV camera axes) and
points.npz (xyz, rgb, error in pixels, track length) for the metric stage. Without a refinement the points come
from the predicted depth. `track` then counts the views that agree on the point, and `error` is the
forward-backward distance in pixels (consistent_points).

The report lists sudden turns of the path (turn_jumps). Look at them before you trust the scene.
The frames must be in the order of the video. The scale of the world is free, as with COLMAP.

Pixel centres: the network puts the principal point at (W / 2, H / 2) with the centre of the first pixel at
(0.5, 0.5), as COLMAP does. cameras.json has that centre at (0, 0) (core/frames.py).
"""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import numpy as np

from ..core import capture as C
from ..core import frames as F
from ..core import geometry as G
from ..core.bundle import SceneBundle
from . import colmap_bin as cb
from .poses import write_cameras
from .poses_colmap import cameras_from_reconstruction, thread_count

HF_REPO = "robbyant/lingbot-map"
HF_REVISION = "832df2c9083d335a0b0eb02859a35ae577ad37ed"
HF_FILE = "lingbot-map.pt"
NET_WIDTH, PATCH = 518, 14


# ------------------------------------------------------------------------------------- network input and output
def network_size(width: int, height: int) -> tuple[int, int, int]:
    """(resized height, rows cut at the top, input height) for the network width of 518 pixels.

    The height is a multiple of the 14 pixel patch. A portrait frame is cut to a square around its centre."""
    resized = max(PATCH, round(height * NET_WIDTH / width / PATCH) * PATCH)
    top = max(0, (resized - NET_WIDTH) // 2)
    return resized, top, min(resized, NET_WIDTH)


def capture_intrinsics(fov_h: float, fov_w: float, width: int, height: int) -> np.ndarray:
    """K of the capture frame (OpenCV pixel centres) from the predicted vertical and horizontal field of view."""
    resized, top, h = network_size(width, height)
    sx, sy = width / NET_WIDTH, height / resized
    K = np.array([[NET_WIDTH / 2 / np.tan(fov_w / 2) * sx, 0.0, NET_WIDTH / 2 * sx],
                  [0.0, h / 2 / np.tan(fov_h / 2) * sy, (h / 2 + top) * sy],
                  [0.0, 0.0, 1.0]])
    return F.convert_intrinsics(K, "colmap", "opencv")


def network_intrinsics(K: np.ndarray, width: int, height: int) -> np.ndarray:
    """The inverse of the resize in capture_intrinsics: K of the depth map (OpenCV pixel centres)."""
    resized, top, _ = network_size(width, height)
    K = F.convert_intrinsics(K, "opencv", "colmap")
    K = np.diag([NET_WIDTH / width, resized / height, 1.0]) @ K
    K[1, 2] -= top
    return F.convert_intrinsics(K, "colmap", "opencv")


def predict(cap: C.Capture, params: dict) -> dict:
    """Run the network. Returns T_wc (n, 4, 4), fov (n, 2: vertical, horizontal), depth and conf (n, h, w)."""
    import torch
    from huggingface_hub import hf_hub_download
    from lingbot_map.models.gct_stream import GCTStream
    from lingbot_map.utils.pose_enc import pose_encoding_to_extri_intri
    from PIL import Image

    resized, top, h = network_size(cap.width, cap.height)
    images = np.stack([np.asarray(Image.fromarray(cap.image(i)).resize((NET_WIDTH, resized), Image.BICUBIC))[top:top + h]
                       for i in range(cap.n)])
    images = torch.from_numpy(images).permute(0, 3, 1, 2).float() / 255.0
    weights = params.get("checkpoint") or hf_hub_download(HF_REPO, HF_FILE, revision=params.get("revision", HF_REVISION))
    scale_frames = min(int(params.get("scale_frames", 8)), cap.n)
    model = GCTStream(img_size=NET_WIDTH, patch_size=PATCH, enable_3d_rope=True, max_frame_num=max(1024, cap.n + 1),
                      kv_cache_sliding_window=64, kv_cache_scale_frames=scale_frames, kv_cache_cross_frame_special=True,
                      kv_cache_include_scale_frames=True, use_sdpa=True,
                      camera_num_iterations=int(params.get("camera_iterations", 4)))
    state = torch.load(weights, map_location="cpu", weights_only=True)
    model.load_state_dict(state.get("model", state), strict=True)
    native_bf16 = torch.cuda.get_device_capability()[0] >= 8
    dtype = torch.bfloat16 if native_bf16 else torch.float16
    if native_bf16:
        model.aggregator.to(dtype=dtype)
    model.cuda().eval()
    # Up to 320 frames enter the memory of the network one by one; a longer video stores every k-th frame.
    keyframes = int(params.get("keyframe_interval") or -(-cap.n // 320))
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    with torch.inference_mode(), torch.autocast("cuda", dtype=dtype):
        pred = model.inference_streaming(images, num_scale_frames=scale_frames, keyframe_interval=keyframes,
                                         output_device=torch.device("cpu"))
    seconds = time.time() - t0
    enc = pred["pose_enc"].float()
    c2w = pose_encoding_to_extri_intri(enc, (h, NET_WIDTH))[0][0].double().numpy()
    T_wc = np.tile(np.eye(4), (cap.n, 1, 1))
    T_wc[:, :3, :] = c2w
    U, _, Vt = np.linalg.svd(T_wc[:, :3, :3])  # float32 rotations to exact ones
    T_wc[:, :3, :3] = U @ Vt
    out = {"T_wc": T_wc, "fov": enc[0, :, 7:9].double().numpy(), "depth": pred["depth"][0, ..., 0].float().numpy(),
           "conf": pred["depth_conf"][0].float().numpy(), "images": (images.permute(0, 2, 3, 1).numpy() * 255).astype(np.uint8),
           "seconds": seconds, "peak_gpu_gib": torch.cuda.max_memory_allocated() / 2**30,
           "gpu": torch.cuda.get_device_name(), "keyframe_interval": keyframes}
    if not all(np.isfinite(out[k]).all() for k in ("T_wc", "fov", "depth")):
        raise RuntimeError("the network returned values that are not finite")
    return out


# --------------------------------------------------------------------------------------- geometry from the depth
def _sample(depth: np.ndarray, uv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Nearest depth at pixel positions uv; second output: inside the picture and depth > 0."""
    h, w = depth.shape
    u, v = np.floor(uv[:, 0] + 0.5), np.floor(uv[:, 1] + 0.5)
    ok = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    d = np.zeros(len(uv))
    d[ok] = depth[v[ok].astype(int), u[ok].astype(int)]
    return d, ok & (d > 0)


def _lift(uv: np.ndarray, d: np.ndarray, K: np.ndarray, T_wc: np.ndarray) -> np.ndarray:
    cam = np.stack([(uv[:, 0] - K[0, 2]) / K[0, 0] * d, (uv[:, 1] - K[1, 2]) / K[1, 1] * d, d], 1)
    return cam @ T_wc[:3, :3].T + T_wc[:3, 3]


def _grid(shape: tuple[int, int], stride: int) -> np.ndarray:
    v, u = np.mgrid[stride // 2:shape[0]:stride, stride // 2:shape[1]:stride]
    return np.stack([u.ravel(), v.ravel()], 1).astype(float)


def covisibility(depth: np.ndarray, K: np.ndarray, T_wc: np.ndarray, stride: int = 32, rel_tol: float = 0.1) -> np.ndarray:
    """(n, n) share of the depth samples of frame i that frame j sees too: inside j, and not behind its surface."""
    n = len(depth)
    T_cw = F.invert_rigid(T_wc)
    uv = _grid(depth.shape[1:], stride)
    out = np.zeros((n, n))
    for i in range(n):
        d, ok = _sample(depth[i], uv)
        P = _lift(uv[ok], d[ok], K[i], T_wc[i])
        for j in range(n):
            q, z = F.project(K[j], T_cw[j], P)
            front = z > 1e-9
            dj, seen = _sample(depth[j], np.where(front[:, None], q, -1e6))
            out[i, j] = np.mean(seen & front & (np.abs(z - dj) < rel_tol * np.maximum(dj, 1e-9))) if len(P) else 0.0
    return out


def covisible_pairs(share: np.ndarray, min_share: float = 0.15, per_frame: int = 20, neighbours: int = 3) -> list[tuple[int, int]]:
    """Image pairs to match: the best `per_frame` partners of each frame, and always its next frames in time."""
    s = np.minimum(share, share.T).copy()
    np.fill_diagonal(s, 0.0)
    n = len(s)
    pairs = {(i, j) for i in range(n) for j in range(i + 1, min(n, i + 1 + neighbours))}
    for i in range(n):
        pairs |= {(min(i, int(j)), max(i, int(j))) for j in np.argsort(-s[i], kind="stable")[:per_frame] if s[i, j] >= min_share}
    return sorted(pairs)


def consistent_points(depth: np.ndarray, conf: np.ndarray, K: np.ndarray, T_wc: np.ndarray, images: np.ndarray,
                      stride: int = 8, offsets=(-8, -4, -2, -1, 1, 2, 4, 8), rel_tol: float = 0.05,
                      conf_quantile: float = 0.2, partners=None) -> dict:
    """World points of the depth maps, each checked in neighbouring views.

    A sample goes into view j. The depth of view j at that pixel, lifted and moved back into view i, gives a second
    position of the sample in view i. View j agrees when its depth is within rel_tol. track = 1 + agreeing views,
    error = median distance of these second positions to the sample, in pixels.
    The views are the frames at `offsets` in time. For photos without a time order, partners[i] lists them instead."""
    n = len(depth)
    T_cw = F.invert_rigid(T_wc)
    uv = _grid(depth.shape[1:], stride)
    iu, iv = uv[:, 0].astype(int), uv[:, 1].astype(int)
    parts: dict[str, list] = {"xyz": [], "rgb": [], "error": [], "track": []}
    for i in range(n):
        d, ok = _sample(depth[i], uv)
        ok &= conf[i][iv, iu] >= np.quantile(conf[i], conf_quantile)
        p = uv[ok]
        P = _lift(p, d[ok], K[i], T_wc[i])
        views = [i + o for o in offsets] if partners is None else [int(j) for j in partners[i]]
        dist = np.full((len(p), max(1, len(views))), np.nan)
        for k, j in enumerate(views):
            if not 0 <= j < n:
                continue
            q, z = F.project(K[j], T_cw[j], P)
            front = z > 1e-9
            q = np.where(front[:, None], q, -1e6)
            dj, seen = _sample(depth[j], q)
            agree = seen & front & (np.abs(z - dj) < rel_tol * np.maximum(dj, 1e-9))
            back, _ = F.project(K[i], T_cw[i], _lift(np.floor(q[agree] + 0.5), dj[agree], K[j], T_wc[j]))
            # The nearest pixel of view j is up to half a pixel away from q: take that shift out again.
            here, _ = F.project(K[i], T_cw[i], _lift(np.floor(q[agree] + 0.5), z[agree], K[j], T_wc[j]))
            dist[agree, k] = np.linalg.norm(back - here, axis=1)
        track = 1 + np.isfinite(dist).sum(1)
        keep = track >= 2
        parts["xyz"].append(P[keep])
        parts["rgb"].append(images[i][iv[ok][keep], iu[ok][keep]])
        parts["error"].append(np.nanmedian(dist[keep], axis=1) if keep.any() else np.zeros(0))
        parts["track"].append(track[keep])
    return {k: np.concatenate(v) for k, v in parts.items()}


# --------------------------------------------------------------------------------------------------- refinement
def accept_refinement(n_frames: int, well_observed: int, error_px: float, min_share: float = 0.9,
                      max_error_px: float = 2.0) -> tuple[bool, str]:
    """Decide between the refined poses and the network poses. error_px: median reprojection error of the points."""
    if well_observed < min_share * n_frames:
        return False, f"only {well_observed} of {n_frames} frames have enough observations"
    if not error_px <= max_error_px:
        return False, f"reprojection error {error_px:.2f} px is above {max_error_px} px"
    return True, "accepted"


def refine(cap: C.Capture, K: np.ndarray, T_wc: np.ndarray, pairs: list[tuple[int, int]], work: Path, params: dict):
    """Triangulate SIFT matches of `pairs` at the given poses, then bundle adjustment. One shared PINHOLE camera.

    Returns (reconstruction, frame numbers with enough observations, statistics)."""
    import pycolmap
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    db, threads = work / "database.db", thread_count(params)
    names = [p.name for p in cap.image_paths]
    K_colmap = F.convert_intrinsics(K, "opencv", "colmap")
    cam = [K_colmap[0, 0], K_colmap[1, 1], K_colmap[0, 2], K_colmap[1, 2]]
    reader = pycolmap.ImageReaderOptions()
    reader.camera_params = ",".join(map(str, cam))
    sift, matching = pycolmap.SiftExtractionOptions(), pycolmap.SiftMatchingOptions()
    sift.num_threads = matching.num_threads = threads
    sift.max_num_features = int(params.get("max_features", 8192))
    t0 = time.time()
    pycolmap.extract_features(db, cap.root / "images", camera_mode=pycolmap.CameraMode.SINGLE, camera_model="PINHOLE",
                              reader_options=reader, sift_options=sift, device=pycolmap.Device.cpu)
    t1 = time.time()
    match_pairs(db, [(names[i], names[j]) for i, j in pairs], work / "pairs.txt", matching)
    t2 = time.time()
    with pycolmap.Database(db) as d:
        db_images, db_cams = d.read_all_images(), d.read_all_cameras()
        inliers = d.read_two_view_geometry_num_inliers()[1]
    model = work / "known"
    model.mkdir()
    index = {name: i for i, name in enumerate(names)}
    T_cw = F.invert_rigid(T_wc)
    cb.write_cameras(model / "cameras.bin", [cb.Camera(c.camera_id, "PINHOLE", cap.width, cap.height, np.array(cam))
                                             for c in db_cams])
    cb.write_images(model / "images.bin", [cb.Image(m.image_id, cb.rotmat_to_qvec(T_cw[index[m.name]][:3, :3]),
                                                    T_cw[index[m.name]][:3, 3], m.camera_id, m.name) for m in db_images])
    cb.write_points3d(model / "points3D.bin", np.zeros((0, 3)), np.zeros((0, 3)))
    rec = pycolmap.Reconstruction(str(model))
    min_obs = int(params.get("min_observations", 30))
    options = pycolmap.IncrementalPipelineOptions()
    options.num_threads = threads
    errors = []
    # pycolmap raises an error when no pair has enough inliers: then there is nothing to triangulate.
    usable = max(inliers, default=0) >= options.min_num_matches
    for k in range(int(params.get("rounds", 3)) if usable else 0):  # better poses let more matches through, so triangulate again
        out = work / f"round{k}"
        out.mkdir()
        rec = pycolmap.triangulate_points(rec, db, cap.root / "images", out, clear_points=True, options=options)
        if rec.num_points3D() < 100:
            break
        ba = pycolmap.BundleAdjustmentOptions()
        ba.refine_principal_point = ba.refine_extra_params = ba.print_summary = False
        ba.refine_focal_length = True
        ba.loss_function_type, ba.loss_function_scale = pycolmap.LossFunctionType.CAUCHY, 1.0
        ba.solver_options.num_threads = threads
        config = pycolmap.BundleAdjustmentConfig()
        for m in rec.images.values():
            config.add_image(m.image_id)
            if m.num_points3D < min_obs:
                config.set_constant_rig_from_world_pose(m.frame_id)
        config.fix_gauge(pycolmap.BundleAdjustmentGauge.TWO_CAMS_FROM_WORLD)
        pycolmap.create_default_bundle_adjuster(ba, config, rec).solve()
        rec.update_point_3d_errors()
        # The median: a few points behind a camera have an error without a limit, and the metric stage drops them.
        errors.append(float(np.median([p.error for p in rec.points3D.values()])))
    good = sorted(index[m.name] for m in rec.images.values() if m.num_points3D >= min_obs)
    stats = {"pairs": len(pairs), "points": int(rec.num_points3D()), "error_px_rounds": errors, "well_observed": len(good),
             "seconds": {"features": t1 - t0, "matching": t2 - t1, "adjustment": time.time() - t2}, "num_threads": threads}
    return rec, good, stats


def match_pairs(db: Path, pairs: list[tuple[str, str]], pairs_file: Path, matching) -> None:
    """Match the listed image pairs on the GPU (or the CPU without one), then check their geometry.

    pycolmap 3.12 has no matcher for a pair list. So mutual_matches applies the limits of SiftMatchingOptions,
    and pycolmap.verify_matches does the geometric check."""
    import pycolmap
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    with pycolmap.Database(db) as d:
        ids = {m.name: m.image_id for m in d.read_all_images()}
        desc = {}
        for name, i in ids.items():
            x = torch.from_numpy(np.array(d.read_descriptors(i), np.float32)).to(device)
            desc[name] = x / x.norm(dim=1, keepdim=True).clamp_min(1e-9)
        written = 0
        for a, b in pairs:
            m = mutual_matches(desc[a], desc[b], matching.max_ratio, matching.max_distance)
            if len(m) >= 15:  # the default min_num_inliers of COLMAP
                d.write_matches(ids[a], ids[b], m)
                written += 1
    if not written:  # pycolmap ends the whole process when it gets nothing to check
        return
    pairs_file.write_text("".join(f"{a} {b}\n" for a, b in pairs))
    pycolmap.verify_matches(db, pairs_file)


def mutual_matches(a, b, max_ratio: float = 0.8, max_distance: float = 0.7) -> np.ndarray:
    """(m, 2) indices of mutual nearest neighbours of unit descriptors (torch) that pass Lowe's ratio test both ways.

    The distance is the angle between two descriptors, as in COLMAP."""
    import torch
    if min(len(a), len(b)) < 2:
        return np.zeros((0, 2), np.uint32)
    cos = a @ b.T

    def best(x):
        top = x.topk(2, dim=1)
        angle = torch.arccos(top.values.clamp(-1.0, 1.0))
        return top.indices[:, 0], (angle[:, 0] < max_ratio * angle[:, 1]) & (angle[:, 0] <= max_distance)

    ab, ok_a = best(cos)
    ba, ok_b = best(cos.T)
    i = torch.arange(len(a), device=a.device)
    keep = ok_a & ok_b[ab] & (ba[ab] == i)
    return torch.stack([i[keep], ab[keep]], 1).cpu().numpy().astype(np.uint32)


def turn_jumps(T_wc: np.ndarray, factor: float = 6.0, min_deg: float = 30.0) -> list[int]:
    """Frames k with a sudden turn from frame k - 1: over min_deg and over `factor` times the median turn.

    A room that looks the same after a quarter turn (a square table on a checkerboard floor) can fool the network
    and COLMAP alike: the path then jumps by 90 degrees while every reprojection error stays small."""
    R = T_wc[:, :3, :3]
    turn = np.array([G.rotation_angle_deg(a.T @ b) for a, b in zip(R[:-1], R[1:])])
    return (np.flatnonzero(turn > max(min_deg, factor * float(np.median(turn)))) + 1).tolist()


# --------------------------------------------------------------------------------------------------- the plugin
def run(scene: Path, out: Path, params: dict) -> dict:
    cap = C.read(SceneBundle(scene).capture_dir)
    if cap.n < 2:
        raise ValueError("poses.lingbot needs at least two frames")
    out = Path(out)
    t0 = time.time()
    net = predict(cap, params)
    T_wc = net["T_wc"]
    Ks = np.stack([capture_intrinsics(v, h, cap.width, cap.height) for v, h in net["fov"]])
    if params.get("shared_intrinsics", True):  # one lens for the whole capture, as in poses.colmap
        Ks = np.tile(np.median(Ks, axis=0), (cap.n, 1, 1))
    K_net = np.stack([network_intrinsics(K, cap.width, cap.height) for K in Ks])
    np.savez_compressed(out / "network.npz", T_wc=T_wc, K=Ks, fov=net["fov"])
    stats = {"frames": cap.n, "registered": cap.n, "network": {k: net[k] for k in ("seconds", "peak_gpu_gib", "gpu", "keyframe_interval")},
             "weights": f"{HF_REPO}@{params.get('revision', HF_REVISION)}"}
    refined, reason, extra = False, "not requested", {}
    if params.get("refine", True):
        share = covisibility(net["depth"], K_net, T_wc)
        pairs = covisible_pairs(share, per_frame=int(params.get("pairs_per_frame", 20)))
        rec, good, extra = refine(cap, np.median(Ks, axis=0), T_wc, pairs, out / "colmap", params)
        error = extra["error_px_rounds"][-1] if extra["error_px_rounds"] else float("inf")
        refined, reason = accept_refinement(cap.n, len(good), error)
    if refined:
        _, T_cw, K_list = cameras_from_reconstruction(rec, {p.name: i for i, p in enumerate(cap.image_paths)})
        T_cw, Ks = np.stack(T_cw), np.stack(K_list)
        points = list(rec.points3D.values())
        pts = {"xyz": np.array([p.xyz for p in points]), "rgb": np.array([p.color for p in points]),
               "error": np.array([p.error for p in points]), "track": np.array([p.track.length() for p in points])}
    else:
        T_cw = F.invert_rigid(T_wc)
        pts = consistent_points(net["depth"], net["conf"], K_net, T_wc, net["images"])
    write_cameras(out / "cameras.json", cap, T_cw, world="unknown", metric=False,
                  source="poses.lingbot" + (" + refinement" if refined else ""), K_override=Ks)
    np.savez_compressed(out / "points.npz", **pts)
    stats |= {"refined": refined, "refinement": {"reason": reason, **extra}, "points": int(len(pts["xyz"])),
              "median_error_px": float(np.median(pts["error"])) if len(pts["error"]) else None,
              "turn_jumps": turn_jumps(F.invert_rigid(T_cw)),
              "focal_px": float(Ks[0][0, 0]), "seconds": time.time() - t0}
    (out / "lingbot_report.json").write_text(json.dumps(stats, indent=1) + "\n")
    return stats
