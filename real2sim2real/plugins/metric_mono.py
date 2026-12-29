"""Metric stage without ARKit and LiDAR: scale from a metric depth network, gravity from the support plane.

1. Depth Anything 3 metric (DA3METRIC-LARGE, Apache-2.0) gives one depth map for each registered
   frame. Its output is canonical: metres = focal_px x output / 300 (depth_anything_3,
   utils/alignment.py, apply_metric_scaling), with the focal length at the processed resolution.
2. Scale s: median over all structure-from-motion points of (network depth / SfM depth) at the pixel
   where each point projects. The spread of these ratios is the quality number of the stage. Each
   depth map is then multiplied by s / s_k, with s_k the median ratio of frame k alone, so that all
   maps agree with one world.
3. Up: people hold the phone level, so the sideways axis of every camera is horizontal and up is the
   direction square to all of them (camera_up). Then refine with the largest horizontal plane of the metric depth points (the table top in a tabletop scan).
4. Floor: the lowest large horizontal plane at least 0.4 m under that support. A tabletop scan often
   misses the floor: then the support goes to `table_height_m` (default 0.75 m) and the report says so.

A plain video holds no size, and the network can guess it wrong (the ruler corrections in
results/photos_to_pick.json are 0.85 to 0.99). `ruler` fixes that with one straight edge that you measured in
the room: {frame, a, b, length_m} (see ruler_correction).

With metric poses (the poses stage wrote metric: true, for example an ARKit trajectory), the pose
scale stays (keep_pose_scale): step 2 then only brings each depth map to that scale, and with a
gravity-aligned world (y_up) step 3 starts from its +Y. Only then, frames that a phone stored sideways (an
iPhone held upright stores landscape sensor frames) are turned upright for the network, and the depth back.
floor_plane "lowest" takes the lowest large plane as the floor (a room scan, where the largest plane
is often the floor itself).

Outputs: cameras.json (world z_up, metric), metric_transform.json, depth/Depth_NNNNNN.png (network
depth after the median alignment, millimetres, capture resolution) and points.npz in the new world.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..core import capture as C
from ..core import frames as F
from ..core import geometry as G
from ..core.bundle import SceneBundle
from .metric import backproject_with_normals, horizontal_planes, look_at_point, merge_planes
from .poses import read_cameras, write_cameras

DA3_REPO = "depth-anything/DA3METRIC-LARGE"
DA3_REVISION = "4010e39"


def upright_turns(T_cw: np.ndarray, up_world: np.ndarray) -> list[int]:
    """Number k of counter-clockwise quarter turns (np.rot90) that make each frame upright.

    The world up direction in camera axes is (a, b, c); image up is -y. One quarter turn maps the
    image direction (a, b) to (b, -a), so up to the right (a = 1) needs k = 1, up to the left k = 3
    and up along +y (upside down) k = 2."""
    ks = []
    for T in T_cw:
        a, b, _ = T[:3, :3] @ up_world
        if abs(a) > abs(b):
            ks.append(1 if a > 0 else 3)
        else:
            ks.append(0 if b < 0 else 2)
    return ks


def camera_up(T_wc: np.ndarray, min_spread: float = 0.02, max_roll: float = 0.02) -> tuple[np.ndarray, str]:
    """Up direction of a hand-held capture, in the pose world, and the rule that gave it ("level" or "mean").

    level: the direction with the least variance of the camera x axes. It also holds for photos from one side.
    mean: the mean camera up axis. It is right only if the cameras surround the scene: from one side, the downward
    tilt of the cameras does not cancel. It stays for captures where the x axes do not tell: they are nearly
    parallel (second eigenvalue under min_spread), or not in one plane (smallest eigenvalue over max_roll). It also
    stays if the two rules differ by more than 45 degrees: then somebody rolled the camera on purpose, or the path is wrong."""
    x, mean = T_wc[:, :3, 0], -T_wc[:, :3, 1].mean(0)
    mean = mean / np.linalg.norm(mean)
    val, vec = np.linalg.eigh(x.T @ x / len(x))
    if val[1] < min_spread or val[0] > max_roll:
        return mean, "mean"
    up = vec[:, 0] if vec[:, 0] @ mean > 0 else -vec[:, 0]
    return (up, "level") if up @ mean > np.cos(np.radians(45.0)) else (mean, "mean")


def metric_depths(images: list[np.ndarray], Ks: np.ndarray, process_res: int, revision: str,
                  turns: list[int] | None = None) -> list[np.ndarray]:
    """DA3 metric depth in metres for each image, at the image resolution. turns: quarter turns that
    make each image upright for the network (upright_turns); the depth comes back in the input layout."""
    import torch
    import torch.nn.functional as TF
    from depth_anything_3.api import DepthAnything3
    model = DepthAnything3.from_pretrained(DA3_REPO, revision=revision).to("cuda").eval()
    out = []
    for n, (img, K) in enumerate(zip(images, Ks)):
        k = 0 if turns is None else int(turns[n]) % 4
        img_u = np.ascontiguousarray(np.rot90(img, k))
        fx, fy = (K[0, 0], K[1, 1]) if k % 2 == 0 else (K[1, 1], K[0, 0])
        with torch.no_grad():
            pred = model.inference([img_u], process_res=process_res)
        d = np.asarray(pred.depth[0], np.float32)
        hp, wp = d.shape
        h, w = img_u.shape[:2]
        focal_proc = 0.5 * (fx * wp / w + fy * hp / h)
        d = d * focal_proc / 300.0
        d = TF.interpolate(torch.from_numpy(d)[None, None], size=(h, w), mode="bilinear", align_corners=False)[0, 0]
        out.append(np.ascontiguousarray(np.rot90(d.numpy(), -k)))
    return out


def sfm_scale(points: np.ndarray, T_cw: np.ndarray, Ks: np.ndarray, depths: list[np.ndarray]) -> dict:
    """Median ratio of network depth to SfM depth at the projections of the SfM points."""
    ratios, per_frame = [], []
    for T, K, d in zip(T_cw, Ks, depths):
        uv, z = F.project(K, T, points)
        h, w = d.shape
        u, v = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
        ok = (z > 1e-6) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
        dz = d[v[ok], u[ok]]
        good = dz > 0
        ratios.append(dz[good] / z[ok][good])
        per_frame.append(float(np.median(ratios[-1])) if good.sum() >= 20 else np.nan)
    r = np.concatenate(ratios)
    med = float(np.median(r))
    mad = float(np.median(np.abs(r - med)))
    pf = np.array(per_frame)
    return {"scale": med, "ratio_mad": mad, "ratio_mad_rel": mad / med, "n": int(len(r)),
            "per_frame": [None if np.isnan(x) else x for x in pf],
            "per_frame_spread_rel": float(np.nanstd(pf) / med)}


def ruler_correction(ruler: dict, idx, Ks: np.ndarray, depths: list[np.ndarray]) -> dict:
    """Real length over estimated length of one straight edge.

    ruler: frame (1-indexed, as in Image_NNNNNN.jpg), a and b (pixels of the two ends), length_m (measured by hand).
    The depth of each end is the median of a small window, so that one bad pixel does not set the size of the room.
    """
    if not ruler["length_m"] > 0:
        raise ValueError("ruler.length_m must be a positive length in metres")
    k = list(idx).index(int(ruler["frame"]) - 1)
    ends = []
    for u, v in (ruler["a"], ruler["b"]):
        w = depths[k][max(0, int(v) - 2):int(v) + 3, max(0, int(u) - 2):int(u) + 3]
        w = w[np.isfinite(w) & (w > 0)]
        if not w.size:
            raise ValueError(f"no depth at the ruler end ({u}, {v})")
        ends.append(np.median(w) * np.linalg.inv(Ks[k]) @ np.array([u, v, 1.0]))
    estimate = float(np.linalg.norm(ends[0] - ends[1]))
    return {**ruler, "estimated_m": estimate, "correction": float(ruler["length_m"]) / estimate}


def level(points: np.ndarray, height: float, band_m: float = 0.04, max_tilt_deg: float = 6.0) -> tuple[np.ndarray, float]:
    """The last degrees of "up": a plane through the triangulated points near the support.

    Returns the turn that makes the plane horizontal, and its new height. A steep plane or too few points change
    nothing.
    """
    P = points[np.abs(points[:, 2] - height) < band_m]
    if len(P) < 200:
        return np.eye(3), height
    A = np.c_[P[:, :2] - P[:, :2].mean(0), np.ones(len(P))]
    q = np.array([0.0, 0.0, np.median(P[:, 2])])
    for tol in (0.03, 0.02, 0.012, 0.008, 0.006, 0.006, 0.006):
        near = np.abs(P[:, 2] - A @ q) < tol
        if near.sum() < 100:
            return np.eye(3), height
        q = np.linalg.lstsq(A[near], P[near, 2], rcond=None)[0]
    if np.degrees(np.arctan(np.hypot(q[0], q[1]))) > max_tilt_deg:
        return np.eye(3), height
    R = G.gravity_alignment(np.array([-q[0], -q[1], 1.0]) / np.sqrt(q[0] ** 2 + q[1] ** 2 + 1))
    return R, float((R @ np.r_[P[:, :2].mean(0), q[2]])[2])


def mono_depth(scene: Path, out: Path, params: dict) -> dict:
    sb = SceneBundle(scene)
    cap = C.read(sb.capture_dir)
    pdir = sb.stage_dir("poses")
    cams = read_cameras(pdir / "cameras.json")
    idx, T_cw, Ks = cams["index"], cams["T_cw"], cams["K"]
    pts = np.load(pdir / "points.npz")
    good = (pts["error"] < params.get("max_point_error_px", 2.0)) & (pts["track"] >= 3)
    P = pts["xyz"][good]
    images = [cap.image(i) for i in idx]
    gravity_known = cams["world"] == "y_up"  # ARKit-style world: +Y is up
    turns = upright_turns(T_cw, np.array([0.0, 1.0, 0.0])) if gravity_known else None
    depths = metric_depths(images, Ks, params.get("process_res", 504), params.get("revision", DA3_REVISION), turns)
    sc = sfm_scale(P, T_cw, Ks, depths)
    keep_scale = params.get("keep_pose_scale", bool(cams.get("metric", False)))
    s = 1.0 if keep_scale else sc["scale"]
    ruler = params.get("ruler")
    if ruler:  # a length that somebody measured in the real room beats the guess of the network
        ruler = ruler_correction(ruler, idx, Ks, [d * (s / f if f else 1.0) for d, f in zip(depths, sc["per_frame"])])
        s *= ruler["correction"]
    # Each frame of the network has its own scale error: bring every depth map to the global scale.
    depths = [d * (s / f if f else 1.0) for d, f in zip(depths, sc["per_frame"])]
    T_wc = F.invert_rigid(T_cw)
    T_wc[:, :3, 3] *= s  # metric pose world
    # Up: +Y of a gravity-aligned world, else from the level camera axes;
    # then the largest near-horizontal plane.
    up0, up_source = (np.array([0.0, 1.0, 0.0]), "poses") if gravity_known else camera_up(T_wc)
    R0 = G.gravity_alignment(up0)
    T_up = np.einsum("ij,njk->nik", F.homogeneous(R0), T_wc)
    pts_m, nrm_m = [], []
    for k in np.linspace(0, len(idx) - 1, min(len(idx), 40)).round().astype(int):
        Pk, Nk = backproject_with_normals(depths[k], Ks[k], T_up[k], stride=params.get("stride", 4),
                                          max_depth_m=params.get("max_depth_m", 6.0))
        pts_m.append(Pk)
        nrm_m.append(Nk)
    Pm, Nm = np.concatenate(pts_m), np.concatenate(nrm_m)
    flat = np.abs(Nm[:, 2]) > np.cos(np.radians(params.get("flat_normal_deg", 25.0)))
    planes = horizontal_planes(Pm[flat], np.array([0.0, 0.0, 1.0]), thresh=params.get("plane_thresh_m", 0.02),
                               min_share=0.03)
    if not planes:
        raise RuntimeError("no horizontal plane: cannot find gravity")
    support = max(planes, key=lambda p: p["inliers"])
    R1 = G.gravity_alignment(np.asarray(support["normal"]))  # small correction of the up guess
    T_up = np.einsum("ij,njk->nik", F.homogeneous(R1), T_up)
    Pm = Pm @ R1.T
    planes = merge_planes(horizontal_planes(Pm[flat], np.array([0.0, 0.0, 1.0]),
                                            thresh=params.get("plane_thresh_m", 0.02), min_share=0.03))
    support = max(planes, key=lambda p: p["inliers"])
    if not gravity_known:
        R2, new = level((s * P) @ (R1 @ R0).T, support["height"])
        T_up, R1 = np.einsum("ij,njk->nik", F.homogeneous(R2), T_up), R2 @ R1
        for p in planes:
            p["height"] += new - support["height"] if p is not support else 0.0
        support["height"] = new
    lower = [p for p in planes if p["height"] < support["height"] - 0.4]
    if params.get("floor_plane", "auto") == "lowest":
        floor_h, floor_source = min(p["height"] for p in planes), "lowest_plane"
    elif lower:
        floor_h, floor_source = min(p["height"] for p in lower), "plane"
    else:
        floor_h, floor_source = support["height"] - params.get("table_height_m", 0.75), "table_height_prior"
    la = look_at_point(T_up)
    shift = np.array([-la[0], -la[1], -floor_h])
    R = R1 @ R0
    world_from_source = G.Sim3(s, R, shift)
    T_final = T_up.copy()
    T_final[:, :3, 3] += shift
    out = Path(out)
    write_cameras(out / "cameras.json", cap, F.invert_rigid(T_final), world="z_up", metric=True,
                  source="metric.mono_depth", index=idx, K_override=Ks)
    from PIL import Image
    (out / "depth").mkdir(exist_ok=True)
    for i, d in zip(idx, depths):
        mm = np.clip(np.round(d * 1000.0), 0, 65535).astype(np.uint16)
        Image.fromarray(mm).save(out / "depth" / f"Depth_{i + 1:06d}.png")
    np.savez_compressed(out / "points.npz", xyz=world_from_source.apply(P), rgb=pts["rgb"][good])
    supports = [{"height_m": p["height"] - floor_h, "inliers": p["inliers"], "share": p["share"]} for p in planes
                if floor_source == "table_height_prior" or p["height"] > floor_h + 0.05]
    report = {"schema": "imv.metric_transform.v1", "scale_source": "ruler" if ruler else "poses" if keep_scale else "da3_metric_depth", "ruler": ruler or None, "da3": {"repo": DA3_REPO,
              "revision": params.get("revision", DA3_REVISION)}, "sfm_scale": sc,
              "world_from_source": world_from_source.to_json(), "up_correction_deg": G.rotation_angle_deg(R1), "up_source": up_source,
              "floor_source": floor_source, "supports": supports, "frames": int(len(idx)),
              "pose_scale_kept": bool(keep_scale), "gravity_from_poses": bool(gravity_known),
              "upright_turns": None if turns is None else {str(k): int(np.sum(np.array(turns) == k)) for k in range(4)}}
    (out / "metric_transform.json").write_text(json.dumps(report, indent=1) + "\n")
    return {"scale": s, "ratio_mad_rel": sc["ratio_mad_rel"], "floor_source": floor_source,
            "support_heights_m": [x["height_m"] for x in supports], "up_correction_deg": report["up_correction_deg"],
            **({"ruler_correction": ruler["correction"]} if ruler else {})}
