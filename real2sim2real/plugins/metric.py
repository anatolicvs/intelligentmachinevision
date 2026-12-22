"""Metric stage: one similarity from the pose world into the testbed world (metres, +Z up, floor at z = 0).

Order of the scale sources (owner decision 2026-12-16, extended 2026-12-17):
1. ARKit trajectory of the capture: metric and gravity-aligned. Other pose sources are aligned to it
   by Sim(3) on the camera centres, as SpAItial's `input_alignment` does.
2. A reference object of known size (later plugin).
3. Metric depth of a network such as ViPE (later plugin).

The floor is the lowest large plane normal to up, found by RANSAC on depth points. Other large
horizontal planes are support candidates (table tops) for the curation stage.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..core import capture as C
from ..core import frames as F
from ..core import geometry as G
from ..core.bundle import SceneBundle
from .poses import read_cameras, write_cameras

SCHEMA = "imv.metric_transform.v1"


def backproject_with_normals(d: np.ndarray, K: np.ndarray, T_wc: np.ndarray, stride: int = 4,
                             max_depth_m: float = 5.0) -> tuple[np.ndarray, np.ndarray]:
    """World points and unit normals of one depth map (depth along the optical axis, K of that map).

    The normal is the cross product of the neighbour differences on the depth grid.
    """
    h, w = d.shape
    v, u = np.mgrid[0:h:stride, 0:w:stride]
    z = d[v, u]
    X = np.stack([(u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z], -1)
    du, dv = X[1:-1, 2:] - X[1:-1, :-2], X[2:, 1:-1] - X[:-2, 1:-1]
    n = np.cross(du, dv)
    n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-12
    Xc, zc = X[1:-1, 1:-1], z[1:-1, 1:-1]
    valid = np.stack([z[1:-1, 2:], z[1:-1, :-2], z[2:, 1:-1], z[:-2, 1:-1], zc])
    ok = np.all((valid > 0) & (valid < max_depth_m), axis=0)
    R, t = T_wc[:3, :3], T_wc[:3, 3]
    return Xc[ok] @ R.T + t, n[ok] @ R.T


def depth_points(cap: C.Capture, T_wc: np.ndarray, stride: int = 4, max_frames: int = 60,
                 max_depth_m: float = 5.0) -> tuple[np.ndarray, np.ndarray]:
    """Back-project the capture depth maps into the pose world, with one surface normal per point.

    Depth maps of any size are matched to K by scaling. Returns points (N, 3) and unit normals (N, 3).
    """
    if not cap.depth_paths:
        raise ValueError("no depth in the capture; a recon point cloud is not wired in yet")
    idx = np.linspace(0, cap.n - 1, min(cap.n, max_frames)).round().astype(int)
    pts, nrm = [], []
    for i in idx:
        d = cap.depth_m(i)
        K = F.scale_intrinsics(cap.K[i], d.shape[1] / cap.width, d.shape[0] / cap.height)
        P, N = backproject_with_normals(d, K, T_wc[i], stride, max_depth_m)
        pts.append(P)
        nrm.append(N)
    return np.concatenate(pts), np.concatenate(nrm)


def horizontal_planes(points: np.ndarray, up: np.ndarray, thresh: float, min_share: float = 0.03,
                      max_planes: int = 4, seed: int = 0) -> list[dict]:
    """Large planes normal to up, by RANSAC with removal. Sorted from low to high."""
    rest = np.ones(len(points), bool)
    planes = []
    for k in range(max_planes):
        if rest.sum() < 100:
            break
        n, d, inl_sub = G.ransac_plane(points[rest], up, thresh, iters=1500, max_tilt_deg=10.0, seed=seed + k)
        inl = np.zeros(len(points), bool)
        inl[np.flatnonzero(rest)[inl_sub]] = True
        if inl.sum() < min_share * len(points):
            break
        P = points[inl]
        planes.append({"normal": n.tolist(), "d": float(d), "height": float(-d), "inliers": int(inl.sum()),
                       "share": float(inl.mean()), "_mask": inl, "_points": P})
        rest &= ~inl
    return sorted(planes, key=lambda p: p["height"])


def merge_planes(planes: list[dict], tol_m: float = 0.05) -> list[dict]:
    """Merge horizontal planes closer than tol_m: noisy depth splits one surface into parallel slices.

    The plane with the most inliers stands for its group; the inlier counts add up.
    """
    out: list[dict] = []
    for p in sorted(planes, key=lambda q: -q["inliers"]):
        near = [q for q in out if abs(q["height"] - p["height"]) < tol_m]
        if near:
            near[0]["inliers"] += p["inliers"]
            near[0]["share"] += p["share"]
        else:
            out.append(dict(p))
    return sorted(out, key=lambda q: q["height"])


def look_at_point(T_wc: np.ndarray) -> np.ndarray:
    """Point closest, in least squares, to all optical axes: the middle of an object-centred capture."""
    A, b = np.zeros((3, 3)), np.zeros(3)
    for T in T_wc:
        c, z = T[:3, 3], T[:3, 2]
        M = np.eye(3) - np.outer(z, z)
        A += M
        b += M @ c
    return np.linalg.solve(A, b)


def gravity_floor(scene: Path, out: Path, params: dict) -> dict:
    """Metric, gravity-aligned world from the selected poses and the capture depth."""
    sb = SceneBundle(scene)
    cams = read_cameras(sb.stage_dir("poses") / "cameras.json")
    cap = C.read(sb.capture_dir)
    T_wc = F.invert_rigid(cams["T_cw"])
    to_gravity = G.Sim3(1.0, np.eye(3), np.zeros(3))
    alignment = None
    if cams["world"] == "y_up" and cams["metric"]:
        scale_source = "arkit"
    elif cap.camera_from_world is not None:
        al = G.align_trajectories(T_wc, cap.world_from_camera())
        to_gravity, alignment, scale_source = al.sim3, al.to_json(), "arkit_alignment"
        T_wc = to_gravity.apply_to_poses(T_wc)
    else:
        raise NotImplementedError("pose world without ARKit trajectory: reference-object and depth-network "
                                  "scale plugins are not written yet")
    # 1. Gravity: the ARKit world is +Y up. Rotate it to +Z up.
    R_up = F.world_rotation("y_up", "z_up")
    T_wc_up = np.einsum("ij,njk->nik", F.homogeneous(R_up), T_wc)
    # 2. Floor and supports from depth points, in the rotated world.
    P, N = depth_points(cap, T_wc_up, stride=params.get("stride", 4))
    flat = np.abs(N[:, 2]) > np.cos(np.radians(params.get("flat_normal_deg", 15.0)))  # walls drop out
    planes = horizontal_planes(P[flat], np.array([0.0, 0.0, 1.0]), thresh=params.get("plane_thresh_m", 0.015),
                               min_share=params.get("min_plane_share", 0.03))
    if not planes:
        raise RuntimeError("no horizontal plane found")
    cam_low = T_wc_up[:, 2, 3].min()
    floor_cands = [p for p in planes if p["height"] < cam_low - params.get("floor_below_camera_m", 0.9)]
    floor = floor_cands[0] if floor_cands else planes[0]
    tilt = float(np.degrees(np.arccos(np.clip(np.asarray(floor["normal"]) @ [0, 0, 1], -1, 1))))
    # 3. Origin: the look-at point of the capture, dropped onto the floor.
    la = look_at_point(T_wc_up)
    shift = np.array([-la[0], -la[1], -floor["height"]])
    to_world = G.Sim3(1.0, R_up, shift)
    world_from_source = G.Sim3(to_world.s * to_gravity.s, to_world.R @ to_gravity.R,
                               to_world.s * to_world.R @ to_gravity.t + to_world.t)
    T_wc_world = world_from_source.apply_to_poses(F.invert_rigid(cams["T_cw"]))
    write_cameras(Path(out) / "cameras.json", cap, F.invert_rigid(T_wc_world), world="z_up", metric=True,
                  source=f"metric.gravity_floor({scale_source})")
    supports = [{"height_m": p["height"] - floor["height"], "inliers": p["inliers"], "share": p["share"],
                 "extent_xy_m": (np.ptp(p["_points"][:, :2], axis=0)).tolist()}
                for p in planes if p is not floor]
    report = {"schema": SCHEMA, "scale_source": scale_source, "source_world": cams["world"],
              "world_from_source": world_from_source.to_json(), "alignment": alignment,
              "floor": {"tilt_to_gravity_deg": tilt, "inliers": floor["inliers"], "share": floor["share"]},
              "supports": supports, "look_at_xy_m": [0.0, 0.0], "points_used": int(len(P)), "flat_points": int(flat.sum())}
    (Path(out) / "metric_transform.json").write_text(json.dumps(report, indent=1) + "\n")
    return {"scale_source": scale_source, "floor_tilt_deg": tilt,
            "support_heights_m": [s["height_m"] for s in supports],
            "rmse_m": alignment["rmse_m"] if alignment else None}
