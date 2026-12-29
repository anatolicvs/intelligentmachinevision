"""Occlusion-aware carving of object points in cluttered scenes (plugin assets.hull_visible).

assets.hull keeps a back-projected point when it falls inside the object mask in at least min_inside of the
views that see it (segment_assets.silhouette_filter). In a cluttered scene that rule removes the points that
another object hides in some views: a view "sees" a point behind another object, and there the mask shows the
other object. This filter lets a view vote only where its own depth map agrees about the point:

    z_j(P) > D_j(u, v) + tol    the point is hidden behind the surface that view j sees: no vote
    z_j(P) < D_j(u, v) - tol    view j looks through the point at a surface behind it: free space, vote "out"
    otherwise                   the point is on the surface that view j sees: vote "in" if mask_j(u, v) is the
                                object, "out" if it is background or a larger instance, no vote if it is a smaller
                                instance (segment.florence_sam2 pastes masks from large to small, so a smaller
                                object's mask covers a support even where the support shows)

with tol = max(tol_m, tol_rel * z). Free-space carving with depth maps follows Curless and Levoy (SIGGRAPH 1996,
the space-carving term of volumetric fusion); the visibility rule is the one of photo-consistent space carving
(Kutulakos and Seitz, IJCV 2000). Afterwards only the largest connected group of occupied voxels stays, so a
detector box that hit a second, similar object in a few views does not add a second cluster.

Plugin assets.hull_visible: the steps of assets.hull (plugins/segment_assets.py) with this filter, depth maps
from depth_from (default "recon/recon.splat_depth", else "capture" or "metric"), and the support height from
the support's own points: the densest 1 cm height bin of a wide, flat segment. On the Mip-NeRF 360 counter the
plane of the monocular depth lies 2.8 cm under the counter surface of the splat (0.900 m and 0.928 m in
results/mipnerf360_counter_scene.json), so the plane height of the metric stage does not match the splat points.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def visible_filter(P: np.ndarray, frames, masks: np.ndarray, iid: int, depth_of, min_inside: float = 0.8,
                   tol_m: float = 0.03, tol_rel: float = 0.04, min_votes: int = 3, max_points: int = 200_000,
                   seed: int = 0) -> np.ndarray:
    """Points of instance iid that the views agree on. frames: (capture index, K, T_world_from_camera)."""
    if len(P) > max_points:
        P = P[np.random.default_rng(seed).choice(len(P), max_points, replace=False)]
    inside = np.zeros(len(P))
    seen = np.zeros(len(P))
    h, w = masks.shape[1:]
    area = np.bincount(masks.reshape(-1), minlength=int(masks.max()) + 1)  # pasting order: large first
    on_top = np.flatnonzero((area < area[iid]) & (np.arange(len(area)) > 0))  # smaller instances paste over iid
    for i, K, T_wc in frames:
        D = depth_of(int(i))
        if D is None:
            continue
        T_cw = np.linalg.inv(T_wc)
        Xc = P @ T_cw[:3, :3].T + T_cw[:3, 3]
        z = Xc[:, 2]
        front = z > 1e-3
        zs = np.where(front, z, 1.0)
        u = np.round(Xc[:, 0] / zs * K[0, 0] + K[0, 2]).astype(int)
        v = np.round(Xc[:, 1] / zs * K[1, 1] + K[1, 2]).astype(int)
        ok = front & (u >= 0) & (u < w) & (v >= 0) & (v < h)
        d = np.zeros(len(P))
        d[ok] = D[v[ok], u[ok]]
        ok &= d > 0
        tol = np.maximum(tol_m, tol_rel * z)
        free = ok & (z < d - tol)            # view j looks through the point
        surf = ok & (np.abs(z - d) <= tol)   # the point lies on the surface view j sees
        lab = np.zeros(len(P), int)
        lab[surf] = masks[int(i)][v[surf], u[surf]]
        surf &= ~np.isin(lab, on_top)        # covered by a smaller instance's mask: no vote
        seen += free | surf
        inside += surf & (lab == iid)
    keep = (seen >= min_votes) & (inside >= min_inside * seen)
    return largest_cluster(P[keep])


def largest_cluster(P: np.ndarray, voxel_m: float = 0.02) -> np.ndarray:
    """Points of the largest 26-connected group of occupied voxels."""
    if len(P) == 0:
        return P
    from scipy import ndimage
    lo = P.min(0)
    idx = np.floor((P - lo) / voxel_m).astype(int)
    grid = np.zeros(idx.max(0) + 1, bool)
    grid[tuple(idx.T)] = True
    lab, n = ndimage.label(grid, structure=np.ones((3, 3, 3), bool))
    if n <= 1:
        return P
    labels = lab[tuple(idx.T)]
    best = np.bincount(labels)[1:].argmax() + 1
    return P[labels == best]


def top_plane(P: np.ndarray, bin_m: float = 0.01) -> tuple[float, float]:
    """Height of the densest horizontal layer of the points (1 cm bins, refined by the median within 1.5 cm) and
    the share of the points within 2 cm of it."""
    edges = np.arange(P[:, 2].min(), P[:, 2].max() + bin_m, bin_m)
    if len(edges) < 2:
        return float(np.median(P[:, 2])), 1.0
    counts, edges = np.histogram(P[:, 2], edges)
    k = int(np.argmax(counts))
    z0 = 0.5 * (edges[k] + edges[k + 1])
    z = float(np.median(P[np.abs(P[:, 2] - z0) < 0.015, 2]))
    return z, float(np.mean(np.abs(P[:, 2] - z) < 0.02))


def _depth_loader(sb, cap, depth_from: str):
    from PIL import Image
    if depth_from == "capture":
        return cap.depth_m
    folder = sb.stage_dir("metric") / "depth" if depth_from == "metric" else \
        sb.stage_dir(*depth_from.split("/", 1)) / "depth"
    cache: dict = {}

    def load(i: int):
        if i not in cache:
            p = folder / f"Depth_{i + 1:06d}.png"
            cache[i] = np.asarray(Image.open(p), np.float32) / 1000.0 if p.exists() else None
        return cache[i]
    return load


def run(scene: Path, out: Path, params: dict) -> dict:
    """assets.hull_visible: one convex hull for each segment, carved with visible_filter on consistent depth.

    Three passes. 1: carved points of every segment; a wide segment with a dense top layer is a support.
    2: each other object rests on the support whose top is nearest its bottom (within 4 cm) or whose footprint
    holds its centre. 3: the support prism covers its own top points and the footprints of its objects (the
    carving keeps only the visible parts of a cluttered top), then the meshes. The footprint is the smallest
    rectangle around those points (support_footprint "rect", for tables and worktops) or their convex outline
    ("hull"). params["exclude"]: segment names to leave out (a detector box that followed a different object in
    most views)."""
    import trimesh
    from scipy.spatial import ConvexHull
    from shapely.geometry import Point, Polygon

    from ..core import capture as C
    from ..core import frames as F
    from ..core.bundle import SceneBundle
    from . import segment_assets as SA
    from .poses import read_cameras
    sb = SceneBundle(scene)
    cap = C.read(sb.capture_dir)
    cams = read_cameras(sb.stage_dir("metric") / "cameras.json")
    frames = list(zip(cams["index"], cams["K"], F.invert_rigid(cams["T_cw"])))
    depth_from = params.get("depth_from", "recon/recon.splat_depth")
    depth_of = _depth_loader(sb, cap, depth_from)
    seg = sb.stage_dir("segment")
    masks = np.load(seg / "masks.npz")["instances"]
    segs = json.loads((seg / "instances.json").read_text())["objects"]
    metric = json.loads((sb.stage_dir("metric") / "metric_transform.json").read_text())
    planes = sorted(s["height_m"] for s in metric["supports"])
    exclude = set(params.get("exclude", []))
    out = Path(out)
    (out / "objects").mkdir(parents=True, exist_ok=True)
    (out / "collision").mkdir(exist_ok=True)
    report, items = [], []
    area = np.bincount(masks.reshape(-1), minlength=max(s["instance_id"] for s in segs) + 1)
    for s in sorted(segs, key=lambda q: -int(area[q["instance_id"]])):  # pass 1, large segments first
        iid = s["instance_id"]
        if s["name"] in exclude:
            report.append({"name": s["name"], "skipped": "excluded (params)"})
            continue
        P = SA.object_points(depth_of, frames, masks, iid, params.get("erode_px", 2))
        n_raw = len(P)
        P = visible_filter(P, frames, masks, iid, depth_of, params.get("min_inside", 0.5),
                           tol_m=params.get("tol_m", 0.03), tol_rel=params.get("tol_rel", 0.04))
        P = SA.robust_filter(P) if len(P) else P
        if len(P) < 50:
            report.append({"name": s["name"], "points_raw": int(n_raw), "skipped": "fewer than 50 points"})
            continue
        top_z, share = top_plane(P)
        wide = min(np.ptp(P[:, 0]), np.ptp(P[:, 1])) > params.get("support_min_width_m", 0.3)
        items.append({"seg": s, "P": P, "n_raw": n_raw, "top_z": top_z, "share": share,
                      "support": bool(wide and share >= params.get("support_min_share", 0.3)), "on": []})
    supports = [it for it in items if it["support"]]
    for it in supports:
        it["xy"] = [it["P"][np.abs(it["P"][:, 2] - it["top_z"]) < 0.02][:, :2]]
    for it in items:  # pass 2: the support of each object
        if it["support"]:
            continue
        P = it["P"]
        bottom = float(np.percentile(P[:, 2], 1))
        c = Point(*np.median(P[:, :2], axis=0))

        def near(sp):
            xy = np.vstack(sp["xy"])
            poly = Polygon(xy[ConvexHull(xy).vertices])
            return abs(bottom - sp["top_z"]) < 0.04 or poly.buffer(0.02).contains(c)
        cand = [sp for sp in supports if near(sp)]
        if cand:
            sp = min(cand, key=lambda q: abs(bottom - q["top_z"]))
            it["floor_z"] = sp["top_z"]
            sp["xy"].append(P[:, :2])
            sp["on"].append(it["seg"]["name"])
        else:
            below = [h for h in planes if h <= bottom + 0.02]
            it["floor_z"] = max(below) if below else 0.0
    objs = []
    for it in items:  # pass 3: meshes
        s, P = it["seg"], it["P"]
        if it["support"]:
            floor_z = 0.0
            xy = np.vstack(it["xy"])
            if params.get("support_footprint", "rect") == "rect":
                from ..robots.tidybot import min_area_rect
                c, ax, half = min_area_rect(xy)
                corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * half
                outline = Polygon(c + corners @ ax)
            else:
                outline = Polygon(xy[ConvexHull(xy).vertices])
            hull = trimesh.creation.extrude_polygon(outline, it["top_z"])
        else:
            floor_z = it["floor_z"]
            P = P[P[:, 2] > floor_z + params.get("support_margin_m", 0.005)]
            if len(P) < 50:
                report.append({"name": s["name"], "points_raw": it["n_raw"], "skipped": "no points above the support"})
                continue
            foot = P.copy()
            foot[:, 2] = floor_z  # the hidden bottom rests on the support
            hull = trimesh.convex.convex_hull(np.vstack([P, foot]))
        centre = hull.bounds.mean(axis=0)
        centre[2] = floor_z if it["support"] else hull.bounds[0, 2]
        hull.apply_translation(-centre)
        name = s["name"]
        hull.export(out / "objects" / f"{name}.obj")
        hull.export(out / "collision" / f"{name}_00.obj")
        objs.append({"id": name, "name": name, "label": s["label"], "mesh": f"objects/{name}.obj",
                     "collision": [f"collision/{name}_00.obj"], "position": centre.tolist(),
                     "quaternion_wxyz": [1, 0, 0, 0], "volume_m3": float(hull.volume),
                     "rgba": [*SA._median_colour(cap, masks, s["instance_id"]), 1.0], "support_z": floor_z,
                     "kind": "support" if it["support"] else "object", "source": "assets.hull_visible"})
        report.append({"name": name, "points_raw": it["n_raw"], "points": int(len(P)),
                       "extent_m": np.ptp(P, axis=0).tolist(), "mesh_extent_m": hull.extents.tolist(),
                       "volume_m3": float(hull.volume), "support_top_z_m": it["top_z"] if it["support"] else None,
                       "objects_on_it": it["on"] if it["support"] else None, "rests_at_z_m": floor_z})
    bg = SA._floor_slab(out)
    (out / "instances.json").write_text(json.dumps({"schema": "imv.instances.v1", "objects": objs,
                                                    "background": bg}, indent=1) + "\n")
    (out / "assets_report.json").write_text(json.dumps(report, indent=1) + "\n")
    return {"objects": len(objs), "skipped": sum("skipped" in r for r in report), "depth": depth_from,
            "supports": [[it["seg"]["name"], round(it["top_z"], 4)] for it in supports],
            "metric_planes_m": [round(h, 4) for h in planes]}
