"""Stage "assets": repair the poses of the objects of another assets plugin (core/placement.py).

assets.rest copies the assets of params["base"], then for each object that is not a support:

1. "twins": true: choose the way round by render-and-compare against the capture photos, the metric depth and the
   instance masks, then refine it. Use it for meshes whose orientation is a guess, such as generated ones.
2. Find the surface below the object: the top of the support whose footprint holds the object's centre.
3. Turn the support face flat and drop the object to that surface, with a small clearance.

An object that floats above the surface by more than a fifth of its height can stand on another object. It stays
where it is when another object lies under it. With nothing under it, it drops up to "free_drop_m". The output keeps
the layout of the base assets (instances.json, objects/, collision/), so the later stages read it as it is.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np

from ..core import placement as P
from ..core.bundle import SceneBundle


def _pose(o: dict) -> np.ndarray:
    from scipy.spatial.transform import Rotation
    w, x, y, z = o.get("quaternion_wxyz", [1, 0, 0, 0])
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat([x, y, z, w]).as_matrix()
    T[:3, 3] = o["position"]
    return T


def _set_pose(o: dict, T: np.ndarray) -> None:
    from scipy.spatial.transform import Rotation
    x, y, z, w = Rotation.from_matrix(T[:3, :3]).as_quat()
    o["quaternion_wxyz"] = [float(w), float(x), float(y), float(z)]
    o["position"] = T[:3, 3].tolist()


def _collision_vertices(adir: Path, o: dict) -> np.ndarray:
    import trimesh
    return np.concatenate([trimesh.load(adir / f, force="mesh").vertices for f in o["collision"]])


def _supports(inst: dict, adir: Path, ids: list[str] | None, min_width_m: float) -> list[dict]:
    """Objects that carry others: named in `ids`, else marked kind "support", else wide in both directions."""
    from shapely.geometry import MultiPoint
    ids = ids or [o["id"] for o in inst["objects"] if o.get("kind") == "support"]
    out = []
    for o in inst["objects"]:
        V = P.move(_pose(o), _collision_vertices(adir, o))
        wide = np.ptp(V[:, :2], axis=0).min() >= min_width_m
        if (o["id"] in ids) if ids else wide:
            out.append({"id": o["id"], "top": float(V[:, 2].max()), "area": MultiPoint(V[:, :2]).convex_hull})
    return out


def _views(sb: SceneBundle, iid: int, count: int) -> list[P.View]:
    """Photos that show the most of an instance, with depth and mask, at the resolution of the masks."""
    from PIL import Image

    from ..core import capture as C
    from ..core import frames as F
    from .poses import read_cameras
    cap = C.read(sb.capture_dir)
    cams = read_cameras(sb.stage_dir("metric") / "cameras.json")
    masks = np.load(sb.stage_dir("segment") / "masks.npz")["instances"]
    h, w = masks.shape[1:]
    idx = np.asarray(cams["index"])
    seen = np.array([np.count_nonzero(masks[i] == iid) for i in idx])
    parts = np.array_split(np.arange(len(idx)), count)  # one photo from each part of the path: different sides
    picks = [p[np.argmax(seen[p])] for p in parts if len(p) and seen[p].max() >= 50]
    out = []
    for k in picks:
        i = int(idx[k])
        rgb = np.asarray(Image.open(cap.image_paths[i]).convert("RGB").resize((w, h)), float)
        d = np.asarray(Image.fromarray(cap.depth_m(i).astype(np.float32)).resize((w, h), Image.NEAREST))
        K = F.scale_intrinsics(np.asarray(cams["K"][k]), w / cap.width, h / cap.height)
        out.append(P.View(rgb, d, masks[i] == iid, K, np.asarray(cams["T_cw"][k])))
    return out


def _instance_ids(sb: SceneBundle) -> dict[str, int]:
    rows = json.loads((sb.stage_dir("segment") / "instances.json").read_text())["objects"]
    return {r["name"]: r["instance_id"] for r in rows}


def rest(scene: Path, out: Path, params: dict) -> dict:
    """params: base ("assets.hull"), twins (False), n_views (5), supports (ids, optional), support_min_width_m (0.3),
    clearance_m (0.0005), max_turn_deg (45), max_gap_fraction (0.2),
    free_drop_m (0.05; 0 is the upstream rule), support_face ("hull" or "box")."""
    import trimesh
    out, sb = Path(out), SceneBundle(scene)
    adir = sb.stage_dir("assets", params["base"])
    if not (adir / "instances.json").exists():
        raise FileNotFoundError(f"run {params['base']} first: no instances.json in {adir}")
    shutil.copytree(adir, out, dirs_exist_ok=True, ignore=shutil.ignore_patterns("result.json", "log.txt"))
    inst = json.loads((adir / "instances.json").read_text())
    supports = _supports(inst, adir, params.get("supports"), params["support_min_width_m"])
    names = {s["id"] for s in supports}
    iids = _instance_ids(sb) if params["twins"] else {}
    up, report = np.array([0.0, 0.0, 1.0]), []
    from shapely.geometry import MultiPoint, Point
    items = {}
    for o in inst["objects"]:
        if o["id"] not in names:
            V = P.move(_pose(o), _collision_vertices(adir, o))
            items[o["id"]] = (float(V[:, 2].min()), MultiPoint(V[:, :2]).convex_hull)
    for o in inst["objects"]:
        if o["id"] in names:
            continue
        T, row = _pose(o), {"id": o["id"]}
        if params["twins"] and o["name"] in iids:
            views = _views(sb, iids[o["name"]], int(params["n_views"]))
            if views:
                mesh = trimesh.load(adir / o["mesh"], force="mesh")
                C = np.asarray(mesh.visual.to_color().face_colors if hasattr(mesh.visual, "to_color")
                               else mesh.visual.face_colors)[:, :3].astype(float)
                sc = P.Scorer(P.move(T, np.asarray(mesh.vertices)), np.asarray(mesh.faces), C, views)
                name, M, costs = P.choose_twin(sc, up)
                M, cost = P.refine(sc, M)
                T = M @ T
                row |= {"twin": name, "costs": costs, "refined_cost": cost, "views": len(views)}
        V = P.move(T, _collision_vertices(adir, o))
        centre, tall = Point(V[:, :2].mean(axis=0)), float(np.ptp(V[:, 2]))
        below = [s for s in supports if s["area"].contains(centre) and V[:, 2].max() > s["top"] - tall]
        top = max((s["top"] for s in below), default=0.0)
        z, area = items[o["id"]]
        under = [k for k, (z2, a2) in items.items() if k != o["id"] and z2 < z and a2.intersects(area)]
        M, rep = P.rest_on_plane(V, top, up, max_turn_deg=params["max_turn_deg"], clearance=params["clearance_m"],
                                 max_gap_fraction=params["max_gap_fraction"], support=params["support_face"],
                                 max_gap_m=0.0 if under else params["free_drop_m"])
        _set_pose(o, M @ T)
        if rep["action"] != "left":
            o["support_z"] = top
        report.append(row | rep | {"surface_z_m": top, "objects_under": under})
    (out / "instances.json").write_text(json.dumps(inst, indent=1) + "\n")
    (out / "rest_report.json").write_text(json.dumps({"base": params["base"], "supports": sorted(names),
                                                      "objects": report}, indent=1) + "\n")
    return {"objects": len(report), "rested": sum(r["action"] == "rested" for r in report),
            "left": sum(r["action"] == "left" for r in report),
            "max_turn_deg": max((r["turn_deg"] for r in report), default=0.0)}
