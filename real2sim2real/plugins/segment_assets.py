"""Segment and assets stages: instance masks per frame, then one mesh per object.

segment/<plugin>/masks.npz      instances (n, h, w) uint8, 0 = background; ids and labels in instances.json
assets/<plugin>/                the layout of plugins/oracle.py (instances.json, objects/, collision/)

assets.hull builds each object from the capture depth:
1. Back-project the depth pixels inside the eroded mask of the object, in every frame (metric world).
2. Drop outliers: points far from the median in any axis (robust z-score above 4).
3. Close the hidden bottom: the object rests on the support plane below it, so the footprint of the
   points is copied down onto that plane (support-aware completion).
4. Visual and collision mesh: the convex hull.
The support (table) comes from the metric stage plane; the room stays the background.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..core import capture as C
from ..core import frames as F
from ..core.bundle import SceneBundle
from .poses import read_cameras


def segment_truth(scene: Path, out: Path, params: dict) -> dict:
    """Synthetic scenes only: the rendered instance masks and the object names of the truth."""
    root = Path(scene) / "truth"
    if not root.exists():
        raise FileNotFoundError("segment.truth needs a synthetic capture")
    inst = np.load(root / "truth_frames.npz")["instances"]
    truth = json.loads((root / "truth.json").read_text())
    objs = [{"instance_id": o["instance_id"], "label": o["name"].replace("_", " "), "name": o["name"]}
            for o in truth["objects"] if "instance_id" in o]
    np.savez_compressed(Path(out) / "masks.npz", instances=inst)
    (Path(out) / "instances.json").write_text(json.dumps({"schema": "imv.segments.v1", "objects": objs}, indent=1) + "\n")
    return {"objects": len(objs), "frames": int(inst.shape[0])}


def _erode(mask: np.ndarray, r: int) -> np.ndarray:
    from scipy.ndimage import binary_erosion
    return binary_erosion(mask, iterations=r) if r > 0 else mask


def object_points(depth_of, frames, masks: np.ndarray, iid: int, erode_px: int = 2) -> np.ndarray:
    """World points of one instance. frames: (capture index, K, T_world_from_camera); depth_of(i) -> metres."""
    pts = []
    for i, K, T in frames:
        m = masks[i] == iid
        if not m.any():
            continue
        d = depth_of(i)
        if d is None:
            continue
        if d.shape != m.shape:
            raise ValueError("depth and mask sizes differ; resample the masks first")
        m = _erode(m, erode_px)
        v, u = np.nonzero(m)
        z = d[v, u]
        ok = z > 0
        X = np.stack([(u[ok] - K[0, 2]) / K[0, 0] * z[ok], (v[ok] - K[1, 2]) / K[1, 1] * z[ok], z[ok]], 1)
        pts.append(X @ T[:3, :3].T + T[:3, 3])
    return np.concatenate(pts) if pts else np.zeros((0, 3))


def depth_source(sb: SceneBundle, cap: C.Capture):
    """Capture depth (LiDAR) if present, else the depth maps of the metric stage."""
    from PIL import Image
    if cap.depth_paths:
        return cap.depth_m, "capture"
    ddir = sb.stage_dir("metric") / "depth"

    def load(i):
        p = ddir / f"Depth_{i + 1:06d}.png"
        return np.asarray(Image.open(p), np.float32) / 1000.0 if p.exists() else None
    return load, "metric_stage"


def silhouette_filter(P: np.ndarray, frames, masks: np.ndarray, iid: int, min_inside: float = 0.8,
                      max_points: int = 200_000, seed: int = 0) -> np.ndarray:
    """Keep points that three or more views see and that fall inside the object mask in at least min_inside of them.

    A view sees a point when the point is in front of the camera and inside the picture. Depth from
    one picture smears edge pixels along the ray; other views place those points outside the
    silhouette (visual-hull carving, Laurentini 1994).
    """
    if len(P) > max_points:
        P = P[np.random.default_rng(seed).choice(len(P), max_points, replace=False)]
    inside = np.zeros(len(P))
    seen = np.zeros(len(P))
    h, w = masks.shape[1:]
    for i, K, T_wc in frames:
        T_cw = np.linalg.inv(T_wc)
        Xc = P @ T_cw[:3, :3].T + T_cw[:3, 3]
        z = Xc[:, 2]
        front = z > 1e-3
        u = np.round(Xc[:, 0] / np.where(front, z, 1) * K[0, 0] + K[0, 2]).astype(int)
        v = np.round(Xc[:, 1] / np.where(front, z, 1) * K[1, 1] + K[1, 2]).astype(int)
        vis = front & (u >= 0) & (u < w) & (v >= 0) & (v < h)
        seen += vis
        inside[vis] += masks[i][v[vis], u[vis]] == iid
    return P[(seen >= 3) & (inside >= min_inside * seen)]


def robust_filter(P: np.ndarray, z_max: float = 4.0) -> np.ndarray:
    med = np.median(P, axis=0)
    mad = np.median(np.abs(P - med), axis=0) * 1.4826 + 1e-9
    return P[np.all(np.abs(P - med) / mad < z_max, axis=1)]


def assets_hull(scene: Path, out: Path, params: dict) -> dict:
    import trimesh
    sb = SceneBundle(scene)
    cap = C.read(sb.capture_dir)
    cams = read_cameras(sb.stage_dir("metric") / "cameras.json")
    T_wc = F.invert_rigid(cams["T_cw"])
    frames = list(zip(cams["index"], cams["K"], T_wc))
    depth_of, depth_src = depth_source(sb, cap)
    seg = sb.stage_dir("segment")
    masks = np.load(seg / "masks.npz")["instances"]
    segs = json.loads((seg / "instances.json").read_text())["objects"]
    metric = json.loads((sb.stage_dir("metric") / "metric_transform.json").read_text())
    support_h = sorted(s["height_m"] for s in metric["supports"])
    out = Path(out)
    (out / "objects").mkdir(parents=True, exist_ok=True)
    (out / "collision").mkdir(exist_ok=True)
    objs, report = [], []
    supports_built: list[tuple[str, float, object]] = []  # (name, top z, footprint polygon)
    # Supports first (largest segments), so that each object can sit on the support under it.
    segs = sorted(segs, key=lambda q: -int((masks == q["instance_id"]).sum()))
    for s in segs:
        P = object_points(depth_of, frames, masks, s["instance_id"], params.get("erode_px", 2))
        n_raw = len(P)
        if params.get("carve", True):
            P = silhouette_filter(P, frames, masks, s["instance_id"], params.get("min_inside", 0.8))
        P = robust_filter(P)
        if len(P) < 50:
            report.append({"name": s["name"], "skipped": "fewer than 50 points"})
            continue
        top = float(np.percentile(P[:, 2], 98))
        match = [h for h in support_h if abs(h - top) < 0.03]
        is_support = bool(match) and np.ptp(P[:, 0]) > 0.3
        if is_support:
            # A support: the prism of its footprint, from the floor up to its fitted plane (noise-free top).
            floor_z, top_z = 0.0, min(match, key=lambda h: abs(h - top))
            xy = P[np.abs(P[:, 2] - top_z) < 0.03][:, :2]
            poly = _footprint(xy)
            hull = trimesh.creation.extrude_polygon(poly, top_z)
            supports_built.append((s["name"], top_z, poly))
        else:
            from shapely.geometry import Point
            c = Point(*np.median(P[:, :2], axis=0))
            under = [t for _, t, poly in supports_built if poly.buffer(0.02).contains(c)]
            if under:
                floor_z = max(under)
            else:
                bottom = float(np.percentile(P[:, 2], 1))
                below = [h for h in support_h if h <= bottom + 0.02]
                floor_z = max(below) if below else 0.0
            P = P[P[:, 2] > floor_z + params.get("support_margin_m", 0.005)]  # drop support pixels in the mask
            foot = P.copy()
            foot[:, 2] = floor_z  # the hidden bottom rests on the support plane
            hull = trimesh.convex.convex_hull(np.vstack([P, foot]))
        centre = hull.bounds.mean(axis=0)
        centre[2] = floor_z if is_support else hull.bounds[0, 2]  # body origin: bottom centre
        hull.apply_translation(-centre)
        name = s["name"]
        hull.export(out / "objects" / f"{name}.obj")
        hull.export(out / "collision" / f"{name}_00.obj")
        rgb = _median_colour(cap, masks, s["instance_id"])
        objs.append({"id": name, "name": name, "label": s["label"], "mesh": f"objects/{name}.obj",
                     "collision": [f"collision/{name}_00.obj"], "position": centre.tolist(),
                     "quaternion_wxyz": [1, 0, 0, 0], "volume_m3": float(hull.volume), "rgba": [*rgb, 1.0],
                     "support_z": floor_z, "kind": "support" if is_support else "object", "source": "assets.hull"})
        report.append({"name": name, "points_raw": int(n_raw), "points": int(len(P)), "extent_m": np.ptp(P, axis=0).tolist(),
                       "volume_m3": float(hull.volume)})
    bg = _floor_slab(out)
    (out / "instances.json").write_text(json.dumps({"schema": "imv.instances.v1", "objects": objs,
                                                    "background": bg}, indent=1) + "\n")
    (out / "assets_report.json").write_text(json.dumps(report, indent=1) + "\n")
    return {"objects": len(objs), "skipped": sum("skipped" in r for r in report), "depth": depth_src}


def _footprint(xy: np.ndarray):
    """Convex 2D outline of points, as a shapely polygon for trimesh extrusion."""
    from scipy.spatial import ConvexHull
    from shapely.geometry import Polygon
    return Polygon(xy[ConvexHull(xy).vertices])


def _median_colour(cap: C.Capture, masks: np.ndarray, iid: int) -> list[float]:
    cols = []
    for i in np.linspace(0, cap.n - 1, min(cap.n, 8)).round().astype(int):
        m = masks[i] == iid
        if m.any():
            cols.append(cap.image(i)[m])
    return (np.median(np.concatenate(cols), axis=0) / 255.0).round(3).tolist() if cols else [0.7, 0.7, 0.7]


def _floor_slab(out: Path) -> dict:
    """The room as one floor slab with its top at z = 0, without walls."""
    import trimesh
    slab = trimesh.creation.box(extents=[6, 6, 0.1]).apply_translation([0, 0, -0.05])
    slab.export(out / "background.obj")
    slab.export(out / "collision" / "background_00.obj")
    return {"mesh": "background.obj", "collision": ["collision/background_00.obj"]}


# Physics without a vision-language model: label words to a material, then density and friction.
# Densities (kg/m3, set by hand): the solid shell spread over the convex volume (a hollow mug is lighter than ceramic).
MATERIALS = {
    "metal_container": {"words": ("tin", "can"), "density": 450.0, "friction": 0.6},
    "ceramic_cup": {"words": ("mug", "cup"), "density": 600.0, "friction": 0.8},
    "cardboard": {"words": ("box", "carton"), "density": 250.0, "friction": 0.7},
    "wood": {"words": ("block", "table", "board"), "density": 600.0, "friction": 0.7},
    # A built brick model is mostly air: assumed 0.2 of ABS (1,050 kg/m3) inside its convex hull.
    "plastic_toy": {"words": ("lego", "toy", "plastic"), "density": 200.0, "friction": 0.5},
}
DEFAULT_MATERIAL = {"density": 500.0, "friction": 0.7}


def physics_table(scene: Path, out: Path, params: dict) -> dict:
    sb = SceneBundle(scene)
    inst = json.loads((sb.stage_dir("assets") / "instances.json").read_text())
    rows = []
    for o in inst["objects"]:
        label = o["label"].lower().replace("_", " ").split()  # whole words: a candle is no can
        name, mat = next(((k, m) for k, m in MATERIALS.items() if any(w in label or w + "s" in label for w in m["words"])),
                         ("unknown", DEFAULT_MATERIAL))
        mass = mat["density"] * o["volume_m3"]
        rows.append({"id": o["id"], "material": name, "density_kg_m3": mat["density"], "mass_kg": mass,
                     "friction": [mat["friction"], 0.005, 0.0001], "source": "physics.table (label words)"})
    (Path(out) / "objects_properties.json").write_text(json.dumps({"schema": "imv.objects_properties.v1",
                                                                   "objects": rows}, indent=1) + "\n")
    return {"objects": len(rows)}


def curate_geometric(scene: Path, out: Path, params: dict) -> dict:
    """Roles from geometry: a support is Support; any other object below max_movable_m3 is Movable, a larger one Fixed.

    Task roles: the object whose label matches params['target'] is the target; other Movable objects
    are distractors.
    """
    sb = SceneBundle(scene)
    inst = json.loads((sb.stage_dir("assets") / "instances.json").read_text())
    target = params.get("target", "").lower()
    rows = []
    for o in inst["objects"]:
        if o.get("kind") == "support":
            role, why = "Support", "the assets stage found a wide, flat top"
        elif o["volume_m3"] < params.get("max_movable_m3", 0.05):
            role, why = "Movable", f"rests on the support at z = {o.get('support_z', 0):.3f} m and is small"
        else:
            role, why = "Fixed", "too large to move"
        task = None
        if role == "Movable":
            task = "target" if target and target in o["label"].lower() else "distractor"
        rows.append({"id": o["id"], "sim_role": role, "task_role": task, "rationale": why})
    (Path(out) / "sim_curation.json").write_text(json.dumps({"schema": "imv.sim_curation.v1", "objects": rows,
                                                             "background": {"sim_role": "Fixed"}}, indent=1) + "\n")
    return {"movable": sum(r["sim_role"] == "Movable" for r in rows), "targets": sum(r["task_role"] == "target" for r in rows)}
