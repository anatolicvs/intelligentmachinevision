"""R2S2R scanned products as tabletop targets and distractors.

Source: the Hugging Face dataset `inspatio/R2S2R` at a pinned revision. It holds 1,218 object
packages (ZIP with `model.usdc` and `textures/`) and the catalog `metadata/objects.parquet`
(mass in kg, size in mm, PhysX friction). Objects, previews and catalog: CC BY 4.0.
The catalog has no product names: the category and label of each selected object below are
our own, read from the preview image of the object.

Three steps, each one command:

1. fetch: download the selected ZIPs, check each SHA-256 against the catalog, unpack them into
   `packages/<id>/`, write `manifest.json` (needs `huggingface_hub` and `pyarrow`):

       pixi exec uv run --with huggingface_hub --with pyarrow --with numpy \
           python -m real2sim2real.plugins.objects_r2s2r fetch

2. convert: one package into the assets layout of plugins/oracle.py, in `library/<id>/`
   (core environment with `usd-core`):

       $IMV_DATA/real2sim2real/envs/core/bin/python -m real2sim2real.plugins.objects_r2s2r convert

3. add_distractors (stage "assets"): copy the assets of a scene and place N library objects on
   the support without overlap. physics_library and curate_library run a base plugin and add
   the rows of the new objects.

The library root is $R2S2R_OBJECTS, else $IMV_DATA/real2sim2real/objects/r2s2r.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import zipfile
from pathlib import Path

import numpy as np

REPO_ID = "inspatio/R2S2R"
REVISION = "b55ed8110c49dcb213a4a52eba2279dbb91ef213"
RELEASE = "2026.12.14.1-rc5"
CATALOG = "metadata/objects.parquet"
CATALOG_SHA256 = "a6886c521593644aa923366845a4ca507232038026c9a996bf3809b2a6bfe5d6"  # manifests/paper_objects.json
LICENSE = "CC-BY-4.0"
LICENSE_URL = "https://creativecommons.org/licenses/by/4.0/"
DATASET_URL = f"https://huggingface.co/datasets/{REPO_ID}"
CHANGES = ("converted from USD to OBJ in metres with the origin at the bottom centre; material colours and "
           "textures baked into one PNG atlas per object; collision parts recomputed with CoACD; "
           "friction mapped for MuJoCo")

# Graspable tabletop products from the catalog: largest side 4 to 20 cm, smaller horizontal side at
# most 8 cm, 0.02 to 0.8 kg, no OmniGlass material; then picked by preview image for many categories.
# id: (category, label). Labels come from the preview images.
SELECTION = {
    "obj_000022": ("can", "beverage can"), "obj_000315": ("can", "beverage can"),
    "obj_000691": ("can", "beverage can"), "obj_001199": ("can", "beverage can"),
    "obj_000267": ("can", "beverage can"), "obj_000256": ("can", "tall beverage can"),
    "obj_000120": ("can", "food can"),
    "obj_000971": ("tin", "metal tin"), "obj_000230": ("tin", "round tin"),
    "obj_000214": ("jar", "small glass jar"), "obj_001048": ("tin", "red tin"),
    "obj_000657": ("jar", "jar"), "obj_000707": ("jar", "jar"), "obj_000569": ("jar", "jar"),
    "obj_000687": ("bottle", "sauce bottle"), "obj_000554": ("bottle", "drink bottle"),
    "obj_000875": ("bottle", "drink bottle"), "obj_001087": ("bottle", "small sauce bottle"),
    "obj_000584": ("mug", "mug"), "obj_000052": ("mug", "mug"),
    "obj_000316": ("cup", "paper cup"), "obj_000633": ("cup", "cup"), "obj_000039": ("cup", "cup"),
    "obj_000718": ("bowl", "bowl"),
    "obj_000970": ("box", "cereal box"), "obj_001002": ("box", "small box"), "obj_000370": ("box", "small box"),
    "obj_000962": ("box", "flat box"),
    "obj_001107": ("carton", "drink carton"), "obj_000509": ("carton", "drink carton"),
    "obj_000887": ("tub", "yogurt cup"), "obj_000978": ("tub", "instant noodle cup"),
}

# Mass fallback when a package has no mass: median of mass / bounding-box volume over the 1,218
# catalog rows at REVISION (496 kg/m^3, interquartile range 257 to 657), times the box volume.
FALLBACK_BOX_DENSITY = 496.0

# Friction. MuJoCo has one sliding coefficient per geom and takes the larger one of a contact pair.
# PhysX, where the dataset authors checked their grasps, averages the two coefficients by default,
# with finger pads of 0.7 static (InSpatio-R2S2R report, p. 21). So the object gets the PhysX
# pad-object pair value, (static + 0.7) / 2. Clip to [0.6, 0.9]: at 0.6 a two-finger pinch holds
# 0.6 kg with 4.9 N per finger (m g / 2 mu); above 0.9 the object would raise every pair it is in.
PAD_FRICTION = 0.7
FRICTION_RANGE = (0.6, 0.9)
TORSION_ROLL = (0.005, 0.0001)

ATLAS_MAX_PX = 2048
CLEAR_OPACITY = 0.2  # below: clear glass, hidden in the visual mesh; translucent contents (honey, 0.38) stay
COACD_THRESHOLD = 0.05
COACD_MAX_PARTS = 16
COACD_OPTIONS = {"preprocess_resolution": 50, "resolution": 1000, "mcts_iterations": 80, "mcts_nodes": 15,
                 "mcts_max_depth": 2, "decimate": True, "max_ch_vertex": 128}


def library_root() -> Path:
    if os.environ.get("R2S2R_OBJECTS"):
        return Path(os.environ["R2S2R_OBJECTS"])
    return Path(os.environ.get("IMV_DATA", str(Path.home() / "imv_data"))) / "real2sim2real" / "objects" / "r2s2r"


def mujoco_friction(static_friction: float) -> list[float]:
    mu = float(np.clip((static_friction + PAD_FRICTION) / 2, *FRICTION_RANGE))
    return [round(mu, 4), *TORSION_ROLL]


def attribution(ids: list[str]) -> str:
    return (f"3D object packages from R2S2R by the InSpatio Team ({DATASET_URL}), release {RELEASE}, "
            f"revision {REVISION}, object IDs {', '.join(sorted(ids))}. Licensed under CC BY 4.0 ({LICENSE_URL}). "
            f"Changes: {CHANGES}.")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# -- 1. fetch --------------------------------------------------------------------------------
def _safe_extract(zip_path: Path, dst: Path) -> list[Path]:
    """Unpack a ZIP; refuse absolute paths, parent references and links."""
    dst = dst.resolve()
    out = []
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            name = info.filename
            target = (dst / name).resolve()
            if name.startswith("/") or ".." in Path(name).parts or not str(target).startswith(str(dst) + os.sep):
                raise ValueError(f"{zip_path}: unsafe member {name!r}")
            if (info.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError(f"{zip_path}: symbolic link {name!r}")
            if info.is_dir():
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as src, open(target, "wb") as f:
                shutil.copyfileobj(src, f)
            out.append(target)
    return out


def fetch(ids: list[str] | None = None, root: Path | None = None) -> dict:
    """Download, check and unpack the selected packages; write manifest.json."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    root = Path(root or library_root())
    src = root / "source"
    ids = list(ids or SELECTION)
    token = os.environ.get("HF_TOKEN")

    def get(rel: str) -> Path:
        return Path(hf_hub_download(REPO_ID, rel, repo_type="dataset", revision=REVISION, local_dir=src, token=token))

    cat_path = get(CATALOG)
    if _sha256(cat_path) != CATALOG_SHA256:
        raise ValueError(f"{cat_path}: SHA-256 differs from the pinned catalog")
    rows = {r["object_id"]: r for r in pq.read_table(cat_path).to_pylist()}
    files = [{"path": str(p.relative_to(root)), "sha256": _sha256(p)}
             for p in (cat_path, get("LICENSE"), get("objects/LICENSE"))]
    objs = []
    for oid in ids:
        r = rows[oid]
        zp = get(r["asset_path"])
        if zp.stat().st_size != r["package_bytes"] or _sha256(zp) != r["package_sha256"]:
            raise ValueError(f"{oid}: ZIP size or SHA-256 differs from the catalog")
        pkg = root / "packages" / oid
        if pkg.exists():
            shutil.rmtree(pkg)
        unpacked = _safe_extract(zp, pkg)
        entry = pkg / r["entry"]
        if _sha256(entry) != r["entry_sha256"]:
            raise ValueError(f"{oid}: {r['entry']} SHA-256 differs from the catalog")
        cat, label = SELECTION.get(oid, ("product", "product"))
        objs.append({
            "id": oid, "category": cat, "label": label, "revision": REVISION, "license": r["license"],
            "catalog": {k: r[k] for k in ("family_id", "paper_role", "mass_kg", "size_x_mm", "size_y_mm", "size_z_mm",
                                          "static_friction", "dynamic_friction", "restitution", "contact_source",
                                          "colliders", "texture_count", "engine_modules")},
            "zip": {"path": str(zp.relative_to(root)), "sha256": r["package_sha256"], "bytes": r["package_bytes"]},
            "files": [{"path": str(p.relative_to(root)), "sha256": _sha256(p)} for p in sorted(unpacked)],
        })
    manifest = {"schema": "imv.r2s2r_objects.v1", "dataset": REPO_ID, "url": DATASET_URL, "revision": REVISION,
                "release": RELEASE, "catalog": {"path": CATALOG, "sha256": CATALOG_SHA256},
                "license": {"id": LICENSE, "url": LICENSE_URL, "scope": "objects/, previews/, metadata/objects.parquet"},
                "attribution": attribution(ids), "labels": "category and label are ours, read from the preview images",
                "files": files, "objects": objs}
    (root / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    return manifest


# -- 2. convert ------------------------------------------------------------------------------
def _connected(inp):
    """(source shader prim, output name) of a shader input, or None."""
    if not inp:
        return None
    try:
        srcs = inp.GetConnectedSources()[0]
        if srcs:
            return srcs[0].source.GetPrim(), str(srcs[0].sourceName)
    except AttributeError:
        pass
    return None


def _asset(value, layer_dir: Path) -> Path | None:
    if value is None:
        return None
    p = getattr(value, "resolvedPath", "") or getattr(value, "path", "") or ""
    if not p:
        return None
    p = Path(p)
    return p if p.is_absolute() else (layer_dir / p)


def _value(shader, name: str, default):
    inp = shader.GetInput(name)
    return inp.Get() if inp and inp.Get() is not None else default


def _material(mat, layer_dir: Path, fallback_rgb) -> dict:
    """Base colour of a material: rgb (linear), texture, xform, opacity, alpha_tex (opacity from the texture).

    UsdPreviewSurface first, then MDL glTF PBR (alpha_mode 0 opaque, 1 mask, 2 blend), then OmniGlass.
    """
    from pxr import UsdShade
    out = {"rgb": tuple(fallback_rgb), "texture": None, "xform": None, "opacity": 1.0, "alpha_tex": False}
    if not mat:
        return out
    surf = mat.ComputeSurfaceSource()[0]
    if surf and surf.GetIdAttr().Get() == "UsdPreviewSurface":
        inp = surf.GetInput("diffuseColor")
        con = _connected(inp)
        if con:
            tex = UsdShade.Shader(con[0])
            out["texture"] = _asset(tex.GetInput("file").Get() if tex.GetInput("file") else None, layer_dir)
            sc = tex.GetInput("scale").Get() if tex.GetInput("scale") else None
            out["rgb"] = tuple(sc[:3]) if sc is not None else (1.0, 1.0, 1.0)
        elif inp and inp.Get() is not None:
            out["rgb"] = tuple(inp.Get())
        op = surf.GetInput("opacity")
        if _connected(op):
            out["alpha_tex"] = out["texture"] is not None
        elif op and op.Get() is not None:
            out["opacity"] = float(op.Get())
        return out
    surf = mat.ComputeSurfaceSource("mdl")[0]
    if not surf:
        return out
    mdl = surf.GetPrim().GetAttribute("info:mdl:sourceAsset")
    if mdl and "glass" in str(mdl.Get()).lower():
        out["opacity"] = 0.0
    for name in ("base_color_factor", "diffuse_color_constant"):
        inp = surf.GetInput(name)
        if inp and inp.Get() is not None:
            out["rgb"] = tuple(inp.Get())[:3]
    for name in ("base_color_texture", "diffuse_texture"):
        inp = surf.GetInput(name)
        con = _connected(inp)
        if con:
            tex = UsdShade.Shader(con[0])
            out["texture"] = _asset(_value(tex, "texture", None), layer_dir)
            out["xform"] = (tuple(_value(tex, "offset", (0.0, 0.0))), float(_value(tex, "rotation", 0.0)),
                            tuple(_value(tex, "scale", (1.0, 1.0))))
        elif inp and inp.Get() is not None:
            out["texture"] = _asset(inp.Get(), layer_dir)
    mode = surf.GetInput("alpha_mode").Get() if surf.GetInput("alpha_mode") else 0
    if mode == 2 and surf.GetInput("base_alpha") and surf.GetInput("base_alpha").Get() is not None:
        out["opacity"] = float(surf.GetInput("base_alpha").Get())
    out["alpha_tex"] = bool(mode in (1, 2) and out["texture"] is not None)
    return out


def _triangulate(counts: np.ndarray, left_handed: bool) -> tuple[np.ndarray, np.ndarray]:
    """Fan triangles as corner indices (into faceVertexIndices) and the face of each triangle."""
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    ntri = np.maximum(counts - 2, 0)
    face = np.repeat(np.arange(len(counts)), ntri)
    k = np.arange(ntri.sum()) - np.repeat(np.cumsum(ntri) - ntri, ntri) + 1
    c0 = starts[face]
    corners = np.stack([c0, c0 + k, c0 + k + 1], 1)
    return (corners[:, ::-1] if left_handed else corners), face


def _primitive(prim):
    """Tessellate a USD Cube, Sphere or Cylinder (no UVs)."""
    import trimesh
    from pxr import UsdGeom
    if prim.IsA(UsdGeom.Cube):
        s = UsdGeom.Cube(prim).GetSizeAttr().Get()
        return trimesh.creation.box(extents=[s, s, s])
    if prim.IsA(UsdGeom.Sphere):
        return trimesh.creation.icosphere(subdivisions=3, radius=UsdGeom.Sphere(prim).GetRadiusAttr().Get())
    if prim.IsA(UsdGeom.Cylinder):
        c = UsdGeom.Cylinder(prim)
        m = trimesh.creation.cylinder(radius=c.GetRadiusAttr().Get(), height=c.GetHeightAttr().Get(), sections=48)
        axis = c.GetAxisAttr().Get()
        if axis == "X":
            m.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [0, 1, 0]))
        elif axis == "Y":
            m.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
        return m
    return None


def read_usd(path: Path) -> dict:
    """Visual triangles of a package in metres, +Z up: corners (m, 3, 3), uv (m, 3, 2) or NaN, material index (m,)."""
    from pxr import Usd, UsdGeom, UsdPhysics, UsdShade
    stage = Usd.Stage.Open(str(path))
    mpu = UsdGeom.GetStageMetersPerUnit(stage) or 1.0
    R_up = np.eye(3) if UsdGeom.GetStageUpAxis(stage) == "Z" else np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)
    layer_dir = Path(stage.GetRootLayer().realPath).parent
    cache = UsdGeom.XformCache()
    mats, mat_index = [], {}
    corners_all, uv_all, mat_all = [], [], []

    def mat_id(material, display_rgb) -> int:
        key = (str(material.GetPath()) if material else "", tuple(np.round(display_rgb, 4)))
        if key not in mat_index:
            mat_index[key] = len(mats)
            mats.append(_material(material, layer_dir, display_rgb))
        return mat_index[key]

    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Gprim) or prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        img = UsdGeom.Imageable(prim)
        if img.ComputeVisibility() == UsdGeom.Tokens.invisible or img.ComputePurpose() not in ("default", "render"):
            continue
        M = np.array(cache.GetLocalToWorldTransform(prim), float)  # row vectors: p_world = p M
        A, t = M[:3, :3], M[3, :3]
        dc = UsdGeom.PrimvarsAPI(prim).GetPrimvar("displayColor")
        disp = np.asarray(dc.ComputeFlattened(), float).reshape(-1, 3)[0] if dc and dc.HasValue() else np.array([0.7, 0.7, 0.7])
        bound = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
        if prim.IsA(UsdGeom.Mesh):
            mesh = UsdGeom.Mesh(prim)
            P = np.asarray(mesh.GetPointsAttr().Get(), float)
            counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), int)
            idx = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), int)
            corners, face = _triangulate(counts, mesh.GetOrientationAttr().Get() == "leftHanded")
            tri = P[idx[corners]]
            uv = np.full(corners.shape + (2,), np.nan)
            pv = UsdGeom.PrimvarsAPI(prim)
            st = next((pv.GetPrimvar(n) for n in ("st", "st0", "UVMap", "uv") if pv.GetPrimvar(n) and pv.GetPrimvar(n).HasValue()), None)
            if st is not None:
                vals = np.asarray(st.ComputeFlattened(), float).reshape(-1, 2)
                interp = st.GetInterpolation()
                if interp in ("vertex", "varying") and len(vals) >= len(P):
                    uv = vals[idx[corners]]
                elif interp == "faceVarying" and len(vals) >= len(idx):
                    uv = vals[corners]
                elif interp == "uniform" and len(vals) >= len(counts):
                    uv = np.repeat(vals[face][:, None], 3, 1)
            fmat = np.full(len(counts), mat_id(bound, disp))
            for sub in UsdGeom.Subset.GetGeomSubsets(img, "face", "materialBind"):
                sm = UsdShade.MaterialBindingAPI(sub.GetPrim()).ComputeBoundMaterial()[0]
                fmat[np.asarray(sub.GetIndicesAttr().Get(), int)] = mat_id(sm, disp)
            tmat = fmat[face]
        else:
            m = _primitive(prim)
            if m is None:
                continue
            tri = m.vertices[m.faces]
            uv = np.full(tri.shape[:2] + (2,), np.nan)
            tmat = np.full(len(tri), mat_id(bound, disp))
        tri = (tri @ A + t) @ R_up.T * mpu
        if np.linalg.det(A) < 0:  # a mirror flips the winding
            tri, uv = tri[:, ::-1], uv[:, ::-1]
        corners_all.append(tri)
        uv_all.append(uv)
        mat_all.append(tmat)
    if not corners_all:
        raise ValueError(f"{path}: no visual mesh")
    root = stage.GetDefaultPrim()
    mass = root.GetAttribute("physics:mass").Get() if root and root.HasAttribute("physics:mass") else None
    fric = None
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.MaterialAPI) and prim.HasAttribute("physics:staticFriction"):
            fric = prim.GetAttribute("physics:staticFriction").Get()
            break
    return {"tri": np.concatenate(corners_all), "uv": np.concatenate(uv_all), "mat": np.concatenate(mat_all),
            "materials": mats, "mass_kg": float(mass) if mass else None,
            "static_friction": float(fric) if fric is not None else None, "root": str(root.GetPath()) if root else ""}


def _srgb(lin: np.ndarray) -> np.ndarray:
    lin = np.clip(lin, 0, 1)
    return np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * lin ** (1 / 2.4) - 0.055)


def _linear(srgb: np.ndarray) -> np.ndarray:
    return np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)


def _gltf_uv(uv: np.ndarray, xform) -> np.ndarray:
    """KHR_texture_transform (offset, rotation, scale) in glTF space, where v points down."""
    if xform is None or (np.allclose(xform[0], 0) and xform[1] == 0 and np.allclose(xform[2], 1)):
        return uv
    (ox, oy), rot, (sx, sy) = xform
    u, v = uv[..., 0] * sx, (1 - uv[..., 1]) * sy
    c, s = math.cos(rot), math.sin(rot)
    u2, v2 = c * u + s * v + ox, -s * u + c * v + oy
    return np.stack([u2, 1 - v2], -1)


def bake_atlas(tri_uv: np.ndarray, tri_mat: np.ndarray, materials: list[dict], max_px: int = ATLAS_MAX_PX,
               weights: np.ndarray | None = None):
    """One RGB atlas: a grid cell per material (its texture times its colour, or a flat colour).

    A texture with an alpha channel for opacity (a label on a clear jar) is laid over the colour of the
    largest visible plain material (by `weights`, the face area per material): mostly the jar contents.
    Returns the atlas image (h, w, 3) uint8, the atlas UV of each triangle corner and the mean colour per material.
    """
    from PIL import Image
    k = len(materials)
    g = max(1, math.ceil(math.sqrt(k)))
    textured = [m["texture"] is not None and Path(m["texture"]).exists() for m in materials]
    cell = min(1024, max_px // g) if any(textured) else 8
    atlas = np.zeros((g * cell, g * cell, 3), np.uint8)
    means = np.zeros((k, 3))
    tiles = {}
    for i, m in enumerate(materials):
        rgb = np.asarray(m["rgb"], float)[:3]
        alpha = None
        if textured[i]:
            im = Image.open(m["texture"]).convert("RGBA").resize((cell, cell), Image.LANCZOS)
            arr = np.asarray(im, float) / 255
            tile, alpha = arr[..., :3], (arr[..., 3:] if m.get("alpha_tex") else None)
            if not np.allclose(rgb, 1, atol=1e-3):
                tile = _srgb(_linear(tile) * rgb)
        else:
            tile = np.broadcast_to(_srgb(rgb), (cell, cell, 3))
        tiles[i] = (tile, alpha)
        means[i] = tile.reshape(-1, 3).mean(0)
    w = np.ones(k) if weights is None else np.asarray(weights, float)
    plain = [i for i, m in enumerate(materials) if tiles[i][1] is None and m.get("opacity", 1.0) >= CLEAR_OPACITY]
    fill = means[max(plain, key=lambda i: w[i])] if plain else np.ones(3)
    for i, (tile, alpha) in tiles.items():
        if alpha is not None:
            tile = alpha * tile + (1 - alpha) * fill
            means[i] = tile.reshape(-1, 3).mean(0)
        r, c = divmod(i, g)
        atlas[r * cell:(r + 1) * cell, c * cell:(c + 1) * cell] = np.round(tile * 255).astype(np.uint8)
    uv = np.empty(tri_uv.shape)
    eps = 0.5 / cell
    for i, m in enumerate(materials):
        sel = tri_mat == i
        if not sel.any():
            continue
        r, c = divmod(i, g)
        local = tri_uv[sel]
        if textured[i] and not np.isnan(local).any():
            local = _gltf_uv(local, m["xform"])
            local = local - np.floor(local.mean(axis=1, keepdims=True))  # repeat wrap, one shift per triangle
            local = eps + np.clip(local, 0, 1) * (1 - 2 * eps)
        else:
            local = np.full(local.shape, 0.5)
        uv[sel] = np.stack([(c + local[..., 0]) / g, (g - 1 - r + local[..., 1]) / g], -1)
    return atlas, uv, means


def _weld(tri: np.ndarray, uv: np.ndarray):
    """Shared vertices for equal (position, uv) corners."""
    key = np.concatenate([np.round(tri.reshape(-1, 3), 7), np.round(uv.reshape(-1, 2), 6)], 1)
    uniq, inv = np.unique(key, axis=0, return_inverse=True)
    return uniq[:, :3], uniq[:, 3:], inv.reshape(-1, 3)


def write_obj(path: Path, V: np.ndarray, F: np.ndarray, UV: np.ndarray | None = None, header: str = "") -> None:
    lines = [f"# {header}"] if header else []
    lines += [f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in V]
    if UV is not None:
        lines += [f"vt {u:.6f} {v:.6f}" for u, v in UV]
        lines += [f"f {a}/{a} {b}/{b} {c}/{c}" for a, b, c in F + 1]
    else:
        lines += [f"f {a} {b} {c}" for a, b, c in F + 1]
    path.write_text("\n".join(lines) + "\n")


def convex_parts(V: np.ndarray, F: np.ndarray, threshold: float = COACD_THRESHOLD, max_parts: int = COACD_MAX_PARTS,
                 seed: int = 0) -> list:
    """CoACD on the welded surface of the object. Manifold preprocessing closes the open label and cap parts.

    COACD_OPTIONS: a lighter tree search than the CoACD default. On the mug obj_000584 it took 43 s
    against 232 s (default search, preprocess resolution 60), for 6 % more collision volume.
    Hulls are decimated to 128 vertices (without: up to 1,066 on a can, for 2 % more volume).
    """
    import coacd
    coacd.set_log_level("error")
    parts = coacd.run_coacd(coacd.Mesh(V.astype(np.float64), F.astype(np.int32)), threshold=threshold,
                            max_convex_hull=max_parts, preprocess_mode="on", seed=seed, **COACD_OPTIONS)
    out = []
    for v, _ in parts:
        m = _hull(np.asarray(v))
        if m is not None and m.volume > 1e-9:
            out.append(m)
    return out


def _hull(points: np.ndarray, grid: float = 1e-5):
    """Convex hull, triangles wound outward. Points snap to a 10 um grid first: the OBJ keeps 1 um, so
    nearer vertices would merge on load and leave holes."""
    import trimesh
    from scipy.spatial import ConvexHull, QhullError
    P = np.unique(np.round(points / grid) * grid, axis=0)
    try:
        h = ConvexHull(P)
    except QhullError:  # flat or degenerate: no solid part
        return None
    F = h.simplices.copy()
    n = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
    flip = (n * h.equations[:, :3]).sum(1) < 0
    F[flip] = F[flip][:, ::-1]
    used = np.unique(F)
    remap = np.full(len(P), -1)
    remap[used] = np.arange(len(used))
    return trimesh.Trimesh(P[used], remap[F], process=False)


def _planes(part) -> np.ndarray:
    """Face planes n.x + c <= 0 (|n| = 1), one row per plane: coplanar triangles share a row."""
    from scipy.spatial import ConvexHull
    return np.unique(np.round(ConvexHull(part.vertices).equations, 7), axis=0)


def _shrink(part, eq: np.ndarray, d: np.ndarray):
    """Move each face plane of a convex part inward by its d (keep the part when it gets too thin)."""
    from scipy.spatial import HalfspaceIntersection
    eq = eq.copy()
    eq[:, 3] += d
    inner = part.vertices.mean(0)
    if (eq[:, :3] @ inner + eq[:, 3]).max() > -1e-5:
        return part
    m = _hull(HalfspaceIntersection(eq, inner).intersections)
    return m if m is not None and m.volume > 1e-9 else part


def undo_inflation(parts: list, V: np.ndarray, cap: float = 0.003) -> tuple[list, float]:
    """The CoACD manifold step inflates the surface by part of a voxel (about 1 mm on a 19 cm box).

    Estimate the inflation from the bounding boxes of the parts and the visual mesh. Then move the
    outer face planes of each part inward by it. Cut planes, shared by two parts, stay in place.
    """
    lo = np.min([p.bounds[0] for p in parts], 0)
    hi = np.max([p.bounds[1] for p in parts], 0)
    d = float(np.clip(np.median(np.concatenate([V.min(0) - lo, hi - V.max(0)])), 0, cap))
    if d <= 1e-5:
        return parts, 0.0
    eqs = [_planes(p) for p in parts]
    out = []
    for a, (p, eq) in enumerate(zip(parts, eqs)):
        others = [e for b, e in enumerate(eqs) if b != a]
        cut = np.zeros(len(eq), bool)
        if others:
            o = np.concatenate(others)
            cut = ((eq[:, :3] @ o[:, :3].T < -0.9999) & (np.abs(eq[:, 3:4] + o[:, 3][None]) < 1e-6)).any(1)
        out.append(_shrink(p, eq, np.where(cut, 0.0, d)))
    return out, d


def convert(package_dir, out_dir, meta: dict | None = None, *, threshold: float = COACD_THRESHOLD,
            max_parts: int = COACD_MAX_PARTS, atlas_px: int = ATLAS_MAX_PX, seed: int = 0) -> dict:
    """One R2S2R package into the assets layout: objects/<id>.obj + .png, collision/<id>_NN.obj, object.json.

    meta: the catalog row of the object (mass_kg, static_friction, size_*_mm) and our category and label.
    Without meta, mass and friction come from the USD file. Returns the object.json content.
    """
    from PIL import Image
    package_dir, out_dir = Path(package_dir), Path(out_dir)
    meta = dict(meta or {})
    oid = meta.get("id") or package_dir.name
    usd = read_usd(package_dir / meta.get("entry", "model.usdc"))
    tri = usd["tri"]
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    keep = area > 1e-14
    tri, tmat, area = tri[keep], usd["mat"][keep], area[keep]
    w = np.bincount(tmat, weights=area, minlength=len(usd["materials"]))
    atlas, uv, means = bake_atlas(usd["uv"][keep], tmat, usd["materials"], atlas_px, w)
    # Collision from every surface; the visual mesh drops clear materials (glass, opacity below CLEAR_OPACITY).
    Vc, _, Fc = _weld(tri, np.zeros(tri.shape[:2] + (2,)))
    shown = np.array([usd["materials"][i].get("opacity", 1.0) >= CLEAR_OPACITY for i in tmat])
    if not shown.any():
        shown[:] = True
    V, UV, F = _weld(tri[shown], uv[shown])
    parts = convex_parts(Vc, Fc, threshold, max_parts, seed)
    if not parts:
        raise ValueError(f"{oid}: CoACD returned no part")
    parts, inflation = undo_inflation(parts, Vc)
    lo = np.minimum(Vc.min(0), np.min([p.bounds[0] for p in parts], 0))
    origin = np.array([*(Vc[:, :2].min(0) + Vc[:, :2].max(0)) / 2, lo[2]])  # bottom centre
    V = V - origin
    (out_dir / "objects").mkdir(parents=True, exist_ok=True)
    (out_dir / "collision").mkdir(exist_ok=True)
    head = f"R2S2R {oid} ({LICENSE}, {DATASET_URL}), changed: {CHANGES}"
    write_obj(out_dir / "objects" / f"{oid}.obj", V, F, UV, head)
    Image.fromarray(atlas).save(out_dir / "objects" / f"{oid}.png", optimize=True)
    coll = []
    for k, p in enumerate(parts):
        p.apply_translation(-origin)
        rel = f"collision/{oid}_{k:02d}.obj"
        write_obj(out_dir / rel, p.vertices, p.faces, None, head)
        coll.append(rel)
    volume = float(sum(p.volume for p in parts))
    ext = Vc.max(0) - Vc.min(0)
    if meta.get("mass_kg"):
        mass, msrc = float(meta["mass_kg"]), "R2S2R catalog mass_kg"
    elif usd["mass_kg"]:
        mass, msrc = usd["mass_kg"], f"USD physics:mass of {usd['root']}"
    else:
        mass = FALLBACK_BOX_DENSITY * float(np.prod(ext))
        msrc = f"fallback: {FALLBACK_BOX_DENSITY:.0f} kg/m^3 (catalog median of mass / box volume) x box volume"
    mus = meta.get("static_friction", usd["static_friction"])
    mus = 0.5 if mus is None else float(mus)
    ws = np.bincount(tmat[shown], weights=area[shown], minlength=len(means))
    rgb = (means * ws[:, None]).sum(0) / max(ws.sum(), 1e-12)
    obj = {"schema": "imv.r2s2r_object.v1", "id": oid, "name": oid, "label": meta.get("label", "product"),
           "category": meta.get("category", "product"), "mesh": f"objects/{oid}.obj", "texture": f"objects/{oid}.png",
           "collision": coll, "volume_m3": volume, "extent_m": ext.round(6).tolist(),
           "rgba": [*np.round(rgb, 3).tolist(), 1.0], "kind": "object",
           "physics": {"mass_kg": mass, "mass_source": msrc, "density_kg_m3": mass / volume,
                       "friction": mujoco_friction(mus), "static_friction_physx": mus,
                       "friction_source": "(PhysX static + 0.7 pad) / 2, clipped to [0.6, 0.9]"},
           "source": {"dataset": REPO_ID, "revision": REVISION, "object_id": oid, "license": LICENSE,
                      "license_url": LICENSE_URL, "attribution": attribution([oid])},
           "conversion": {"visual_triangles": int(len(F)), "visual_vertices": int(len(V)), "materials": len(usd["materials"]),
                          "clear_triangles_hidden": int((~shown).sum()),
                          "atlas_px": int(atlas.shape[0]), "coacd": {"threshold": threshold, "max_parts": max_parts,
                                                                   "parts": len(parts), "seed": seed, **COACD_OPTIONS},
                          "coacd_inflation_removed_m": round(inflation, 6), "origin_shift_m": (-origin).round(6).tolist()}}
    if "size_x_mm" in meta:
        obj["source"]["catalog_size_m"] = [meta[f"size_{a}_mm"] / 1000 for a in "xyz"]
    (out_dir / "object.json").write_text(json.dumps(obj, indent=1) + "\n")
    return obj


def _convert_one(args) -> dict:
    root, item = args
    out = Path(root) / "library" / item["id"]
    if out.exists():
        shutil.rmtree(out)
    meta = {"id": item["id"], "category": item["category"], "label": item["label"], **item["catalog"]}
    obj = convert(Path(root) / "packages" / item["id"], out, meta)
    return {"id": item["id"], "parts": obj["conversion"]["coacd"]["parts"], "volume_m3": obj["volume_m3"],
            "extent_m": obj["extent_m"]}


def build_library(root: Path | None = None, ids: list[str] | None = None, workers: int = 8) -> list[dict]:
    """Convert the fetched packages of manifest.json into library/<id>/."""
    from concurrent.futures import ProcessPoolExecutor
    root = Path(root or library_root())
    items = [o for o in json.loads((root / "manifest.json").read_text())["objects"] if not ids or o["id"] in ids]
    with ProcessPoolExecutor(max_workers=max(1, min(workers, len(items)))) as ex:
        return list(ex.map(_convert_one, [(str(root), o) for o in items]))


# -- 3. placement -----------------------------------------------------------------------------
def _quat_matrix(q) -> np.ndarray:
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _hull2d(P: np.ndarray) -> np.ndarray:
    from scipy.spatial import ConvexHull
    return P[ConvexHull(P).vertices]


def _world_vertices(adir: Path, o: dict, files: list[str]) -> np.ndarray:
    import trimesh
    V = np.concatenate([np.asarray(trimesh.load(adir / f, force="mesh").vertices) for f in files])
    return V @ _quat_matrix(o.get("quaternion_wxyz", [1, 0, 0, 0])).T + np.asarray(o["position"], float)


def polygon_gap(A: np.ndarray, B: np.ndarray) -> float:
    """Largest separation of two convex polygons along an edge normal; negative when they overlap.

    The Euclidean distance is at least this value, so gap >= margin proves the margin holds.
    """
    best = -np.inf
    for P, Q in ((A, B), (B, A)):
        E = np.roll(P, -1, 0) - P
        N = np.stack([E[:, 1], -E[:, 0]], 1)
        N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-15
        pa, pb = P @ N.T, Q @ N.T
        best = max(best, float(np.max(np.maximum(pb.min(0) - pa.max(0), pa.min(0) - pb.max(0)))))
    return best


def inside_margin(poly: np.ndarray, region: np.ndarray) -> float:
    """Smallest distance from a vertex of `poly` to the border of the convex `region` (negative outside)."""
    from scipy.spatial import ConvexHull
    eq = ConvexHull(region).equations  # n.x + d <= 0 inside, |n| = 1
    return float(-(poly @ eq[:, :2].T + eq[:, 2]).max())


def support_of(inst: dict, adir: Path, support_id: str | None = None) -> tuple[dict, float, np.ndarray]:
    """The support object, its top height and the 2D convex outline of its top face."""
    objs = inst["objects"]
    cand = [o for o in objs if (support_id and o["id"] == support_id)
            or (not support_id and (o.get("kind") == "support" or o["id"] == "table" or o.get("name") == "table"))]
    if not cand:
        raise LookupError("no support object (kind 'support' or id 'table') in the base assets")
    best = None
    for o in cand:
        W = _world_vertices(adir, o, [o["mesh"]])
        top = float(W[:, 2].max())
        outline = _hull2d(W[W[:, 2] > top - 0.005, :2])
        a, b = outline - outline.mean(0), np.roll(outline, -1, 0) - outline.mean(0)
        area = float(np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum() / 2)
        if best is None or area > best[3]:
            best = (o, top, outline, area)
    return best[:3]


def place(footprints: list[np.ndarray], region: np.ndarray, obstacles: list[np.ndarray], rng, margin: float = 0.03,
          edge_margin: float = 0.05, max_tries: int = 4000) -> list[tuple[float, float, float]]:
    """Random (x, y, yaw) per footprint (body-frame 2D polygon): inside the region with edge_margin,
    at least `margin` from every obstacle and every earlier placement. Raises when a footprint does not fit.
    """
    lo, hi = region.min(0), region.max(0)
    placed, polys = [], [*obstacles]
    for fp in footprints:
        for _ in range(max_tries):
            yaw = rng.uniform(0, 2 * np.pi)
            c, s = np.cos(yaw), np.sin(yaw)
            xy = rng.uniform(lo, hi)
            poly = fp @ np.array([[c, s], [-s, c]]) + xy
            if inside_margin(poly, region) < edge_margin:
                continue
            if all(polygon_gap(poly, q) >= margin for q in polys):
                placed.append((float(xy[0]), float(xy[1]), float(yaw)))
                polys.append(poly)
                break
        else:
            raise RuntimeError(f"no free place for footprint {len(placed)} after {max_tries} tries")
    return placed


def _library_objects(lib: Path) -> dict[str, dict]:
    return {p.parent.name: json.loads(p.read_text()) for p in sorted(lib.glob("*/object.json"))}


def add_distractors(scene: Path, out: Path, params: dict) -> dict:
    """Stage "assets": the assets of params["base"] plus N R2S2R objects placed on the support.

    params: base ("assets.truth"), n (4, or the number of ids), seed (0), ids or categories (filters), library
    (default $R2S2R_OBJECTS or $IMV_DATA/.../r2s2r/library), margin_m (0.03), edge_margin_m (0.05),
    support (id, optional), task_role ("distractor").
    """
    from ..core.bundle import SceneBundle
    out = Path(out)
    base = params.get("base", "assets.truth")
    bdir = SceneBundle(scene).stage_dir("assets", base)
    inst = json.loads((bdir / "instances.json").read_text())
    shutil.copytree(bdir, out, dirs_exist_ok=True, ignore=shutil.ignore_patterns("result.json", "log.txt"))
    lib = Path(params.get("library") or library_root() / "library")
    library = _library_objects(lib)
    if params.get("ids"):
        pool = [i for i in params["ids"] if i in library]
        missing = sorted(set(params["ids"]) - set(pool))
        if missing:
            raise FileNotFoundError(f"not in the library {lib}: {missing}")
    else:
        cats = set(params.get("categories") or [])
        pool = [i for i, o in library.items() if not cats or o["category"] in cats]
    n = int(params.get("n", len(params["ids"]) if params.get("ids") else 4))
    if len(pool) < n:
        raise ValueError(f"{len(pool)} library objects match, {n} requested (library {lib})")
    rng = np.random.default_rng(int(params.get("seed", 0)))
    chosen = list(pool[:n]) if params.get("ids") else list(rng.choice(pool, n, replace=False))
    sup, top_z, region = support_of(inst, bdir, params.get("support"))
    sup["kind"] = "support"
    obstacles = [_hull2d(_world_vertices(bdir, o, [o["mesh"], *o["collision"]])[:, :2])
                 for o in inst["objects"] if o is not sup]
    fps = []
    for lid in chosen:
        lo = library[lid]
        fps.append(_hull2d(np.concatenate([_world_vertices(lib / lid, {"position": [0, 0, 0]}, [f])
                                           for f in (lo["mesh"], *lo["collision"])])[:, :2]))
    margin, edge = float(params.get("margin_m", 0.03)), float(params.get("edge_margin_m", 0.05))
    poses = place(fps, region, obstacles, rng, margin, edge, int(params.get("max_tries", 4000)))
    ids_used = {o["id"] for o in inst["objects"]}
    default_role = params.get("task_role", "distractor")
    target_id = params.get("target_id")  # this library object becomes the target, the others keep default_role
    report = []
    for lid, (x, y, yaw), fp in zip(chosen, poses, fps):
        lo = library[lid]
        role = "target" if lid == target_id else default_role
        iid, k = lid, 1
        while iid in ids_used:
            iid, k = f"{lid}_{k}", k + 1
        ids_used.add(iid)
        ren = {lo["mesh"]: f"objects/{iid}.obj", **{c: f"collision/{iid}_{j:02d}.obj" for j, c in enumerate(lo["collision"])}}
        if lo.get("texture"):
            ren[lo["texture"]] = f"objects/{iid}.png"
        for src, dst in ren.items():
            (out / dst).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(lib / lid / src, out / dst)
        q = [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]
        inst["objects"].append({
            "id": iid, "name": iid, "label": lo["label"], "mesh": ren[lo["mesh"]], "texture": ren.get(lo.get("texture")),
            "collision": [ren[c] for c in lo["collision"]], "position": [x, y, top_z + 0.0005], "quaternion_wxyz": q,
            "volume_m3": lo["volume_m3"], "rgba": lo["rgba"], "kind": "object", "support_z": top_z,
            "source": "objects.r2s2r", "physics": lo["physics"],
            "task_hint": {"task_role": role, "sim_role": "Movable",
                          "category": lo["category"], "label": lo["label"], "support": sup["id"],
                          "reason": f"R2S2R {lo['category']} placed on {sup['id']} by add_distractors (seed "
                                    f"{params.get('seed', 0)}); task role {role}",
                          "placement": {"margin_m": margin, "edge_margin_m": edge}},
            "r2s2r": lo["source"]})
        c, s = math.cos(yaw), math.sin(yaw)
        report.append({"id": iid, "library_id": lid, "xy": [x, y], "yaw_rad": yaw,
                       "edge_clearance_m": inside_margin(fp @ np.array([[c, s], [-s, c]]) + [x, y], region)})
    (out / "instances.json").write_text(json.dumps(inst, indent=1) + "\n")
    (out / "placement_report.json").write_text(json.dumps({"support": sup["id"], "top_z_m": top_z, "base": base,
                                                          "seed": params.get("seed", 0), "placed": report}, indent=1) + "\n")
    return {"objects": len(inst["objects"]), "distractors": len(chosen), "support": sup["id"], "top_z_m": top_z}


# -- physics and curation for the new ids ------------------------------------------------------
def _run_base(scene: Path, out: Path, base: str, params: dict) -> None:
    from ..core.dispatch import call_entry
    from ..core.registry import Registry
    spec = Registry.load().get(base)
    call_entry(spec.entry, Path(scene), Path(out), {**spec.defaults, **params})


def _default_base(scene: Path, truth: str, other: str) -> str:
    return truth if (Path(scene) / "truth" / "truth.json").exists() else other


def physics_library(scene: Path, out: Path, params: dict) -> dict:
    """Stage "physics": a base plugin, then catalog mass and mapped friction for objects with a physics block."""
    from ..core.bundle import SceneBundle
    base = params.get("base") or _default_base(scene, "physics.truth", "physics.table")
    _run_base(scene, out, base, params.get("base_params", {}))
    path = Path(out) / "objects_properties.json"
    props = json.loads(path.read_text())
    rows = {r["id"]: r for r in props["objects"]}
    inst = json.loads((SceneBundle(scene).stage_dir("assets") / "instances.json").read_text())
    added = 0
    for o in inst["objects"]:
        ph = o.get("physics")
        if not ph:
            continue
        rows[o["id"]] = {"id": o["id"], "material": f"r2s2r {o.get('task_hint', {}).get('category', 'product')}",
                         "mass_kg": ph["mass_kg"], "density_kg_m3": ph["mass_kg"] / o["volume_m3"],
                         "friction": ph["friction"], "source": f"{ph['mass_source']}; friction {ph['friction_source']}"}
        added += 1
    props["objects"] = list(rows.values())
    props["base"] = base
    path.write_text(json.dumps(props, indent=1) + "\n")
    return {"objects": len(rows), "library_rows": added, "base": base}


def curate_library(scene: Path, out: Path, params: dict) -> dict:
    """Stage "curate": a base plugin, then the roles of the task hints in instances.json."""
    from ..core.bundle import SceneBundle
    base = params.get("base") or _default_base(scene, "curate.truth", "curate.geometric")
    _run_base(scene, out, base, params.get("base_params", {}))
    path = Path(out) / "sim_curation.json"
    cur = json.loads(path.read_text())
    rows = {r["id"]: r for r in cur["objects"]}
    inst = json.loads((SceneBundle(scene).stage_dir("assets") / "instances.json").read_text())
    hinted = 0
    for o in inst["objects"]:
        h = o.get("task_hint")
        if h:
            rows[o["id"]] = {"id": o["id"], "sim_role": h["sim_role"], "task_role": h["task_role"], "rationale": h["reason"]}
            hinted += 1
    cur["objects"] = list(rows.values())
    cur["base"] = base
    path.write_text(json.dumps(cur, indent=1) + "\n")
    return {"movable": sum(r["sim_role"] == "Movable" for r in rows.values()),
            "targets": sum(r["task_role"] == "target" for r in rows.values()), "hinted": hinted, "base": base}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="R2S2R products: fetch packages, convert them into the library.")
    ap.add_argument("command", choices=("fetch", "convert"))
    ap.add_argument("--ids", nargs="*", help="object ids (default: SELECTION)")
    ap.add_argument("--root", type=Path, help="library root (default: $R2S2R_OBJECTS or $IMV_DATA/real2sim2real/objects/r2s2r)")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(argv)
    if a.command == "fetch":
        m = fetch(a.ids, a.root)
        print(json.dumps({"objects": len(m["objects"]), "root": str(a.root or library_root())}))
    else:
        for r in build_library(a.root, a.ids, a.workers):
            print(json.dumps(r))


if __name__ == "__main__":
    main()
