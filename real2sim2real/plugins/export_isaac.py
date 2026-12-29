"""Export stage for Isaac Sim and Omniverse: the splat and the physics objects in one USD stage.

Output folder `simulation_isaac_usd/` (the Proxima-1 export names it `simulation_isaac_usd.zip`):

| File                         | Content                                                                    |
|------------------------------|----------------------------------------------------------------------------|
| `scene.usda`                 | Stage: metres, +Z up, physics scene, ground, cameras, splat variant set    |
| `objects.usdc`               | Rigid bodies of the curated objects: convex collision parts, mass, friction |
| `splat_particle_field.usdc`  | Splat as `UsdVol.ParticleField3DGaussianSplat` (OpenUSD 26.03 schema)      |
| `splat_nurec.usdz`           | Splat as NuRec volume: the beta format of 3DGRUT for Kit 107.3 / Isaac Sim 5.0 |
| `cameras.json`               | The held-out cameras of the recon stage, OpenCV and USD conventions        |

The two splat formats store different numbers for the same Gaussian:

| Format          | Scale, opacity, rotation           | Precision | Source                                    |
|-----------------|------------------------------------|-----------|-------------------------------------------|
| ParticleField   | activated: exp, sigmoid, unit quat | float32   | schema `ParticleFieldScaleAttributeAPI`   |
| NuRec volume    | raw, plus the activation names     | float16   | `threedgrut/export/usdz_exporter.py:62-99`, `nurec_templates.py:51-85` |

The NuRec file comes from the upstream 3DGRUT exporter functions, loaded from the submodule at run time
(Apache-2.0, not copied). Upstream puts a fixed COLMAP-to-USD turn on the volume prim
(`usd_util.py:143-152`); the testbed splat is already metric and +Z up, so this plugin sets the
`splat_to_world` matrix there instead (identity by default).

Physics follows the MuJoCo export (plugins/export.py): the same convex parts, mass and inertia from the
parts at uniform density, the sliding friction of objects_properties.json, a ground plane at z = 0,
gravity 9.81 m/s^2 along -Z. The splat is static: a moving body shows only its mesh.
"""
from __future__ import annotations

import gzip
import importlib.util
import io
import json
import logging
import sys
from pathlib import Path

import numpy as np

from ..core import gaussian_data as GD
from ..core.bundle import SceneBundle
from ..core.registry import REPO_DIR
from .export import _inertia, _load
from .poses import read_cameras

UPSTREAM = REPO_DIR / "third_party" / "3DGRUT-ArtiFixer"
FORMATS = ("particle_field", "nurec")

# Render settings of a NuRec USDZ (usd_util.py:123-133). Kit reads them from the root layer only, so
# scene.usda repeats them (for both splat formats): a referenced layer does not pass its customLayerData on.
NUREC_RENDER_SETTINGS = {
    "rtx:rendermode": "RaytracedLighting",
    "rtx:directLighting:sampledLighting:samplesPerPixel": 8,
    "rtx:post:histogram:enabled": False,
    "rtx:post:registeredCompositing:invertToneMap": True,
    "rtx:post:registeredCompositing:invertColorCorrection": True,
    "rtx:material:enableRefraction": False,
    "rtx:post:tonemap:op": 2,
    "rtx:raytracing:fractionalCutoutOpacity": False,
    "rtx:matteObject:visibility:secondaryRays": True,
}

# 3DGUT render settings of the upstream PLY converter (ply_to_usd.py:33-48 loads apps/colmap_3dgut.yaml):
# configs/render/3dgut.yaml over configs/render/3dgrt.yaml.
NUREC_3DGUT_DEFAULTS = {
    "density_kernel_density_clamping": True,      # 3dgrt.yaml: particle_kernel_density_clamping
    "density_kernel_min_response": 0.0113,        # 3dgut.yaml: particle_kernel_min_response
    "transmittance_threshold": 0.0001,            # 3dgut.yaml: min_transmittance
    "global_z_order": True,
    "n_rolling_shutter_iterations": 5,
    "ut_alpha": 1.0,
    "ut_beta": 2.0,
    "ut_kappa": 0.0,
    "ut_require_all_sigma_points": False,
    "image_margin_factor": 0.1,
    "rect_bounding": True,
    "tight_opacity_bounding": True,
    "tile_based_culling": True,
    "k_buffer_size": 0,
}

USD_FOCAL_MM = 24.0          # any focal length works; the apertures follow from it
GL_FROM_CV = np.diag([1.0, -1.0, -1.0, 1.0])   # OpenCV camera axes (x right, y down, z forward) -> USD camera


# -- small numeric helpers (tested against pxr) ------------------------------------------------------
def gf_matrix(T: np.ndarray):
    """Gf.Matrix4d of a 4 x 4 transform in column-vector form (p' = T p). USD uses row vectors: p' = p M."""
    from pxr import Gf
    return Gf.Matrix4d(*np.asarray(T, float).T.flatten().tolist())


def quat_wxyz_from_matrix(R: np.ndarray) -> np.ndarray:
    """Unit quaternion (w, x, y, z) of a proper rotation matrix (column-vector form)."""
    R = np.asarray(R, float)
    tr = np.trace(R)
    if tr > 0:
        s = 2.0 * np.sqrt(1.0 + tr)
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        q = [(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s]
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        q = [(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s]
    else:
        s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        q = [(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s]
    q = np.asarray(q)
    return q / np.linalg.norm(q) * (1.0 if q[0] >= 0 else -1.0)


def principal_inertia(I: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Diagonal inertia and the quaternion (w, x, y, z) of its principal axes: I = R diag(d) R^T, det R = +1."""
    d, R = np.linalg.eigh(np.asarray(I, float))
    if np.linalg.det(R) < 0:
        R[:, 2] *= -1.0
    return d, quat_wxyz_from_matrix(R)


def usd_camera_params(K: np.ndarray, width: int, height: int, focal_mm: float = USD_FOCAL_MM,
                      pixel_centre: float = 0.0) -> dict:
    """USD pinhole camera that projects like K at this image size.

    `pixel_centre` is the K coordinate of the centre of pixel 0. The K of cameras.json follows the OpenCV rule of
    core/frames.py (0), so the principal point lies cx + 0.5 from the image edge. gsplat and COLMAP use 0.5
    (gsplat samples pixel j at j + 0.5): there it lies cx from the edge. Give 0.5 for a splat that was trained with
    the K of cameras.json as stored; splat_depth.pixel_rule finds out which rule fits the photos.
    USD centres the film window on the aperture offset (mm, +y up on the film).
    """
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    px, py = cx + 0.5 - pixel_centre, cy + 0.5 - pixel_centre      # principal point, from the image edge
    h_ap, v_ap = width * focal_mm / fx, height * focal_mm / fy
    return {"focalLength": focal_mm, "horizontalAperture": h_ap, "verticalAperture": v_ap,
            "horizontalApertureOffset": (width / 2.0 - px) * h_ap / width,
            "verticalApertureOffset": (py - height / 2.0) * v_ap / height}


def usd_camera_world(T_cw_cv: np.ndarray) -> np.ndarray:
    """World-from-camera transform of the USD camera (looks along -Z, +Y up) for an OpenCV camera_from_world."""
    return np.linalg.inv(np.asarray(T_cw_cv, float)) @ GL_FROM_CV


# -- splat writers --------------------------------------------------------------------------------
def write_particle_field(path: Path, g: GD.GaussianData, splat_to_world: np.ndarray | None = None) -> dict:
    """`UsdVol.ParticleField3DGaussianSplat` with activated float32 arrays; the prim transform holds splat_to_world."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdVol, Vt
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    pf = UsdVol.ParticleField3DGaussianSplat.Define(stage, "/World/splat")
    UsdGeom.Xformable(pf.GetPrim()).AddTransformOp().Set(gf_matrix(np.eye(4) if splat_to_world is None else splat_to_world))
    means = np.ascontiguousarray(g.means, np.float32)
    pf.CreatePositionsAttr(Vt.Vec3fArray.FromNumpy(means))
    # Vt.QuatfArray.FromNumpy takes (x, y, z, w): the real part last.
    q = g.unit_quats().astype(np.float32)
    pf.CreateOrientationsAttr(Vt.QuatfArray.FromNumpy(np.ascontiguousarray(q[:, [1, 2, 3, 0]])))
    pf.CreateScalesAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(g.scales(), np.float32)))
    pf.CreateOpacitiesAttr(Vt.FloatArray.FromNumpy(np.ascontiguousarray(g.opacities(), np.float32)))
    pf.CreateRadianceSphericalHarmonicsDegreeAttr(int(g.sh_degree))
    pf.CreateRadianceSphericalHarmonicsCoefficientsAttr(
        Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(g.sh.reshape(-1, 3), np.float32)))
    pf.CreateProjectionModeHintAttr("perspective")
    pf.CreateSortingModeHintAttr("zDepth")
    lo, hi = means.min(0), means.max(0)
    pf.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, lo)), Gf.Vec3f(*map(float, hi))]))
    pf.GetPrim().SetCustomDataByKey("imv:source", Path(g.source).name)
    pf.GetPrim().CreateAttribute("imv:kernelDegree", Sdf.ValueTypeNames.Int).Set(int(g.kernel_degree))
    stage.GetRootLayer().Save()
    return {"file": path.name, "prim": "/World/splat", "gaussians": g.n, "sh_degree": g.sh_degree,
            "bytes": path.stat().st_size, "kernel_matches_schema": g.kernel_degree == 2}


def _upstream(name: str):
    """One module of threedgrut/export, loaded by file path: the package __init__ would import torch."""
    path = UPSTREAM / "threedgrut" / "export" / f"{name}.py"
    if not path.exists():
        raise FileNotFoundError(f"{path}: initialise the submodule third_party/3DGRUT-ArtiFixer")
    key = f"_imv_threedgrut_export_{name}"
    if key not in sys.modules:
        spec = importlib.util.spec_from_file_location(key, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        sys.modules[key] = mod
        logging.getLogger(key).setLevel(logging.WARNING)   # usd_util logs each step at INFO
    return sys.modules[key]


def write_nurec_usdz(path: Path, g: GD.GaussianData, splat_to_world: np.ndarray | None = None) -> dict:
    """NuRec USDZ of the 3DGRUT exporter (usdz_exporter.py:61-137), with splat_to_world on the volume prim."""
    import msgpack
    from pxr import UsdGeom
    templates, usd_util = _upstream("nurec_templates"), _upstream("usd_util")
    n, deg = g.n, g.sh_degree
    template = templates.fill_3dgut_template(
        positions=g.means.astype(np.float32), rotations=g.quats_wxyz.astype(np.float32),
        scales=g.log_scales.astype(np.float32), densities=g.opacity_logits.reshape(n, 1).astype(np.float32),
        features_albedo=g.sh[:, 0].astype(np.float32), features_specular=g.sh[:, 1:].reshape(n, -1).astype(np.float32),
        n_active_features=deg, density_activation="sigmoid", scale_activation="exp", rotation_activation="normalize",
        density_kernel_degree=int(g.kernel_degree), radiance_sph_degree=deg, **NUREC_3DGUT_DEFAULTS)
    buffer = io.BytesIO()
    with gzip.GzipFile(fileobj=buffer, mode="wb", compresslevel=0) as f:   # as usdz_exporter.py:125-128
        f.write(msgpack.packb(template))
    model_file = templates.NamedSerialized(filename=path.stem + ".nurec", serialized=buffer.getvalue())
    gauss = usd_util.serialize_nurec_usd(model_file, g.means, np.eye(4))
    ops = UsdGeom.Xformable(gauss.stage.GetPrimAtPath("/World/gauss")).GetOrderedXformOps()
    ops[0].Set(gf_matrix(np.eye(4) if splat_to_world is None else splat_to_world))
    default = usd_util.serialize_usd_default_layer(gauss)
    usd_util.write_to_usdz(path, model_file, gauss, default)
    return {"file": path.name, "prim": "/World/gauss/gauss", "gaussians": n, "sh_degree": deg, "bytes": path.stat().st_size,
            "nurec_bytes": len(model_file.serialized), "kernel_degree": int(g.kernel_degree)}


def read_nurec_payload(usdz: Path) -> dict:
    """The msgpack template inside a NuRec USDZ, with the float16 arrays as numpy arrays."""
    import zipfile

    import msgpack
    with zipfile.ZipFile(usdz) as z:
        name = next(m for m in z.namelist() if m.endswith(".nurec"))
        raw = gzip.decompress(z.read(name))
    data = msgpack.unpackb(raw, strict_map_key=False)
    sd = data["nre_data"]["state_dict"]
    arrays = {}
    for key in ("positions", "rotations", "scales", "densities", "features_albedo", "features_specular"):
        k = f".gaussians_nodes.gaussians.{key}"
        arrays[key] = np.frombuffer(sd[k], np.float16).reshape(sd[k + ".shape"])
    arrays["n_active_features"] = int(np.frombuffer(sd[".gaussians_nodes.gaussians.n_active_features"], np.int64)[0])
    return {"config": data["nre_data"]["config"], "arrays": arrays, "version": data["nre_data"]["version"]}


def float16_report(g: GD.GaussianData, usdz: Path) -> dict:
    """What the float16 storage of the NuRec file costs on this splat, against the float32 source."""
    a = read_nurec_payload(usdz)["arrays"]
    err = np.abs(a["positions"].astype(np.float64) - g.means)
    s_lin = g.scales()
    s16 = np.exp(a["scales"].astype(np.float64))
    o16 = 1.0 / (1.0 + np.exp(-a["densities"].astype(np.float64).ravel()))
    return {"max_abs_coordinate_m": float(np.abs(g.means).max()),
            "position_error_max_m": float(err.max()), "position_error_mean_m": float(err.mean()),
            "scale_relative_error_max": float((np.abs(s16 - s_lin) / s_lin).max()),
            "opacity_error_max": float(np.abs(o16 - g.opacities()).max()),
            "share_of_linear_scales_below_float16_normal": float((s_lin < 2.0 ** -14).mean()),
            "share_of_opacities_rounding_to_one_in_float16": float((g.opacities().astype(np.float16) == 1.0).mean())}


# -- physics and scene ----------------------------------------------------------------------------
def _mesh_prim(stage, path: str, obj: Path):
    import trimesh
    from pxr import UsdGeom, Vt
    m = trimesh.load(obj, force="mesh", process=False)
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(m.vertices, np.float32)))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(m.faces), 3, np.int32)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.ascontiguousarray(m.faces.reshape(-1), np.int32)))
    mesh.CreateSubdivisionSchemeAttr("none")
    return mesh


def _physics_material(stage, path: str, mu: float):
    from pxr import UsdPhysics, UsdShade
    mat = UsdShade.Material.Define(stage, path)
    api = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    api.CreateStaticFrictionAttr(float(mu))
    api.CreateDynamicFrictionAttr(float(mu))
    api.CreateRestitutionAttr(0.0)
    # MuJoCo takes the larger friction of two geoms; PhysX averages unless told otherwise. The PhysX
    # schema is not part of usd-core, so the applied schema and its attribute are authored by name.
    from pxr import Sdf
    mat.GetPrim().AddAppliedSchema("PhysxMaterialAPI")
    mat.GetPrim().CreateAttribute("physxMaterial:frictionCombineMode", Sdf.ValueTypeNames.Token).Set("max")
    return mat


def write_objects(path: Path, inst: dict, props: dict, roles: dict, adir: Path, show_meshes: bool) -> list[dict]:
    """Rigid bodies under /World/Objects: Movable gets RigidBodyAPI and MassAPI; Support and Fixed are static."""
    from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdShade
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    UsdGeom.Scope.Define(stage, "/World/Objects")
    UsdGeom.Scope.Define(stage, "/World/PhysicsMaterials")
    rows = []
    items = [dict(o, _role=roles.get(o["id"], {}).get("sim_role", "Excluded")) for o in inst["objects"]]
    if inst.get("background"):
        items.append({"id": "background", "mesh": inst["background"]["mesh"], "collision": inst["background"].get("collision", []),
                      "position": [0, 0, 0], "quaternion_wxyz": [1, 0, 0, 0], "_role": "Fixed"})
    for o in items:
        role, oid = o["_role"], o["id"]
        if role == "Excluded":
            continue
        p = props.get(oid, {})
        mu = float(p.get("friction", [0.8])[0])
        root = f"/World/Objects/{oid}"
        xf = UsdGeom.Xform.Define(stage, root)
        xf.AddTranslateOp().Set(Gf.Vec3d(*map(float, o["position"])))
        w, x, y, z = map(float, o.get("quaternion_wxyz", [1, 0, 0, 0]))
        xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(w, x, y, z))
        visual = _mesh_prim(stage, f"{root}/visual", adir / o["mesh"])
        if o.get("rgba"):
            visual.CreateDisplayColorAttr([Gf.Vec3f(*map(float, o["rgba"][:3]))])
        if not show_meshes:
            visual.CreateVisibilityAttr("invisible")
        mat = _physics_material(stage, f"/World/PhysicsMaterials/{oid}", mu)
        for k, rel in enumerate(o["collision"]):
            part = _mesh_prim(stage, f"{root}/collision_{k:02d}", adir / rel)
            part.CreatePurposeAttr("guide")
            UsdPhysics.CollisionAPI.Apply(part.GetPrim())
            UsdPhysics.MeshCollisionAPI.Apply(part.GetPrim()).CreateApproximationAttr("convexHull")
            UsdShade.MaterialBindingAPI.Apply(part.GetPrim()).Bind(
                mat, UsdShade.Tokens.weakerThanDescendants, "physics")
        row = {"id": oid, "role": role, "friction": mu, "parts": len(o["collision"])}
        if role == "Movable":
            UsdPhysics.RigidBodyAPI.Apply(xf.GetPrim())
            com, I = _inertia([adir / r for r in o["collision"]], p["mass_kg"])
            d, q = principal_inertia(I)
            mass = UsdPhysics.MassAPI.Apply(xf.GetPrim())
            mass.CreateMassAttr(float(p["mass_kg"]))
            mass.CreateCenterOfMassAttr(Gf.Vec3f(*map(float, com)))
            mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*map(float, d)))
            mass.CreatePrincipalAxesAttr(Gf.Quatf(*map(float, q)))
            row.update(mass_kg=float(p["mass_kg"]), com=com.tolist(), diagonal_inertia=d.tolist())
        rows.append(row)
    stage.GetRootLayer().Save()
    return rows


def write_scene(path: Path, cams: list[dict], formats: list[str], default_format: str, objects_file: str | None,
                render_settings: dict) -> None:
    """scene.usda: the composition root. The splat sits in the variant set `splat` of /World/Splat."""
    from pxr import Gf, Usd, UsdGeom, UsdLux, UsdPhysics
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)
    if objects_file:
        stage.GetRootLayer().subLayerPaths.append(f"./{objects_file}")
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    if render_settings:
        stage.SetMetadataByDictKey("customLayerData", "renderSettings", render_settings)
    scene = UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
    scene.CreateGravityDirectionAttr(Gf.Vec3f(0.0, 0.0, -1.0))
    scene.CreateGravityMagnitudeAttr(9.81)
    ground = UsdGeom.Cube.Define(stage, "/World/Ground")      # top face at z = 0, like the MuJoCo floor plane
    ground.CreateSizeAttr(1.0)
    ground.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, -0.05))
    ground.AddScaleOp().Set(Gf.Vec3f(40.0, 40.0, 0.1))
    ground.CreateVisibilityAttr("invisible")
    UsdPhysics.CollisionAPI.Apply(ground.GetPrim())
    UsdLux.DomeLight.Define(stage, "/World/DomeLight").CreateIntensityAttr(1000.0)
    splat = UsdGeom.Xform.Define(stage, "/World/Splat").GetPrim()
    vset = splat.GetVariantSets().AddVariantSet("splat")
    files = {"particle_field": "./splat_particle_field.usdc", "nurec": "./splat_nurec.usdz"}
    for fmt in [*formats, "none"]:
        vset.AddVariant(fmt)
        vset.SetVariantSelection(fmt)
        if fmt != "none":
            with vset.GetVariantEditContext():
                splat.GetReferences().AddReference(files[fmt])
    vset.SetVariantSelection(default_format)
    UsdGeom.Scope.Define(stage, "/World/Cameras")
    for c in cams:
        cam = UsdGeom.Camera.Define(stage, f"/World/Cameras/{c['name']}")
        for key, value in c["usd"].items():
            cam.GetPrim().GetAttribute(key).Set(float(value))
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 1000.0))
        cam.AddTransformOp().Set(gf_matrix(np.array(c["world_from_usd_camera"])))
    stage.GetRootLayer().Save()


def load_splat(src: Path, torch_env: str = "gsplat", tmp_dir: Path | None = None) -> GD.GaussianData:
    """Read a splat. A 3DGRUT checkpoint needs torch, which the core environment lacks: a worker in
    `torch_env` converts it to npz first (core/gaussian_data.py, read_3dgrut_ckpt)."""
    if src.suffix.lower() != ".pt":
        return GD.load(src)
    try:
        import torch  # noqa: F401
        return GD.load(src)
    except ImportError:
        pass
    import os
    import subprocess
    import tempfile

    from ..core.registry import Registry
    python = Registry.load().envs[torch_env].interpreter()
    with tempfile.TemporaryDirectory(dir=tmp_dir) as tmp:  # a container does not see the system temp folder
        npz = Path(tmp) / "splat.npz"
        code = ("import sys; from real2sim2real.core import gaussian_data as GD; "
                "GD.save_npz(sys.argv[2], GD.read_3dgrut_ckpt(sys.argv[1]))")
        env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(REPO_DIR), os.environ.get("PYTHONPATH", "")])}
        subprocess.run([python, "-c", code, str(src), str(npz)], check=True, env=env, cwd=REPO_DIR)
        g = GD.read_npz(npz)
    g.source = str(src)
    return g


def isaac_usd(scene: Path, out: Path, params: dict) -> dict:
    sb = SceneBundle(scene)
    out = Path(out)
    dst = out / "simulation_isaac_usd"
    dst.mkdir(parents=True, exist_ok=True)
    recon_dir = sb.stage_dir("recon")
    src = Path(params["splat_path"]) if params.get("splat_path") else GD.find_splat(recon_dir)
    if src is None:
        raise FileNotFoundError(f"no splat in {recon_dir}")
    g = load_splat(src, params.get("torch_env", "gsplat"), tmp_dir=out)
    cams_all = read_cameras(recon_dir / "cameras.json")
    if params.get("splat_to_world") is not None:
        splat_to_world = np.asarray(params["splat_to_world"], float).reshape(4, 4)
    elif cams_all["world"] == "z_up":
        splat_to_world = np.eye(4)
    else:
        raise ValueError(f"the recon world is {cams_all['world']!r}; give params['splat_to_world'] (4 x 4)")
    formats = [f for f in params.get("formats", list(FORMATS)) if f in FORMATS]
    default_format = params.get("default_format", formats[0])
    if default_format not in formats:
        default_format = formats[0]
    splats = {}
    if "particle_field" in formats:
        splats["particle_field"] = write_particle_field(dst / "splat_particle_field.usdc", g, splat_to_world)
    if "nurec" in formats:
        splats["nurec"] = write_nurec_usdz(dst / "splat_nurec.usdz", g, splat_to_world)
        splats["nurec"]["float16"] = float16_report(g, dst / "splat_nurec.usdz")
    # Held-out cameras of the recon stage (every test_every-th frame, as recon.gsplat holds them out).
    every = int(params.get("test_every", 8))
    cams = []
    for i in range(len(cams_all["frames"])):
        if every and i % every:
            continue
        f = cams_all["frames"][i]
        T_cw = np.asarray(f["camera_from_world"], float)
        cams.append({"name": f"test_{i:03d}", "frame": i, "image": f["image"], "width": f["width"], "height": f["height"],
                     "K": cams_all["K"][i].tolist(), "camera_from_world_opencv": T_cw.tolist(),
                     "world_from_usd_camera": usd_camera_world(T_cw).tolist(),
                     "usd": usd_camera_params(cams_all["K"][i], f["width"], f["height"],
                                              pixel_centre=float(params.get("pixel_centre", 0.0)))})
    objects, objects_file = [], None
    if params.get("objects", True) and sb.selected("assets") and sb.selected("physics") and sb.selected("curate"):
        inst, props, roles, adir = _load(scene)
        objects_file = "objects.usdc"
        objects = write_objects(dst / objects_file, inst, props, roles, adir, bool(params.get("show_meshes", False)))
    write_scene(dst / "scene.usda", cams, formats, default_format, objects_file,
                NUREC_RENDER_SETTINGS if params.get("render_settings", True) else {})
    info = {"schema": "imv.isaac_usd.v1", "source_splat": str(src.relative_to(scene)) if src.is_relative_to(scene) else src.name,
            "world": "z_up", "units": "m", "pixel_centre": float(params.get("pixel_centre", 0.0)), "splat_to_world": splat_to_world.tolist(), "splats": splats,
            "default_format": default_format, "objects": objects, "cameras": cams,
            "nurec_render_settings": NUREC_RENDER_SETTINGS}
    (dst / "cameras.json").write_text(json.dumps({"cameras": cams}, indent=1) + "\n")
    (out / "isaac_usd.json").write_text(json.dumps(info, indent=1) + "\n")
    return {"gaussians": g.n, "sh_degree": g.sh_degree, "formats": formats, "cameras": len(cams),
            "objects": len(objects), "movable": sum(o["role"] == "Movable" for o in objects),
            "bytes": {k: v["bytes"] for k, v in splats.items()}}
