"""export.isaac_usd: splat formats, frames, units, cameras and physics prims, checked with pxr on the CPU."""
import json
import os
import shutil

import numpy as np
import pytest

pxr = pytest.importorskip("pxr")
pytest.importorskip("msgpack")

from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdShade, UsdVol  # noqa: E402

from real2sim2real.core import dispatch  # noqa: E402
from real2sim2real.core import frames as F  # noqa: E402
from real2sim2real.core import gaussian_data as GD  # noqa: E402
from real2sim2real.core.bundle import SceneBundle  # noqa: E402
from real2sim2real.plugins import export_isaac as X  # noqa: E402

os.environ.setdefault("MUJOCO_GL", "egl")
UPSTREAM = X.UPSTREAM
needs_upstream = pytest.mark.skipif(not (UPSTREAM / "threedgrut" / "export" / "usd_util.py").exists(),
                                    reason="submodule third_party/3DGRUT-ArtiFixer not initialised")


def random_splat(n=200, deg=3, seed=0, centre=(0.3, -0.2, 0.9)) -> GD.GaussianData:
    rng = np.random.default_rng(seed)
    k = (deg + 1) ** 2
    return GD.GaussianData(
        means=(rng.normal(size=(n, 3)) * 0.4 + centre).astype(np.float32),
        quats_wxyz=(rng.normal(size=(n, 4)) * 2.0).astype(np.float32),        # raw: not unit length
        log_scales=rng.uniform(-6.0, -2.0, (n, 3)).astype(np.float32),
        opacity_logits=rng.uniform(-4.0, 6.0, n).astype(np.float32),
        sh=(rng.normal(size=(n, k, 3)) * 0.3).astype(np.float32), sh_degree=deg, source="random").check()


def rotation_from_wxyz(q):
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


# -- Gaussian data ---------------------------------------------------------------------------------
def test_ply_reader_matches_the_recon_writer(tmp_path):
    from real2sim2real.plugins.recon_gsplat import save_ply
    g = random_splat()
    save_ply(tmp_path / "s.ply", {"means": g.means, "sh0": g.sh[:, :1], "shN": g.sh[:, 1:], "opacities": g.opacity_logits,
                                  "scales": g.log_scales, "quats": g.quats_wxyz})
    r = GD.read_ply(tmp_path / "s.ply")
    assert r.sh_degree == 3 and r.kernel_degree == 2
    for name in ("means", "quats_wxyz", "log_scales", "opacity_logits", "sh"):
        assert np.array_equal(getattr(r, name), getattr(g, name)), name
    GD.write_ply(tmp_path / "t.ply", r)
    assert np.array_equal(GD.read_ply(tmp_path / "t.ply").sh, g.sh)


# -- ParticleField ---------------------------------------------------------------------------------
def test_particle_field_stores_activated_values(tmp_path):
    g = random_splat()
    info = X.write_particle_field(tmp_path / "pf.usdc", g)
    stage = Usd.Stage.Open(str(tmp_path / "pf.usdc"))
    assert UsdGeom.GetStageUpAxis(stage) == UsdGeom.Tokens.z and UsdGeom.GetStageMetersPerUnit(stage) == 1.0
    pf = UsdVol.ParticleField3DGaussianSplat(stage.GetPrimAtPath("/World/splat"))
    assert pf and info["gaussians"] == g.n
    assert np.allclose(np.array(pf.GetPositionsAttr().Get()), g.means)
    assert np.allclose(np.array(pf.GetScalesAttr().Get()), np.exp(g.log_scales), rtol=1e-6)
    assert np.allclose(np.array(pf.GetOpacitiesAttr().Get()), 1 / (1 + np.exp(-g.opacity_logits)), rtol=1e-6)
    sh = np.array(pf.GetRadianceSphericalHarmonicsCoefficientsAttr().Get()).reshape(g.n, 16, 3)
    assert pf.GetRadianceSphericalHarmonicsDegreeAttr().Get() == 3 and np.allclose(sh, g.sh)
    # Each stored quaternion turns a vector like the matrix of the raw quaternion (independent formula).
    quats = pf.GetOrientationsAttr().Get()
    v = Gf.Vec3f(0.3, -0.5, 0.8)
    for i in range(0, g.n, 37):
        got = np.array(Gf.Rotation(Gf.Quatd(quats[i])).TransformDir(Gf.Vec3d(v)))
        assert np.allclose(got, rotation_from_wxyz(g.quats_wxyz[i]) @ np.array(v), atol=1e-5)
    # Identity prim transform: the splat is already in the +Z-up testbed world.
    M = UsdGeom.Xformable(pf.GetPrim()).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    assert np.allclose(np.array(M), np.eye(4))


# -- NuRec volume ----------------------------------------------------------------------------------
def _render_yaml():
    import yaml
    grt = yaml.safe_load((UPSTREAM / "configs" / "render" / "3dgrt.yaml").read_text())
    gut = yaml.safe_load((UPSTREAM / "configs" / "render" / "3dgut.yaml").read_text())
    return {**grt, **{k: v for k, v in gut.items() if k != "splat"}}, gut["splat"]


@needs_upstream
def test_nurec_defaults_match_the_upstream_3dgut_config():
    render, splat = _render_yaml()
    d = X.NUREC_3DGUT_DEFAULTS
    assert render["particle_kernel_degree"] == 2
    assert d["density_kernel_density_clamping"] == render["particle_kernel_density_clamping"]
    assert d["density_kernel_min_response"] == render["particle_kernel_min_response"]
    assert d["transmittance_threshold"] == render["min_transmittance"]
    for ours, theirs in (("global_z_order", "global_z_order"), ("ut_alpha", "ut_alpha"), ("ut_beta", "ut_beta"),
                         ("ut_kappa", "ut_kappa"), ("image_margin_factor", "ut_in_image_margin_factor"),
                         ("ut_require_all_sigma_points", "ut_require_all_sigma_points_valid"),
                         ("rect_bounding", "rect_bounding"), ("tight_opacity_bounding", "tight_opacity_bounding"),
                         ("tile_based_culling", "tile_based_culling"), ("k_buffer_size", "k_buffer_size"),
                         ("n_rolling_shutter_iterations", "n_rolling_shutter_iterations")):
        assert d[ours] == splat[theirs], ours


@needs_upstream
def test_nurec_usdz_stores_raw_float16_values(tmp_path):
    g = random_splat()
    X.write_nurec_usdz(tmp_path / "splat_nurec.usdz", g)
    payload = X.read_nurec_payload(tmp_path / "splat_nurec.usdz")
    a, cfg = payload["arrays"], payload["config"]["layers"]["gaussians"]
    # Raw values in float16: the error of a value is at most half a float16 step.
    for name, ref in (("positions", g.means), ("rotations", g.quats_wxyz), ("scales", g.log_scales),
                      ("densities", g.opacity_logits[:, None]), ("features_albedo", g.sh[:, 0]),
                      ("features_specular", g.sh[:, 1:].reshape(g.n, -1))):
        half_step = np.spacing(np.abs(ref).astype(np.float16)).astype(np.float64) / 2
        assert a[name].shape == ref.shape, name
        assert np.all(np.abs(a[name].astype(np.float64) - ref) <= half_step + 1e-12), name
    assert cfg["density_activation"] == "sigmoid" and cfg["scale_activation"] == "exp"
    assert cfg["rotation_activation"] == "normalize" and cfg["precision"] == 16
    assert cfg["particle"]["density_kernel_degree"] == 2 and cfg["particle"]["radiance_sph_degree"] == 3
    assert a["n_active_features"] == 3

    stage = Usd.Stage.Open(str(tmp_path / "splat_nurec.usdz"))
    # default.usda references gauss.usda (default prim /World) onto /World/gauss: the volume is one level down.
    vol = stage.GetPrimAtPath("/World/gauss/gauss")
    assert vol.GetTypeName() == "Volume" and vol.GetAttribute("omni:nurec:isNuRecVolume").Get()
    fields = UsdVol.Volume(vol).GetFieldPaths()
    assert set(fields) == {"density", "emissiveColor"}
    for path in fields.values():
        field = stage.GetPrimAtPath(path)
        assert field.GetTypeName() == "OmniNuRecFieldAsset"
        assert field.GetAttribute("filePath").Get().path == "./splat_nurec.nurec"
    M = UsdGeom.Xformable(vol).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    assert np.allclose(np.array(M), np.eye(4))
    lo, hi = np.array(vol.GetAttribute("extent").Get())
    assert np.allclose(lo, g.means.min(0)) and np.allclose(hi, g.means.max(0))


@needs_upstream
def test_upstream_turn_maps_opencv_up_to_usd_up(tmp_path):
    # Upstream writes the fixed turn of usd_util.py:143-145 when nothing replaces it.
    usd_util = X._upstream("usd_util")
    templates = X._upstream("nurec_templates")
    model = templates.NamedSerialized(filename="m.nurec", serialized=b"")
    stage = usd_util.serialize_nurec_usd(model, np.zeros((2, 3)), np.eye(4)).stage
    M = UsdGeom.Xformable(stage.GetPrimAtPath("/World/gauss")).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    up_cv = Gf.Vec3d(0.0, -1.0, 0.0)          # "up" in an OpenCV / COLMAP world (y points down)
    assert np.allclose(np.array(M.TransformDir(up_cv)), [0.0, 0.0, 1.0])
    assert np.isclose(M.ExtractRotationMatrix().GetDeterminant(), 1.0)


def test_gf_matrix_uses_the_row_vector_convention():
    rng = np.random.default_rng(3)
    R = rotation_from_wxyz(rng.normal(size=4))
    T = F.homogeneous(R, rng.normal(size=3))
    p = rng.normal(size=3)
    assert np.allclose(np.array(X.gf_matrix(T).Transform(Gf.Vec3d(*p))), R @ p + T[:3, 3])
    # The plain row-major copy of the same numpy matrix (as usd_util.py:152 builds it) puts the
    # translation into the projective column: the point no longer lands at T p.
    plain = Gf.Matrix4d(*T.flatten())
    assert not np.allclose(np.array(plain.Transform(Gf.Vec3d(*p))), R @ p + T[:3, 3])


# -- cameras ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("pixel_centre", [0.5, 0.0])
def test_usd_camera_projects_like_the_pinhole_camera(pixel_centre):
    """K coordinate of the centre of pixel 0. 0.5: gsplat and COLMAP; 0.0: the OpenCV rule of core/frames.py."""
    w, h = 779, 520
    K = np.array([[808.8, 0.0, 371.2], [0.0, 811.4, 271.9], [0.0, 0.0, 1.0]])
    T_wc = F.look_at_opencv([1.2, -0.9, 1.4], [0.0, 0.1, 0.7])
    T_cw = F.invert_rigid(T_wc)
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    cam = UsdGeom.Camera.Define(stage, "/cam")
    for key, value in X.usd_camera_params(K, w, h, pixel_centre=pixel_centre).items():
        cam.GetPrim().GetAttribute(key).Set(float(value))
    cam.AddTransformOp().Set(X.gf_matrix(X.usd_camera_world(T_cw)))
    frustum = cam.GetCamera(Usd.TimeCode.Default()).frustum
    view, proj = frustum.ComputeViewMatrix(), frustum.ComputeProjectionMatrix()
    rng = np.random.default_rng(0)
    pts = rng.uniform([-0.3, -0.2, 0.5], [0.3, 0.4, 0.9], (50, 3))
    uv_cv, z = F.project(K, T_cw, pts)
    assert np.all(z > 0)
    for p, uv in zip(pts, uv_cv):
        ndc = proj.Transform(view.Transform(Gf.Vec3d(*p)))
        u = (ndc[0] + 1.0) / 2.0 * w - 0.5 + pixel_centre   # film coordinate (0 at the image edge) to K coordinates
        v = (1.0 - ndc[1]) / 2.0 * h - 0.5 + pixel_centre
        assert abs(u - uv[0]) < 1e-4 and abs(v - uv[1]) < 1e-4   # USD stores the apertures as float32


# -- whole plugin on the synthetic tabletop --------------------------------------------------------
@pytest.fixture(scope="module")
def scene(tmp_path_factory):
    b = SceneBundle(tmp_path_factory.mktemp("r2s") / "tabletop").create()
    dispatch.run(b, "capture.synthetic", {"n_frames": 9, "width": 160, "height": 120})
    for p in ("poses.arkit", "metric.gravity_floor", "assets.truth", "physics.truth", "curate.truth"):
        dispatch.run(b, p)
    rec = b.root / "recon" / "recon.test"            # a stand-in recon output: cameras of the metric stage
    rec.mkdir(parents=True)
    shutil.copy2(b.stage_dir("metric") / "cameras.json", rec / "cameras.json")
    GD.write_ply(rec / "splat.ply", random_splat(n=300))
    b.select("recon", "recon.test")
    dispatch.run(b, "export.isaac_usd", {"formats": ["particle_field", "nurec"] if (
        UPSTREAM / "threedgrut").exists() else ["particle_field"]})
    return b


def test_scene_units_physics_and_objects(scene):
    dst = scene.stage_dir("export") / "simulation_isaac_usd"
    stage = Usd.Stage.Open(str(dst / "scene.usda"))
    assert UsdGeom.GetStageUpAxis(stage) == UsdGeom.Tokens.z
    assert UsdGeom.GetStageMetersPerUnit(stage) == 1.0 and UsdPhysics.GetStageKilogramsPerUnit(stage) == 1.0
    ps = UsdPhysics.Scene(stage.GetPrimAtPath("/World/PhysicsScene"))
    assert np.allclose(np.array(ps.GetGravityDirectionAttr().Get()), [0, 0, -1])
    assert np.isclose(ps.GetGravityMagnitudeAttr().Get(), 9.81)
    ground = stage.GetPrimAtPath("/World/Ground")
    box = UsdGeom.Imageable(ground).ComputeWorldBound(Usd.TimeCode.Default(), "default").ComputeAlignedRange()
    assert np.isclose(box.GetMax()[2], 0.0) and ground.HasAPI(UsdPhysics.CollisionAPI)

    truth = {o["name"]: o for o in json.loads((scene.root / "truth" / "truth.json").read_text())["objects"]}
    for name in ("tea_tin", "mug", "box", "block"):
        prim = stage.GetPrimAtPath(f"/World/Objects/{name}")
        assert prim.HasAPI(UsdPhysics.RigidBodyAPI), name
        mass = UsdPhysics.MassAPI(prim)
        assert np.isclose(mass.GetMassAttr().Get(), truth[name]["mass_kg"], rtol=1e-6)
        xf = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        assert np.allclose(np.array(xf.ExtractTranslation()), truth[name]["position"], atol=1e-6)
        # Principal axes and diagonal give back the full inertia of the MuJoCo export.
        from real2sim2real.plugins.export import _inertia
        o = next(x for x in json.loads((scene.stage_dir("assets") / "instances.json").read_text())["objects"]
                 if x["id"] == name)
        _, I = _inertia([scene.stage_dir("assets") / r for r in o["collision"]], truth[name]["mass_kg"])
        R = np.array(Gf.Matrix3d(Gf.Rotation(Gf.Quatd(mass.GetPrincipalAxesAttr().Get())))).T
        d = np.array(mass.GetDiagonalInertiaAttr().Get())
        assert np.allclose(R @ np.diag(d) @ R.T, I, rtol=1e-4, atol=1e-9)
        parts = [c for c in prim.GetChildren() if c.GetName().startswith("collision_")]
        assert parts
        for c in parts:
            assert c.HasAPI(UsdPhysics.CollisionAPI)
            assert UsdPhysics.MeshCollisionAPI(c).GetApproximationAttr().Get() == "convexHull"
            mat, _ = UsdShade.MaterialBindingAPI(c).ComputeBoundMaterial("physics")
            mu = UsdPhysics.MaterialAPI(mat.GetPrim()).GetStaticFrictionAttr().Get()
            assert mu > 0 and mat.GetPrim().GetAttribute("physxMaterial:frictionCombineMode").Get() == "max"
    table = stage.GetPrimAtPath("/World/Objects/table")
    assert table and not table.HasAPI(UsdPhysics.RigidBodyAPI)


def test_scene_splat_variants_and_cameras(scene):
    dst = scene.stage_dir("export") / "simulation_isaac_usd"
    stage = Usd.Stage.Open(str(dst / "scene.usda"))
    vset = stage.GetPrimAtPath("/World/Splat").GetVariantSets().GetVariantSet("splat")
    names = vset.GetVariantNames()
    assert vset.GetVariantSelection() == ("nurec" if "nurec" in names else "particle_field")   # plugins.yaml default
    if "nurec" in names:
        assert stage.GetPrimAtPath("/World/Splat/gauss/gauss").GetTypeName() == "Volume"
    vset.SetVariantSelection("particle_field")
    assert stage.GetPrimAtPath("/World/Splat/splat").GetTypeName() == "ParticleField3DGaussianSplat"
    vset.SetVariantSelection("none")
    assert not stage.GetPrimAtPath("/World/Splat/splat")
    cams = json.loads((dst / "cameras.json").read_text())["cameras"]
    assert [c["frame"] for c in cams] == [0, 8]          # every 8th recon frame, as recon.gsplat holds out
    for c in cams:
        prim = stage.GetPrimAtPath(f"/World/Cameras/{c['name']}")
        M = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        T_wc = F.invert_rigid(np.array(c["camera_from_world_opencv"]))
        assert np.allclose(np.array(M.ExtractTranslation()), T_wc[:3, 3])
        # The USD camera looks along its -Z: the OpenCV +Z axis.
        assert np.allclose(np.array(M.TransformDir(Gf.Vec3d(0, 0, -1))), T_wc[:3, 2], atol=1e-9)
