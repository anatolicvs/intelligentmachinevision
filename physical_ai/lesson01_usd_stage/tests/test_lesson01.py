"""Tests of lesson 01 (ours). They run against solution.py, or against exercise.py with PAI_TARGET=exercise.

Oracles: the UsdGeom stage functions and the validator StageMetadataChecker of OpenUSD, the bounding box of an
asset file opened alone, a NumPy rotation, closed forms, hashlib, Newton's USD importer, and scenes with a cause
built in on purpose.
"""

import itertools
import warnings

import numpy as np
import pytest
from pxr import Gf, Usd, UsdGeom, UsdValidation

from physical_ai import course

helpers = course.sibling(__file__, "helpers")

# OpenUSD computes the extent of a gprim in float32 (float3[] extent): about 6e-8 relative error per value, a few
# values per box. 1e-6 covers that with margin; a wrong unit or axis is off by a factor of 10 or more.
F32 = 1e-6


def validator_errors(stage) -> set:
    v = UsdValidation.ValidationRegistry().GetOrLoadValidatorByName("usdGeomValidators:StageMetadataChecker")
    return {e.GetName() for e in v.Validate(stage)}


def world_size_alone(asset_file) -> np.ndarray:
    """Oracle: the asset file opened alone, its box in its own units times its own metersPerUnit."""
    stage = Usd.Stage.Open(str(asset_file))
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    size = np.array(cache.ComputeWorldBound(stage.GetDefaultPrim()).ComputeAlignedRange().GetSize())
    return size * UsdGeom.GetStageMetersPerUnit(stage)


# ---------------------------------------------------------------- Ex 1: the stage decides the unit and the up axis
def test_ex1_fallbacks_are_centimetres_and_y_up(mod):
    stage = helpers.new_stage()
    m = mod.read_metrics(stage)
    assert m == {"meters_per_unit": UsdGeom.GetStageMetersPerUnit(stage), "up_axis": UsdGeom.GetStageUpAxis(stage),
                 "mpu_authored": False, "up_authored": False}
    assert m["meters_per_unit"] == pytest.approx(0.01) and m["up_axis"] == "Y"
    assert validator_errors(stage) == {"MissingMetersPerUnitMetadata", "MissingUpAxisMetadata"}


def test_ex1_authored_metrics_match_usdgeom(mod, rng):
    for _ in range(40):
        mpu = [None, 1.0, 0.01, 0.001, 0.0254, float(rng.uniform(1e-4, 10.0))][rng.integers(6)]
        up = [None, "Y", "Z"][rng.integers(3)]
        stage = helpers.new_stage(mpu, up)
        m = mod.read_metrics(stage)
        assert m["meters_per_unit"] == pytest.approx(UsdGeom.GetStageMetersPerUnit(stage), rel=1e-12)
        assert m["up_axis"] == UsdGeom.GetStageUpAxis(stage)
        assert m["mpu_authored"] is UsdGeom.StageHasAuthoredMetersPerUnit(stage) is (mpu is not None)
        assert m["up_authored"] is (up is not None)
        errors = validator_errors(stage)
        assert ("MissingMetersPerUnitMetadata" in errors) is (not m["mpu_authored"])
        assert ("MissingUpAxisMetadata" in errors) is (not m["up_authored"])


def test_ex1_a_120_cm_cube_in_a_mm_stage_measures_1_2_m(mod):
    stage = helpers.new_stage(0.001, "Z")
    cube = UsdGeom.Cube.Define(stage, "/World/Cube")
    cube.GetSizeAttr().Set(1200.0)                                   # 120 cm, written in millimetres
    assert mod.metric_size(cube.GetPrim()) == pytest.approx([1.2, 1.2, 1.2], rel=1e-12)
    fallback = helpers.new_stage()                                   # no metadata: OpenUSD reads centimetres
    cube = UsdGeom.Cube.Define(fallback, "/World/Cube")
    cube.GetSizeAttr().Set(120.0)
    assert mod.metric_size(cube.GetPrim()) == pytest.approx([1.2, 1.2, 1.2], rel=1e-12)


def test_ex1_metric_size_is_edge_times_scales_times_units(mod, rng):
    """Closed form: a cube of edge e under nested scales s1, s2 measures e * s1 * s2 * metersPerUnit."""
    for _ in range(20):
        mpu = float(rng.choice([1.0, 0.01, 0.001, 0.0254]))
        stage = helpers.new_stage(mpu, "Z")
        s1, s2 = rng.uniform(0.2, 3.0, 3), rng.uniform(0.2, 3.0, 3)
        outer = UsdGeom.Xform.Define(stage, "/World/A")
        outer.AddTranslateOp().Set(Gf.Vec3d(*rng.uniform(-5, 5, 3)))
        outer.AddScaleOp().Set(Gf.Vec3d(*s1))
        inner = UsdGeom.Xform.Define(stage, "/World/A/B")
        inner.AddScaleOp().Set(Gf.Vec3d(*s2))
        edge = float(rng.uniform(0.5, 50.0))
        cube = UsdGeom.Cube.Define(stage, "/World/A/B/C")
        cube.GetSizeAttr().Set(edge)
        assert mod.metric_size(outer.GetPrim()) == pytest.approx(edge * s1 * s2 * mpu, rel=F32)


# ---------------------------------------------------------------- Ex 2: a reference brings its own units
def test_ex2_units_resolve_scale_of_the_page(mod):
    assert mod.units_resolve_scale(0.01, 0.001) == pytest.approx(10.0)       # TWIN page: a pallet gets 10
    assert mod.units_resolve_scale(1.0, 0.001) == pytest.approx(1000.0)
    assert mod.units_resolve_scale(0.001, 1.0) == pytest.approx(0.001)
    for a, s in itertools.product(helpers.UNITS.values(), repeat=2):
        assert mod.units_resolve_scale(a, s) * s == pytest.approx(a)       # one asset unit, in metres, is kept


def test_ex2_up_axis_fix_turns_the_asset_up_into_the_stage_up(mod):
    axis = {"Y": np.array([0.0, 1.0, 0.0]), "Z": np.array([0.0, 0.0, 1.0])}
    for a, s in itertools.product("YZ", repeat=2):
        angle = mod.up_axis_fix(a, s)
        c, si = np.cos(np.radians(angle)), np.sin(np.radians(angle))
        rx = np.array([[1, 0, 0], [0, c, -si], [0, si, c]])          # independent of helpers.rot_x
        assert rx @ axis[a] == pytest.approx(axis[s], abs=1e-12)
        assert (angle == 0.0) is (a == s)


@pytest.mark.parametrize("asset_mpu,asset_up", [(1.0, "Z"), (0.01, "Y"), (0.001, "Z"), (0.01, "Z"), (0.0254, "Y"),
                                                (1.0, "Y")])
def test_ex2_referenced_asset_keeps_its_metric_size(mod, tmp_path, asset_mpu, asset_up):
    asset = helpers.write_box_asset(tmp_path / "machine.usda", asset_mpu, asset_up)
    alone = world_size_alone(asset)                                   # metres, along the axes of the asset file
    for stage_mpu, stage_up in itertools.product([1.0, 0.001], "YZ"):
        stage = helpers.new_stage(stage_mpu, stage_up)
        prim = mod.reference_asset(stage, "/World/Machine", asset)
        turn = {("Y", "Z"): 90.0, ("Z", "Y"): -90.0}.get((asset_up, stage_up), 0.0)
        c, s = np.cos(np.radians(turn)), np.sin(np.radians(turn))
        expected = np.abs(np.array([[1, 0, 0], [0, c, -s], [0, s, c]]) @ alone)
        assert mod.metric_size(prim) == pytest.approx(expected, rel=F32), (asset_mpu, asset_up, stage_mpu, stage_up)
        up = "XYZ".index(stage_up)
        assert mod.metric_size(prim)[up] == pytest.approx(helpers.MACHINE_M[2], rel=F32)    # the height stays up
        # The box is symmetric, so its size cannot see a turn of the wrong sign. OpenUSD's own transform of the prim
        # must carry the up axis of the asset onto +up of the stage, not onto -up (an asset upside down).
        world = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        top = world.TransformDir(Gf.Vec3d(*[float(a == asset_up) for a in "XYZ"])).GetNormalized()
        assert list(top) == pytest.approx([float(a == stage_up) for a in "XYZ"], abs=1e-12)
        wanted = {op for op, needed in (("xformOp:scale:unitsResolve", asset_mpu != stage_mpu),
                                        ("xformOp:rotateX:unitsResolve", asset_up != stage_up)) if needed}
        assert set(helpers.xform_op_names(prim)) == wanted               # an op only where the asset differs


def test_ex2_resolve_ops_come_last_and_the_source_keeps_its_bytes(mod, tmp_path):
    asset = helpers.write_box_asset(tmp_path / "pallet.usda", 0.01, "Y")
    before = helpers.file_sha256(asset)
    stage = helpers.new_stage(0.001, "Z", path=tmp_path / "factory.usda")
    prim = mod.reference_asset(stage, "/World/Pallet", asset, translate=(2000.0, 0.0, 600.0))
    names = helpers.xform_op_names(prim)
    assert names[0] == "xformOp:translate"
    assert sorted(names[1:]) == ["xformOp:rotateX:unitsResolve", "xformOp:scale:unitsResolve"]
    assert prim.GetAttribute("xformOp:scale:unitsResolve").Get() == Gf.Vec3d(10, 10, 10)
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    center = np.array(cache.ComputeWorldBound(prim).ComputeCentroid()) * 0.001
    assert center == pytest.approx([2.0, 0.0, 0.6], abs=1e-9)          # the translate is in stage units
    stage.Save()
    assert helpers.file_sha256(asset) == before
    assert "unitsResolve" not in asset.read_text()


def test_ex2_newton_reads_the_up_axis_but_not_the_units():
    """Second engine: Newton's USD importer turns a Y-up stage, but it keeps millimetre numbers as metres."""
    import newton
    from pxr import UsdPhysics
    out = {}
    for name, mpu, up in (("mm_z", 0.001, "Z"), ("m_y", 1.0, "Y")):
        stage = helpers.new_stage(mpu, up)
        box = UsdGeom.Cube.Define(stage, "/World/Box")
        box.GetSizeAttr().Set(2.0)
        box.AddTranslateOp().Set(Gf.Vec3d(0, 0, 5) if up == "Z" else Gf.Vec3d(0, 5, 0))
        UsdPhysics.CollisionAPI.Apply(box.GetPrim())
        UsdPhysics.RigidBodyAPI.Apply(box.GetPrim())
        builder = newton.ModelBuilder()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            builder.add_usd(stage)
        out[name] = {"warned": any("metersPerUnit" in str(w.message) for w in caught),
                     "pos": np.array(builder.body_q[0][:3]), "half": np.array(builder.shape_scale[0])}
    assert out["mm_z"]["warned"] and out["mm_z"]["pos"] == pytest.approx([0, 0, 5])   # 5 units read as 5 m
    assert out["mm_z"]["half"] == pytest.approx([1, 1, 1])
    assert not out["m_y"]["warned"] and out["m_y"]["pos"] == pytest.approx([0, 0, 5], abs=1e-6)  # Y up turned to Z


# ---------------------------------------------------------------- Ex 3: diagnose a wrong size
def test_ex3_each_built_cause_gets_its_name(mod, tmp_path):
    for name, built, stage, path, expected in helpers.cause_scenes(tmp_path):
        assert mod.diagnose(stage, path, expected) == built, name
        assert built in helpers.CAUSES


def test_ex3_the_bowl_of_an_open_scene(mod):
    """RoboLab (Apache-2.0): marble3.usda writes no metersPerUnit; its bowl payload writes 1.0."""
    scene, path, asset = helpers.ROBOLAB_BOWL
    if not (helpers.ROBOLAB_SCENES / scene).is_file():
        pytest.skip("the submodule third_party/RoboLab is not checked out")
    expected = world_size_alone(helpers.ROBOLAB / "assets" / asset)
    stage = Usd.Stage.Open(str(helpers.ROBOLAB_SCENES / scene))
    assert mod.diagnose(stage, path, expected) == "stage_units_unauthored"
    assert mod.metric_size(stage.GetPrimAtPath(path)) == pytest.approx(expected * 0.01, rel=1e-6)
