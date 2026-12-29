"""Tests of lesson 04 (ours). They run against solution.py, or against exercise.py with PAI_TARGET=exercise.

Oracles: pxr's own physics parser (UsdPhysics.LoadUsdPhysicsFromRange), Newton 1.8 runs on the CPU (solver XPBD,
the loop of the Newton course), MuJoCo 3.17 (a second engine with its own accelerometer) and closed forms.
The Newton runs come from helpers.py and do not use your functions: each test compares your function with them.
"""

import hashlib
import math
import warnings

import numpy as np
import pytest
from pxr import Gf, Usd, UsdGeom, UsdPhysics

from physical_ai import course

helpers = course.sibling(__file__, "helpers")
G, DT, Z0, SIZE = helpers.G, helpers.DT, helpers.Z0, helpers.SIZE
HALF = SIZE / 2


# ---------------------------------------------------------------- oracles and shared runs
def pxr_parse(stage) -> dict:
    """pxr's physics parser: the descriptors of a stage by object type (the second reader of the schemas)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        return UsdPhysics.LoadUsdPhysicsFromRange(stage, ["/"])


SHAPE_TYPES = {UsdPhysics.ObjectType.CubeShape, UsdPhysics.ObjectType.MeshShape, UsdPhysics.ObjectType.PlaneShape,
               UsdPhysics.ObjectType.SphereShape, UsdPhysics.ObjectType.CylinderShape,
               UsdPhysics.ObjectType.CapsuleShape, UsdPhysics.ObjectType.ConeShape}


@pytest.fixture(scope="module")
def case_runs():
    """Newton runs of 0.6 s for each broken stage of helpers.CASES."""
    return {name: helpers.newton_drop(helpers.drop_stage(**kw), 0.6) for name, (kw, _) in helpers.CASES.items()}


@pytest.fixture(scope="module")
def complete_run():
    """The complete stage for 1.5 s, with the contact sensor on the cube."""
    return helpers.newton_drop(helpers.drop_stage(), 1.5, sensor=True)


@pytest.fixture(scope="module")
def free_runs():
    """Free falls (no ground) of 0.35 s with 8 and with 16 substeps per frame."""
    return {n: helpers.newton_drop(helpers.drop_stage(ground=False), 0.35, substeps=n) for n in (8, 16)}


@pytest.fixture(scope="module")
def mujoco_run():
    return helpers.mujoco_drop(1.5)


# ---------------------------------------------------------------- Ex 1: what the solver sees
def test_ex1_report_counts_equal_the_pxr_parser(mod):
    for name, (kw, _) in helpers.CASES.items():
        stage = helpers.drop_stage(**kw)
        report = mod.stage_report(stage)
        parsed = pxr_parse(stage)
        bodies = len(parsed[UsdPhysics.ObjectType.RigidBody][0]) if UsdPhysics.ObjectType.RigidBody in parsed else 0
        shapes = sum(len(parsed[t][0]) for t in SHAPE_TYPES if t in parsed)
        scenes = len(parsed[UsdPhysics.ObjectType.Scene][0]) if UsdPhysics.ObjectType.Scene in parsed else 0
        assert len(report["bodies"]) == bodies, name
        assert sum(b["colliders"] for b in report["bodies"]) + report["static_colliders"] == shapes, name
        assert report["scenes"] == scenes, name


def test_ex1_report_reads_units_axis_and_flags(mod):
    r = mod.stage_report(helpers.drop_stage(mpu=None, up="Y", kinematic=True))
    assert r["meters_per_unit"] == pytest.approx(0.01) and r["meters_per_unit_authored"] is False
    assert r["up_axis"] == "Y"
    assert r["bodies"] == [{"path": "/World/Cube", "enabled": True, "kinematic": True, "colliders": 1,
                            "mass_authored": False}]
    r = mod.stage_report(helpers.drop_stage(mpu=0.01, collider=False, mass=2.0))
    assert r["meters_per_unit_authored"] is True and r["meters_per_unit"] == pytest.approx(0.01)
    assert r["bodies"][0]["colliders"] == 0 and r["bodies"][0]["mass_authored"] is True
    assert r["static_colliders"] == 1 and r["scenes"] == 1


def test_ex1_each_broken_stage_has_its_cause(mod):
    for name, (kw, cause) in helpers.CASES.items():
        assert mod.diagnose(mod.stage_report(helpers.drop_stage(**kw))) == cause, name


def test_ex1_the_cause_predicts_what_newton_does(mod, case_runs):
    """The diagnosis comes from the schemas alone. The Newton run of each stage shows the matching symptom."""
    for name, (kw, _) in helpers.CASES.items():
        run = case_runs[name]
        cause = mod.diagnose(mod.stage_report(helpers.drop_stage(**kw)))
        if cause == "no_rigid_body":
            assert run["bodies"] == 0, name
            continue
        assert run["bodies"] == len(mod.stage_report(helpers.drop_stage(**kw))["bodies"]), name
        moved = run["z_start"] - run["z"][-1]
        if cause in ("kinematic", "no_mass"):
            assert abs(moved) < 1e-6, name                         # time passes, nothing moves
        elif cause in ("no_collider", "no_ground"):
            assert run["z"][-1] < 0.0, name                         # nothing stops the fall
        elif cause in ("ok", "no_scene"):
            assert abs(run["z"][-1] - HALF) < 1e-3, name            # rests on the ground
        elif name == "centimetres":
            assert abs(run["z"][-1] - HALF / 0.01) < 0.1 and run["warnings"], name
        elif name == "units_unauthored":
            assert not run["warnings"], name                        # no warning ...
            first = int(np.argmax(run["z"] <= HALF + 1e-3))
            assert first * run["dt"] < 0.05, name                   # ... and it lands 10 times sooner
        else:
            pytest.fail(f"no symptom rule for {name}: {cause}")


# ---------------------------------------------------------------- Ex 2: how far one step falls
def test_ex2_euler_heights_equal_a_step_loop(mod, rng):
    for _ in range(5):
        z0, g, dt, n = rng.uniform(0.5, 3.0), rng.uniform(1.0, 20.0), rng.uniform(1e-4, 2e-2), int(rng.integers(1, 400))
        z, v, loop = z0, 0.0, []
        for _ in range(n):
            v -= g * dt
            z += v * dt
            loop.append(z)
        # the loop adds n rounded terms: its error stays below n * 2.2e-16 * |z|, far under rtol 1e-10
        assert np.allclose(mod.euler_heights(z0, g, dt, n), loop, rtol=1e-10, atol=1e-12)


def test_ex2_bias_is_the_closed_form(mod, rng):
    for _ in range(5):
        g, dt, n = rng.uniform(1.0, 20.0), rng.uniform(1e-4, 2e-2), int(rng.integers(1, 400))
        t = n * dt
        parabola = 1.0 - g * t * t / 2.0
        assert parabola - mod.euler_heights(1.0, g, dt, n)[-1] == pytest.approx(mod.free_fall_bias(g, dt, t),
                                                                               rel=1e-9)


def test_ex2_newton_falls_like_the_euler_closed_form(mod, free_runs):
    """Before contact, Newton's XPBD trace equals semi-implicit Euler to the precision of float32."""
    run = free_runs[8]
    closed = mod.euler_heights(Z0, G, run["dt"], len(run["z"]))
    assert np.max(np.abs(run["z"] - closed)) < 2e-6


def test_ex2_halving_the_step_halves_the_bias(mod, free_runs):
    t = 0.3
    bias = {}
    for n, run in free_runs.items():
        k = int(round(t / run["dt"])) - 1
        bias[n] = (Z0 - G * t * t / 2.0) - run["z"][k]
        assert bias[n] == pytest.approx(mod.free_fall_bias(G, run["dt"], t), abs=2e-6)
    assert bias[8] / bias[16] == pytest.approx(2.0, rel=0.01)


def euler_impact_loop(z0, half, g, dt):
    """The oracle of impact_step: step semi-implicit Euler until the height is at or below `half`."""
    z, v, n = z0, 0.0, 0
    while z > half:
        n, v = n + 1, v - g * dt
        z += v * dt
    return n


def test_ex2_impact_step_is_newtons_first_contact(mod, complete_run, rng):
    for _ in range(5):
        z0, half, g, dt = rng.uniform(0.5, 3.0), rng.uniform(0.01, 0.4), rng.uniform(1.0, 20.0), rng.uniform(1e-4, 1e-2)
        assert mod.impact_step(z0, half, g, dt) == euler_impact_loop(z0, half, g, dt)
    first = int(np.argmax(complete_run["z"] <= HALF + 1e-4)) + 1            # steps are counted from 1
    k = mod.impact_step(Z0, HALF, G, complete_run["dt"])
    assert k == euler_impact_loop(Z0, HALF, G, complete_run["dt"])
    assert abs(first - k) <= 1
    assert abs(k * complete_run["dt"] - math.sqrt(2 * (Z0 - HALF) / G)) <= complete_run["dt"]


def test_ex2_rest_height_and_ground_force(complete_run):
    """The ground holds the cube at its half edge and pushes with m g (Newton SensorContact)."""
    run = complete_run
    last = slice(-int(0.25 / run["dt"]), None)
    mass = run["mass"][0]
    assert mass == pytest.approx(helpers.DENSITY * SIZE ** 3, rel=1e-6)
    assert np.max(np.abs(run["z"][last] - HALF)) < 1e-4
    assert np.mean(run["force"][last, 2]) == pytest.approx(mass * G, rel=1e-3)


def test_ex2_mujoco_gives_the_same_rest(complete_run, mujoco_run):
    """A second engine with the same numbers: the same verdict, and a rest height within 1 mm."""
    assert abs(mujoco_run["z"][-1] - complete_run["z"][-1]) < 1e-3
    assert mujoco_run["mass"] == pytest.approx(complete_run["mass"][0], rel=1e-6)


def test_ex2_two_cpu_runs_are_bit_identical():
    a = helpers.newton_drop(helpers.drop_stage(), 0.6)
    b = helpers.newton_drop(helpers.drop_stage(), 0.6)
    assert np.array_equal(a["z"], b["z"])


# ---------------------------------------------------------------- Ex 3: gravity in stage units
def random_scene_stage(rng):
    mpu = [1.0, 0.01, 0.001, 0.3048, None][int(rng.integers(0, 5))]
    up = "Z" if rng.random() < 0.5 else "Y"
    stage = helpers.drop_stage(mpu=mpu, up=up, gravity=float(rng.uniform(0.5, 2000.0)) if rng.random() < 0.5
                               else None)
    if rng.random() < 0.5:
        d = rng.normal(size=3)
        UsdPhysics.Scene(stage.GetPrimAtPath("/World/physics")).CreateGravityDirectionAttr(Gf.Vec3f(*d))
    return stage


def test_ex3_gravity_equals_the_pxr_parser(mod, rng):
    for _ in range(12):
        stage = random_scene_stage(rng)
        desc = pxr_parse(stage)[UsdPhysics.ObjectType.Scene][1][0]
        d = np.array(desc.gravityDirection, dtype=float)
        expected = d / np.linalg.norm(d) * desc.gravityMagnitude
        got = mod.resolved_gravity(stage)
        assert np.allclose(got["stage_units"], expected, rtol=1e-5, atol=1e-6)
        assert np.allclose(got["si"], np.array(expected) * UsdGeom.GetStageMetersPerUnit(stage), rtol=1e-5,
                           atol=1e-8)
    assert mod.resolved_gravity(helpers.drop_stage(scene=False)) == {"source": "none", "stage_units": None,
                                                                     "si": None, "meters_per_unit": 1.0}


def test_ex3_newton_takes_gravity_in_stage_units(mod):
    """Newton copies the vector of the scene without a unit conversion; without a scene it keeps 9.81."""
    for kw in (dict(mpu=0.01), dict(mpu=None), dict(mpu=1.0), dict(mpu=0.01, gravity=500.0)):
        stage = helpers.drop_stage(**kw)
        model, _ = helpers.newton_import(stage)
        assert np.allclose(model.gravity.numpy()[0], mod.resolved_gravity(stage)["stage_units"], rtol=1e-6)
    model, _ = helpers.newton_import(helpers.drop_stage(mpu=0.01, scene=False))
    assert np.allclose(model.gravity.numpy()[0], [0.0, 0.0, -G], rtol=1e-6)


@pytest.mark.parametrize("kw", [dict(mpu=0.01), dict(mpu=0.01, gravity=981.0), dict(mpu=0.01, scene=False),
                                dict(mpu=0.001, gravity=9810.0)], ids=["earth", "authored", "no_scene", "mm"])
def test_ex3_to_si_falls_like_the_metre_stage(mod, kw):
    metre = helpers.newton_drop(helpers.drop_stage(), 0.6)
    source = helpers.drop_stage(**kw)
    before = hashlib.sha256(source.GetRootLayer().ExportToString().encode()).hexdigest()
    si = mod.to_si(source)
    assert UsdGeom.GetStageMetersPerUnit(si) == 1.0 and UsdGeom.StageHasAuthoredMetersPerUnit(si)
    run = helpers.newton_drop(si, 0.6)
    assert run["warnings"] == []
    assert np.max(np.abs(run["z"] - metre["z"])) < 1e-6
    assert hashlib.sha256(source.GetRootLayer().ExportToString().encode()).hexdigest() == before
    moved = helpers.drop_stage(**kw)              # a root prim with its own op: the scale op must come first
    unit = UsdGeom.GetStageMetersPerUnit(moved)
    UsdGeom.Xformable(moved.GetPrimAtPath("/World")).AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 0.5 / unit))
    moved_si = mod.to_si(moved)                   # keep the stage: a prim needs its stage alive
    cube = UsdGeom.Xformable(moved_si.GetPrimAtPath("/World/Cube"))
    assert cube.ComputeLocalToWorldTransform(Usd.TimeCode.Default()).ExtractTranslation()[2] == pytest.approx(Z0 + 0.5)


def test_ex3_source_pitfall_newton_needs_no_scene_for_gravity(case_runs):
    """SIM building/01 says the physics scene provides gravity. Newton keeps 9.81 without one: same fall in SI."""
    assert np.array_equal(case_runs["no_scene"]["z"], case_runs["complete"]["z"])


def test_ex3_source_pitfall_an_authored_9_8_is_in_stage_units(mod):
    """SIM sil/04 authors gravity = 9.8 with no unit. The magnitude is in stage units: 0.098 m/s^2 in centimetres."""
    assert mod.resolved_gravity(helpers.drop_stage(gravity=9.8))["si"] == pytest.approx([0.0, 0.0, -9.8])
    assert mod.resolved_gravity(helpers.drop_stage(mpu=0.01, gravity=9.8))["si"] == pytest.approx([0.0, 0.0, -0.098])


def test_ex3_a_centimetre_stage_without_scene_falls_100_times_less():
    with_scene = helpers.newton_drop(helpers.drop_stage(mpu=0.01), 0.3)
    without = helpers.newton_drop(helpers.drop_stage(mpu=0.01, scene=False), 0.3)
    a, b = helpers.fall_distance(with_scene, 0.3), helpers.fall_distance(without, 0.3)
    assert a / b == pytest.approx(100.0, rel=1e-4)


# ---------------------------------------------------------------- Extension: what an accelerometer reads
def test_ext_euler_has_the_exact_acceleration(mod):
    z = mod.euler_heights(Z0, G, DT, 200)
    assert np.allclose(mod.central_accel(z, DT), -G, rtol=0, atol=1e-6)


def test_ext_accelerometer_reads_zero_in_free_fall_and_g_at_rest(mod, complete_run, mujoco_run):
    """MuJoCo's accelerometer is the oracle: 0 while the cube falls, +g while it rests."""
    for run in (complete_run, mujoco_run):
        f = mod.specific_force(mod.central_accel(run["z"], run["dt"]), -G)
        fall = slice(5, int(0.3 / run["dt"]))
        rest = slice(-int(0.25 / run["dt"]), None)
        assert np.max(np.abs(f[fall])) < 0.1                    # float32 noise of a second difference
        assert np.mean(f[rest]) == pytest.approx(G, rel=1e-3)
    acc = mujoco_run["acc"]
    assert np.max(np.abs(acc[5:int(0.3 / mujoco_run["dt"]), 2])) < 1e-6
    assert np.mean(acc[-int(0.25 / mujoco_run["dt"]):, 2]) == pytest.approx(G, rel=1e-6)
    vec = mod.specific_force(np.zeros((3, 3)), np.array([0.0, 0.0, -G]))
    assert np.allclose(vec, [[0.0, 0.0, G]] * 3)


# ---------------------------------------------------------------- Extension, GPU: a CUDA graph records
@pytest.mark.gpu
def test_gpu_capture_records_and_does_not_step():
    run = helpers.graph_drop(8, 3, "cuda:0", mode="capture_first")
    assert run["z_after_capture"] == run["z_before_capture"] == pytest.approx(Z0)


@pytest.mark.gpu
def test_gpu_replay_equals_eager_steps(mod):
    eager = helpers.graph_drop(8, 10, "cuda:0", mode="eager")
    graph = helpers.graph_drop(8, 10, "cuda:0", mode="graph")
    closed = mod.euler_heights(Z0, G, eager["dt"], 8 * 10)
    assert np.max(np.abs(graph["z"] - eager["z"])) < 1e-6
    assert np.max(np.abs(graph["z"] - closed[7::8])) < 2e-6


@pytest.mark.gpu
def test_gpu_source_pitfall_capture_in_the_first_frame_loses_that_frame(mod):
    """The loop of NEW robot-control captures in its first GPU frame. That frame does not step."""
    run = helpers.graph_drop(8, 10, "cuda:0", mode="capture_first")
    closed = mod.euler_heights(Z0, G, run["dt"], 8 * 10)
    assert run["z"][0] == pytest.approx(Z0)
    assert np.max(np.abs(run["z"][1:] - closed[7:-8:8])) < 2e-6     # frame k shows k - 1 frames of motion
