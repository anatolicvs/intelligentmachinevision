"""Tests of stretch item S2 (ours): scene, projection, pass rules, PNG writer, and a Newton drop of the same scene.

Environment `newton` (usd-core, Newton, Warp, NumPy, SciPy, Pillow), from the repository root:

    pixi run --frozen -e newton python -m pytest -q -p no:cacheprovider physical_ai/stretch/s2_isaac_sim_image/tests

Isaac Sim does not run in these tests. The smoke test (smoke.py) runs it, after you accept its license (README.md).
Oracles: Gf.Matrix4d.SetLookAt and the Gf.Camera frustum of OpenUSD, UsdGeom.BBoxCache, the UsdPhysics stage parser
of OpenUSD, Pillow's PNG decoder, the closed form of semi-implicit Euler, Newton's USD importer and XPBD solver.
"""

from __future__ import annotations

import json
import pathlib

import numpy as np
import pytest
from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdShade

from physical_ai.stretch.s2_isaac_sim_image import checks, scene

HERE = pathlib.Path(__file__).resolve().parents[1]
SPEC = scene.Spec()
DISCRETE_TOL_M = 1e-5   # Newton (float32) against the exact discrete free fall: results/newton_drop.json, 7.9e-7 m


def _stage(spec: scene.Spec = SPEC) -> Usd.Stage:
    stage = Usd.Stage.CreateInMemory()
    scene.build(stage, spec)
    return stage


def _gf_pixel(point, cam_to_world: Gf.Matrix4d, spec: scene.Spec) -> tuple[float, float]:
    """Projection through the Gf.Camera frustum of OpenUSD: world -> normalized device coordinates -> pixels."""
    cam = Gf.Camera(transform=cam_to_world, projection=Gf.Camera.Perspective,
                    horizontalAperture=spec.horizontal_aperture, verticalAperture=spec.vertical_aperture,
                    focalLength=spec.focal_length)
    frustum = cam.frustum
    ndc = (frustum.ComputeViewMatrix() * frustum.ComputeProjectionMatrix()).Transform(Gf.Vec3d(*point))
    return ((ndc[0] + 1.0) / 2.0 * spec.width, (1.0 - ndc[1]) / 2.0 * spec.height)


def _free_fall(spec, dt, steps, offset):
    """Discrete free fall: z_n = z0 - g dt^2 n (n + offset) / 2. offset 1: semi-implicit Euler; -1: explicit."""
    return [(n * dt, spec.start_height - spec.gravity * dt * dt * n * (n + offset) / 2) for n in range(1, steps)]


# Scene and camera

def test_look_at_is_the_inverse_of_gf_set_look_at(rng):
    for _ in range(25):
        eye, target = rng.uniform(-3.0, 3.0, 3), rng.uniform(-1.0, 1.0, 3)
        if np.linalg.norm(np.cross(target - eye, [0.0, 0.0, 1.0])) < 1e-3:
            continue
        mine = scene.look_at(eye, target)
        view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(0.0, 0.0, 1.0))
        assert np.allclose(np.array(mine.GetInverse()), np.array(view), atol=1e-12)


def test_pixel_matches_the_gf_camera_frustum(rng):
    cam = scene.look_at(SPEC.camera_eye, SPEC.target)
    for p in rng.uniform([-0.5, -0.5, 0.0], [0.5, 0.5, 0.5], size=(50, 3)):
        assert np.allclose(scene.pixel(p, cam, SPEC), _gf_pixel(p, cam, SPEC), atol=1e-6)
    with pytest.raises(ValueError):
        scene.pixel((2.0, -2.0, 1.0), cam, SPEC)   # behind the camera


def test_the_image_patches_see_only_the_cube_and_only_the_ground():
    from scipy.spatial import Delaunay

    cam = scene.look_at(SPEC.camera_eye, SPEC.target)
    assert scene.pixel(SPEC.target, cam, SPEC) == pytest.approx((SPEC.width / 2, SPEC.height / 2), abs=1e-9)
    h = SPEC.cube_edge / 2
    corners = np.array([scene.pixel((x, y, z), cam, SPEC) for x in (-h, h) for y in (-h, h) for z in (0.0, 2 * h)])
    silhouette = Delaunay(corners)       # the convex hull of the 8 projected corners is the cube silhouette
    r = checks.PATCH_RADIUS_PX + 0.5
    square = np.array([(-r, -r), (-r, r), (r, -r), (r, r)])
    cube_patch = square + (SPEC.width / 2, SPEC.height / 2)
    ground_patch = square + scene.pixel(SPEC.ground_probe, cam, SPEC)
    assert (silhouette.find_simplex(cube_patch) >= 0).all()
    assert (silhouette.find_simplex(ground_patch) < 0).all()
    assert ((ground_patch >= 0) & (ground_patch < (SPEC.width, SPEC.height))).all()


def test_stage_units_schemas_and_bounds():
    stage = _stage()
    assert UsdGeom.GetStageUpAxis(stage) == UsdGeom.Tokens.z
    assert UsdGeom.GetStageMetersPerUnit(stage) == 1.0
    assert UsdPhysics.GetStageKilogramsPerUnit(stage) == 1.0
    cube, ground = stage.GetPrimAtPath(scene.PATHS["cube"]), stage.GetPrimAtPath(scene.PATHS["ground"])
    assert cube.HasAPI(UsdPhysics.RigidBodyAPI) and cube.HasAPI(UsdPhysics.CollisionAPI)
    assert ground.HasAPI(UsdPhysics.CollisionAPI) and not ground.HasAPI(UsdPhysics.RigidBodyAPI)
    assert UsdPhysics.MassAPI(cube).GetMassAttr().Get() == pytest.approx(SPEC.cube_mass)
    physics_scene = UsdPhysics.Scene(stage.GetPrimAtPath(scene.PATHS["physics_scene"]))
    assert tuple(physics_scene.GetGravityDirectionAttr().Get()) == (0.0, 0.0, -1.0)
    assert physics_scene.GetGravityMagnitudeAttr().Get() == pytest.approx(SPEC.gravity)
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    cube_box = cache.ComputeWorldBound(cube).ComputeAlignedRange()
    ground_box = cache.ComputeWorldBound(ground).ComputeAlignedRange()
    assert cube_box.GetMin()[2] == pytest.approx(SPEC.start_height - SPEC.cube_edge / 2)
    assert np.allclose(cube_box.GetSize(), [SPEC.cube_edge] * 3)
    assert ground_box.GetMax()[2] == pytest.approx(0.0, abs=1e-12)
    assert np.allclose(ground_box.GetSize(), SPEC.ground_edges)
    for prim, path in ((cube, "cube_material"), (ground, "ground_material")):
        material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
        assert material.GetPath() == scene.PATHS[path]
    camera = UsdGeom.Camera(stage.GetPrimAtPath(scene.PATHS["camera"]))
    world = camera.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    assert np.allclose(np.array(world), np.array(scene.look_at(SPEC.camera_eye, SPEC.target)), atol=1e-12)


def test_the_openusd_physics_parser_finds_one_body_and_two_box_colliders():
    load = getattr(UsdPhysics, "UsdPhysicsLoadStageFromPrimRange", None) or UsdPhysics.LoadUsdPhysicsFromRange
    parsed = {str(kind): [str(p) for p in value[0]] for kind, value in load(_stage(), ["/"]).items()}
    assert parsed["Scene"] == [scene.PATHS["physics_scene"]]
    assert parsed["RigidBody"] == [scene.PATHS["cube"]]
    assert sorted(parsed["CubeShape"]) == sorted([scene.PATHS["cube"], scene.PATHS["ground"]])


# PNG writer

@pytest.mark.parametrize("channels", [3, 4])
def test_write_png_round_trips_through_pillow(tmp_path, rng, channels):
    from PIL import Image

    img = rng.integers(0, 256, size=(37, 53, channels), dtype=np.uint8)
    path = tmp_path / "image.png"
    checks.write_png(path, img)
    back = np.asarray(Image.open(path))
    assert back.shape == img.shape and np.array_equal(back, img)


# Pass rules

def test_free_fall_rule_accepts_both_euler_variants_and_a_late_pose_read():
    dt = 1.0 / 60.0
    for offset in (1, -1):
        assert checks.free_fall(_free_fall(SPEC, dt, 40, offset), SPEC, dt)["ok"]
    late = [(t + dt, z) for t, z in _free_fall(SPEC, dt, 40, 1)]      # the pose of step n, labeled step n + 1
    assert checks.free_fall(late, SPEC, dt)["ok"]


def test_free_fall_rule_rejects_wrong_gravity_and_no_fall():
    dt = 1.0 / 60.0
    strong = scene.Spec(gravity=2 * SPEC.gravity)
    assert not checks.free_fall(_free_fall(strong, dt, 40, 1), SPEC, dt)["ok"]
    assert not checks.free_fall([(n * dt, SPEC.start_height) for n in range(1, 40)], SPEC, dt)["ok"]
    assert not checks.free_fall([], SPEC, dt)["ok"]


def test_rest_rule():
    good = checks.rest(SPEC.rest_height, SPEC)
    assert good["fell"] and good["above_ground"] and good["near_rest"]
    assert not checks.rest(-0.2, SPEC)["above_ground"]              # fell through the ground
    assert not checks.rest(SPEC.start_height, SPEC)["fell"]         # did not fall
    assert not checks.rest(0.2, SPEC)["near_rest"]                  # hovers


def test_image_rule():
    cam = scene.look_at(SPEC.camera_eye, SPEC.target)
    cube_px = scene.pixel(SPEC.target, cam, SPEC)
    ground_px = scene.pixel(SPEC.ground_probe, cam, SPEC)
    grey = np.full((SPEC.height, SPEC.width, 3), 120, dtype=np.uint8)
    red = grey.copy()
    red[220:261, 300:341] = (200, 30, 30)
    assert checks.image(red, cube_px, ground_px)["cube_red"]
    assert checks.image(red, cube_px, ground_px)["not_uniform"]
    assert not checks.image(grey, cube_px, ground_px)["cube_red"]
    assert not checks.image(grey, cube_px, ground_px)["not_uniform"]
    assert not checks.image(red, (float("nan"), 0.0), ground_px)["cube_red"]
    assert not checks.image(red, (5000.0, 10.0), ground_px)["cube_red"]


def test_evaluate_passes_only_when_every_rule_holds():
    dt = 1.0 / 60.0
    cam = scene.look_at(SPEC.camera_eye, SPEC.target)
    cube_px, ground_px = scene.pixel(SPEC.target, cam, SPEC), scene.pixel(SPEC.ground_probe, cam, SPEC)
    img = np.full((SPEC.height, SPEC.width, 4), 120, dtype=np.uint8)
    img[220:261, 300:341, :3] = (200, 30, 30)
    samples = _free_fall(SPEC, dt, 40, 1)
    assert checks.evaluate(samples, SPEC.rest_height, img, cube_px, ground_px, SPEC, dt)["passed"]
    result = checks.evaluate(samples, -0.2, img, cube_px, ground_px, SPEC, dt)
    assert not result["passed"] and not result["checks"]["above_ground"]


# A second engine on the same USD scene

@pytest.mark.slow
def test_newton_drop_of_the_same_usd_scene_passes_the_rules():
    from physical_ai.stretch.s2_isaac_sim_image import newton_drop

    run = newton_drop.simulate(SPEC)
    assert run["bodies"] == 1 and run["shapes"] == 2
    assert run["gravity"] == pytest.approx([0.0, 0.0, -SPEC.gravity])
    dt, substeps = run["step_dt_s"], run["substeps"]
    t_end = checks.FREE_FALL_SHARE * scene.contact_time(SPEC)
    for k, (t, z) in enumerate(run["samples"], start=1):
        if t > t_end:
            break
        n = k * substeps
        assert z == pytest.approx(SPEC.start_height - SPEC.gravity * dt * dt * n * (n + 1) / 2, abs=DISCRETE_TOL_M)
    rest = checks.rest(run["final_position_m"][2], SPEC)
    assert checks.free_fall(run["samples"], SPEC, dt)["ok"]
    assert rest["fell"] and rest["above_ground"] and rest["near_rest"]

    recorded = json.loads((HERE / "results" / "newton_drop.json").read_text())
    assert recorded["final_position_m"] == pytest.approx(run["final_position_m"], abs=1e-6)
    assert [z for _, z in recorded["samples_t_z"]] == pytest.approx([z for _, z in run["samples"]], abs=1e-6)
