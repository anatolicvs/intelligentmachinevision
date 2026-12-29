"""Lesson 01: run all tasks and write the figures and figures/results.json (ours).

Usage (from the repository root):
  pixi run --frozen -e newton python physical_ai/lesson01_usd_stage/run.py                     # our solution
  pixi run --frozen -e newton python physical_ai/lesson01_usd_stage/run.py --target exercise   # your exercise.py
  pixi run --frozen -e newton python physical_ai/lesson01_usd_stage/run.py --quick             # no RoboLab scan

Parts:
  1. Ex 1: the metrics of a stage without metadata; one cube of 120 units read under four stage settings; the
     metadata of the 70 RoboLab scene files (submodule third_party/RoboLab, Apache-2.0).
  2. Ex 2: 24 references (asset units and up axis against stage units and up axis); the page case (an asset in
     centimetres in a millimetre stage); Newton's USD importer on a millimetre stage and on a Y-up stage.
  3. Ex 3: the diagnosis of five scenes with a cause built in, and of the bowl of RoboLab marble3.usda.
"""

from __future__ import annotations

import itertools
import pathlib
import sys
import tempfile
import warnings

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from physical_ai import course  # noqa: E402

CUBE_SETTINGS = {                       # name: (metersPerUnit or None, label)
    "m": (1.0, "metersPerUnit 1"),
    "cm": (0.01, "metersPerUnit 0.01"),
    "mm": (0.001, "metersPerUnit 0.001"),
    "unauthored": (None, "not written"),
}


def metrics_part(m, h) -> dict:
    from pxr import UsdGeom, UsdValidation
    fresh = h.new_stage()
    checker = UsdValidation.ValidationRegistry().GetOrLoadValidatorByName("usdGeomValidators:StageMetadataChecker")
    cube = {}
    for name, (mpu, label) in CUBE_SETTINGS.items():
        stage = h.new_stage(mpu, "Z")
        c = UsdGeom.Cube.Define(stage, "/World/Cube")
        c.GetSizeAttr().Set(120.0)
        r = m.read_metrics(stage)
        cube[name] = {"label": label, "mpu_authored": r["mpu_authored"], "meters_per_unit": r["meters_per_unit"],
                      "edge_m": round(float(m.metric_size(c.GetPrim())[0]), 9)}
    return {"fresh_stage": m.read_metrics(fresh),
            "validator_on_fresh_stage": sorted(e.GetName() for e in checker.Validate(fresh)),
            "cube_120": cube}


def units_part(m, h, folder: pathlib.Path) -> dict:
    import numpy as np
    from pxr import Usd, UsdGeom
    rows, worst = [], 0.0
    for asset_mpu, asset_up in itertools.product([1.0, 0.01, 0.001], "YZ"):
        asset = h.write_box_asset(folder / f"asset_{asset_mpu}_{asset_up}.usda", asset_mpu, asset_up)
        alone = Usd.Stage.Open(str(asset))
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
        true = np.array(cache.ComputeWorldBound(alone.GetDefaultPrim()).ComputeAlignedRange().GetSize()) * asset_mpu
        for stage_mpu, stage_up in itertools.product([1.0, 0.001], "YZ"):
            stage = h.new_stage(stage_mpu, stage_up)
            prim = m.reference_asset(stage, "/World/Machine", asset)
            size = m.metric_size(prim)
            expected = np.abs(h.rot_x(m.up_axis_fix(asset_up, stage_up)) @ true)
            err = float(np.max(np.abs(size - expected) / expected))
            worst = max(worst, err)
            rows.append({"asset_mpu": asset_mpu, "asset_up": asset_up, "stage_mpu": stage_mpu, "stage_up": stage_up,
                         "scale": m.units_resolve_scale(asset_mpu, stage_mpu),
                         "turn_deg": m.up_axis_fix(asset_up, stage_up),
                         "ops": h.xform_op_names(prim), "size_m": [round(float(v), 9) for v in size],
                         "rel_error": err})
    pallet = h.write_box_asset(folder / "pallet.usda", 0.01, "Y")
    before = h.file_sha256(pallet)
    stage = h.new_stage(0.001, "Z", path=folder / "factory.usda")
    prim = m.reference_asset(stage, "/World/Pallet", pallet, translate=(2000.0, 0.0, 600.0))
    stage.Save()
    page = {"asset_mpu": 0.01, "stage_mpu": 0.001, "scale": m.units_resolve_scale(0.01, 0.001),
            "turn_deg": m.up_axis_fix("Y", "Z"), "ops": h.xform_op_names(prim),
            "size_m": [round(float(v), 9) for v in m.metric_size(prim)],
            "asset_unchanged": h.file_sha256(pallet) == before}
    return {"cases": rows, "count": len(rows), "max_rel_error": worst, "page_case": page}


def panels_part(m, h, folder: pathlib.Path) -> list[dict]:
    """The pallet of the page: centimetres, Y up, into a millimetre Z-up stage, with no fix, scale only, both."""
    asset = h.write_box_asset(folder / "pallet_panels.usda", 0.01, "Y")
    w, _, height = h.MACHINE_M
    panels = [{"title": "the asset alone (cm, Y up)", "extent_x_m": w, "extent_up_m": height, "good": True}]
    for title, angle, scale in (("no unitsResolve", 0.0, 1.0), ("scale only", 0.0, 10.0),
                                ("scale and turn", m.up_axis_fix("Y", "Z"), m.units_resolve_scale(0.01, 0.001))):
        stage = h.new_stage(0.001, "Z")
        prim = h.resolve_by_hand(stage, "/World/Pallet", asset, angle=angle, scale=scale)
        size = m.metric_size(prim)
        panels.append({"title": title, "extent_x_m": float(size[0]), "extent_up_m": float(size[2]),
                       "good": bool(abs(size[2] - height) < 1e-6)})
    for p in panels:
        p["true_x_m"], p["true_up_m"] = w, height
    return panels


def newton_part(h) -> dict:
    import newton
    from pxr import Gf, UsdGeom, UsdPhysics
    out = {"newton": newton.__version__}
    for name, mpu, up in (("mm_stage", 0.001, "Z"), ("y_up_stage", 1.0, "Y")):
        stage = h.new_stage(mpu, up)
        box = UsdGeom.Cube.Define(stage, "/World/Box")
        box.GetSizeAttr().Set(2.0)
        box.AddTranslateOp().Set(Gf.Vec3d(0, 0, 5) if up == "Z" else Gf.Vec3d(0, 5, 0))
        UsdPhysics.CollisionAPI.Apply(box.GetPrim())
        UsdPhysics.RigidBodyAPI.Apply(box.GetPrim())
        builder = newton.ModelBuilder()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            builder.add_usd(stage)
        out[name] = {"meters_per_unit": mpu, "up_axis": up,
                     "warned_units": any("metersPerUnit" in str(w.message) for w in caught),
                     "body_position": [round(float(v), 6) for v in builder.body_q[0][:3]],
                     "body_quat_xyzw": [round(float(v), 6) for v in builder.body_q[0][3:]],
                     "half_extents": [round(float(v), 6) for v in builder.shape_scale[0]]}
    return out


def diagnosis_part(m, h, folder: pathlib.Path) -> dict:
    import numpy as np
    from pxr import Usd, UsdGeom
    rows = [{"scene": name, "built": built, "found": m.diagnose(stage, path, expected),
             "size_m": [round(float(v), 6) for v in m.metric_size(stage.GetPrimAtPath(path))],
             "expected_m": [float(v) for v in expected]}
            for name, built, stage, path, expected in h.cause_scenes(folder)]
    out = {"cases": rows, "correct": sum(r["built"] == r["found"] for r in rows)}
    scene, path, asset = h.ROBOLAB_BOWL
    if (h.ROBOLAB_SCENES / scene).is_file():
        alone = Usd.Stage.Open(str(h.ROBOLAB / "assets" / asset))
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
        expected = np.array(cache.ComputeWorldBound(alone.GetDefaultPrim()).ComputeAlignedRange().GetSize())
        expected *= m.read_metrics(alone)["meters_per_unit"]
        stage = Usd.Stage.Open(str(h.ROBOLAB_SCENES / scene))
        out["robolab_bowl"] = {"scene": scene, "prim": path.rsplit("/", 1)[-1], "asset": asset,
                               "scene_metrics": m.read_metrics(stage),
                               "asset_metrics": m.read_metrics(alone),
                               "ops": h.xform_op_names(stage.GetPrimAtPath(path)),
                               "scale": list(stage.GetPrimAtPath(path).GetAttribute("xformOp:scale").Get()),
                               "units_resolve_scale": list(stage.GetPrimAtPath(path).GetAttribute(
                                   "xformOp:scale:unitsResolve").Get()),
                               "expected_m": [round(float(v), 6) for v in expected],
                               "size_m": [round(float(v), 8) for v in m.metric_size(stage.GetPrimAtPath(path))],
                               "cause": m.diagnose(stage, path, expected)}
    return out


def main() -> None:
    args = course.run_parser(__doc__).parse_args()
    target = course.target_name(args.target)
    m = course.load(HERE, target)
    h = course.sibling(HERE, "helpers")
    out = course.figures_dir(HERE, quick=args.quick, target=target)

    with tempfile.TemporaryDirectory() as tmp:
        folder = pathlib.Path(tmp)
        metrics = metrics_part(m, h)
        units = units_part(m, h, folder)
        panels = panels_part(m, h, folder)
        newton_import = newton_part(h)
        diagnosis = diagnosis_part(m, h, folder)
    scan = None if args.quick else h.robolab_scan()
    results = {"metrics": metrics, "open_scenes": {"robolab": scan}, "units_resolve": units,
               "newton_import": newton_import, "diagnosis": diagnosis}
    sources = {
        "metrics.fresh_stage": "read_metrics() on an in-memory stage without metadata; oracle UsdGeom and "
                               "usdGeomValidators:StageMetadataChecker; test test_ex1_fallbacks_are_centimetres_and_y_up",
        "metrics.cube_120": "one UsdGeom.Cube of size 120 under four stage settings; metric_size(); test "
                            "test_ex1_a_120_cm_cube_in_a_mm_stage_measures_1_2_m",
        "units_resolve.cases": "reference_asset() for 6 asset files x 4 stages; oracle: the asset alone times its "
                               "metersPerUnit, axes turned by NumPy; test test_ex2_referenced_asset_keeps_its_metric_size",
        "units_resolve.page_case": "TWIN start/workspace-preferences, Axis, Units, and Reference Defaults (unitsResolve "
                                   "10); test test_ex2_resolve_ops_come_last_and_the_source_keeps_its_bytes",
        "newton_import": "newton.ModelBuilder.add_usd on a millimetre stage and a Y-up stage; test "
                         "test_ex2_newton_reads_the_up_axis_but_not_the_units",
        "diagnosis.cases": "helpers.cause_scenes (a cause built in on purpose); test "
                           "test_ex3_each_built_cause_gets_its_name",
    }
    if scan is not None:
        sources["open_scenes.robolab"] = "helpers.robolab_scan: layer metadata of every .usda file in " \
                                         "third_party/RoboLab/assets/scenes (submodule, Apache-2.0)"
    if "robolab_bowl" in diagnosis:
        sources["diagnosis.robolab_bowl"] = "RoboLab marble3.usda and objects/ycb/bowl.usd; test " \
                                            "test_ex3_the_bowl_of_an_open_scene"
    versions = course.versions("usd-core", "numpy", "newton", "warp-lang", "matplotlib")
    path = course.write_results(HERE, results, sources, target=target, quick=args.quick, device="cpu",
                                versions=versions)

    h.plot_metrics(metrics["cube_120"], scan, out / "lesson01_metrics.png")
    h.plot_units_resolve(panels, out / "lesson01_units_resolve.png")
    h.plot_diagnosis(diagnosis["cases"] + ([{"scene": "RoboLab marble3.usda, the bowl",
                                             "built": "stage_units_unauthored",
                                             "found": diagnosis["robolab_bowl"]["cause"]}]
                                           if "robolab_bowl" in diagnosis else []), out / "lesson01_diagnosis.png")

    print(f"wrote {path.relative_to(course.REPO)} and 3 figures in {out.relative_to(course.REPO)}/")
    print(f"  fresh stage: {metrics['fresh_stage']}, validator {metrics['validator_on_fresh_stage']}")
    for name, c in metrics["cube_120"].items():
        print(f"  cube of 120 units, {c['label']:20} edge {c['edge_m']:g} m")
    print(f"  {units['count']} references, max relative error {units['max_rel_error']:.2e}; page case {units['page_case']}")
    print(f"  Newton: {newton_import}")
    print(f"  diagnosis: {diagnosis['correct']} of {len(diagnosis['cases'])} correct; bowl {diagnosis.get('robolab_bowl')}")
    if scan:
        print(f"  RoboLab {scan['commit']}: {scan['files']} files, metersPerUnit authored in {scan['mpu_authored']}, "
              f"unauthored {scan['mpu_unauthored']}, unitsResolve ops {scan['units_resolve_ops']}")


if __name__ == "__main__":
    main()
