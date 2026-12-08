"""Lesson 02: run all tasks and write the figures and figures/results.json (ours).

Usage (from the repository root):
  pixi run --frozen -e newton python physical_ai/lesson02_usd_assets/run.py                     # our solution
  pixi run --frozen -e newton python physical_ai/lesson02_usd_assets/run.py --target exercise   # your exercise.py
  pixi run --frozen -e newton python physical_ai/lesson02_usd_assets/run.py --quick             # fewer copies

Parts:
  1. Ex 1: one override of a machine file in two workflows: the sublayer of the page, and an app-owned layer;
     layer_order and winner against OpenUSD on random layer trees.
  2. Ex 2: one line of 5 stations as payloads and as references, loaded or not; the station tags found while
     nothing is loaded; the variant set ee_link of a robot.
  3. Ex 3: the prim count against the number of copies of a 51-prim prop, instanced and not.
  Extension: the checklist on Newton's palletizer scene and on a small training scene before and after a fix.
"""

from __future__ import annotations

import pathlib
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from physical_ai import course  # noqa: E402

STATIONS = 5


def layers_part(m, h, folder: pathlib.Path, trials: int) -> dict:
    import numpy as np
    from pxr import Sdf, Usd
    course_case = h.course_workflow(folder / "page", m)
    app_case = h.app_layer_workflow(folder / "app", m)
    rng = np.random.default_rng(course.seed("lesson02 layer trees"))
    agree_order = agree_winner = 0
    for trial in range(trials):
        sub = folder / f"tree{trial}"
        sub.mkdir(parents=True)
        root = Sdf.Layer.CreateNew(str(sub / "root.usda"))
        names = [f"L{i}" for i in range(6)]
        layers = {n: Sdf.Layer.CreateNew(str(sub / f"{n}.usda")) for n in names}
        for i, n in enumerate(names):
            owner = root if i == 0 or rng.random() < 0.4 else layers[names[int(rng.integers(i))]]
            owner.subLayerPaths.insert(int(rng.integers(len(owner.subLayerPaths) + 1)), f"./{n}.usda")
            prim = Sdf.CreatePrimInLayer(layers[n], "/World/Box")
            prim.specifier = Sdf.SpecifierOver
            if rng.random() < 0.6:
                Sdf.AttributeSpec(prim, "size", Sdf.ValueTypeNames.Double).default = float(i + 1)
        top = Sdf.CreatePrimInLayer(root, "/World/Box")
        top.typeName = "Cube"
        for layer in list(layers.values()) + [root]:
            layer.Save()
        stage = Usd.Stage.Open(str(sub / "root.usda"))
        agree_order += m.layer_order(stage) == [x.identifier for x in stage.GetLayerStack(includeSessionLayers=True)]
        attr = stage.GetPrimAtPath("/World/Box").GetAttribute("size")
        oracle = next((s.layer.identifier for s in attr.GetPropertyStack(Usd.TimeCode.Default())
                       if s.HasDefaultValue()), None)
        agree_winner += m.winner(stage, "/World/Box", "size") == oracle
    return {"page_workflow": course_case, "app_layer": app_case,
            "random_trees": {"trials": trials, "layer_order_agrees": agree_order, "winner_agrees": agree_winner}}


def payloads_part(m, h, folder: pathlib.Path) -> dict:
    from pxr import Usd
    counts = {}
    for payload in (False, True):
        line = h.build_line(folder, m, STATIONS, payload=payload)
        kind = "payloads" if payload else "references"
        for load, label in ((Usd.Stage.LoadAll, "load all"), (Usd.Stage.LoadNone, "load none")):
            stage = Usd.Stage.Open(str(line), load)
            counts[f"{kind}, {label}"] = len(list(stage.Traverse()))
        if payload:
            stage = Usd.Stage.Open(str(line), Usd.Stage.LoadNone)
            stage.Load("/World/Line/Station_2")
            counts["payloads, load one"] = len(list(stage.Traverse()))
            none = Usd.Stage.Open(str(line), Usd.Stage.LoadNone)
            found = m.inventory(none, h.STATION_ATTR)
            inventory = {"traverse": sum(p.HasAttribute(h.STATION_ATTR) for p in none.Traverse()),
                         "ours": len(found), "ids": sorted(found.values())}
    variants = {"counts": {}}
    for selection in ("None", "gripper"):
        stage = h.build_robot(folder, m, selection)
        variants["counts"][selection] = len(list(Usd.PrimRange(stage.GetPrimAtPath("/World/Robot"))))
    return {"stations": STATIONS, "machine_parts": h.MACHINE_PARTS, "traverse_counts": counts,
            "inventory_unloaded": inventory, "variants": variants}


def instancing_part(m, h, folder: pathlib.Path, copies: list[int]) -> dict:
    from pxr import UsdUtils
    prop = h.write_prop(folder / "prop.usda")
    rows = []
    for n in copies:
        row = {"copies": n}
        for instanced, key in ((True, "instanced"), (False, "plain")):
            stage = h.new_stage(1.0, "Z")
            m.make_copies(stage, prop, n, instanced)
            ours = m.prim_budget(stage)
            stats = UsdUtils.ComputeUsdStageStats(stage)
            row[key] = ours["total"]
            row[f"{key}_agrees"] = (ours["total"], ours["prototypes"], ours["instances"]) == \
                (stats["totalPrimCount"], stats["prototypeCount"], stats["totalInstanceCount"])
        rows.append(row)
    robot = h.robot_by_hand(folder)
    stage = h.new_stage(1.0, "Z")
    copies4 = m.make_copies(stage, robot, 4, instanced=True)
    copies4[3].GetVariantSets().GetVariantSet("ee_link").SetVariantSelection("None")
    return {"prop_prims": 1 + h.PROP_PARTS, "rows": rows,
            "at_25": next(r for r in rows if r["copies"] == 25),
            "robots_two_variant_choices": m.prim_budget(stage)}


def checklist_part(m, h, folder: pathlib.Path) -> dict:
    import newton
    from pxr import Usd, UsdGeom
    palletizer = pathlib.Path(newton.__file__).parent / "examples" / "assets" / "palletizer_scene.usda"
    pallet_findings = m.checklist(Usd.Stage.Open(str(palletizer), Usd.Stage.LoadNone))
    project = folder / "training"
    project.mkdir()
    prop = h.write_prop(project / "prop.usda")
    robot = h.robot_by_hand(project)
    stage = h.new_stage(None, None, path=project / "scene.usda")
    m.make_copies(stage, prop, 8, instanced=True)
    stage.DefinePrim("/World/Robot", "Xform").GetReferences().AddReference(str(robot.resolve()))
    Usd.ModelAPI(stage.GetPrimAtPath("/World/Robot")).SetKind("component")        # below a /World without kind
    stage.Save()
    before = m.checklist(stage)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, "Z")
    Usd.ModelAPI(stage.GetPrimAtPath("/World")).SetKind("assembly")
    robot_prim = stage.GetPrimAtPath("/World/Robot")
    robot_prim.GetReferences().ClearReferences()
    robot_prim.GetReferences().AddReference("./" + robot.name)
    stage.Save()
    after = m.checklist(stage)

    def short(findings):
        return [{"rule": f["rule"], "severity": f["severity"],
                 "path": pathlib.Path(f["path"]).name if f["rule"] == "absolute_path"
                 else ("/" if f["path"] == "/" else f["path"].lstrip("/"))}
                for f in findings]
    return {"palletizer_scene": short(pallet_findings), "training_scene_before": short(before),
            "training_scene_after": short(after)}


def main() -> None:
    args = course.run_parser(__doc__).parse_args()
    target = course.target_name(args.target)
    m = course.load(HERE, target)
    h = course.sibling(HERE, "helpers")
    out = course.figures_dir(HERE, quick=args.quick, target=target)
    copies = [1, 5, 25, 100] if args.quick else [1, 2, 5, 10, 25, 50, 100, 250, 500, 1000]

    with tempfile.TemporaryDirectory() as tmp:
        folder = pathlib.Path(tmp)
        layers = layers_part(m, h, folder, trials=10 if args.quick else 50)
        payloads = payloads_part(m, h, folder)
        instancing = instancing_part(m, h, folder, copies)
        checks = checklist_part(m, h, folder)
    results = {"layers": layers, "payloads": payloads, "instancing": instancing, "checklist": checks}
    sources = {
        "layers.page_workflow": "TWIN materials-assembly/replace-asset-materials, Create a Material Override "
                                "Sublayer: the steps with pxr on a machine file that binds its own material; test "
                                "test_ex1_the_page_override_sublayer_loses_and_rewrites_the_machine_file",
        "layers.app_layer": "open_with_app_layer(); test test_ex1_an_app_layer_wins_and_the_source_keeps_its_bytes",
        "layers.random_trees": "layer_order() and winner() against Usd.Stage.GetLayerStack and "
                               "UsdAttribute.GetPropertyStack on random sublayer trees; tests test_ex1_*",
        "payloads.traverse_counts": "stage.Traverse() on line files of 5 stations; test "
                                    "test_ex2_payload_counts_follow_the_load_set",
        "payloads.inventory_unloaded": "inventory() against a plain Sdf read of the line file; test "
                                       "test_ex2_inventory_reads_the_ids_of_unloaded_stations",
        "payloads.variants": "add_variant(); test test_ex2_a_variant_changes_the_prims_not_the_files",
        "instancing.rows": "prim_budget() against UsdUtils.ComputeUsdStageStats; test "
                           "test_ex3_budget_equals_the_stage_statistics_of_openusd",
        "instancing.robots_two_variant_choices": "test test_ex3_one_file_with_two_variant_choices_makes_two_prototypes",
        "checklist.palletizer_scene": "checklist() on newton/examples/assets/palletizer_scene.usda (Newton 1.8.0, "
                                      "Apache-2.0); test test_ext_default_prim_and_units_equal_the_validators_of_openusd",
        "checklist.training_scene_before": "checklist() on a scene with one fault of each rule; tests test_ext_*",
    }
    versions = course.versions("usd-core", "numpy", "newton", "matplotlib")
    path = course.write_results(HERE, results, sources, target=target, quick=args.quick, device="cpu",
                                versions=versions)

    h.plot_layer_stack(layers["page_workflow"], layers["app_layer"], out / "lesson02_layer_stack.png")
    h.plot_payloads(payloads["traverse_counts"], payloads["inventory_unloaded"], payloads["variants"],
                    out / "lesson02_payloads.png")
    h.plot_instancing(instancing["rows"], out / "lesson02_instancing.png")

    print(f"wrote {path.relative_to(course.REPO)} and 3 figures in {out.relative_to(course.REPO)}/")
    for key in ("page_workflow", "app_layer"):
        print(f"  {key}: {layers[key]}")
    print(f"  random trees: {layers['random_trees']}")
    print(f"  traverse counts: {payloads['traverse_counts']}")
    print(f"  inventory while unloaded: {payloads['inventory_unloaded']}; variants {payloads['variants']}")
    for r in instancing["rows"]:
        print(f"  {r}")
    print(f"  two variant choices: {instancing['robots_two_variant_choices']}")
    for key, value in checks.items():
        print(f"  checklist {key}: {value}")


if __name__ == "__main__":
    main()
