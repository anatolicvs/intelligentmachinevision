"""Tests of lesson 02 (ours). They run against solution.py, or against exercise.py with PAI_TARGET=exercise.

Oracles: the layer stack and the property stack of OpenUSD, a plain read of each layer file (Sdf, no
composition), hashlib, the stage statistics of UsdUtils, Usd.Prim.IsModel, the validators of pxr.UsdValidation,
UsdUtils.ComputeAllDependencies after a move, and closed forms of prim counts.
"""

import ast
import inspect
import pathlib

import pytest
from pxr import Kind, Sdf, Tf, Usd, UsdGeom, UsdUtils, UsdValidation

from physical_ai import course

helpers = course.sibling(__file__, "helpers")
K = helpers.MACHINE_PARTS


def calls(function, names) -> list[str]:
    """Attribute names of `names` that a function reads or calls, also through the other functions of its file."""
    tree = ast.parse(pathlib.Path(inspect.getsourcefile(function)).read_text(encoding="utf-8"))
    defs = {n.name: n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    found, seen, todo = set(), set(), [function.__name__]
    while todo:
        name = todo.pop()
        if name in seen or name not in defs:
            continue
        seen.add(name)
        for node in ast.walk(defs[name]):
            if isinstance(node, ast.Attribute) and node.attr in names:
                found.add(node.attr)
            elif isinstance(node, ast.Name) and node.id in defs:
                todo.append(node.id)
    return sorted(found)


# ---------------------------------------------------------------- Ex 1: the strongest opinion wins
def random_layer_tree(folder: pathlib.Path, rng, n: int = 6) -> pathlib.Path:
    """root.usda with sublayers L0 ... L{n-1} in a random tree (depth up to 3), each with or without a value."""
    names = [f"L{i}" for i in range(n)]
    layers = {name: Sdf.Layer.CreateNew(str(folder / f"{name}.usda")) for name in names}
    root = Sdf.Layer.CreateNew(str(folder / "root.usda"))
    parents = {}
    for i, name in enumerate(names):
        choices = ["root"] + [p for p in names[:i] if parents.get(p, "root") == "root" or rng.random() < 0.5]
        parents[name] = choices[rng.integers(len(choices))]
    for name in names:
        owner = root if parents[name] == "root" else layers[parents[name]]
        owner.subLayerPaths.insert(int(rng.integers(len(owner.subLayerPaths) + 1)), f"./{name}.usda")
    for name, layer in layers.items():
        prim = Sdf.CreatePrimInLayer(layer, "/World/Box")
        prim.specifier = Sdf.SpecifierOver
        if rng.random() < 0.5:
            spec = Sdf.AttributeSpec(prim, "size", Sdf.ValueTypeNames.Double)
            if rng.random() < 0.7:
                spec.default = float(names.index(name) + 1)
    world = Sdf.CreatePrimInLayer(root, "/World/Box")
    world.specifier = Sdf.SpecifierDef
    world.typeName = "Cube"
    for layer in list(layers.values()) + [root]:
        layer.Save()
    return folder / "root.usda"


def oracle_winner(stage, path, name):
    attr = stage.GetPrimAtPath(path).GetAttribute(name)
    for spec in attr.GetPropertyStack(Usd.TimeCode.Default()):
        if spec.HasDefaultValue():
            return spec.layer.identifier
    return None


def test_ex1_layer_order_equals_the_layer_stack_of_openusd(mod, tmp_path, rng):
    for trial in range(12):
        folder = tmp_path / f"t{trial}"
        folder.mkdir()
        stage = Usd.Stage.Open(str(random_layer_tree(folder, rng)))
        if trial % 3 == 1:                                   # a session sublayer
            extra = Sdf.Layer.CreateNew(str(folder / "session_extra.usda"))
            extra.Save()
            stage.GetSessionLayer().subLayerPaths.append(str(folder / "session_extra.usda"))
        if trial % 3 == 2:                                   # a muted layer
            stage.MuteLayer(str(folder / "L1.usda"))
        expected = [layer.identifier for layer in stage.GetLayerStack(includeSessionLayers=True)]
        assert mod.layer_order(stage) == expected


def test_ex1_winner_equals_the_property_stack_of_openusd(mod, tmp_path, rng):
    for trial in range(20):
        folder = tmp_path / f"t{trial}"
        folder.mkdir()
        stage = Usd.Stage.Open(str(random_layer_tree(folder, rng)))
        assert mod.winner(stage, "/World/Box", "size") == oracle_winner(stage, "/World/Box", "size")


def test_ex1_layer_order_and_winner_ask_openusd_nothing(mod):
    forbidden = {"GetLayerStack", "GetPropertyStack", "GetResolveInfo", "GetPrimStack"}
    for function in (mod.layer_order, mod.winner):
        assert calls(function, forbidden) == [], function.__name__


def test_ex1_the_page_override_sublayer_loses_and_rewrites_the_machine_file(mod, tmp_path):
    """The steps of TWIN materials-assembly/replace-asset-materials on a machine file that binds its own material."""
    r = helpers.course_workflow(tmp_path, mod)
    assert r["layers"][1:] == ["Machine.usda", "MaterialOverride.usda"]       # the sublayer is weaker
    assert r["color_winner"] == "Machine.usda" and not r["color_is_override"]
    assert r["binding"] == "m_Own"
    assert r["machine_changed"] and r["machine_now_lists"] == ["./MaterialOverride.usda"]


def test_ex1_an_app_layer_wins_and_the_source_keeps_its_bytes(mod, tmp_path):
    r = helpers.app_layer_workflow(tmp_path, mod)
    assert r["layers"][1:] == ["App.usda", "Machine.usda"]
    assert r["color_winner"] == "App.usda" and r["color_is_override"]
    assert r["binding"] == "m_PolishedSteel"
    assert not r["machine_changed"] and r["machine_now_lists"] == []
    app = Sdf.Layer.FindOrOpen(str(tmp_path / "App.usda"))
    assert list(app.subLayerPaths) == ["./Machine.usda"]
    alone = Usd.Stage.Open(str(tmp_path / "Machine.usda"))                      # the source opened alone
    assert alone.GetPrimAtPath("/World/Housing").GetRelationship("material:binding").GetTargets()[0].name == "m_Own"


# ---------------------------------------------------------------- Ex 2: payloads and variants select what composes
@pytest.mark.parametrize("n", [1, 5, 12])
def test_ex2_payload_counts_follow_the_load_set(mod, tmp_path, n):
    line = helpers.build_line(tmp_path, mod, n, payload=True)
    full = Usd.Stage.Open(str(line), Usd.Stage.LoadAll)
    assert len(list(full.Traverse())) == 2 + n * (1 + K)                       # World, Line, n stations with parts
    none = Usd.Stage.Open(str(line), Usd.Stage.LoadNone)
    assert len(list(none.Traverse())) == 2                                       # the unloaded stations drop out
    assert len(list(none.TraverseAll())) == 2 + n
    none.Load("/World/Line/Station_0")
    assert len(list(none.Traverse())) == 2 + 1 + K


def test_ex2_references_always_load(mod, tmp_path):
    line = helpers.build_line(tmp_path, mod, 5, payload=False)
    none = Usd.Stage.Open(str(line), Usd.Stage.LoadNone)
    assert len(list(none.Traverse())) == 2 + 5 * (1 + K)
    assert not any(p.HasPayload() for p in none.TraverseAll())


def test_ex2_inventory_reads_the_ids_of_unloaded_stations(mod, tmp_path):
    line = helpers.build_line(tmp_path, mod, 5, payload=True)
    machine_sha = helpers.file_sha256(tmp_path / "machine.usda")
    stage = Usd.Stage.Open(str(line), Usd.Stage.LoadNone)
    layer = Sdf.Layer.FindOrOpen(str(line))                                       # oracle: the file, no composition
    expected = {f"/World/Line/Station_{k}":
                layer.GetAttributeAtPath(f"/World/Line/Station_{k}.{helpers.STATION_ATTR}").default for k in range(5)}
    assert mod.inventory(stage, helpers.STATION_ATTR) == expected == {
        f"/World/Line/Station_{k}": 100 + k for k in range(5)}
    assert [p for p in stage.Traverse() if p.HasAttribute(helpers.STATION_ATTR)] == []   # the default walk misses all
    stage.LoadAndUnload(["/World/Line/Station_1"], [])
    stage.Unload("/World/Line/Station_1")
    assert helpers.file_sha256(tmp_path / "machine.usda") == machine_sha        # loading changes no file


def test_ex2_a_variant_changes_the_prims_not_the_files(mod, tmp_path):
    counts = {}
    for selection in ("None", "gripper"):
        stage = helpers.build_robot(tmp_path, mod, selection)
        counts[selection] = len(list(Usd.PrimRange(stage.GetPrimAtPath("/World/Robot"))))
    assert counts == {"None": 1 + 3, "gripper": 1 + 3 + 1 + helpers.GRIPPER_PARTS}
    before = helpers.file_sha256(tmp_path / "gripper.usda")
    stage = Usd.Stage.Open(str(tmp_path / "robot_gripper.usda"))
    vset = stage.GetPrimAtPath("/World/Robot").GetVariantSets().GetVariantSet("ee_link")
    assert sorted(vset.GetVariantNames()) == ["None", "gripper"]
    vset.SetVariantSelection("None")
    assert len(list(Usd.PrimRange(stage.GetPrimAtPath("/World/Robot")))) == counts["None"]
    stage.Save()
    assert helpers.file_sha256(tmp_path / "gripper.usda") == before
    assert Sdf.Layer.FindOrOpen(str(tmp_path / "robot_gripper.usda")).GetPrimAtPath(
        "/World/Robot").variantSelections["ee_link"] == "None"                    # the choice lives in the stage file


# ---------------------------------------------------------------- Ex 3: instances share one prototype
@pytest.mark.parametrize("n,instanced", [(1, True), (25, True), (25, False), (60, True), (60, False)])
def test_ex3_budget_equals_the_stage_statistics_of_openusd(mod, tmp_path, n, instanced):
    prop = helpers.write_prop(tmp_path / "prop.usda")
    stage = helpers.new_stage(1.0, "Z")
    mod.make_copies(stage, prop, n, instanced)
    stats = UsdUtils.ComputeUsdStageStats(stage)
    assert mod.prim_budget(stage) == {"total": stats["totalPrimCount"], "prototypes": stats["prototypeCount"],
                                      "instances": stats["totalInstanceCount"]}
    p = 1 + helpers.PROP_PARTS                                                   # prims of one prop
    assert stats["totalPrimCount"] == (1 + n + p if instanced else 1 + n * p)  # closed form


def test_ex3_an_instance_proxy_rejects_an_edit(mod, tmp_path):
    prop = helpers.write_prop(tmp_path / "prop.usda")
    stage = helpers.new_stage(1.0, "Z")
    first = mod.make_copies(stage, prop, 3, instanced=True)[0]
    part = stage.GetPrimAtPath(first.GetPath().AppendChild("Part_000"))
    assert part.IsInstanceProxy()
    with pytest.raises(Tf.ErrorException):
        UsdGeom.Gprim(part).CreateDisplayColorAttr().Set([(1.0, 0.0, 0.0)])
    first.CreateAttribute("prop:serial", Sdf.ValueTypeNames.Int).Set(7)            # the instance root takes it
    assert first.GetAttribute("prop:serial").Get() == 7


def test_ex3_one_file_with_two_variant_choices_makes_two_prototypes(mod, tmp_path):
    """TWIN instancing page: composition, not the file name, decides which instances share a prototype."""
    robot_file = helpers.robot_by_hand(tmp_path)
    scene = helpers.new_stage(1.0, "Z")
    copies = mod.make_copies(scene, robot_file, 4, instanced=True)
    copies[3].GetVariantSets().GetVariantSet("ee_link").SetVariantSelection("None")
    assert mod.prim_budget(scene)["prototypes"] == 2 == len(scene.GetPrototypes())


# ---------------------------------------------------------------- Extension: a checklist before you publish
def rules(findings) -> list[tuple[str, str]]:
    return [(f["rule"], f["path"]) for f in findings]


def test_ext_kind_rule_equals_is_model(mod, rng):
    for _ in range(30):
        stage = helpers.new_stage(1.0, "Z")
        paths = ["/World"]
        for i in range(10):
            parent = paths[rng.integers(len(paths))]
            path = f"{parent}/P{i}"
            prim = stage.DefinePrim(path, "Xform")
            kind = ["", "component", "group", "assembly", "subcomponent"][rng.integers(5)]
            if kind:
                Usd.ModelAPI(prim).SetKind(kind)
            paths.append(path)
        Usd.ModelAPI(stage.GetPrimAtPath("/World")).SetKind(["assembly", "group", ""][rng.integers(3)])
        expected = sorted(str(p.GetPath()) for p in stage.Traverse()
                          if Usd.ModelAPI(p).GetKind() and Kind.Registry.IsA(Usd.ModelAPI(p).GetKind(), "model")
                          and not p.IsModel())
        found = sorted(path for rule, path in rules(mod.checklist(stage)) if rule == "kind")
        assert found == expected


def test_ext_default_prim_and_units_equal_the_validators_of_openusd(mod, tmp_path):
    registry = UsdValidation.ValidationRegistry()
    meta = registry.GetOrLoadValidatorByName("usdValidation:StageMetadataChecker")
    geom = registry.GetOrLoadValidatorByName("usdGeomValidators:StageMetadataChecker")
    import newton
    palletizer = pathlib.Path(newton.__file__).parent / "examples" / "assets" / "palletizer_scene.usda"
    stages = [Usd.Stage.Open(str(palletizer), Usd.Stage.LoadNone), helpers.new_stage(), helpers.new_stage(1.0, "Z")]
    bare = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(bare, "/World")
    stages.append(bare)
    for stage in stages:
        found = rules(mod.checklist(stage))
        assert (("default_prim", "/") in found) is any(e.GetName() == "MissingDefaultPrim" for e in meta.Validate(stage))
        names = {e.GetName() for e in geom.Validate(stage)}
        assert found.count(("units", "/")) == len(names & {"MissingMetersPerUnitMetadata", "MissingUpAxisMetadata"})
    assert ("default_prim", "/") in rules(mod.checklist(stages[0]))                # Newton's palletizer scene


def test_ext_absolute_paths_are_the_ones_that_break_after_a_move(mod, tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    prop = helpers.write_prop(project / "prop.usda")
    machine = helpers.write_machine(project / "machine.usda")
    stage = helpers.new_stage(1.0, "Z", path=project / "scene.usda")
    stage.DefinePrim("/World/Prop", "Xform").GetReferences().AddReference("./prop.usda")       # relative
    stage.DefinePrim("/World/Machine", "Xform").GetReferences().AddReference(str(machine.resolve()))  # absolute
    stage.Save()
    flagged = sorted(path for rule, path in rules(mod.checklist(stage)) if rule == "absolute_path")
    unresolved = helpers.unresolved_after_move(project, "scene.usda", tmp_path / "moved")
    assert flagged == [str(machine.resolve())] == unresolved


def test_ext_checklist_asks_openusd_nothing(mod):
    assert calls(mod.checklist, {"IsModel", "IsGroup", "IsComponent", "ComputeAllDependencies"}) == []
