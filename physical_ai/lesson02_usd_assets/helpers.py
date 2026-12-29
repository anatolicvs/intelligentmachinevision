"""Lesson 02 helpers (ours): code that is not a task. Asset files, the two override workflows, the figures.

pxr and NumPy load at import time (environment newton). Matplotlib loads inside the plot functions.
"""

from __future__ import annotations

import os
import pathlib
import shutil

from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

from physical_ai import course
from physical_ai.common import plots

units = course.sibling("01", "helpers")             # lesson 01 helpers: new_stage, asset_path_for, file_sha256

STATION_ATTR = "station:id"                         # the tag of a station, authored outside its payload
MACHINE_PARTS = 20                                  # cubes in one machine file
PROP_PARTS = 50                                     # cubes in one prop file: 51 prims with its root
GRIPPER_PARTS = 3                                   # base and two fingers

new_stage = units.new_stage
asset_path_for = units.asset_path_for
file_sha256 = units.file_sha256


# ---------------------------------------------------------------- asset files
def write_parts(path: str | os.PathLike, root: str, parts: int, mpu: float = 1.0, up: str = "Z",
                kind: str | None = "component") -> pathlib.Path:
    """An asset file: /<root> (default prim, the given kind) with `parts` cubes below it."""
    path = pathlib.Path(path)
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(stage, mpu)
    UsdGeom.SetStageUpAxis(stage, up)
    top = UsdGeom.Xform.Define(stage, f"/{root}")
    stage.SetDefaultPrim(top.GetPrim())
    if kind:
        Usd.ModelAPI(top.GetPrim()).SetKind(kind)
    for i in range(parts):
        cube = UsdGeom.Cube.Define(stage, f"/{root}/Part_{i:03d}")
        cube.GetSizeAttr().Set(0.1)
        cube.AddTranslateOp().Set(Gf.Vec3d(0.12 * i, 0.0, 0.05))
    stage.Save()
    return path


def write_machine(path: str | os.PathLike, parts: int = MACHINE_PARTS) -> pathlib.Path:
    return write_parts(path, "Machine", parts)


def write_prop(path: str | os.PathLike, parts: int = PROP_PARTS) -> pathlib.Path:
    return write_parts(path, "Prop", parts)


def write_gripper(path: str | os.PathLike, parts: int = GRIPPER_PARTS) -> pathlib.Path:
    return write_parts(path, "Gripper", parts, kind="subcomponent")


def asset_paths(layer: Sdf.Layer) -> list[str]:
    """The asset paths that a layer writes in its sublayers, references and payloads, as written (no composition)."""
    return list(layer.GetCompositionAssetDependencies())


def unresolved_after_move(project: pathlib.Path, scene: str, moved: pathlib.Path) -> list[str]:
    """Copy a project folder to `moved`, delete the original, and list the asset paths that no longer resolve."""
    from pxr import UsdUtils
    shutil.copytree(project, moved)
    shutil.rmtree(project)
    layers, assets, unresolved = UsdUtils.ComputeAllDependencies(str(moved / scene))
    return sorted(unresolved)


# ---------------------------------------------------------------- Ex 1: two ways to override a machine file
def write_machine_with_binding(folder: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
    """Machine.usda (the protected source: a housing with its own material and color) and MaterialLibrary.usda."""
    lib_path, machine_path = folder / "MaterialLibrary.usda", folder / "Machine.usda"
    lib = new_stage(0.001, "Z", path=lib_path)
    UsdGeom.Scope.Define(lib, "/World/Looks")
    for name in ("m_PolishedSteel", "m_Paint"):
        UsdShade.Material.Define(lib, f"/World/Looks/{name}")
    lib.Save()
    stage = new_stage(0.001, "Z", path=machine_path)
    housing = UsdGeom.Cube.Define(stage, "/World/Housing")
    housing.CreateDisplayColorAttr([Gf.Vec3f(0.2, 0.2, 0.2)])
    own = UsdShade.Material.Define(stage, "/World/Looks/m_Own")
    UsdShade.MaterialBindingAPI.Apply(housing.GetPrim()).Bind(own)
    stage.Save()
    return machine_path, lib_path


OVERRIDE_COLOR = Gf.Vec3f(0.9, 0.9, 0.9)


def _override(stage: Usd.Stage) -> None:
    """The edit of the page: the housing gets the steel material of the library and a new color."""
    housing = stage.GetPrimAtPath("/World/Housing")
    steel = UsdShade.Material(stage.GetPrimAtPath("/World/Looks/m_PolishedSteel"))
    UsdShade.MaterialBindingAPI.Apply(housing).Bind(steel)
    UsdGeom.Gprim(housing).GetDisplayColorAttr().Set([OVERRIDE_COLOR])


def _state(stage: Usd.Stage, m) -> dict:
    housing = stage.GetPrimAtPath("/World/Housing")
    targets = housing.GetRelationship("material:binding").GetTargets()
    color = UsdGeom.Gprim(housing).GetDisplayColorAttr().Get()
    win = m.winner(stage, "/World/Housing", "primvars:displayColor")
    return {"layers": [_name(i) for i in m.layer_order(stage)],
            "binding": targets[0].name if targets else None,
            "color_is_override": bool(color is not None and tuple(color[0]) == tuple(OVERRIDE_COLOR)),
            "color_winner": _name(win) if win else None}


def _name(identifier: str) -> str:
    """A layer identifier as a file name; "session layer" for the session layer of a stage."""
    if identifier.startswith("anon:"):
        return "session layer" if identifier.endswith("-session.usda") else "anonymous layer"
    return pathlib.Path(identifier).name


def course_workflow(folder: pathlib.Path, m) -> dict:
    """The steps of the page: open the machine file itself, reference the library on /World, create the sublayer
    MaterialOverride.usda, make it the edit target, override, save."""
    machine, lib = write_machine_with_binding(folder)
    before = file_sha256(machine)
    stage = Usd.Stage.Open(str(machine))
    stage.GetPrimAtPath("/World").GetReferences().AddReference("./" + lib.name)
    override = Sdf.Layer.CreateNew(str(folder / "MaterialOverride.usda"))
    stage.GetRootLayer().subLayerPaths.insert(0, "./MaterialOverride.usda")
    stage.SetEditTarget(Usd.EditTarget(override))
    _override(stage)
    stage.Save()
    return {**_state(stage, m), "machine_changed": file_sha256(machine) != before,
            "machine_now_lists": [p for p in Sdf.Layer.FindOrOpen(str(machine)).subLayerPaths]}


def app_layer_workflow(folder: pathlib.Path, m) -> dict:
    """The same edit through an app-owned layer above the machine file (open_with_app_layer)."""
    machine, lib = write_machine_with_binding(folder)
    before = file_sha256(machine)
    stage = m.open_with_app_layer(machine, folder / "App.usda")
    stage.GetPrimAtPath("/World").GetReferences().AddReference("./" + lib.name)
    _override(stage)
    stage.Save()
    return {**_state(stage, m), "machine_changed": file_sha256(machine) != before,
            "machine_now_lists": [p for p in Sdf.Layer.FindOrOpen(str(machine)).subLayerPaths]}


# ---------------------------------------------------------------- Ex 2: a production line of stations
def build_line(folder: pathlib.Path, m, n: int, payload: bool) -> pathlib.Path:
    """line.usda with n stations /Line/Station_k, each one a payload (or a reference) of machine.usda."""
    machine = folder / "machine.usda"
    if not machine.exists():
        write_machine(machine)
    path = folder / f"line_{'payload' if payload else 'reference'}.usda"
    stage = new_stage(1.0, "Z", path=path)
    UsdGeom.Xform.Define(stage, "/World/Line")
    for k in range(n):
        m.add_station(stage, f"/World/Line/Station_{k}", machine, 100 + k, payload=payload)
    stage.Save()
    return path


def build_robot(folder: pathlib.Path, m, selection: str) -> Usd.Stage:
    """robot.usda: /World/Robot with 3 links and the variant set ee_link: None or gripper (gripper.usda)."""
    gripper = folder / "gripper.usda"
    if not gripper.exists():
        write_gripper(gripper)
    stage = new_stage(1.0, "Z", path=folder / f"robot_{selection}.usda")
    robot = UsdGeom.Xform.Define(stage, "/World/Robot").GetPrim()
    for i in range(3):
        UsdGeom.Cube.Define(stage, f"/World/Robot/Link_{i}")
    m.add_variant(robot, "ee_link", {"None": None, "gripper": gripper}, selection=selection)
    stage.Save()
    return stage


def robot_by_hand(folder: pathlib.Path) -> pathlib.Path:
    """robot_by_hand.usda: the robot of build_robot with its variant set written without a task function."""
    gripper = folder / "gripper.usda"
    if not gripper.exists():
        write_gripper(gripper)
    path = folder / "robot_by_hand.usda"
    stage = new_stage(1.0, "Z", path=path)
    robot = UsdGeom.Xform.Define(stage, "/World/Robot").GetPrim()
    for i in range(3):
        UsdGeom.Cube.Define(stage, f"/World/Robot/Link_{i}")
    vset = robot.GetVariantSets().AddVariantSet("ee_link")
    vset.AddVariant("None")
    vset.AddVariant("gripper")
    vset.SetVariantSelection("gripper")
    with vset.GetVariantEditContext():
        stage.DefinePrim("/World/Robot/ee_link", "Xform").GetReferences().AddReference("./gripper.usda")
    stage.Save()
    return path


# ---------------------------------------------------------------- figures
def plot_layer_stack(course_case: dict, app_case: dict, path: pathlib.Path) -> None:
    """The layers of each workflow, strongest at the top, the winning layer of the color, and the machine file."""
    from matplotlib.patches import FancyBboxPatch
    fig, axes = plots.figure(10.0, 3.6, ncols=2)
    for ax, (title, case) in zip(axes, (("the page: an override sublayer below the machine file", course_case),
                                        ("an app-owned layer above the machine file", app_case))):
        layers = case["layers"]
        ax.set_xlim(0, 1)
        ax.set_ylim(-0.5, len(layers) - 0.5)
        ax.invert_yaxis()
        ax.axis("off")
        for i, name in enumerate(layers):
            won = name == case["color_winner"]
            good = won and case["color_is_override"]
            face = plots.OK if good else (plots.BAD if won else plots.NONE)
            ax.add_patch(FancyBboxPatch((0.05, i - 0.35), 0.9, 0.7, boxstyle="round,pad=0.01", facecolor=face,
                                        edgecolor="#555555"))
            label = f"{i + 1}. {name}" + ("   <- wins the color" if won else "")
            ax.text(0.08, i, label, va="center", fontsize=9)
        verdict = (f"override visible: {'yes' if case['color_is_override'] else 'no'};  binding: {case['binding']};  "
                   f"machine file changed: {'yes' if case['machine_changed'] else 'no'}")
        ax.set_title(title + "\n" + verdict, fontsize=8.5)
    plots.save(fig, path)


def plot_payloads(counts: dict, inventory: dict, variants: dict, path: pathlib.Path) -> None:
    """Left: prims that stage.Traverse() visits. Middle: tags found while unloaded. Right: variant prim counts."""
    fig, axes = plots.figure(11.0, 3.6, ncols=3, gridspec_kw={"width_ratios": [2.2, 1.0, 1.0]})
    ax = axes[0]
    names = list(counts)
    ax.bar(range(len(names)), [counts[n] for n in names], color=plots.COLORS["state"])
    ax.set_xticks(range(len(names)), names, fontsize=7, rotation=20, ha="right")
    ax.set_ylabel("prims visited by stage.Traverse()")
    for i, n in enumerate(names):
        ax.text(i, counts[n] + 2, str(counts[n]), ha="center", fontsize=8)
    ax.set_ylim(0, max(counts.values()) * 1.15)
    ax.set_title("one line of stations, loaded or not", fontsize=9)
    ax = axes[1]
    keys = ["stage.Traverse()", "inventory()"]
    vals = [inventory["traverse"], inventory["ours"]]
    ax.bar(keys, vals, color=[plots.COLORS["uncertainty"], plots.COLORS["state"]])
    for i, v in enumerate(vals):
        ax.text(i, v + 0.1, str(v), ha="center", fontsize=8)
    ax.set_title("station tags found, nothing loaded", fontsize=9)
    ax.tick_params(axis="x", labelsize=8)
    ax = axes[2]
    keys = list(variants["counts"])
    ax.bar(keys, [variants["counts"][k] for k in keys], color=plots.COLORS["data"])
    for i, k in enumerate(keys):
        ax.text(i, variants["counts"][k] + 0.1, str(variants["counts"][k]), ha="center", fontsize=8)
    ax.set_title("variant set ee_link: prims", fontsize=9)
    plots.save(fig, path)


def plot_instancing(rows: list[dict], path: pathlib.Path) -> None:
    """Prim count against the number of copies of a 51-prim prop, instanced and not."""
    fig, ax = plots.figure(6.4, 3.8)
    n = [r["copies"] for r in rows]
    ax.loglog(n, [r["plain"] for r in rows], "o-", color=plots.COLORS["uncertainty"], label="plain references")
    ax.loglog(n, [r["instanced"] for r in rows], "o-", color=plots.COLORS["state"], label="instanceable references")
    for r in rows:
        if r["copies"] == 25:
            ax.annotate(f"{r['plain']}", (25, r["plain"]), textcoords="offset points", xytext=(6, -12), fontsize=8)
            ax.annotate(f"{r['instanced']}", (25, r["instanced"]), textcoords="offset points", xytext=(6, -12),
                        fontsize=8)
    ax.set_xlabel("copies of the prop")
    ax.set_ylabel("prims of the stage (UsdUtils stage stats)")
    ax.set_title("a prop of 51 prims: copies against prims", fontsize=9)
    ax.legend(fontsize=8)
    ax.grid(True, which="both", alpha=0.3)
    plots.save(fig, path)
