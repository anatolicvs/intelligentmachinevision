"""Lesson 02, composition and scale of a USD stage: our reference solution (ours).

Same functions as exercise.py. Later lessons may load them: course.load("02", "solution").
"""

from __future__ import annotations

import os
import pathlib

from pxr import Kind, Sdf, Usd

from physical_ai import course

helpers = course.sibling(__file__, "helpers")
stage_units = course.load("01", "solution")              # lesson 01: read_metrics


# ---------------------------------------------------------------- Ex 1: the strongest opinion wins
def layer_order(stage: Usd.Stage) -> list[str]:
    """Ex 1: the identifiers of the layers of the stage, strongest first."""
    out: list[str] = []

    def walk(layer: Sdf.Layer) -> None:
        if stage.IsLayerMuted(layer.identifier):
            return
        out.append(layer.identifier)
        for sub in layer.subLayerPaths:                  # the first sublayer is the strongest
            child = Sdf.Layer.FindOrOpenRelativeToLayer(layer, sub)
            if child is not None:
                walk(child)

    walk(stage.GetSessionLayer())
    walk(stage.GetRootLayer())
    return out


def winner(stage: Usd.Stage, path: str, name: str) -> str | None:
    """Ex 1: the identifier of the strongest layer of the stage that holds a value of the attribute."""
    attr_path = Sdf.Path(path).AppendProperty(name)
    for identifier in layer_order(stage):
        spec = Sdf.Layer.Find(identifier).GetAttributeAtPath(attr_path)
        if spec is not None and spec.HasDefaultValue():
            return identifier
    return None                                          # the value comes from a reference or the fallback


def open_with_app_layer(source: str | os.PathLike, app_path: str | os.PathLike) -> Usd.Stage:
    """Ex 1: a new app-owned layer above a protected source file; the stage edits the app layer."""
    source, app_path = pathlib.Path(source).resolve(), pathlib.Path(app_path).resolve()
    app = Sdf.Layer.CreateNew(str(app_path))
    rel = os.path.relpath(source, app_path.parent)
    app.subLayerPaths.append(rel if rel.startswith("..") else "./" + rel)
    app.Save()
    stage = Usd.Stage.Open(app)
    stage.SetEditTarget(Usd.EditTarget(app))
    return stage


# ---------------------------------------------------------------- Ex 2: payloads and variants select what composes
def add_station(stage: Usd.Stage, path: str, asset_file: str | os.PathLike, station_id: int,
                payload: bool = True) -> Usd.Prim:
    """Ex 2: a station prim that composes a machine file, with its id outside the machine file."""
    prim = stage.DefinePrim(path, "Xform")
    asset = helpers.asset_path_for(stage, asset_file)
    if payload:
        prim.GetPayloads().AddPayload(asset)
    else:
        prim.GetReferences().AddReference(asset)
    prim.CreateAttribute(helpers.STATION_ATTR, Sdf.ValueTypeNames.Int).Set(int(station_id))
    return prim


def inventory(stage: Usd.Stage, attr: str) -> dict[str, object]:
    """Ex 2: {prim path: value} of every prim that holds a value of `attr`, loaded or not."""
    predicate = Usd.PrimIsActive & Usd.PrimIsDefined & ~Usd.PrimIsAbstract     # no Usd.PrimIsLoaded
    out = {}
    for prim in Usd.PrimRange.Stage(stage, predicate):
        a = prim.GetAttribute(attr)
        if a and a.HasValue():
            out[str(prim.GetPath())] = a.Get()
    return out


def add_variant(prim: Usd.Prim, set_name: str, choices: dict, selection: str, child: str = "ee_link") \
        -> Usd.VariantSet:
    """Ex 2: a variant set whose variants reference a file below prim/child, or add nothing (value None)."""
    vset = prim.GetVariantSets().AddVariantSet(set_name)
    for name, asset_file in choices.items():
        vset.AddVariant(name)
        if asset_file is None:
            continue
        vset.SetVariantSelection(name)
        with vset.GetVariantEditContext():
            part = prim.GetStage().DefinePrim(prim.GetPath().AppendChild(child), "Xform")
            part.GetReferences().AddReference(helpers.asset_path_for(prim.GetStage(), asset_file))
    vset.SetVariantSelection(selection)
    return vset


# ---------------------------------------------------------------- Ex 3: instances share one prototype
def make_copies(stage: Usd.Stage, prop_file: str | os.PathLike, n: int, instanced: bool,
                parent: str = "/World") -> list[Usd.Prim]:
    """Ex 3: n copies of a prop file below `parent`, each one a reference; instanceable or not."""
    asset = helpers.asset_path_for(stage, prop_file)
    out = []
    for k in range(n):
        prim = stage.DefinePrim(f"{parent}/Prop_{k:04d}", "Xform")
        prim.GetReferences().AddReference(asset)
        prim.SetInstanceable(instanced)
        out.append(prim)
    return out


def prim_budget(stage: Usd.Stage) -> dict[str, int]:
    """Ex 3: {"total", "prototypes", "instances"}: the prims of the stage, its prototypes and its instances."""
    total = instances = 0
    for prim in stage.Traverse():                       # the stage itself, without instance proxies
        total += 1
        instances += prim.IsInstance()
    prototypes = stage.GetPrototypes()
    for proto in prototypes:
        total += sum(1 for _ in Usd.PrimRange(proto))   # each prototype once, whatever the number of instances
    return {"total": total, "prototypes": len(prototypes), "instances": instances}


# ---------------------------------------------------------------- Extension: a checklist before you publish
def checklist(stage: Usd.Stage) -> list[dict]:
    """Extension: findings {"rule", "severity", "layer", "path", "message"} of four rules, sorted."""
    root = stage.GetRootLayer()
    layer = pathlib.Path(root.realPath).name if root.realPath else root.identifier
    out = []
    default = stage.GetDefaultPrim()
    if not default or not default.IsValid():
        out.append({"rule": "default_prim", "severity": "error", "layer": layer, "path": "/",
                    "message": "the root layer names no valid default prim"})
    m = stage_units.read_metrics(stage)
    for key, flag in (("metersPerUnit", "mpu_authored"), ("upAxis", "up_authored")):
        if not m[flag]:
            out.append({"rule": "units", "severity": "warning", "layer": layer, "path": "/",
                        "message": f"the stage writes no {key}"})
    for prim in stage.Traverse():
        kind = Usd.ModelAPI(prim).GetKind()
        if kind and Kind.Registry.IsA(kind, Kind.Tokens.model) and not _model_chain(prim):
            out.append({"rule": "kind", "severity": "error", "layer": layer, "path": str(prim.GetPath()),
                        "message": f"kind {kind!r} below a parent that is no group"})
    for asset_path in helpers.asset_paths(root):
        if os.path.isabs(asset_path):
            out.append({"rule": "absolute_path", "severity": "warning", "layer": layer, "path": asset_path,
                        "message": "an absolute asset path breaks when the project moves"})
    return sorted(out, key=lambda f: (f["rule"], f["path"]))


def _model_chain(prim: Usd.Prim) -> bool:
    """True if each ancestor up to the pseudo-root has the kind group or a kind derived from group."""
    parent = prim.GetParent()
    while parent and not parent.IsPseudoRoot():
        kind = Usd.ModelAPI(parent).GetKind()
        if not kind or not Kind.Registry.IsA(kind, Kind.Tokens.group):
            return False
        parent = parent.GetParent()
    return True

