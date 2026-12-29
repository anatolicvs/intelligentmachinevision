"""Lesson 02, composition and scale of a USD stage: your scaffold.

Fill in each function. Each one raises NotImplementedError until you do.
Check your work (from the repository root):
  pixi run --frozen -e pora python physical_ai/check.py run --lesson 02
Read README.md of this folder first. The functions match solution.py one to one.
The tests compare your answers with OpenUSD itself. So do not ask OpenUSD for the answer:
  layer_order and winner: no stage.GetLayerStack, GetPropertyStack, GetResolveInfo or GetPrimStack
  prim_budget: no pxr.UsdUtils (lesson.toml, [forbid])
  checklist: no IsModel, IsGroup, IsComponent and no pxr.UsdValidation or pxr.UsdUtils
"""

from __future__ import annotations

import os
import pathlib  # noqa: F401

from pxr import Kind, Sdf, Usd  # noqa: F401

from physical_ai import course

helpers = course.sibling(__file__, "helpers")
stage_units = course.load("01", "solution")              # lesson 01: read_metrics


# ---------------------------------------------------------------- Ex 1: the strongest opinion wins
def layer_order(stage: Usd.Stage) -> list[str]:
    """Ex 1: the identifiers of the layers of the stage, strongest first.

    The session layer and its sublayers come first, then the root layer and its sublayers. A layer comes before
    its sublayers; the first entry of layer.subLayerPaths is the strongest sublayer; walk depth first.
    Sdf.Layer.FindOrOpenRelativeToLayer(layer, sub) opens a sublayer. Leave out a muted layer and its sublayers
    (stage.IsLayerMuted(identifier)).
    """
    raise NotImplementedError("lesson 02, Ex 1: layer_order")


def winner(stage: Usd.Stage, path: str, name: str) -> str | None:
    """Ex 1: the identifier of the strongest layer of layer_order(stage) that holds a value of the attribute
    `name` of the prim at `path`. None when no layer of the stage holds one (the value then comes from a
    reference or from the fallback of the schema).

    A layer holds a value if layer.GetAttributeAtPath(Sdf.Path(path).AppendProperty(name)) is a spec with
    spec.HasDefaultValue(). A spec without a value is no opinion on the value.
    """
    raise NotImplementedError("lesson 02, Ex 1: winner")


def open_with_app_layer(source: str | os.PathLike, app_path: str | os.PathLike) -> Usd.Stage:
    """Ex 1: protect a source file: create a new layer at app_path (Sdf.Layer.CreateNew) that lists the source as
    its only sublayer, with a path relative to the folder of app_path ("./Machine.usda"). Save it, open a stage on
    it and make it the edit target. Return the stage. Edits then land in the app layer, and the source keeps its
    bytes.
    """
    raise NotImplementedError("lesson 02, Ex 1: open_with_app_layer")


# ---------------------------------------------------------------- Ex 2: payloads and variants select what composes
def add_station(stage: Usd.Stage, path: str, asset_file: str | os.PathLike, station_id: int,
                payload: bool = True) -> Usd.Prim:
    """Ex 2: define an Xform prim at `path` that composes the machine file, and return it.

    payload=True: a payload (prim.GetPayloads().AddPayload). payload=False: a reference.
    Use helpers.asset_path_for(stage, asset_file) as the asset path. Write the id as an int attribute
    helpers.STATION_ATTR on the station prim itself, outside the machine file.
    """
    raise NotImplementedError("lesson 02, Ex 2: add_station")


def inventory(stage: Usd.Stage, attr: str) -> dict[str, object]:
    """Ex 2: {prim path as a string: value} of every prim that holds a value of `attr`.

    Count prims whose payload is not loaded too: their own attributes stay readable. stage.Traverse() skips
    them. Usd.PrimRange.Stage(stage, predicate) takes a predicate such as Usd.PrimIsActive & Usd.PrimIsDefined.
    """
    raise NotImplementedError("lesson 02, Ex 2: inventory")


def add_variant(prim: Usd.Prim, set_name: str, choices: dict, selection: str, child: str = "ee_link") \
        -> Usd.VariantSet:
    """Ex 2: add the variant set `set_name` to `prim` and return it.

    choices maps a variant name to an asset file or None. For a file, the variant defines the Xform prim
    prim/<child> that references the file (inside vset.GetVariantEditContext(), after selecting the variant).
    For None, the variant adds nothing. At the end, select `selection`.
    """
    raise NotImplementedError("lesson 02, Ex 2: add_variant")


# ---------------------------------------------------------------- Ex 3: instances share one prototype
def make_copies(stage: Usd.Stage, prop_file: str | os.PathLike, n: int, instanced: bool,
                parent: str = "/World") -> list[Usd.Prim]:
    """Ex 3: n copies of the prop file: Xform prims f"{parent}/Prop_{k:04d}", each one a reference to the file
    (helpers.asset_path_for), instanceable when `instanced` is True (prim.SetInstanceable). Return the prims.
    """
    raise NotImplementedError("lesson 02, Ex 3: make_copies")


def prim_budget(stage: Usd.Stage) -> dict[str, int]:
    """Ex 3: {"total", "prototypes", "instances"}.

    total       the prims that stage.Traverse() visits, plus the prims of each prototype once
                (stage.GetPrototypes(); Usd.PrimRange(prototype) walks one prototype)
    prototypes  the number of prototypes
    instances   the number of visited prims with prim.IsInstance()
    """
    raise NotImplementedError("lesson 02, Ex 3: prim_budget")


# ---------------------------------------------------------------- Extension: a checklist before you publish
def checklist(stage: Usd.Stage) -> list[dict]:
    """Extension: the findings of four rules, each a dict {"rule", "severity", "layer", "path", "message"},
    sorted by (rule, path). "layer" is the file name of the root layer.

    default_prim   (error)    the stage has no valid default prim (stage.GetDefaultPrim()); path "/"
    units          (warning)  one finding for each of metersPerUnit and upAxis that the stage does not write
                              (stage_units.read_metrics); path "/"
    kind           (error)    a prim (stage.Traverse()) with a model kind (Kind.Registry.IsA(kind, "model"))
                              whose ancestors are not all of kind group or a kind derived from group
                              (Kind.Registry.IsA(kind, "group")); path = the prim path
    absolute_path  (warning)  an absolute asset path in the sublayers, references or payloads of the root layer
                              (helpers.asset_paths(root layer)); path = that asset path
    """
    raise NotImplementedError("lesson 02, Extension: checklist")
