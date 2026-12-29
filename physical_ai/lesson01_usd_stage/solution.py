"""Lesson 01, units and up axis of a USD stage: our reference solution (ours).

Same functions as exercise.py. Later lessons may load them: course.load("01", "solution").
"""

from __future__ import annotations

import math
import pathlib

import numpy as np
from pxr import Gf, Usd, UsdGeom

from physical_ai import course

helpers = course.sibling(__file__, "helpers")


# ---------------------------------------------------------------- Ex 1: the stage decides the unit and the up axis
def read_metrics(stage: Usd.Stage) -> dict:
    """Ex 1: metersPerUnit and upAxis of a stage, and whether the stage authors each value."""
    return {
        "meters_per_unit": float(stage.GetMetadata("metersPerUnit")),     # fallback 0.01 (centimetres)
        "up_axis": str(stage.GetMetadata("upAxis")),                      # fallback "Y"
        "mpu_authored": bool(stage.HasAuthoredMetadata("metersPerUnit")),
        "up_authored": bool(stage.HasAuthoredMetadata("upAxis")),
    }


def metric_size(prim: Usd.Prim) -> np.ndarray:
    """Ex 1: the size of the world-space box of a prim, in metres, along the stage axes X, Y, Z."""
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    box = cache.ComputeWorldBound(prim).ComputeAlignedRange()
    if box.IsEmpty():
        return np.zeros(3)
    return np.array(box.GetSize(), dtype=float) * read_metrics(prim.GetStage())["meters_per_unit"]


# ---------------------------------------------------------------- Ex 2: a reference brings its own units
def units_resolve_scale(asset_mpu: float, stage_mpu: float) -> float:
    """Ex 2: the uniform scale that turns asset units into stage units."""
    return asset_mpu / stage_mpu


def up_axis_fix(asset_up: str, stage_up: str) -> float:
    """Ex 2: the rotation about X, in degrees, that turns the up axis of the asset into the up axis of the stage."""
    if asset_up == stage_up:
        return 0.0
    return 90.0 if (asset_up, stage_up) == ("Y", "Z") else -90.0


def reference_asset(stage: Usd.Stage, path: str, asset_file: str | pathlib.Path,
                    translate: tuple[float, float, float] | None = None) -> Usd.Prim:
    """Ex 2: reference an asset file at `path` and resolve its units and up axis on the referencing prim."""
    asset_file = pathlib.Path(asset_file)
    prim = stage.DefinePrim(path, "Xform")
    prim.GetReferences().AddReference(helpers.asset_path_for(stage, asset_file))
    xf = UsdGeom.Xformable(prim)
    if translate is not None:
        xf.AddTranslateOp().Set(Gf.Vec3d(*translate))                     # stage units, parent frame
    asset = read_metrics(Usd.Stage.Open(str(asset_file), Usd.Stage.LoadNone))
    here = read_metrics(stage)
    angle = up_axis_fix(asset["up_axis"], here["up_axis"])
    if angle != 0.0:
        xf.AddRotateXOp(opSuffix="unitsResolve").Set(angle)
    k = units_resolve_scale(asset["meters_per_unit"], here["meters_per_unit"])
    if not math.isclose(k, 1.0, rel_tol=1e-12):
        xf.AddScaleOp(opSuffix="unitsResolve").Set(Gf.Vec3d(k, k, k))
    # The last ops of xformOpOrder act first on the points: the asset turns into stage units and axes before the
    # translate places it in the stage.
    ops = xf.GetOrderedXformOps()
    resolve = [op for op in ops if op.GetOpName().endswith(":unitsResolve")]
    xf.SetXformOpOrder([op for op in ops if op not in resolve] + resolve)
    return prim


# ---------------------------------------------------------------- Ex 3: diagnose a wrong size
def diagnose(stage: Usd.Stage, path: str, expected_m) -> str:
    """Ex 3: the cause of a wrong metric size, one of helpers.CAUSES."""
    prim = stage.GetPrimAtPath(path)
    expected = np.asarray(expected_m, dtype=float)
    size = metric_size(prim)

    def same(a) -> bool:
        return bool(np.allclose(a, expected, rtol=1e-6, atol=1e-12))

    if same(size):
        return "ok"
    here = read_metrics(stage)
    if not here["mpu_authored"] and same(size / here["meters_per_unit"]):
        return "stage_units_unauthored"                                   # the author meant metres
    ops = set(helpers.xform_op_names(prim))
    for layer in helpers.arc_layers(prim):
        asset = read_metrics(Usd.Stage.Open(layer, Usd.Stage.LoadNone))
        k = units_resolve_scale(asset["meters_per_unit"], here["meters_per_unit"])
        if "xformOp:scale:unitsResolve" not in ops and not math.isclose(k, 1.0) and same(size * k):
            return "units_not_resolved"
        angle = up_axis_fix(asset["up_axis"], here["up_axis"])
        if "xformOp:rotateX:unitsResolve" not in ops and angle != 0.0:
            turned = np.abs(helpers.rot_x(angle) @ size)
            if same(turned):
                return "up_axis_not_resolved"
    return "unknown"
