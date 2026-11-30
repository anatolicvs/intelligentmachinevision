"""Lesson 01, units and up axis of a USD stage: your scaffold.

Fill in each function. Each one raises NotImplementedError until you do.
Check your work (from the repository root):
  pixi run --frozen -e pora python physical_ai/check.py run --lesson 01
Read README.md of this folder first. The functions match solution.py one to one.
Do not call UsdGeom.GetStageMetersPerUnit, UsdGeom.GetStageUpAxis, UsdGeom.StageHasAuthoredMetersPerUnit or
pxr.UsdValidation in read_metrics(): the tests use them as the oracle (lesson.toml, [forbid]).
"""

from __future__ import annotations

import math  # noqa: F401
import pathlib

import numpy as np
from pxr import Gf, Usd, UsdGeom  # noqa: F401

from physical_ai import course

helpers = course.sibling(__file__, "helpers")


# ---------------------------------------------------------------- Ex 1: the stage decides the unit and the up axis
def read_metrics(stage: Usd.Stage) -> dict:
    """Ex 1: the units and the up axis of a stage. Return a dict with these keys:

    "meters_per_unit"  float: metres for one unit of the stage (its metadata metersPerUnit, else the fallback)
    "up_axis"          "Y" or "Z" (its metadata upAxis, else the fallback)
    "mpu_authored"     True if the stage itself writes metersPerUnit
    "up_authored"      True if the stage itself writes upAxis
    Hint: stage.GetMetadata(key) and stage.HasAuthoredMetadata(key). Which values come back when nothing is written?
    """
    raise NotImplementedError("lesson 01, Ex 1: read_metrics")


def metric_size(prim: Usd.Prim) -> np.ndarray:
    """Ex 1: the size of the world-space box of a prim in metres, as an array (size along X, Y, Z of the stage).

    UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_]) computes the world box in stage units.
    Return zeros for an empty box.
    """
    raise NotImplementedError("lesson 01, Ex 1: metric_size")


# ---------------------------------------------------------------- Ex 2: a reference brings its own units
def units_resolve_scale(asset_mpu: float, stage_mpu: float) -> float:
    """Ex 2: the uniform scale that turns numbers in asset units into numbers in stage units.

    Example: an asset in centimetres (0.01) in a stage in millimetres (0.001).
    """
    raise NotImplementedError("lesson 01, Ex 2: units_resolve_scale")


def up_axis_fix(asset_up: str, stage_up: str) -> float:
    """Ex 2: the rotation about X, in degrees, that turns the up axis of the asset into the up axis of the stage.

    0 when both are equal. Check the sign with the right-hand rule: which turn about X moves +Y onto +Z?
    """
    raise NotImplementedError("lesson 01, Ex 2: up_axis_fix")


def reference_asset(stage: Usd.Stage, path: str, asset_file: str | pathlib.Path,
                    translate: tuple[float, float, float] | None = None) -> Usd.Prim:
    """Ex 2: reference an asset file at `path` and resolve its units and up axis. Return the prim.

    1. Define an Xform prim at `path` and add a reference to the file (helpers.asset_path_for gives the path text).
    2. If `translate` is given, add a translate op with it (stage units).
    3. Read the metrics of the asset: open it with Usd.Stage.Open(str(asset_file), Usd.Stage.LoadNone).
    4. Add "xformOp:rotateX:unitsResolve" if the up axes differ, and "xformOp:scale:unitsResolve" if the units
       differ (AddRotateXOp(opSuffix="unitsResolve"), AddScaleOp(opSuffix="unitsResolve")).
    5. Keep both unitsResolve ops at the end of xformOpOrder (Xformable.SetXformOpOrder).
    Never change the asset file: the correction lives on the referencing prim.
    """
    raise NotImplementedError("lesson 01, Ex 2: reference_asset")


# ---------------------------------------------------------------- Ex 3: diagnose a wrong size
def diagnose(stage: Usd.Stage, path: str, expected_m) -> str:
    """Ex 3: why does the prim at `path` not measure `expected_m` (metres along stage X, Y, Z)? Return one of
    helpers.CAUSES, checked in this order:

    "ok"                      metric_size equals expected_m (np.allclose, rtol 1e-6)
    "stage_units_unauthored"  the stage writes no metersPerUnit, and the size would match if one unit were 1 m
    "units_not_resolved"      a referenced or payloaded asset (helpers.arc_layers) has other units, the prim has
                              no "xformOp:scale:unitsResolve" (helpers.xform_op_names), and that scale would fix it
    "up_axis_not_resolved"    the asset has another up axis, the prim has no "xformOp:rotateX:unitsResolve", and
                              the size turned by helpers.rot_x(up_axis_fix(...)) matches in absolute values
    "unknown"                 none of the above
    """
    raise NotImplementedError("lesson 01, Ex 3: diagnose")
