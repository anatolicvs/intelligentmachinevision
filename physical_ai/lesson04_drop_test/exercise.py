"""Lesson 04, drop test: your scaffold.

Fill in each function. Each one raises NotImplementedError until you do.
Check your work (from the repository root):
  pixi run --frozen -e pora python physical_ai/check.py run --lesson 04
Read README.md of this folder first. The functions match solution.py one to one.
Use pxr and NumPy only. Do not call Newton or pxr's physics parser (UsdPhysics.LoadUsdPhysicsFromRange):
the tests use them as the independent oracles (lesson.toml, [forbid]).
"""

from __future__ import annotations

import math  # noqa: F401

import numpy as np  # noqa: F401
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics  # noqa: F401

EARTH_G = 9.81           # m/s^2, the value that a PhysicsScene with an unauthored magnitude stands for
CAUSES = ("no_rigid_body", "kinematic", "no_mass", "no_collider", "no_ground", "no_scene", "units", "ok")


# ---------------------------------------------------------------- Ex 1: what the solver sees
def stage_report(stage: Usd.Stage) -> dict:
    """Ex 1: the facts of a stage that decide whether a cube falls. Return a dict with these keys:

    "meters_per_unit"           UsdGeom.GetStageMetersPerUnit(stage) as a float (the fallback is 0.01)
    "meters_per_unit_authored"  UsdGeom.StageHasAuthoredMetersPerUnit(stage)
    "up_axis"                   "Y" or "Z"
    "scenes"                    the number of prims that are a UsdPhysics.Scene
    "bodies"                    one dict for each prim with UsdPhysics.RigidBodyAPI whose physics:rigidBodyEnabled
                                is not False: {"path", "enabled": True, "kinematic": physics:kinematicEnabled,
                                "colliders": the number of prims with UsdPhysics.CollisionAPI whose nearest
                                rigid-body prim (itself or an ancestor) is this body,
                                "mass_authored": True if UsdPhysics.MassAPI authors a mass > 0 or a density > 0}
    "static_colliders"          the number of colliders without a rigid-body prim above them (the ground)
    """
    raise NotImplementedError("lesson 04, Ex 1: stage_report")


def diagnose(report: dict) -> str:
    """Ex 1: the first cause of CAUSES that a report of stage_report() shows.

    "no_rigid_body"  no body                        "kinematic"  a body has physics:kinematicEnabled
    "no_mass"        a body has no collider and no authored mass (Newton gives it mass 0)
    "no_collider"    a body has no collider, but a mass
    "no_ground"      no static collider             "no_scene"   no PhysicsScene
    "units"          metersPerUnit is not authored, or not 1
    "ok"             none of these
    """
    raise NotImplementedError("lesson 04, Ex 1: diagnose")


# ---------------------------------------------------------------- Ex 2: how far one step falls
def euler_heights(z0: float, g: float, dt: float, n: int) -> np.ndarray:
    """Ex 2: the heights after steps 1, 2, ..., n of a body that falls from rest at height z0.

    The step is semi-implicit Euler, as in Newton's solvers: first v += -g dt, then z += v dt.
    Return a NumPy array of shape (n,). Use the closed form, not a loop.
    """
    raise NotImplementedError("lesson 04, Ex 2: euler_heights")


def free_fall_bias(g: float, dt: float, t: float) -> float:
    """Ex 2: the exact parabola z0 - g t^2 / 2 minus the Euler height at time t = n dt (a positive number)."""
    raise NotImplementedError("lesson 04, Ex 2: free_fall_bias")


def impact_step(z0: float, half: float, g: float, dt: float) -> int:
    """Ex 2: the first step k (k >= 1) at which the Euler height of the center is at or below `half`.

    `half` is the rest height of the center: half the edge of the cube on a ground at height 0.
    """
    raise NotImplementedError("lesson 04, Ex 2: impact_step")


# ---------------------------------------------------------------- Ex 3: gravity in stage units
def resolved_gravity(stage: Usd.Stage) -> dict:
    """Ex 3: the gravity that the first PhysicsScene of a stage states. Return a dict with these keys:

    "source"          "authored" (physics:gravityMagnitude has a finite value >= 0), "earth" (no such value: the
                      scene stands for EARTH_G in metres, so EARTH_G / metersPerUnit in stage units), or "none"
                      (the stage has no PhysicsScene)
    "stage_units"     the gravity vector [x, y, z] in stage units per s^2; None for "none"
                      Direction: physics:gravityDirection normalized; an unauthored or zero direction means minus
                      the up axis of the stage
    "si"              the same vector in m/s^2 (times metersPerUnit); None for "none"
    "meters_per_unit" UsdGeom.GetStageMetersPerUnit(stage)
    """
    raise NotImplementedError("lesson 04, Ex 3: resolved_gravity")


def to_si(stage: Usd.Stage) -> Usd.Stage:
    """Ex 3: a new in-memory stage with metersPerUnit 1 and the up axis of `stage`, at the same physical size.

    For each root prim of `stage`: define a prim at the same path that references it, and add the scale op
    "xformOp:scale:unitsResolve" = metersPerUnit as the FIRST op of its xformOpOrder (keep the referenced ops
    after it). Keep the default prim. For each PhysicsScene with an authored magnitude (finite, >= 0), author the
    magnitude times metersPerUnit on the same path in the new stage.
    """
    raise NotImplementedError("lesson 04, Ex 3: to_si")


# ---------------------------------------------------------------- Extension: what an accelerometer reads
def central_accel(z: np.ndarray, dt: float) -> np.ndarray:
    """Extension: the acceleration at samples 1..n-2 of a height trace z (n samples, step dt).

    Second central difference: (z[k+1] - 2 z[k] + z[k-1]) / dt^2. Return shape (n - 2,).
    """
    raise NotImplementedError("lesson 04, extension: central_accel")


def specific_force(acc: np.ndarray, gravity: np.ndarray) -> np.ndarray:
    """Extension: the reading of an accelerometer that does not rotate: acceleration minus gravity.

    acc and gravity broadcast: a z trace with g = -9.81, or (n, 3) vectors with g = (0, 0, -9.81).
    """
    raise NotImplementedError("lesson 04, extension: specific_force")
