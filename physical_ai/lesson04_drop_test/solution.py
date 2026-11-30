"""Lesson 04, drop test: our solution (ours). The functions match exercise.py one to one.

Ex 1  stage_report, diagnose       what the solver sees in a stage, and the first missing part
Ex 2  euler_heights, free_fall_bias, impact_step
                                   how far one step falls, and when the cube touches the ground
Ex 3  resolved_gravity, to_si      gravity in stage units, and a stage in metres
Ext.  central_accel, specific_force
                                   what an accelerometer on the cube reads

pxr and NumPy only: the tests use Newton, MuJoCo and pxr's own physics parser as oracles.
"""

from __future__ import annotations

import math

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

EARTH_G = 9.81           # m/s^2, the value that a PhysicsScene with an unauthored magnitude stands for
CAUSES = ("no_rigid_body", "kinematic", "no_mass", "no_collider", "no_ground", "no_scene", "units", "ok")


# ---------------------------------------------------------------- Ex 1: what the solver sees
def _rigid_owner(prim: Usd.Prim) -> Usd.Prim | None:
    """The prim itself or its nearest ancestor with RigidBodyAPI, else None."""
    while prim and prim.GetPath() != Sdf.Path.absoluteRootPath:
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            return prim
        prim = prim.GetParent()
    return None


def stage_report(stage: Usd.Stage) -> dict:
    """Ex 1: the facts of a stage that decide whether a cube falls."""
    report = {
        "meters_per_unit": float(UsdGeom.GetStageMetersPerUnit(stage)),
        "meters_per_unit_authored": bool(UsdGeom.StageHasAuthoredMetersPerUnit(stage)),
        "up_axis": str(UsdGeom.GetStageUpAxis(stage)),
        "scenes": 0,
        "bodies": [],
        "static_colliders": 0,
    }
    bodies: dict[str, dict] = {}
    for prim in stage.Traverse():
        if prim.IsA(UsdPhysics.Scene):
            report["scenes"] += 1
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            api = UsdPhysics.RigidBodyAPI(prim)
            enabled = api.GetRigidBodyEnabledAttr().Get()
            mass_api = UsdPhysics.MassAPI(prim) if prim.HasAPI(UsdPhysics.MassAPI) else None
            mass = mass_api.GetMassAttr().Get() if mass_api else None
            density = mass_api.GetDensityAttr().Get() if mass_api else None
            bodies[str(prim.GetPath())] = {
                "path": str(prim.GetPath()),
                "enabled": enabled is not False,
                "kinematic": bool(api.GetKinematicEnabledAttr().Get()),
                "colliders": 0,
                "mass_authored": bool((mass or 0.0) > 0.0 or (density or 0.0) > 0.0),
            }
    for prim in stage.Traverse():
        if not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        owner = _rigid_owner(prim)
        if owner is None:
            report["static_colliders"] += 1
        else:
            bodies[str(owner.GetPath())]["colliders"] += 1
    report["bodies"] = [b for b in bodies.values() if b["enabled"]]
    return report


def diagnose(report: dict) -> str:
    """Ex 1: the first cause of CAUSES that the report shows, or "ok"."""
    bodies = report["bodies"]
    if not bodies:
        return "no_rigid_body"
    if any(b["kinematic"] for b in bodies):
        return "kinematic"
    if any(b["colliders"] == 0 and not b["mass_authored"] for b in bodies):
        return "no_mass"
    if any(b["colliders"] == 0 for b in bodies):
        return "no_collider"
    if report["static_colliders"] == 0:
        return "no_ground"
    if report["scenes"] == 0:
        return "no_scene"
    if not report["meters_per_unit_authored"] or not math.isclose(report["meters_per_unit"], 1.0):
        return "units"
    return "ok"


# ---------------------------------------------------------------- Ex 2: how far one step falls
def euler_heights(z0: float, g: float, dt: float, n: int) -> np.ndarray:
    """Ex 2: heights after steps 1..n of a drop from rest with semi-implicit Euler (v += g dt, then z += v dt)."""
    k = np.arange(1, n + 1, dtype=float)
    return z0 - g * dt * dt * k * (k + 1.0) / 2.0


def free_fall_bias(g: float, dt: float, t: float) -> float:
    """Ex 2: the exact parabola minus the Euler height at time t = n dt. It grows linearly in dt and in t."""
    return g * dt * t / 2.0


def impact_step(z0: float, half: float, g: float, dt: float) -> int:
    """Ex 2: the first step k at which the Euler height of the center reaches the rest height `half`."""
    need = 2.0 * (z0 - half) / (g * dt * dt)          # k (k + 1) >= need
    k = max(1, math.ceil((-1.0 + math.sqrt(1.0 + 4.0 * need)) / 2.0))
    while k * (k + 1) < need:                          # guard against round-off in the square root
        k += 1
    while k > 1 and (k - 1) * k >= need:
        k -= 1
    return k


# ---------------------------------------------------------------- Ex 3: gravity in stage units
def _axis_vector(token: str) -> np.ndarray:
    return np.array([0.0, 0.0, 1.0]) if token == UsdGeom.Tokens.z else np.array([0.0, 1.0, 0.0])


def resolved_gravity(stage: Usd.Stage) -> dict:
    """Ex 3: the gravity that the first PhysicsScene of a stage states, in stage units and in m/s^2."""
    mpu = float(UsdGeom.GetStageMetersPerUnit(stage))
    scenes = [p for p in stage.Traverse() if p.IsA(UsdPhysics.Scene)]
    if not scenes:
        return {"source": "none", "stage_units": None, "si": None, "meters_per_unit": mpu}
    scene = UsdPhysics.Scene(scenes[0])
    magnitude = scene.GetGravityMagnitudeAttr().Get()
    if magnitude is None or not math.isfinite(magnitude) or magnitude < 0.0:
        magnitude, source = EARTH_G / mpu, "earth"
    else:
        source = "authored"
    direction = scene.GetGravityDirectionAttr().Get()
    d = np.zeros(3) if direction is None else np.array(direction, dtype=float)
    if np.linalg.norm(d) == 0.0:
        d = -_axis_vector(UsdGeom.GetStageUpAxis(stage))
    d = d / np.linalg.norm(d)
    vec = d * float(magnitude)
    return {"source": source, "stage_units": [float(v) for v in vec], "si": [float(v) for v in vec * mpu],
            "meters_per_unit": mpu}


def to_si(stage: Usd.Stage) -> Usd.Stage:
    """Ex 3: a new stage in metres (metersPerUnit 1) that shows the same scene at the same physical size."""
    mpu = float(UsdGeom.GetStageMetersPerUnit(stage))
    out = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(out, UsdGeom.GetStageUpAxis(stage))
    UsdGeom.SetStageMetersPerUnit(out, 1.0)
    layer = stage.GetRootLayer().identifier
    for root in stage.GetPseudoRoot().GetChildren():
        prim = out.DefinePrim(root.GetPath(), root.GetTypeName())
        prim.GetReferences().AddReference(Sdf.Reference(layer, root.GetPath()))
        xformable = UsdGeom.Xformable(prim)
        order = list(UsdGeom.Xformable(root).GetXformOpOrderAttr().Get() or [])
        scale = xformable.AddScaleOp(opSuffix="unitsResolve")
        scale.Set(Gf.Vec3f(mpu, mpu, mpu))
        xformable.GetXformOpOrderAttr().Set(["xformOp:scale:unitsResolve"] + [str(o) for o in order])
    if stage.HasDefaultPrim():
        out.SetDefaultPrim(out.GetPrimAtPath(stage.GetDefaultPrim().GetPath()))
    for prim in stage.Traverse():
        if prim.IsA(UsdPhysics.Scene):
            magnitude = UsdPhysics.Scene(prim).GetGravityMagnitudeAttr().Get()
            if magnitude is not None and math.isfinite(magnitude) and magnitude >= 0.0:
                over = UsdPhysics.Scene(out.OverridePrim(prim.GetPath()))
                over.CreateGravityMagnitudeAttr(float(magnitude) * mpu)
    return out


# ---------------------------------------------------------------- Extension: what an accelerometer reads
def central_accel(z: np.ndarray, dt: float) -> np.ndarray:
    """Extension: the acceleration at the inner samples of a height trace, by second central differences."""
    z = np.asarray(z, dtype=float)
    return (z[2:] - 2.0 * z[1:-1] + z[:-2]) / (dt * dt)


def specific_force(acc: np.ndarray, gravity: np.ndarray) -> np.ndarray:
    """Extension: what an accelerometer that does not rotate reads: acceleration minus gravity, per sample."""
    return np.asarray(acc, dtype=float) - np.asarray(gravity, dtype=float)
