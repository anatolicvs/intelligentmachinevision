"""Lesson 06, joint drives: our solution (ours). The functions match exercise.py one to one.

Ex 1  drive_si, usd_gains           the unit of a gain: per degree in USD, per radian in Newton
Ex 2  pd_gains, step_metrics        a position drive is a spring: natural frequency and damping ratio
Ex 3  velocity_step, explicit_damper_factor
                                    a velocity drive is a damper: time constant, torque limit, explicit steps
Ext.  explicit_pd_radius            a stiff drive at a coarse step

pxr, NumPy and math only. The tests use Newton's USD importer, Newton runs (Featherstone, XPBD) and MuJoCo C as
the oracles.
"""

from __future__ import annotations

import math

import numpy as np
from pxr import UsdPhysics

RAD_PER_DEG = math.pi / 180.0


# ---------------------------------------------------------------- Ex 1: the unit of a gain
def drive_si(prim) -> dict:
    """Ex 1: the drive of a USD joint prim in SI units (per radian for an angular drive)."""
    kind = "angular" if prim.HasAPI(UsdPhysics.DriveAPI, "angular") else "linear"
    drive = UsdPhysics.DriveAPI(prim, kind)

    def value(attr, default=0.0):
        v = attr.Get()
        return default if v is None else float(v)

    k, c = value(drive.GetStiffnessAttr()), value(drive.GetDampingAttr())
    x, v = value(drive.GetTargetPositionAttr()), value(drive.GetTargetVelocityAttr())
    f = value(drive.GetMaxForceAttr(), math.inf)
    if kind == "angular":                      # a torque per degree is 180/pi times a torque per radian
        k, c, x, v = k / RAD_PER_DEG, c / RAD_PER_DEG, x * RAD_PER_DEG, v * RAD_PER_DEG
    return {"kind": kind, "stiffness": k, "damping": c, "target_pos": x, "target_vel": v,
            "max_force": f if math.isfinite(f) else math.inf}


def usd_gains(stiffness: float, damping: float, target_pos: float, target_vel: float) -> dict:
    """Ex 1: SI values of a revolute drive (per radian, radians) as USD values (per degree, degrees)."""
    return {"stiffness": stiffness * RAD_PER_DEG, "damping": damping * RAD_PER_DEG,
            "target_pos": target_pos / RAD_PER_DEG, "target_vel": target_vel / RAD_PER_DEG}


# ---------------------------------------------------------------- Ex 2: a position drive is a spring
def pd_gains(inertia: float, wn: float, zeta: float) -> tuple[float, float]:
    """Ex 2: stiffness and damping that give natural frequency wn (rad/s) and damping ratio zeta."""
    return inertia * wn * wn, 2.0 * zeta * wn * inertia


def step_metrics(t: np.ndarray, q: np.ndarray, target: float) -> dict:
    """Ex 2: overshoot, damped period and the wn and zeta that they imply, for a step from 0 to target."""
    t, q = np.asarray(t, float), np.asarray(q, float)
    overshoot = (float(np.max(q)) - target) / target
    e = q - target
    down = np.where((e[:-1] > 0.0) & (e[1:] <= 0.0))[0]
    # crossing times by linear interpolation between the two samples around each down-crossing
    times = [t[i] + (t[i + 1] - t[i]) * e[i] / (e[i] - e[i + 1]) for i in down]
    period = float(times[1] - times[0]) if len(times) >= 2 else math.nan
    log = math.log(overshoot) if overshoot > 0.0 else -math.inf
    zeta = -log / math.sqrt(math.pi ** 2 + log * log) if overshoot > 0.0 else 1.0
    wn = 2.0 * math.pi / period / math.sqrt(1.0 - zeta * zeta) if math.isfinite(period) and zeta < 1.0 else math.nan
    return {"overshoot": overshoot, "period": period, "zeta": zeta, "wn": wn}


# ---------------------------------------------------------------- Ex 3: a velocity drive is a damper
def velocity_step(t: np.ndarray, inertia: float, damping: float, w_target: float,
                  max_force: float = math.inf) -> np.ndarray:
    """Ex 3: the rate of a wheel at rest that gets a velocity target at t = 0: a ramp at the torque limit, then an
    exponential approach with time constant inertia / damping."""
    t = np.asarray(t, float)
    tau = inertia / damping
    if damping * w_target <= max_force:
        return w_target * (1.0 - np.exp(-t / tau))
    w_knee = w_target - max_force / damping           # the rate where the drive leaves the torque limit
    t_knee = w_knee * inertia / max_force
    ramp = max_force / inertia * t
    tail = w_target - (w_target - w_knee) * np.exp(-(t - t_knee) / tau)
    return np.where(t < t_knee, ramp, tail)


def explicit_damper_factor(inertia: float, damping: float, h: float) -> float:
    """Ex 3: the factor by which one explicit Euler step multiplies the rate error of a damper drive."""
    return 1.0 - h * damping / inertia


# ---------------------------------------------------------------- Extension: a stiff drive at a coarse step
def explicit_pd_radius(wn: float, zeta: float, h: float) -> float:
    """Extension: the spectral radius of one semi-implicit Euler step of a PD drive (v first, then q)."""
    x = wn * h
    step = np.array([[1.0 - x * x, h * (1.0 - 2.0 * zeta * x)], [-wn * x, 1.0 - 2.0 * zeta * x]])
    return float(np.max(np.abs(np.linalg.eigvals(step))))
