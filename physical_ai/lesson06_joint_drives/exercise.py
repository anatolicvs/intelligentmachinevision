"""Lesson 06, joint drives: your scaffold.

Fill in each function. Each one raises NotImplementedError until you do.
Check your work (from the repository root):
  pixi run --frozen -e pora python physical_ai/check.py run --lesson 06
Read README.md of this folder first. The functions match solution.py one to one.
Use pxr, NumPy and math. Do not call Newton in drive_si: the tests use Newton's USD importer as the oracle.
"""

from __future__ import annotations

import math  # noqa: F401

import numpy as np  # noqa: F401
from pxr import UsdPhysics  # noqa: F401

RAD_PER_DEG = math.pi / 180.0


# ---------------------------------------------------------------- Ex 1: the unit of a gain
def drive_si(prim) -> dict:
    """Ex 1: the drive of a USD joint prim in SI units. Return a dict with these keys:

    "kind"        "angular" if the prim has UsdPhysics.DriveAPI with the instance name "angular", else "linear"
    "stiffness"   torque per radian (angular) or force per metre (linear)
    "damping"     torque per radian per second, or force per metre per second
    "target_pos"  radians or metres;  "target_vel": radians or metres per second
    "max_force"   physics:maxForce as authored (N m or N); math.inf if it is not authored
    USD writes an angular drive per degree: stiffness in N m per degree, targets in degrees. Unauthored values are 0.
    """
    raise NotImplementedError("lesson 06, Ex 1: drive_si")


def usd_gains(stiffness: float, damping: float, target_pos: float, target_vel: float) -> dict:
    """Ex 1: the SI values of a revolute drive (per radian, radians, radians per second) as USD values.

    Return {"stiffness", "damping", "target_pos", "target_vel"}: per degree, degrees and degrees per second.
    """
    raise NotImplementedError("lesson 06, Ex 1: usd_gains")


# ---------------------------------------------------------------- Ex 2: a position drive is a spring
def pd_gains(inertia: float, wn: float, zeta: float) -> tuple[float, float]:
    """Ex 2: (stiffness, damping) of a drive on a joint with this inertia, so that the joint moves like a
    spring-damper with natural frequency wn (rad/s) and damping ratio zeta."""
    raise NotImplementedError("lesson 06, Ex 2: pd_gains")


def step_metrics(t: np.ndarray, q: np.ndarray, target: float) -> dict:
    """Ex 2: measure a step response from 0 to `target` (the angle q at the times t).

    "overshoot"  (largest q - target) / target
    "period"     the time between the first two down-crossings of the target (q goes from above to below it);
                 find each crossing time by linear interpolation between the two samples around it
    "zeta"       from the overshoot: -ln(os) / sqrt(pi^2 + ln(os)^2); 1.0 if there is no overshoot
    "wn"         from the damped period: 2 pi / period / sqrt(1 - zeta^2); nan without a period
    """
    raise NotImplementedError("lesson 06, Ex 2: step_metrics")


# ---------------------------------------------------------------- Ex 3: a velocity drive is a damper
def velocity_step(t: np.ndarray, inertia: float, damping: float, w_target: float,
                  max_force: float = math.inf) -> np.ndarray:
    """Ex 3: the rate of a wheel at rest that gets the velocity target w_target at time 0, at the times t.

    The drive torque is damping * (w_target - w), clipped to max_force. While the clip is active the rate grows
    linearly; after that it approaches w_target exponentially with the time constant inertia / damping.
    """
    raise NotImplementedError("lesson 06, Ex 3: velocity_step")


def explicit_damper_factor(inertia: float, damping: float, h: float) -> float:
    """Ex 3: one explicit Euler step of the damper drive multiplies the rate error w - w_target by a factor.
    Return that factor. The step is stable when its absolute value is below 1."""
    raise NotImplementedError("lesson 06, Ex 3: explicit_damper_factor")


# ---------------------------------------------------------------- Extension: a stiff drive at a coarse step
def explicit_pd_radius(wn: float, zeta: float, h: float) -> float:
    """Extension: the spectral radius of one semi-implicit Euler step of a PD drive (Newton's Featherstone).

    The state is (q - target, v). One step: v += h (-wn^2 (q - target) - 2 zeta wn v), then q += h v (the new v).
    Write the step as a 2 x 2 matrix and return the largest absolute value of its eigenvalues.
    """
    raise NotImplementedError("lesson 06, extension: explicit_pd_radius")
