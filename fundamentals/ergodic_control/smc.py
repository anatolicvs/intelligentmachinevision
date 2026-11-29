"""Spectral multiscale coverage (SMC): the closed-form ergodic controller. Paper section 4.4.3, pages 67-70.

Plain words. At each moment the controller knows two lists of numbers: the coefficients c_k of the target and
the coefficients phi_k(t) of the path up to now. The difference says which shapes are under-visited.
The controller moves in the direction that reduces this difference fastest. It plans nothing ahead.

    B(t) = sum_k lam_k (phi_k(t) - c_k) grad f_k(s(t))            equation (4.74)
    single integrator   u = -u_max B / |B|                         equation (4.73)
    double integrator   u = -u_max (c v + B) / |c v + B|           equation (4.76)
    phi_k(t)            running time average                       equations (4.72) and (4.77)

Ours: the law for the differential-drive robot. The paper states that SMC needs "additional techniques" for
other dynamics (page 77). We steer the heading of the robot toward the direction -B (systems.LimeDiffDrive.steer).

Idea shown in: third_party/ergodic-control-sandbox/notebooks/smc_ergodic_control.ipynb, cells 3 and 6.
"""

from __future__ import annotations

import numpy as np

from fundamentals.ergodic_control.metric import CoverageStatistics, FourierBasis


class SmcController:
    """`control(k, x)` returns the SMC control for the state x. Call it once for each time step."""

    def __init__(self, basis: FourierBasis, target_coefficients, system, dt: float,
                 damping: float = 1.0, steer_gain: float = 3.0):
        self.basis, self.c, self.system, self.dt = basis, np.asarray(target_coefficients), system, dt
        self.damping = damping            # the weight c of equation (4.75), double integrator only
        self.steer_gain = steer_gain      # differential drive only
        self.stats = CoverageStatistics(basis)

    def descent_vector(self, position) -> np.ndarray:
        """B(t) of equation (4.74). It first adds the position to the time average, equation (4.77)."""
        phi = self.stats.add(position, self.dt)
        weights = self.basis.lam * (phi - self.c)
        return weights @ self.basis.grad(position)

    def control(self, k: int, x) -> np.ndarray:
        B = self.descent_vector(x[:2])
        name = self.system.name
        if name == "single_integrator":
            norm = np.linalg.norm(B)
            if norm < 1e-12:
                return np.zeros(2)
            return -self.system.v_max * B / norm                              # (4.73)
        if name == "double_integrator":
            # B is scaled by the area: the law then does not depend on the size of the room (ours).
            vector = self.damping * x[2:] + B * self.basis.area
            norm = np.linalg.norm(vector)
            if norm < 1e-12:
                return np.zeros(2)
            return -self.system.a_max * vector / norm                         # (4.76)
        if name == "lime_diff_drive":
            norm = np.linalg.norm(B)
            if norm < 1e-12:
                return np.zeros(2)
            return self.system.steer(x, -B / norm, gain=self.steer_gain)      # ours
        raise ValueError(f"no SMC law for {name}")
