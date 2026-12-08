"""Vehicle physics around the MuJoCo X2: frames, mixer, rate controller, motor lag, Dryden wind, rotor drag.

All code here is our own. Sources of the models:

* Frames: the X2 nose is body -x (see scene/course.py). The flight frame F is forward-left-up:
  x_F = -x_B, y_F = -y_B, z_F = z_B. Policy observations and actions live in F.
* Mixer: thrust T_i of rotor i acts along body z at the rotor site r_i; the drag torque of the rotor
  is c_i T_i about body z (Menagerie x2.xml:55-58, gear "0 0 1 0 0 -+0.0201"). Then
  [F, tau_x, tau_y, tau_z] = A T with rows 1, r_y, -r_x, c (r relative to the centre of mass).
* Rate controller: tau = J K (omega_des - omega) + omega x J omega (proportional rate loop with
  feed-forward of the gyroscopic term). Kaufmann et al. 2023 (Nature 620:982) command collective
  thrust and body rates and leave the rate loop to the flight controller; this is our version of it.
* Motor lag: first-order filter on each rotor thrust (MuJoCo actuator dyntype "filterexact").
  Molchanov et al. 2019 (arXiv:1903.04628) also model motor lag as a first-order low-pass filter.
  RotorS (ethz-asl/rotors_simulator cd813b7, firefly.xacro:37-38) uses 0.0125 s up and 0.025 s down
  for a 1.5 kg hexacopter: our nominal 0.02 s lies between them.
* Dryden turbulence: MIL-F-8785C forms as summarised by the MathWorks Aerospace Blockset page
  "Dryden Wind Turbulence Model (Continuous)": low-altitude scale lengths and intensities with h in
  feet; H_u first order, H_v and H_w second order with the zero sqrt(3) L / V.
* Rotor drag: linear in the air-relative velocity in the body frame, F = -m R D R^T v_rel, with the
  mass-normalised coefficients D = diag(d_x, d_y, d_z) of Faessler et al. 2018 (arXiv:1712.02402,
  measured d_x = 0.544, d_y = 0.386 1/s on a circle, d_z = 0). MuJoCo adds the drag of the body
  itself through opt.wind with the density and viscosity of x2.xml:4 (inertia-box fluid model).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco
import numpy as np

from integrations.drone_mujoco.scene import course as C

G = 9.81
FT = 0.3048  # m per foot
KNOT = 0.514444  # m/s per knot
R_BF = C.R_BODY_FROM_FLIGHT  # flight frame -> MuJoCo body frame (180 deg about z)
R_BF_DIAG = np.diag(R_BF).copy()  # R_BF is diagonal: v_B = R_BF_DIAG * v_F


def quat_to_mat_batch(q: np.ndarray) -> np.ndarray:
    """Rotation matrices (n, 3, 3) from unit quaternions (n, 4) in MuJoCo order (w, x, y, z)."""
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return np.stack(
        [
            np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
            np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
            np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
        ],
        -2,
    )


@dataclass(frozen=True)
class X2Geometry:
    """Nominal X2 numbers read from the compiled MuJoCo model (not typed in by hand)."""

    mass: float
    inertia: np.ndarray  # (3, 3) about the centre of mass, body frame
    rotor_xy: np.ndarray  # (4, 2) rotor positions relative to the centre of mass, body frame
    yaw_coeff: np.ndarray  # (4,) drag torque per thrust, from the actuator gear
    thrust_max: float
    alloc: np.ndarray  # (4, 4): [F, tau_x, tau_y, tau_z] = alloc @ T
    mixer: np.ndarray  # inverse of alloc

    @staticmethod
    def from_model(model: mujoco.MjModel) -> X2Geometry:
        bid = model.body("x2").id
        mass = float(model.body_subtreemass[bid])
        rot = np.zeros(9)
        mujoco.mju_quat2Mat(rot, model.body_iquat[bid])
        rot = rot.reshape(3, 3)
        inertia = rot @ np.diag(model.body_inertia[bid]) @ rot.T
        com = np.array(model.body_ipos[bid])
        rotor_xy, yaw = [], []
        for i in range(4):
            act = model.actuator(f"thrust{i + 1}")
            site = model.site(f"thrust{i + 1}")
            rotor_xy.append(np.array(model.site_pos[site.id][:2]) - com[:2])
            gear = np.array(model.actuator_gear[act.id])
            yaw.append(gear[5] / gear[2])
        rotor_xy, yaw = np.array(rotor_xy), np.array(yaw)
        alloc = np.vstack([np.ones(4), rotor_xy[:, 1], -rotor_xy[:, 0], yaw])
        thrust_max = float(model.actuator_ctrlrange[model.actuator("thrust1").id][1])
        return X2Geometry(mass, inertia, rotor_xy, yaw, thrust_max, alloc, np.linalg.inv(alloc))


@dataclass
class RateController:
    """Body-rate loop plus mixer: (collective thrust, desired body rates) -> four rotor thrusts.

    Works on a batch of n vehicles. Gains in 1/s. It knows only the nominal geometry, as a real
    flight controller would.
    """

    geom: X2Geometry
    kp: tuple = (20.0, 20.0, 8.0)

    def __call__(self, thrust_total: np.ndarray, omega_des_b: np.ndarray, omega_b: np.ndarray) -> np.ndarray:
        J = self.geom.inertia
        err = (omega_des_b - omega_b) * np.asarray(self.kp)
        h = omega_b @ J.T
        w = omega_b
        gyro = np.stack(
            [w[:, 1] * h[:, 2] - w[:, 2] * h[:, 1], w[:, 2] * h[:, 0] - w[:, 0] * h[:, 2], w[:, 0] * h[:, 1] - w[:, 1] * h[:, 0]],
            axis=1,
        )
        tau = err @ J.T + gyro
        return self.mix(thrust_total, tau)

    def mix(self, thrust_total: np.ndarray, tau: np.ndarray) -> np.ndarray:
        """Wrench -> rotor thrusts with saturation priorities: roll/pitch first, then collective, yaw last.

        Plain clipping of A^-1 [F, tau] changes the total thrust when one rotor hits 0 or T_max (a large
        yaw command then lifts the drone). Here the roll/pitch part shrinks only if its spread exceeds
        T_max, the collective moves to make room for it, and the yaw part gets the remaining margin.
        """
        M, t_max = self.geom.mixer, self.geom.thrust_max
        n = len(thrust_total)
        zeros = np.zeros(n)
        t_rp = np.stack([zeros, tau[:, 0], tau[:, 1], zeros], 1) @ M.T
        t_y = np.stack([zeros, zeros, zeros, tau[:, 2]], 1) @ M.T
        spread = t_rp.max(1) - t_rp.min(1)
        t_rp *= np.minimum(1.0, t_max / np.maximum(spread, 1e-9))[:, None]
        coll = np.clip(thrust_total / 4.0, -t_rp.min(1), t_max - t_rp.max(1))
        base = t_rp + coll[:, None]
        with np.errstate(divide="ignore", invalid="ignore"):
            room = np.where(t_y > 0, (t_max - base) / t_y, np.where(t_y < 0, -base / t_y, np.inf))
        k = np.clip(room.min(1), 0.0, 1.0)
        return np.clip(base + k[:, None] * t_y, 0.0, t_max)


def dryden_params(h_m: np.ndarray, w20_ms: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """MIL-F-8785C low-altitude scale lengths L (n, 3) in m and intensities sigma (n, 3) in m/s.

    h in feet inside the formulas: L_w = h, L_u = L_v = h / (0.177 + 0.000823 h)^1.2,
    sigma_w = 0.1 W20, sigma_u = sigma_v = sigma_w / (0.177 + 0.000823 h)^0.4.
    The spec is written for aircraft above 10 ft; we keep h >= 1 ft (own choice) for a drone near 1 m.
    """
    h_ft = np.maximum(np.asarray(h_m, dtype=float) / FT, 1.0)
    base = 0.177 + 0.000823 * h_ft
    l_uv = h_ft / base**1.2 * FT
    l_w = h_ft * FT
    sig_w = 0.1 * np.asarray(w20_ms, dtype=float)
    sig_uv = sig_w / base**0.4
    return np.stack([l_uv, l_uv, l_w], -1), np.stack([sig_uv, sig_uv, sig_w], -1)


class DrydenWind:
    """Dryden gusts (u, v, w) for a batch of n vehicles, updated once per control period dt.

    u: first-order Gauss-Markov, exact discretisation.
    v, w: H(s) = sigma sqrt(L / (pi V)) (1 + sqrt(3) T s) / (1 + T s)^2 with T = L / V, realised as a
    critically damped second-order state driven by white noise of intensity q = sigma^2 T
    (then the output variance is sigma^2). The transition matrix is exact; the noise enters by
    Euler-Maruyama, which is accurate for dt << T (dt = 0.02 s, T >= 0.17 s here).
    Frame: u along the mean wind direction, v horizontal and to its left, w up (MathWorks page).
    V is the air-relative speed of the vehicle, at least v_min (own choice; the model needs V > 0).
    """

    def __init__(self, n: int, dt: float, rng: np.random.Generator, v_min: float = 1.0):
        self.n, self.dt, self.rng, self.v_min = n, dt, rng, v_min
        self.u = np.zeros(n)
        self.xv = np.zeros((n, 2))
        self.xw = np.zeros((n, 2))
        self.w20 = np.zeros(n)
        self.mean = np.zeros((n, 3))
        self.axis_u = np.tile([1.0, 0.0, 0.0], (n, 1))

    def reset(self, idx: np.ndarray, mean_wind: np.ndarray, w20: np.ndarray, h_m: np.ndarray) -> None:
        """Start the filters of the vehicles idx in their stationary distribution."""
        self.mean[idx] = mean_wind
        self.w20[idx] = w20
        speed = np.linalg.norm(mean_wind[:, :2], axis=1)
        ang = np.where(speed > 1e-6, np.arctan2(mean_wind[:, 1], mean_wind[:, 0]), self.rng.uniform(-np.pi, np.pi, len(idx)))
        self.axis_u[idx] = np.stack([np.cos(ang), np.sin(ang), np.zeros_like(ang)], -1)
        L, sig = dryden_params(h_m, w20)
        T = L / np.maximum(speed, self.v_min)[:, None]
        k = len(idx)
        self.u[idx] = sig[:, 0] * self.rng.standard_normal(k)
        # Stationary start of the second-order states: Var(z) = sigma^2 / 4, Var(dz/dt) = sigma^2 / (4 T^2),
        # Cov = 0; then Var(z + sqrt(3) T dz/dt) = sigma^2.
        for j, x in ((1, self.xv), (2, self.xw)):
            x[idx, 0] = 0.5 * sig[:, j] * self.rng.standard_normal(k)
            x[idx, 1] = 0.5 * sig[:, j] / T[:, j] * self.rng.standard_normal(k)

    def _advance(self, idx, v_rel, h_m):
        L, sig = dryden_params(h_m, self.w20[idx])
        V = np.maximum(v_rel, self.v_min)
        T = L / V[:, None]
        dt = self.dt
        # u: exact Gauss-Markov step
        a = np.exp(-dt / T[:, 0])
        self.u[idx] = a * self.u[idx] + sig[:, 0] * np.sqrt(1 - a * a) * self.rng.standard_normal(len(idx))
        out = []
        for k, x in ((1, self.xv), (2, self.xw)):
            Tk = T[:, k]
            e = np.exp(-dt / Tk)
            r = dt / Tk
            p11, p12, p21, p22 = e * (1 + r), e * dt, -e * r / Tk, e * (1 - r)
            z, zd = x[idx, 0], x[idx, 1]
            q = sig[:, k] ** 2 * Tk
            noise = np.sqrt(q * dt) / Tk**2 * self.rng.standard_normal(len(idx))
            x[idx, 0] = p11 * z + p12 * zd
            x[idx, 1] = p21 * z + p22 * zd + noise
            out.append(x[idx, 0] + math.sqrt(3.0) * Tk * x[idx, 1])
        return self.u[idx], out[0], out[1]

    def step(self, v_body_w: np.ndarray, h_m: np.ndarray) -> np.ndarray:
        """Advance all n filters by dt; return the wind velocity (n, 3) in the world frame."""
        idx = np.arange(self.n)
        v_rel = np.linalg.norm(v_body_w - self.mean, axis=1)
        u, v, w = self._advance(idx, v_rel, h_m)
        axis_v = np.stack([-self.axis_u[:, 1], self.axis_u[:, 0], np.zeros(self.n)], -1)
        gust = u[:, None] * self.axis_u + v[:, None] * axis_v
        gust[:, 2] += w
        return self.mean + gust


def rotor_drag_force(mass: np.ndarray, R_wb: np.ndarray, v_rel_w: np.ndarray, d: np.ndarray) -> np.ndarray:
    """Linear rotor drag F_w = -m R D R^T v_rel (Faessler et al. 2018), batch (n, 3)."""
    v_b = np.einsum("nji,nj->ni", R_wb, v_rel_w)
    f_b = -mass[:, None] * d * v_b
    return np.einsum("nij,nj->ni", R_wb, f_b)
