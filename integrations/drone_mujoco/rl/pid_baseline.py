"""Cascade PID baseline for the gate course (our own design; no upstream code).

It sees only what the policy sees: the 46-value observation (noisy when sensor noise is on), and it
commands the same CTBR action through the same latency, rate loop and mixer. Three loops:

1. Guidance (50 Hz): a velocity field around the axis of the next gate. Across the axis it pulls the
   drone back with k_lat. Inside an approach cone (half angle cone_deg, radius 0.1 m at the gate
   plane) it flies along the axis at up to v_cruise, slower near the cone edge; outside the cone it
   backs away from the gate plane at back_speed until it is inside again. Thus a side approach to a
   rotated gate turns into a straight pass along its normal.
2. Velocity loop (50 Hz): PI on the velocity error with a clamp on the integral (anti-windup), plus
   gravity: a_des = k_v (v_des - v) + k_i int(v_des - v) + g z.
3. Attitude loop (50 Hz): desired z axis = a_des / |a_des|, nose towards the gate axis direction,
   rate command omega = -k_att e_R with the attitude error e_R = vee(R_des^T R - R^T R_des) / 2 of
   Lee, Leok and McClamroch (arXiv:1003.2005, eq. 8; geometric control on SE(3)).
   The rate loop itself runs inside the environment (physics.RateController, 250 Hz).

AutonomousDroneMujoco (dg7s, no license) uses Euler-angle PID loops on thrust differences; we read it
for the comparison in the digest, but this file follows the geometric design above.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from integrations.drone_mujoco.rl.x2_gate_env import ACT_DIM, C_MAX_G, OMEGA_MAX

G = 9.81


@dataclass
class PIDGains:
    # Tuned on 128 development episodes of the randomized condition (seed 123, not the test seeds):
    # 11 settings tried, this one had the highest full-course rate (66 of 128).
    v_cruise: float = 3.0
    k_lat: float = 2.0
    k_v: float = 3.0
    k_i: float = 0.4
    i_max: float = 2.0  # m/s^2, clamp of the integral term
    k_att: float = 12.0
    k_yaw: float = 2.0
    tilt_max_deg: float = 35.0
    cone_deg: float = 35.0  # approach cone around the gate axis
    back_speed: float = 0.6  # m/s away from the gate plane when outside the cone


def split_obs(obs: np.ndarray) -> dict:
    """Named views of the 46-value observation (see x2_gate_env)."""
    o = np.asarray(obs)
    return {
        "pos": o[..., 0:3],
        "vel_f": o[..., 3:6],
        "R_wf": o[..., 6:15].reshape(*o.shape[:-1], 3, 3),
        "omega_f": o[..., 15:18],
        "gate1_f": o[..., 18:30].reshape(*o.shape[:-1], 4, 3),
        "gate2_f": o[..., 30:42].reshape(*o.shape[:-1], 4, 3),
        "last_action": o[..., 42:46],
    }


def gate_frame_from_corners(corners_w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Centre and unit normal (gate +x) of an opening from its 4 corners (world)."""
    centre = corners_w.mean(axis=-2)
    e_y = corners_w[..., 0, :] - corners_w[..., 1, :]
    e_z = corners_w[..., 0, :] - corners_w[..., 3, :]
    n = np.cross(e_y, e_z)
    return centre, n / np.linalg.norm(n, axis=-1, keepdims=True)


class CascadePID:
    """Batch controller: act(obs (n, 46)) -> action (n, 4)."""

    def __init__(self, n: int, dt: float = 0.02, gains: PIDGains | None = None):
        self.n, self.dt, self.g = n, dt, gains or PIDGains()
        self.integral = np.zeros((n, 3))

    def reset(self, idx=None) -> None:
        if idx is None:
            self.integral[:] = 0.0
        else:
            self.integral[idx] = 0.0

    def act(self, obs: np.ndarray) -> np.ndarray:
        g = self.g
        o = split_obs(np.atleast_2d(obs))
        pos, R_wf = o["pos"], o["R_wf"]
        vel = np.einsum("nij,nj->ni", R_wf, o["vel_f"])
        corners_w = np.einsum("nij,ncj->nci", R_wf, o["gate1_f"]) + pos[:, None, :]
        centre, normal = gate_frame_from_corners(corners_w)
        travel = -normal  # the course goes through a gate against its +x axis
        rel = pos - centre
        s = np.einsum("ni,ni->n", rel, normal)  # distance in front of the gate plane
        lateral = rel - s[:, None] * normal
        lat_err = np.linalg.norm(lateral, axis=1)
        # Inside the approach cone (lateral error < s tan(cone)) fly along the axis; outside it, back off
        # from the plane while the lateral term pulls the drone onto the axis.
        margin = s * np.tan(np.radians(g.cone_deg)) + 0.1 - lat_err
        v_axis = np.where(margin > 0, g.v_cruise * np.clip(margin / 0.3, 0.3, 1.0), -g.back_speed)
        v_des = v_axis[:, None] * travel - g.k_lat * lateral
        err = v_des - vel
        self.integral = np.clip(self.integral + g.k_i * err * self.dt, -g.i_max, g.i_max)
        a_des = g.k_v * err + self.integral + np.array([0.0, 0.0, G])
        # limit the tilt: keep the vertical part, shrink the horizontal part
        horiz = np.linalg.norm(a_des[:, :2], axis=1)
        max_h = np.maximum(a_des[:, 2], 0.1) * np.tan(np.radians(g.tilt_max_deg))
        scale = np.minimum(1.0, max_h / np.maximum(horiz, 1e-9))
        a_des[:, :2] *= scale[:, None]
        z_des = a_des / np.linalg.norm(a_des, axis=1, keepdims=True)
        # nose along the travel direction, projected onto the plane normal to z_des
        x_c = travel - np.einsum("ni,ni->n", travel, z_des)[:, None] * z_des
        x_c /= np.maximum(np.linalg.norm(x_c, axis=1, keepdims=True), 1e-9)
        y_c = np.cross(z_des, x_c)
        R_des = np.stack([x_c, y_c, z_des], axis=2)  # columns: desired F axes in the world
        # collective: project the desired acceleration on the current thrust axis
        c = np.einsum("ni,ni->n", a_des, R_wf[:, :, 2])
        E = np.einsum("nji,njk->nik", R_wf, R_des) - np.einsum("nji,njk->nik", R_des, R_wf)
        e_r = 0.5 * np.stack([E[:, 2, 1], E[:, 0, 2], E[:, 1, 0]], axis=1)
        omega_cmd = e_r * np.array([g.k_att, g.k_att, g.k_yaw])
        action = np.zeros((len(pos), ACT_DIM))
        action[:, 0] = (np.clip(c, 0.0, C_MAX_G * G) / G - 1.0) / 2.0
        action[:, 1:] = omega_cmd / OMEGA_MAX
        return np.clip(action, -1.0, 1.0)
