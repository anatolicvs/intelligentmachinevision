"""Sensor fusion & SLAM transferred from PoRA Ch. 12, 14, 15 onto TurtleBot3 Lime.

Implements:
  - ``sanitize_lidar_scan``: Isaac Sim RTX LiDAR ``-1.0 -> +inf`` REP-117 fix
    (Lime Tutorial 14 ``scan_fix.py``).
  - ``BiasAwareLimeEKF``: 7-state Extended Kalman Filter
        x = [px, py, theta, v, omega, b_gyro, b_odom_v]^T
    fusing wheel odometry, biased IMU gyroscope, and 2D LiDAR landmark
    range-bearing measurements with:
      * Joseph-stabilized covariance update (PoRA Ch. 12 & 15.3.7)
      * Normalized Innovation Squared (NIS) chi-square outlier gating (PoRA 15.2.1)
      * Toggleable bias augmentation (PoRA Ch. 15 Block 4 vs Block 5)
  - ``LimeEKFSLAM``: Joint robot pose + 2D landmark EKF-SLAM (PoRA Ch. 14).
  - ``compute_nees``: Normalized Estimation Error Squared consistency check.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

from . import constants as C
from .kinematics import wrap_angle


def sanitize_lidar_scan(
    ranges: np.ndarray,
    range_min: float = C.LIDAR_MIN_RANGE,
    range_max: float = C.LIDAR_MAX_RANGE,
) -> np.ndarray:
    """Replace Isaac Sim's ``-1.0`` no-return beams with ``+inf`` (ROS REP-117).

    Directly transfers ``ros2_ws/src/lime_isaac_bringup/scripts/scan_fix.py``.
    Without this fix, scan matchers interpret ``-1.0`` as a phantom obstacle
    1 m behind the beam, causing >1 m SLAM map drift in Tutorial 14.
    """
    r = np.asarray(ranges, dtype=np.float64)
    return np.where((r >= range_min) & (r <= range_max), r, np.inf)


@dataclass
class FusionSnapshot:
    mean: np.ndarray
    cov: np.ndarray
    last_nis: float
    gated_outliers: int


class BiasAwareLimeEKF:
    """Multi-sensor bias-aware EKF for the TurtleBot3 Lime mobile base.

    State vector (7-D):
        0: x        world x position [m]
        1: y        world y position [m]
        2: theta    world heading [rad]
        3: v        forward velocity [m/s]
        4: omega    yaw rate [rad/s]
        5: b_gyro   IMU z-gyroscope bias [rad/s]
        6: b_odom   wheel odometry linear velocity bias [m/s]

    When ``estimate_bias=False``, states 5 and 6 are frozen at zero so you can
    directly compare biased fusion without bias states (PoRA Ch. 15 Block 4)
    against bias-augmented fusion (PoRA Ch. 15 Block 5).
    """

    def __init__(
        self,
        init_pose: Sequence[float] = (0.0, 0.0, 0.0),
        estimate_bias: bool = True,
        landmarks: Optional[np.ndarray] = None,
        nis_gate_2d: float = 13.816,  # chi^2_{2, 0.999}
    ):
        self.estimate_bias = bool(estimate_bias)
        self.landmarks = C.ROOM_LANDMARKS if landmarks is None else np.asarray(landmarks, dtype=np.float64)
        self.nis_gate_2d = float(nis_gate_2d)

        self.mean = np.zeros(7, dtype=np.float64)
        self.mean[:3] = np.asarray(init_pose, dtype=np.float64)

        b_var = 0.04 if self.estimate_bias else 1e-12
        self.cov = np.diag([0.02, 0.02, 0.02, 0.05, 0.05, b_var, b_var]).astype(np.float64)
        self.last_nis = 0.0
        self.gated_outliers = 0

    def reset(self, init_pose: Sequence[float] = (0.0, 0.0, 0.0)) -> None:
        self.mean = np.zeros(7, dtype=np.float64)
        self.mean[:3] = np.asarray(init_pose, dtype=np.float64)
        b_var = 0.04 if self.estimate_bias else 1e-12
        self.cov = np.diag([0.02, 0.02, 0.02, 0.05, 0.05, b_var, b_var]).astype(np.float64)
        self.last_nis = 0.0
        self.gated_outliers = 0

    def predict(self, dt: float, v_cmd: Optional[float] = None, w_cmd: Optional[float] = None) -> None:
        """Nonlinear unicycle motion prediction + Jacobian propagation."""
        x, y, th, v, w, b_g, b_v = self.mean
        if v_cmd is not None and w_cmd is not None:
            # Blend predicted velocity gently toward commanded twist (motor model tau=0.06s)
            a = min(1.0, dt / 0.06)
            v_next = v + a * (float(v_cmd) - v)
            w_next = w + a * (float(w_cmd) - w)
        else:
            a = 0.0
            v_next, w_next = v, w

        c, s = math.cos(th), math.sin(th)
        self.mean[0] = x + v * c * dt
        self.mean[1] = y + v * s * dt
        self.mean[2] = float(wrap_angle(th + w * dt))
        self.mean[3] = v_next
        self.mean[4] = w_next
        self.mean[5] = b_g if self.estimate_bias else 0.0
        self.mean[6] = b_v if self.estimate_bias else 0.0

        F = np.eye(7, dtype=np.float64)
        F[0, 2] = -v * s * dt
        F[0, 3] = c * dt
        F[1, 2] = v * c * dt
        F[1, 3] = s * dt
        F[2, 4] = dt
        F[3, 3] = 1.0 - a
        F[4, 4] = 1.0 - a

        # Process noise: small pose diffusion + velocity uncertainty + slow bias random walk
        q_bias = 1e-5 * dt if self.estimate_bias else 0.0
        Q = np.diag([
            (0.015 * dt) ** 2 + 1e-6,
            (0.015 * dt) ** 2 + 1e-6,
            (0.02 * dt) ** 2 + 1e-6,
            (0.25 * dt) ** 2 + 2e-4,
            (0.35 * dt) ** 2 + 4e-4,
            q_bias,
            q_bias,
        ])
        self.cov = F @ self.cov @ F.T + Q
        self.cov = 0.5 * (self.cov + self.cov.T)

    def _joseph_update(self, innov: np.ndarray, H: np.ndarray, R: np.ndarray, gate: Optional[float] = None) -> bool:
        """Apply one Kalman measurement update using the Joseph-stabilized form."""
        S = H @ self.cov @ H.T + R
        nis = float(innov.T @ np.linalg.solve(S, innov))
        self.last_nis = nis
        if gate is not None and nis > gate:
            self.gated_outliers += 1
            return False

        # K = P H^T S^{-1} solved without explicit matrix inversion
        K = np.linalg.solve(S, H @ self.cov).T
        self.mean = self.mean + K @ innov
        self.mean[2] = float(wrap_angle(self.mean[2]))
        if not self.estimate_bias:
            self.mean[5] = 0.0
            self.mean[6] = 0.0

        I_KH = np.eye(len(self.mean)) - K @ H
        self.cov = I_KH @ self.cov @ I_KH.T + K @ R @ K.T
        self.cov = 0.5 * (self.cov + self.cov.T)
        return True

    def update_odom_and_imu(
        self,
        v_odom: float,
        w_odom: float,
        imu_gyro_z: float,
        r_odom_v: float = 0.02**2,
        r_odom_w: float = 0.03**2,
        r_imu_w: float = 0.012**2,
    ) -> bool:
        """Stacked multi-sensor update fusing wheel odometry + IMU yaw rate (PoRA 15.2.1).

        Measurement model:
            z = [v_odom, w_odom, imu_gyro_z]^T
              = [v + b_odom, omega, omega + b_gyro]^T + noise
        """
        z = np.array([v_odom, w_odom, imu_gyro_z], dtype=np.float64)
        H = np.zeros((3, 7), dtype=np.float64)
        H[0, 3] = 1.0
        H[0, 6] = 1.0 if self.estimate_bias else 0.0
        H[1, 4] = 1.0
        H[2, 4] = 1.0
        H[2, 5] = 1.0 if self.estimate_bias else 0.0
        R = np.diag([r_odom_v, r_odom_w, r_imu_w])
        innov = z - H @ self.mean
        return self._joseph_update(innov, H, R, gate=None)

    def update_landmarks(
        self,
        landmark_obs: Sequence[Tuple[int, float, float]],
        r_range: float = 0.045**2,
        r_bearing: float = 0.025**2,
    ) -> int:
        """Sequential range-bearing EKF updates with NIS chi-square outlier gating."""
        accepted = 0
        for lm_id, z_r, z_b in landmark_obs:
            if lm_id < 0 or lm_id >= len(self.landmarks):
                continue
            lx, ly = self.landmarks[lm_id]
            dx = lx - self.mean[0]
            dy = ly - self.mean[1]
            q = dx * dx + dy * dy
            r_hat = math.sqrt(max(q, 1e-8))
            b_hat = float(wrap_angle(math.atan2(dy, dx) - self.mean[2]))

            innov = np.array([z_r - r_hat, float(wrap_angle(z_b - b_hat))], dtype=np.float64)
            H = np.zeros((2, 7), dtype=np.float64)
            H[0, 0] = -dx / r_hat
            H[0, 1] = -dy / r_hat
            H[1, 0] = dy / max(q, 1e-8)
            H[1, 1] = -dx / max(q, 1e-8)
            H[1, 2] = -1.0
            R = np.diag([r_range, r_bearing])
            if self._joseph_update(innov, H, R, gate=self.nis_gate_2d):
                accepted += 1
        return accepted

    def snapshot(self) -> FusionSnapshot:
        return FusionSnapshot(
            mean=self.mean.copy(),
            cov=self.cov.copy(),
            last_nis=self.last_nis,
            gated_outliers=self.gated_outliers,
        )

    @property
    def pose(self) -> np.ndarray:
        return self.mean[:3].copy()

    @property
    def gyro_bias(self) -> float:
        return float(self.mean[5])

    @property
    def pos_uncertainty_trace(self) -> float:
        return float(self.cov[0, 0] + self.cov[1, 1])


class LimeEKFSLAM:
    """2D Range-Bearing EKF-SLAM (transferred from PoRA Ch. 14 onto ``lime_room``).

    Jointly estimates robot pose ``[x, y, theta]`` and unknown 2D landmark
    coordinates ``[m_{0,x}, m_{0,y}, ..., m_{K-1,x}, m_{K-1,y}]`` starting from
    zero prior knowledge of landmark positions.
    """

    def __init__(self, num_landmarks: int = len(C.ROOM_LANDMARKS), init_pose: Sequence[float] = (0.0, 0.0, 0.0)):
        self.num_landmarks = int(num_landmarks)
        self.dim = 3 + 2 * self.num_landmarks
        self.mean = np.zeros(self.dim, dtype=np.float64)
        self.mean[:3] = np.asarray(init_pose, dtype=np.float64)
        self.cov = np.eye(self.dim, dtype=np.float64) * 1e4
        self.cov[:3, :3] = np.diag([1e-3, 1e-3, 1e-3])
        self.seen = np.zeros(self.num_landmarks, dtype=bool)

    def predict(self, v: float, w: float, dt: float, sigma_v: float = 0.03, sigma_w: float = 0.04) -> None:
        x, y, th = self.mean[:3]
        c, s = math.cos(th), math.sin(th)
        self.mean[0] = x + v * c * dt
        self.mean[1] = y + v * s * dt
        self.mean[2] = float(wrap_angle(th + w * dt))

        F = np.eye(self.dim, dtype=np.float64)
        F[0, 2] = -v * s * dt
        F[1, 2] = v * c * dt

        Q = np.zeros((self.dim, self.dim), dtype=np.float64)
        Q[0, 0] = (sigma_v * dt) ** 2 + 1e-6
        Q[1, 1] = (sigma_v * dt) ** 2 + 1e-6
        Q[2, 2] = (sigma_w * dt) ** 2 + 1e-6
        self.cov = F @ self.cov @ F.T + Q
        self.cov = 0.5 * (self.cov + self.cov.T)

    def update(
        self,
        landmark_obs: Sequence[Tuple[int, float, float]],
        r_range: float = 0.05**2,
        r_bearing: float = 0.03**2,
    ) -> None:
        R = np.diag([r_range, r_bearing])
        for lm_id, z_r, z_b in landmark_obs:
            if lm_id < 0 or lm_id >= self.num_landmarks:
                continue
            idx = 3 + 2 * lm_id
            x, y, th = self.mean[:3]
            if not self.seen[lm_id]:
                # Initialize landmark from first range-bearing observation
                ang = th + z_b
                self.mean[idx] = x + z_r * math.cos(ang)
                self.mean[idx + 1] = y + z_r * math.sin(ang)
                self.seen[lm_id] = True
                # Set finite initial landmark covariance
                self.cov[idx : idx + 2, :] = 0.0
                self.cov[:, idx : idx + 2] = 0.0
                self.cov[idx : idx + 2, idx : idx + 2] = np.eye(2) * 0.5
                continue

            dx = self.mean[idx] - x
            dy = self.mean[idx + 1] - y
            q = max(dx * dx + dy * dy, 1e-8)
            r_hat = math.sqrt(q)
            b_hat = float(wrap_angle(math.atan2(dy, dx) - th))
            innov = np.array([z_r - r_hat, float(wrap_angle(z_b - b_hat))], dtype=np.float64)

            H = np.zeros((2, self.dim), dtype=np.float64)
            H[0, 0], H[0, 1] = -dx / r_hat, -dy / r_hat
            H[1, 0], H[1, 1], H[1, 2] = dy / q, -dx / q, -1.0
            H[0, idx], H[0, idx + 1] = dx / r_hat, dy / r_hat
            H[1, idx], H[1, idx + 1] = -dy / q, dx / q

            S = H @ self.cov @ H.T + R
            K = np.linalg.solve(S, H @ self.cov).T
            self.mean = self.mean + K @ innov
            self.mean[2] = float(wrap_angle(self.mean[2]))
            I_KH = np.eye(self.dim) - K @ H
            self.cov = I_KH @ self.cov @ I_KH.T + K @ R @ K.T
            self.cov = 0.5 * (self.cov + self.cov.T)

    @property
    def robot_pose(self) -> np.ndarray:
        return self.mean[:3].copy()

    @property
    def landmark_estimates(self) -> np.ndarray:
        return self.mean[3:].reshape(self.num_landmarks, 2).copy()


def compute_nees(
    true_poses: np.ndarray,
    est_means: np.ndarray,
    est_covs: np.ndarray,
) -> np.ndarray:
    """Compute pose NEES = e^T P^{-1} e (expected value = 3 for consistent 2D pose)."""
    n = len(true_poses)
    nees = np.zeros(n, dtype=np.float64)
    for k in range(n):
        e = np.array(
            [
                true_poses[k, 0] - est_means[k, 0],
                true_poses[k, 1] - est_means[k, 1],
                float(wrap_angle(true_poses[k, 2] - est_means[k, 2])),
            ],
            dtype=np.float64,
        )
        P = est_covs[k, :3, :3] + 1e-9 * np.eye(3)
        nees[k] = float(e.T @ np.linalg.solve(P, e))
    return nees
