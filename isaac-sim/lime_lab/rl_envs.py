"""Gymnasium RL environments for TurtleBot3 Lime with integrated Sensor Fusion.

Two tasks bridge ``reinforcement_learning/`` directly onto TurtleBot3 Lime:
  1. ``LimeNavEnv``:
     Goal-directed mobile navigation + obstacle avoidance in ``lime_room``.
     Observation source is selectable (``obs_source``):
       - ``"truth"``: exact simulator pose (oracle baseline)
       - ``"raw_odom"``: noisy/drifting wheel odometry (no fusion)
       - ``"ekf_fused"``: live ``BiasAwareLimeEKF`` fusing wheel odom + biased
         IMU + 2D LiDAR landmarks!
     Action space supports continuous ``[-1, 1]^2`` (for PPO / SAC) OR discrete
     5-action set (for DQN).
  2. ``LimeArmReachEnv``:
     6-DoF SARA arm end-effector reaching with the **exact same 19-D
     observation and 6-D continuous action layout** as
     ``reinforcement_learning/envs/so100_rl_env.py``.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from . import constants as C
from .kinematics import arm_fk, top_down_ik, wrap_angle
from .sensor_fusion import BiasAwareLimeEKF, sanitize_lidar_scan
from .sim_backend import SimObservation, make_backend


DISCRETE_NAV_ACTIONS = np.array(
    [
        [0.25, 0.0],    # 0: forward
        [0.18, 0.70],   # 1: forward-left
        [0.18, -0.70],  # 2: forward-right
        [0.0, 0.90],    # 3: turn left
        [0.0, -0.90],   # 4: turn right
    ],
    dtype=np.float32,
)


def _downsample_lidar(ranges: np.ndarray, n_sectors: int = 16) -> np.ndarray:
    """Convert 360-beam raw Isaac LiDAR scan into ``n_sectors`` normalized min ranges in [0, 1]."""
    clean = sanitize_lidar_scan(ranges)
    capped = np.where(np.isfinite(clean), np.clip(clean, C.LIDAR_MIN_RANGE, C.LIDAR_MAX_RANGE), C.LIDAR_MAX_RANGE)
    chunks = np.array_split(capped, n_sectors)
    mins = np.array([float(np.min(ch)) for ch in chunks], dtype=np.float32)
    return mins / float(C.LIDAR_MAX_RANGE)


class LimeNavEnv(gym.Env):
    """TurtleBot3 Lime navigation environment with seamless EKF sensor fusion.

    Observation (24-D float32):
        [0:2]   goal vector in estimated robot body frame (dx_b, dy_b) [m]
        [2]     goal distance [m]
        [3:5]   cos(heading_err), sin(heading_err)
        [5:7]   estimated twist (v, w)
        [7]     EKF position uncertainty sqrt(tr(P_xy)) [m] (0 for truth/raw_odom)
        [8:24]  16-sector sanitized LDS-01 LiDAR normalized min ranges
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        backend: str = "twin",
        obs_source: str = "ekf_fused",
        discrete_actions: bool = False,
        max_steps: int = 160,
        ctrl_dt: float = 0.10,
        sim_dt: float = 1.0 / 60.0,
        goal_tolerance: float = 0.28,
        include_cone: bool = False,
        odom_v_bias: float = 0.05,
        odom_w_noise: float = 0.08,
        imu_gyro_bias: float = 0.12,
        seed: int = 0,
        backend_kwargs: Optional[Dict[str, Any]] = None,
    ):
        super().__init__()
        if obs_source not in ("truth", "raw_odom", "ekf_fused"):
            raise ValueError("obs_source must be 'truth', 'raw_odom', or 'ekf_fused'")

        self.backend_name = backend
        self.obs_source = obs_source
        self.discrete_actions = bool(discrete_actions)
        self.max_steps = int(max_steps)
        self.ctrl_dt = float(ctrl_dt)
        self.sim_dt = float(sim_dt)
        self.substeps = max(1, int(round(self.ctrl_dt / self.sim_dt)))
        self.goal_tolerance = float(goal_tolerance)
        self.rng = np.random.default_rng(seed)

        kw = dict(
            dt=self.sim_dt,
            include_cone=include_cone,
            seed=seed,
            odom_v_bias=odom_v_bias,
            odom_w_noise=odom_w_noise,
            imu_gyro_bias=imu_gyro_bias,
        )
        if backend_kwargs:
            kw.update(backend_kwargs)
        self.sim = make_backend(backend, **kw)
        self.ekf = BiasAwareLimeEKF(estimate_bias=True)

        self.state_dim = 24
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(self.state_dim,), dtype=np.float32)
        if self.discrete_actions:
            self.action_dim = len(DISCRETE_NAV_ACTIONS)
            self.action_space = spaces.Discrete(self.action_dim)
        else:
            self.action_dim = 2
            self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)

        self.goal_xy = np.array([1.2, 0.0], dtype=np.float64)
        self.step_count = 0
        self.prev_dist = 0.0
        self.last_sim_obs: Optional[SimObservation] = None

    def _sample_free_point(self, min_clearance: float = 0.42) -> np.ndarray:
        for _ in range(200):
            x = float(self.rng.uniform(C.ROOM_X[0] + min_clearance, C.ROOM_X[1] - min_clearance))
            y = float(self.rng.uniform(C.ROOM_Y[0] + min_clearance, C.ROOM_Y[1] - min_clearance))
            if hasattr(self.sim, "check_collision") and self.sim.check_collision(x, y, margin=min_clearance):
                continue
            return np.array([x, y], dtype=np.float64)
        return np.array([0.8, 0.0], dtype=np.float64)

    def reset(self, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        opts = options or {}
        if "start_pose" in opts:
            start_pose = tuple(opts["start_pose"])
        else:
            sp = self._sample_free_point(0.45)
            start_pose = (float(sp[0]), float(sp[1]), float(self.rng.uniform(-math.pi, math.pi)))

        if "goal_xy" in opts:
            self.goal_xy = np.asarray(opts["goal_xy"], dtype=np.float64)
        else:
            for _ in range(100):
                gp = self._sample_free_point(0.45)
                d = float(np.linalg.norm(gp - np.array(start_pose[:2])))
                if 0.8 <= d <= 2.4:
                    self.goal_xy = gp
                    break

        self.last_sim_obs = self.sim.reset(pose=start_pose, seed=int(self.rng.integers(0, 10_000_000)))
        self.ekf.reset(init_pose=start_pose)
        self.step_count = 0
        self.prev_dist = float(np.linalg.norm(self.last_sim_obs.true_pose[:2] - self.goal_xy))
        return self._build_obs(self.last_sim_obs), {"goal_xy": self.goal_xy.copy()}

    def _estimated_pose_and_twist(self, sim_obs: SimObservation) -> Tuple[np.ndarray, np.ndarray, float]:
        if self.obs_source == "truth":
            return sim_obs.true_pose, sim_obs.true_twist, 0.0
        if self.obs_source == "raw_odom":
            return sim_obs.odom_pose, sim_obs.odom_twist, 0.0
        return self.ekf.pose, self.ekf.mean[3:5].copy(), math.sqrt(max(self.ekf.pos_uncertainty_trace, 0.0))

    def _build_obs(self, sim_obs: SimObservation) -> np.ndarray:
        pose, twist, unc = self._estimated_pose_and_twist(sim_obs)
        dx = float(self.goal_xy[0] - pose[0])
        dy = float(self.goal_xy[1] - pose[1])
        c, s = math.cos(float(pose[2])), math.sin(float(pose[2]))
        dx_b = c * dx + s * dy
        dy_b = -s * dx + c * dy
        dist = math.hypot(dx, dy)
        heading_err = float(wrap_angle(math.atan2(dy, dx) - pose[2]))
        sectors = _downsample_lidar(sim_obs.lidar_ranges, n_sectors=16)

        obs = np.concatenate(
            [
                np.array(
                    [
                        dx_b / 4.0,
                        dy_b / 4.0,
                        dist / 4.0,
                        math.cos(heading_err),
                        math.sin(heading_err),
                        float(twist[0]) / C.MAX_LINEAR_SPEED,
                        float(twist[1]) / C.MAX_ANGULAR_SPEED,
                        min(unc, 1.0),
                    ],
                    dtype=np.float32,
                ),
                sectors,
            ]
        )
        return obs

    def step(self, action) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        if self.discrete_actions:
            v_cmd, w_cmd = DISCRETE_NAV_ACTIONS[int(action)]
        else:
            a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
            # Forward-biased linear speed in [-0.10, 0.32] m/s, angular in [-1.2, 1.2] rad/s
            v_cmd = float(0.11 + 0.21 * a[0])
            w_cmd = float(1.20 * a[1])

        sim_obs = self.sim.step(v_cmd=v_cmd, w_cmd=w_cmd, substeps=self.substeps)
        self.last_sim_obs = sim_obs
        self.step_count += 1

        # Update BiasAwareLimeEKF every control step
        self.ekf.predict(self.ctrl_dt, v_cmd=v_cmd, w_cmd=w_cmd)
        self.ekf.update_odom_and_imu(sim_obs.odom_twist[0], sim_obs.odom_twist[1], sim_obs.imu_gyro[2])
        self.ekf.update_landmarks(sim_obs.landmark_obs)

        true_dist = float(np.linalg.norm(sim_obs.true_pose[:2] - self.goal_xy))
        progress = self.prev_dist - true_dist
        self.prev_dist = true_dist

        heading_err = abs(float(wrap_angle(math.atan2(self.goal_xy[1] - sim_obs.true_pose[1], self.goal_xy[0] - sim_obs.true_pose[0]) - sim_obs.true_pose[2])))
        clean_scan = sanitize_lidar_scan(sim_obs.lidar_ranges)
        finite = clean_scan[np.isfinite(clean_scan)]
        min_lidar = float(np.min(finite)) if len(finite) else C.LIDAR_MAX_RANGE

        reward = 4.0 * progress + 0.08 * math.cos(heading_err) - 0.02
        if min_lidar < 0.30:
            reward -= 0.35 * (0.30 - min_lidar) / 0.30

        success = true_dist <= self.goal_tolerance
        terminated = False
        if sim_obs.collided:
            reward -= 5.0
            terminated = True
        elif success:
            reward += 10.0
            terminated = True

        truncated = (not terminated) and (self.step_count >= self.max_steps)

        est_pose, _, _ = self._estimated_pose_and_twist(sim_obs)
        pose_err = float(np.linalg.norm(est_pose[:2] - sim_obs.true_pose[:2]))
        info = {
            "success": success,
            "collided": sim_obs.collided,
            "dist_to_goal": true_dist,
            "pose_est_error": pose_err,
            "gyro_bias_est": self.ekf.gyro_bias,
            "true_pose": sim_obs.true_pose.copy(),
            "odom_pose": sim_obs.odom_pose.copy(),
            "ekf_pose": self.ekf.pose.copy(),
            "ekf_cov": self.ekf.cov[:3, :3].copy(),
        }
        return self._build_obs(sim_obs), float(reward), terminated, truncated, info

    def close(self) -> None:
        self.sim.close()


class LimeArmReachEnv(gym.Env):
    """6-DoF SARA arm end-effector reaching environment matching ``SO100RLEnv``.

    Exact 19-D observation & 6-D continuous action contract of
    ``reinforcement_learning/envs/so100_rl_env.py``:
        obs[0:6]   arm joint positions (rad)
        obs[6:9]   end-effector position in base_footprint (m)
        obs[9:13]  end-effector orientation quaternion wxyz
        obs[13:16] target position in base_footprint (m)
        obs[16:19] position error (target - ee_pos) (m)
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        backend: str = "twin",
        max_steps: int = 40,
        ctrl_dt: float = 0.10,
        sim_dt: float = 1.0 / 60.0,
        seed: int = 0,
        backend_kwargs: Optional[Dict[str, Any]] = None,
    ):
        super().__init__()
        self.max_steps = int(max_steps)
        self.ctrl_dt = float(ctrl_dt)
        self.sim_dt = float(sim_dt)
        self.substeps = max(1, int(round(self.ctrl_dt / self.sim_dt)))
        self.rng = np.random.default_rng(seed)

        kw = dict(dt=self.sim_dt, seed=seed, arm_ki=25.0)
        if backend_kwargs:
            kw.update(backend_kwargs)
        self.sim = make_backend(backend, **kw)

        self.state_dim = 19
        self.action_dim = 6
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(19,), dtype=np.float32)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(6,), dtype=np.float32)

        self.target_pos = np.array([0.16, 0.0, 0.12], dtype=np.float64)
        self.step_count = 0
        self.ee_tracking_error = 0.0

    def _sample_reachable_target(self) -> np.ndarray:
        """Sample a verified reachable 3D target in front of the TurtleBot3 Lime."""
        for _ in range(100):
            x = float(self.rng.uniform(0.11, 0.21))
            y = float(self.rng.uniform(-0.10, 0.10))
            z = float(self.rng.uniform(0.05, 0.18))
            if top_down_ik(x, y, z, 0.0) is not None:
                return np.array([x, y, z], dtype=np.float64)
        return np.array([0.16, 0.0, 0.10], dtype=np.float64)

    def _map_action_to_joints(self, action: np.ndarray) -> np.ndarray:
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        lo, hi = C.ARM_JOINT_LIMITS[:, 0], C.ARM_JOINT_LIMITS[:, 1]
        # Delta-bounded around home for smoother exploration, matching full workspace
        return 0.5 * (a + 1.0) * (hi - lo) + lo

    def _build_obs(self, sim_obs: SimObservation) -> np.ndarray:
        err = self.target_pos - sim_obs.ee_pos_base
        return np.concatenate(
            [sim_obs.arm_q, sim_obs.ee_pos_base, sim_obs.ee_quat_base, self.target_pos, err]
        ).astype(np.float32)

    def reset(self, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        opts = options or {}
        self.target_pos = (
            np.asarray(opts["target_pos"], dtype=np.float64)
            if "target_pos" in opts
            else self._sample_reachable_target()
        )
        q0 = C.ARM_HOME + self.rng.uniform(-0.10, 0.10, size=6)
        q0 = np.clip(q0, C.ARM_JOINT_LIMITS[:, 0], C.ARM_JOINT_LIMITS[:, 1])
        sim_obs = self.sim.reset(pose=(0.0, 0.0, 0.0), arm_q=q0)
        self.step_count = 0
        self.ee_tracking_error = float(np.linalg.norm(sim_obs.ee_pos_base - self.target_pos))
        return self._build_obs(sim_obs), {"target_pos": self.target_pos.copy()}

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        q_target = self._map_action_to_joints(action)
        sim_obs = self.sim.step(v_cmd=0.0, w_cmd=0.0, arm_target=q_target, substeps=self.substeps)
        self.step_count += 1
        self.ee_tracking_error = float(np.linalg.norm(sim_obs.ee_pos_base - self.target_pos))

        # Reward closely matches reinforcement_learning/envs/so100_mdp_utils.py
        reward = (
            2.0 * math.exp(-5.0 * self.ee_tracking_error)
            - 1.5 * self.ee_tracking_error
            - 0.01 * float(np.linalg.norm(sim_obs.arm_qd))
        )
        terminated = False
        truncated = self.step_count >= self.max_steps
        info = {
            "ee_tracking_error": self.ee_tracking_error,
            "ee_pos": sim_obs.ee_pos_base.copy(),
            "target_pos": self.target_pos.copy(),
            "arm_q": sim_obs.arm_q.copy(),
        }
        return self._build_obs(sim_obs), float(reward), terminated, truncated, info

    def close(self) -> None:
        self.sim.close()
