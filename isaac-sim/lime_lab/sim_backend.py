"""Two simulators of the TurtleBot3 Lime in ``lime_room`` with the same ``reset`` and ``step`` interface.

``LimeTwinBackend`` is a simplified NumPy model for the CPU:
  - base: unicycle with a first-order lag. Constant factors stand for caster drag and tyre scrub.
  - arm: six independent joints with a PID controller. A formula turns arm torque into base tilt.
  - sensors: wheel odometry, an IMU with a gyro bias, landmarks, and LiDAR and depth by ray casting against boxes.

``IsaacLimeBackend`` runs Isaac Sim 6.2 with the tuned Lime model of the submodule. PhysX moves the robot, but the
observation does not read the simulated sensors (see the class). Only the twin has ``render_depth``.
"""

from __future__ import annotations

import inspect
import math
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from . import constants as C
from .kinematics import (
    arm_fk,
    diff_drive_forward,
    diff_drive_inverse,
    rot_to_quat_wxyz,
    wrap_angle,
)


@dataclass
class SimObservation:
    """Sensor data and ground truth of one step."""

    t: float
    # Ground truth of the base in the world frame
    true_pose: np.ndarray        # [x, y, yaw]
    true_twist: np.ndarray       # [v, w]
    # Wheel odometry. The pose drifts.
    odom_pose: np.ndarray        # [x, y, yaw]
    odom_twist: np.ndarray       # [v_meas, w_meas]
    # IMU in the body frame: acceleration [m/s^2] (z is about +9.81 at rest) and gyroscope [rad/s]
    imu_acc: np.ndarray          # (3,)
    imu_gyro: np.ndarray         # (3,)
    # LiDAR scan, beams from -pi to +pi. -1.0 means no return (inf with emit_isaac_neg_one=False).
    lidar_ranges: np.ndarray     # (360,)
    lidar_angles: np.ndarray     # (360,)
    # Arm joints [rad, rad/s], gripper [m] and end effector in base_footprint
    arm_q: np.ndarray            # (6,)
    arm_qd: np.ndarray           # (6,)
    gripper_q: float
    ee_pos_base: np.ndarray      # (3,)
    ee_quat_base: np.ndarray     # (4,) wxyz
    # collided is always False with IsaacLimeBackend
    collided: bool
    base_tilt_deg: float
    # (id, range [m], bearing [rad]) of each landmark in range
    landmark_obs: List[Tuple[int, float, float]] = field(default_factory=list)


def _ray_aabb_batch(
    origin: np.ndarray,
    dirs: np.ndarray,
    boxes: List[Tuple[str, float, float, float, float, float]],
    z_height: float,
    max_range: float,
) -> np.ndarray:
    """Distance [m] of N horizontal rays to the nearest box that is at least ``z_height`` high. ``inf`` is no hit."""
    ox, oy = float(origin[0]), float(origin[1])
    dx = dirs[:, 0]
    dy = dirs[:, 1]
    inv_dx = np.where(np.abs(dx) > 1e-12, 1.0 / np.where(np.abs(dx) > 1e-12, dx, 1.0), np.inf)
    inv_dy = np.where(np.abs(dy) > 1e-12, 1.0 / np.where(np.abs(dy) > 1e-12, dy, 1.0), np.inf)

    best = np.full(len(dirs), np.inf, dtype=np.float64)
    for _name, cx, cy, sx, sy, sz in boxes:
        if sz < z_height:
            continue
        x_min, x_max = cx - 0.5 * sx, cx + 0.5 * sx
        y_min, y_max = cy - 0.5 * sy, cy + 0.5 * sy

        t1x = (x_min - ox) * inv_dx
        t2x = (x_max - ox) * inv_dx
        tmin_x = np.minimum(t1x, t2x)
        tmax_x = np.maximum(t1x, t2x)

        t1y = (y_min - oy) * inv_dy
        t2y = (y_max - oy) * inv_dy
        tmin_y = np.minimum(t1y, t2y)
        tmax_y = np.maximum(t1y, t2y)

        # Rays parallel to an axis
        par_x = np.abs(dx) <= 1e-12
        par_y = np.abs(dy) <= 1e-12
        inside_x = (ox >= x_min) & (ox <= x_max)
        inside_y = (oy >= y_min) & (oy <= y_max)
        tmin_x = np.where(par_x, -np.inf if inside_x else np.inf, tmin_x)
        tmax_x = np.where(par_x, np.inf if inside_x else -np.inf, tmax_x)
        tmin_y = np.where(par_y, -np.inf if inside_y else np.inf, tmin_y)
        tmax_y = np.where(par_y, np.inf if inside_y else -np.inf, tmax_y)

        t_enter = np.maximum(tmin_x, tmin_y)
        t_exit = np.minimum(tmax_x, tmax_y)
        hit = (t_exit >= np.maximum(t_enter, 0.0)) & (t_enter >= 0.0) & (t_enter <= max_range)
        best = np.where(hit & (t_enter < best), t_enter, best)
    return best


class LimeTwinBackend:
    """Simplified CPU model of the robot, the room and the sensors (see the module docstring)."""

    def __init__(
        self,
        dt: float = 1.0 / 60.0,
        include_cone: bool = False,
        seed: int = 0,
        # Factors for two effects that Lime Tutorial 03 measured
        caster_drag: float = 0.0,         # 0.25 gives 0.67 m in 3 s at 0.30 m/s, as measured with untuned casters
        turn_scrub: float = 1.0,          # 0.88 gives 0.44 of 0.50 rad/s, as measured with cylinder colliders
        arm_kp: float = C.ARM_STIFFNESS,
        arm_ki: float = 0.0,              # a value above 0 reduces the static error
        arm_kd: float = C.ARM_DAMPING,
        arm_gravity_torque: float = 1.8,  # N*m, amplitude of the load on joint2, not computed from the URDF
        # Sensor errors
        odom_v_noise: float = 0.015,
        odom_w_noise: float = 0.025,
        odom_v_bias: float = 0.0,
        imu_gyro_bias: float = 0.08,      # rad/s, constant
        imu_gyro_noise: float = 0.01,
        imu_acc_noise: float = 0.05,
        lidar_noise: float = C.LIDAR_NOISE_STD,
        emit_isaac_neg_one: bool = True,  # beams without return: -1.0 as in Isaac Sim, else inf
        landmark_range_noise: float = 0.04,
        landmark_bearing_noise: float = 0.02,
    ):
        self.dt = float(dt)
        self.include_cone = include_cone
        self.boxes = C.all_room_boxes(include_cone=include_cone)
        self.rng = np.random.default_rng(seed)

        self.caster_drag = float(caster_drag)
        self.turn_scrub = float(turn_scrub)
        self.arm_kp = float(arm_kp)
        self.arm_ki = float(arm_ki)
        self.arm_kd = float(arm_kd)
        self.arm_gravity_torque = float(arm_gravity_torque)

        self.odom_v_noise = float(odom_v_noise)
        self.odom_w_noise = float(odom_w_noise)
        self.odom_v_bias = float(odom_v_bias)
        self.imu_gyro_bias = float(imu_gyro_bias)
        self.imu_gyro_noise = float(imu_gyro_noise)
        self.imu_acc_noise = float(imu_acc_noise)
        self.lidar_noise = float(lidar_noise)
        self.emit_isaac_neg_one = bool(emit_isaac_neg_one)
        self.landmark_range_noise = float(landmark_range_noise)
        self.landmark_bearing_noise = float(landmark_bearing_noise)

        self.lidar_angles = np.linspace(-math.pi, math.pi, C.LIDAR_SAMPLES, endpoint=False)
        self.objects: Dict[str, np.ndarray] = {}
        self.reset()

    def reset(
        self,
        pose: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        arm_q: Optional[np.ndarray] = None,
        seed: Optional[int] = None,
    ) -> SimObservation:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.t = 0.0
        self.pose = np.array(pose, dtype=np.float64)
        self.twist = np.zeros(2, dtype=np.float64)
        self.prev_v = 0.0
        self.odom_pose = self.pose.copy()
        self.odom_twist = np.zeros(2, dtype=np.float64)
        self.arm_q = (C.ARM_HOME.copy() if arm_q is None else np.asarray(arm_q, dtype=np.float64).copy())
        self.arm_qd = np.zeros(6, dtype=np.float64)
        self.arm_int_err = np.zeros(6, dtype=np.float64)
        self.gripper_q = 0.0
        self.base_tilt_deg = 0.0
        self.collided = False
        self.objects = {
            name: np.array([x, y, half_h], dtype=np.float64)
            for name, x, y, _yaw, half_h, _r, _cls in C.SCENE_OBJECTS
        }
        return self.get_observation()

    def check_collision(self, x: float, y: float, margin: float = C.ROBOT_RADIUS) -> bool:
        """True if a circle of radius ``margin`` at (x, y) touches a wall or an obstacle."""
        if (
            x - margin < C.ROOM_X[0]
            or x + margin > C.ROOM_X[1]
            or y - margin < C.ROOM_Y[0]
            or y + margin > C.ROOM_Y[1]
        ):
            return True
        for name, cx, cy, sx, sy, _sz in self.boxes:
            if name.startswith("Wall_"):
                continue
            dx = max(abs(x - cx) - 0.5 * sx, 0.0)
            dy = max(abs(y - cy) - 0.5 * sy, 0.0)
            if math.hypot(dx, dy) < margin:
                return True
        return False

    def step(
        self,
        v_cmd: float = 0.0,
        w_cmd: float = 0.0,
        arm_target: Optional[np.ndarray] = None,
        gripper_target: Optional[float] = None,
        substeps: int = 1,
    ) -> SimObservation:
        """Advance the model by ``substeps * dt`` seconds."""
        dt = self.dt
        for _ in range(max(1, substeps)):
            # Base: wheel speed limit, tyre scrub and caster drag
            wl, wr = diff_drive_inverse(v_cmd, w_cmd)
            v_des, w_des = diff_drive_forward(wl, wr, turn_scrub=self.turn_scrub)
            v_des *= max(0.0, 1.0 - self.caster_drag)
            w_des *= max(0.0, 1.0 - 0.5 * self.caster_drag)

            # First-order lag of the base speeds, 0.06 s
            alpha_base = min(1.0, dt / 0.06)
            self.prev_v = float(self.twist[0])
            self.twist[0] += alpha_base * (v_des - self.twist[0])
            self.twist[1] += alpha_base * (w_des - self.twist[1])

            # A collision stops the translation. The robot can still turn.
            v_act, w_act = float(self.twist[0]), float(self.twist[1])
            yaw_mid = self.pose[2] + 0.5 * w_act * dt
            nx = self.pose[0] + v_act * math.cos(yaw_mid) * dt
            ny = self.pose[1] + v_act * math.sin(yaw_mid) * dt
            ntheta = float(wrap_angle(self.pose[2] + w_act * dt))
            if self.check_collision(nx, ny):
                self.collided = True
                self.twist[0] = 0.0
                self.pose[2] = ntheta
            else:
                self.collided = False
                self.pose[0], self.pose[1], self.pose[2] = nx, ny, ntheta

            # Odometry integrates the noisy speeds, so the error of its pose grows
            v_odom = float(self.twist[0]) + self.odom_v_bias + float(self.rng.normal(0.0, self.odom_v_noise))
            w_odom = float(self.twist[1]) + float(self.rng.normal(0.0, self.odom_w_noise))
            self.odom_twist[:] = [v_odom, w_odom]
            oyaw_mid = self.odom_pose[2] + 0.5 * w_odom * dt
            self.odom_pose[0] += v_odom * math.cos(oyaw_mid) * dt
            self.odom_pose[1] += v_odom * math.sin(oyaw_mid) * dt
            self.odom_pose[2] = float(wrap_angle(self.odom_pose[2] + w_odom * dt))

            # Arm: PID position control of each joint
            q_ref = self.arm_q if arm_target is None else np.clip(
                np.asarray(arm_target, dtype=np.float64),
                C.ARM_JOINT_LIMITS[:, 0],
                C.ARM_JOINT_LIMITS[:, 1],
            )
            err = q_ref - self.arm_q
            self.arm_int_err = np.clip(self.arm_int_err + err * dt, -0.5, 0.5)
            # Gravity on the pitch joints 2, 3 and 5. The arm is upright at zero, so the load grows with the angle.
            g_tau = np.array(
                [
                    0.0,
                    self.arm_gravity_torque * math.sin(self.arm_q[1]),
                    0.55 * self.arm_gravity_torque * math.sin(self.arm_q[1] + self.arm_q[2]),
                    0.0,
                    0.25 * self.arm_gravity_torque * math.sin(self.arm_q[1] + self.arm_q[2] + self.arm_q[4]),
                    0.0,
                ],
                dtype=np.float64,
            )
            tau_ctrl = self.arm_kp * err + self.arm_ki * self.arm_int_err - self.arm_kd * self.arm_qd
            tau_ctrl = np.clip(tau_ctrl, -C.ARM_MAX_TORQUE, C.ARM_MAX_TORQUE)
            # Fixed inertia of each joint [kg*m^2], not computed from the URDF
            inertia = np.array([0.08, 0.14, 0.10, 0.05, 0.05, 0.03], dtype=np.float64)
            qdd = (tau_ctrl + g_tau - 0.8 * self.arm_qd) / inertia
            self.arm_qd = np.clip(self.arm_qd + qdd * dt, -4.7, 4.7)
            self.arm_q = np.clip(
                self.arm_q + self.arm_qd * dt,
                C.ARM_JOINT_LIMITS[:, 0],
                C.ARM_JOINT_LIMITS[:, 1],
            )
            # Rough base tilt from the arm torques, not calibrated with the angles of Lime Tutorial 04
            pitch_impulse = abs(float(tau_ctrl[1])) + 0.5 * abs(float(tau_ctrl[2]))
            instant_tilt = max(0.0, (pitch_impulse - 2.2) * 14.0) if abs(float(self.arm_qd[1])) > 1.5 else 0.0
            self.base_tilt_deg = 0.85 * self.base_tilt_deg + 0.15 * instant_tilt

            # Gripper: first-order lag, 0.15 s
            if gripper_target is not None:
                g_des = float(np.clip(gripper_target, C.GRIPPER_CLOSED, C.GRIPPER_OPEN))
                self.gripper_q += min(1.0, dt / 0.15) * (g_des - self.gripper_q)

            self.t += dt

        return self.get_observation()

    def _simulate_lidar(self) -> np.ndarray:
        """Ranges [m] of 360 horizontal rays against the room boxes.

        The rays start at the centre of the base, 27 mm behind ``base_scan``. The objects on the floor are not included.
        """
        world_angles = self.pose[2] + self.lidar_angles
        dirs = np.stack([np.cos(world_angles), np.sin(world_angles)], axis=1)
        origin = self.pose[:2]
        true_ranges = _ray_aabb_batch(origin, dirs, self.boxes, C.LIDAR_HEIGHT, C.LIDAR_MAX_RANGE)
        valid = np.isfinite(true_ranges) & (true_ranges >= C.LIDAR_MIN_RANGE) & (true_ranges <= C.LIDAR_MAX_RANGE)
        noisy = true_ranges + self.rng.normal(0.0, self.lidar_noise, size=len(true_ranges))
        no_hit_val = -1.0 if self.emit_isaac_neg_one else math.inf
        out = np.where(valid, np.clip(noisy, C.LIDAR_MIN_RANGE, C.LIDAR_MAX_RANGE), no_hit_val)
        return out.astype(np.float32)

    def _simulate_landmarks(self) -> List[Tuple[int, float, float]]:
        """Range and bearing of each landmark within LiDAR range. Walls and obstacles do not hide a landmark."""
        obs: List[Tuple[int, float, float]] = []
        x, y, yaw = self.pose
        for lm_id, (lx, ly) in enumerate(C.ROOM_LANDMARKS):
            dx, dy = lx - x, ly - y
            r = math.hypot(dx, dy)
            if C.LIDAR_MIN_RANGE <= r <= C.LIDAR_MAX_RANGE:
                bearing = float(wrap_angle(math.atan2(dy, dx) - yaw))
                r_meas = r + float(self.rng.normal(0.0, self.landmark_range_noise))
                b_meas = float(wrap_angle(bearing + float(self.rng.normal(0.0, self.landmark_bearing_noise))))
                obs.append((lm_id, max(C.LIDAR_MIN_RANGE, r_meas), b_meas))
        return obs

    def render_depth(self, width: int = 80, height: int = 60, max_depth: float = 4.0) -> Tuple[np.ndarray, np.ndarray]:
        """Pinhole depth and color image of the walls, the obstacles and the floor, with the field of view of the D435.

        The camera is at ``CAMERA_MOUNT_BASE`` and looks along +x of the robot (pose: ``get_camera_pose_world``).
        Returns ``(depth [H, W] in m, rgb [H, W, 3] uint8)``. A depth of 0 means no hit within ``max_depth``.
        """
        fx = width / (2.0 * math.tan(C.CAMERA_HFOV / 2.0))
        fy = fx
        cx, cy = width / 2.0, height / 2.0

        u, v = np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5)
        # Viewing rays in the body frame (x forward, y left, z up)
        x_opt = (u - cx) / fx   # right
        y_opt = (v - cy) / fy   # down
        bx = np.ones_like(x_opt)
        by = -x_opt
        bz = -y_opt
        norm = np.sqrt(bx * bx + by * by + bz * bz)
        bx, by, bz = bx / norm, by / norm, bz / norm

        c_y, s_y = math.cos(self.pose[2]), math.sin(self.pose[2])
        wx = c_y * bx - s_y * by
        wy = s_y * bx + c_y * by
        wz = bz

        cam_pos, _ = self.get_camera_pose_world()
        ox, oy, oz = cam_pos

        # Floor (z = 0)
        t_best = np.full((height, width), np.inf, dtype=np.float64)
        rgb = np.full((height, width, 3), [190, 210, 235], dtype=np.uint8)  # background

        floor_hit = wz < -1e-6
        t_floor = np.where(floor_hit, -oz / np.where(floor_hit, wz, -1.0), np.inf)
        ok_floor = floor_hit & (t_floor > 0.05) & (t_floor <= max_depth)
        t_best = np.where(ok_floor, t_floor, t_best)
        rgb[ok_floor] = [175, 175, 170]

        # Walls and obstacles
        flat_wx, flat_wy, flat_wz = wx.ravel(), wy.ravel(), wz.ravel()
        t_flat = t_best.ravel()
        rgb_flat = rgb.reshape(-1, 3)

        for name, bcx, bcy, bsx, bsy, bsz in self.boxes:
            bmin = np.array([bcx - 0.5 * bsx, bcy - 0.5 * bsy, 0.0])
            bmax = np.array([bcx + 0.5 * bsx, bcy + 0.5 * bsy, bsz])
            t0 = np.full(flat_wx.shape, -np.inf)
            t1 = np.full(flat_wx.shape, np.inf)
            for orig, d_arr, lo, hi in (
                (ox, flat_wx, bmin[0], bmax[0]),
                (oy, flat_wy, bmin[1], bmax[1]),
                (oz, flat_wz, bmin[2], bmax[2]),
            ):
                par = np.abs(d_arr) < 1e-12
                inv = np.where(par, 0.0, 1.0 / np.where(par, 1.0, d_arr))
                ta = (lo - orig) * inv
                tb = (hi - orig) * inv
                lo_t = np.where(par, -np.inf if (lo <= orig <= hi) else np.inf, np.minimum(ta, tb))
                hi_t = np.where(par, np.inf if (lo <= orig <= hi) else -np.inf, np.maximum(ta, tb))
                t0 = np.maximum(t0, lo_t)
                t1 = np.minimum(t1, hi_t)
            hit = (t1 >= np.maximum(t0, 0.05)) & (t0 >= 0.05) & (t0 < t_flat) & (t0 <= max_depth)
            t_flat = np.where(hit, t0, t_flat)
            color = [215, 215, 205] if name.startswith("Wall_") else [240, 140, 38]
            rgb_flat[hit] = color

        # Distance along the ray to depth along the optical axis
        cos_ray = 1.0 / norm
        z_depth = np.where(np.isfinite(t_flat.reshape(height, width)), t_flat.reshape(height, width) * cos_ray, 0.0)
        return z_depth.astype(np.float32), rgb_flat.reshape(height, width, 3)

    def get_camera_pose_world(self) -> Tuple[np.ndarray, np.ndarray]:
        """Camera position ``(3,)`` and rotation matrix from camera to world axes ``(3, 3)``.

        Camera axes as in ``fundamentals/tsdf_mapping/tsdf.py``: x right, y up, view along -z.
        """
        c_y, s_y = math.cos(self.pose[2]), math.sin(self.pose[2])
        R_wb = np.array([[c_y, -s_y, 0.0], [s_y, c_y, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        pos = np.array([self.pose[0], self.pose[1], 0.0]) + R_wb @ C.CAMERA_MOUNT_BASE
        # Columns: camera right, up and back in the body frame (-y, +z, -x)
        R_bc = np.array(
            [
                [0.0, 0.0, -1.0],
                [-1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
            ],
            dtype=np.float64,
        )
        return pos, R_wb @ R_bc

    def get_observation(self) -> SimObservation:
        ax = (float(self.twist[0]) - self.prev_v) / max(self.dt, 1e-6)
        ay = float(self.twist[0]) * float(self.twist[1])
        imu_acc = np.array(
            [
                ax + float(self.rng.normal(0.0, self.imu_acc_noise)),
                ay + float(self.rng.normal(0.0, self.imu_acc_noise)),
                C.GRAVITY + float(self.rng.normal(0.0, self.imu_acc_noise)),
            ],
            dtype=np.float64,
        )
        imu_gyro = np.array(
            [
                float(self.rng.normal(0.0, self.imu_gyro_noise)),
                float(self.rng.normal(0.0, self.imu_gyro_noise)),
                float(self.twist[1]) + self.imu_gyro_bias + float(self.rng.normal(0.0, self.imu_gyro_noise)),
            ],
            dtype=np.float64,
        )
        ee_pos, ee_rot, _ = arm_fk(self.arm_q)
        return SimObservation(
            t=self.t,
            true_pose=self.pose.copy(),
            true_twist=self.twist.copy(),
            odom_pose=self.odom_pose.copy(),
            odom_twist=self.odom_twist.copy(),
            imu_acc=imu_acc,
            imu_gyro=imu_gyro,
            lidar_ranges=self._simulate_lidar(),
            lidar_angles=self.lidar_angles.copy(),
            arm_q=self.arm_q.copy(),
            arm_qd=self.arm_qd.copy(),
            gripper_q=float(self.gripper_q),
            ee_pos_base=ee_pos,
            ee_quat_base=rot_to_quat_wxyz(ee_rot),
            collided=self.collided,
            base_tilt_deg=float(self.base_tilt_deg),
            landmark_obs=self._simulate_landmarks(),
        )

    def close(self) -> None:
        pass


class IsaacLimeBackend:
    """Isaac Sim 6.2 with the robot, room and sensor code of ``third_party/turtlebot3-lime-isaac-sim``.

    PhysX moves the robot. The observation does not read the simulated sensors:
      - LiDAR: ray casting against the room boxes, as in the twin
      - odometry, IMU and landmarks: computed from the true state, with noise
    The camera, LiDAR and IMU of the simulator feed only the ROS 2 graphs (``enable_ros2=True``).
    Needs ``isaacsim``: ``isaac-sim/singularity/`` has a container definition.
    """

    def __init__(
        self,
        headless: bool = True,
        livestream: str = "none",
        enable_ros2: bool = False,
        with_objects: bool = True,
        object_physics: bool = False,
        include_cone: bool = False,
        dt: float = 1.0 / 60.0,
        seed: int = 0,
        imu_gyro_bias: float = 0.08,
    ):
        self.dt = float(dt)
        self.rng = np.random.default_rng(seed)
        self.imu_gyro_bias = float(imu_gyro_bias)
        self.lidar_angles = np.linspace(-math.pi, math.pi, C.LIDAR_SAMPLES, endpoint=False)

        if str(C.UPSTREAM_ISAAC_DIR) not in sys.path:
            sys.path.insert(0, str(C.UPSTREAM_ISAAC_DIR))

        from isaacsim import SimulationApp

        app_cfg = {"headless": headless, "width": 1280, "height": 720}
        self._app = SimulationApp(app_cfg)

        import isaacsim.core.experimental.utils.app as app_utils
        import isaacsim.core.experimental.utils.stage as stage_utils
        from common import graphs, lime, sensors
        from common.scene import add_traffic_cone, build_lime_room
        from isaacsim.core.experimental.prims import Articulation
        from isaacsim.core.simulation_manager import SimulationManager

        self._app_utils = app_utils
        self._stage_utils = stage_utils
        self._lime = lime

        if livestream == "webrtc":
            app_utils.enable_extension("omni.kit.livestream.app")
            self._app.update()

        if enable_ros2:
            graphs.enable_ros2_realtime(self._app, hz=int(round(1.0 / self.dt)))

        stage = stage_utils.create_new_stage(template="empty")
        build_lime_room(stage, with_objects=with_objects, object_physics=object_physics)
        if include_cone:
            add_traffic_cone(stage)
        while stage_utils.is_stage_loading():
            self._app.update()

        self._robot_path = "/World/turtlebot3_lime"
        self._articulation_root = lime.add_lime(self._robot_path)
        self._camera_path = sensors.add_d435_camera(self._robot_path)
        self._lidar_path = sensors.add_lds_lidar(self._robot_path)
        self._imu_path = sensors.add_imu(self._robot_path)

        if enable_ros2:
            graphs.create_clock_graph()
            graphs.create_drive_graph(self._articulation_root)
            graphs.create_odom_tf_joint_states_graph(self._articulation_root)
            graphs.create_camera_graph(self._camera_path)
            graphs.create_lidar_graph(self._lidar_path)
            graphs.create_imu_graph(self._imu_path)

        SimulationManager.setup_simulation(dt=self.dt)
        app_utils.play()
        self._app.update()

        self._robot = Articulation(self._articulation_root)
        self._wheel_idx = self._robot.get_dof_indices(lime.WHEEL_JOINTS)
        self._arm_idx = self._robot.get_dof_indices(lime.ARM_JOINTS)
        self._grip_idx = self._robot.get_dof_indices([lime.GRIPPER_JOINT])
        self._boxes = C.all_room_boxes(include_cone=include_cone)
        self.t = 0.0
        self.odom_pose = np.zeros(3, dtype=np.float64)
        self.odom_twist = np.zeros(2, dtype=np.float64)
        self.prev_v = 0.0

    def reset(
        self,
        pose: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        arm_q: Optional[np.ndarray] = None,
        seed: Optional[int] = None,
    ) -> SimObservation:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        x, y, yaw = pose
        half = 0.5 * yaw
        self._robot.set_world_poses(
            positions=[[x, y, 0.06]],
            orientations=[[math.cos(half), 0.0, 0.0, math.sin(half)]],
        )
        q_arm = C.ARM_HOME if arm_q is None else np.asarray(arm_q, dtype=np.float64)
        self._robot.set_dof_positions([q_arm.tolist()], dof_indices=self._arm_idx)
        self._robot.set_dof_position_targets([q_arm.tolist()], dof_indices=self._arm_idx)
        self._robot.set_dof_velocity_targets([[0.0, 0.0]], dof_indices=self._wheel_idx)
        for _ in range(5):
            self._app.update()
        self.t = 0.0
        self.odom_pose = np.array(pose, dtype=np.float64)
        self.odom_twist = np.zeros(2, dtype=np.float64)
        self.prev_v = 0.0
        return self.get_observation()

    def step(
        self,
        v_cmd: float = 0.0,
        w_cmd: float = 0.0,
        arm_target: Optional[np.ndarray] = None,
        gripper_target: Optional[float] = None,
        substeps: int = 1,
    ) -> SimObservation:
        wl, wr = diff_drive_inverse(v_cmd, w_cmd)
        self._robot.set_dof_velocity_targets([[wl, wr]], dof_indices=self._wheel_idx)
        if arm_target is not None:
            q_ref = np.clip(arm_target, C.ARM_JOINT_LIMITS[:, 0], C.ARM_JOINT_LIMITS[:, 1])
            self._robot.set_dof_position_targets([q_ref.tolist()], dof_indices=self._arm_idx)
        if gripper_target is not None:
            g = float(np.clip(gripper_target, C.GRIPPER_CLOSED, C.GRIPPER_OPEN))
            self._robot.set_dof_position_targets([[g]], dof_indices=self._grip_idx)

        for _ in range(max(1, substeps)):
            self._app.update()
            self.t += self.dt
            vel = self._robot.get_velocities()[0].numpy()[0]
            pos, quat = self._robot.get_world_poses()
            w_, x_, y_, z_ = quat.numpy()[0]
            yaw = math.atan2(2 * (w_ * z_ + x_ * y_), 1 - 2 * (y_ * y_ + z_ * z_))
            v_true = vel[0] * math.cos(yaw) + vel[1] * math.sin(yaw)
            w_true = float(vel[5])
            v_odom = float(v_true) + float(self.rng.normal(0.0, 0.015))
            w_odom = w_true + float(self.rng.normal(0.0, 0.025))
            self.odom_twist[:] = [v_odom, w_odom]
            ym = self.odom_pose[2] + 0.5 * w_odom * self.dt
            self.odom_pose[0] += v_odom * math.cos(ym) * self.dt
            self.odom_pose[1] += v_odom * math.sin(ym) * self.dt
            self.odom_pose[2] = float(wrap_angle(self.odom_pose[2] + w_odom * self.dt))
            self.prev_v = float(v_true)
        return self.get_observation()

    def get_observation(self) -> SimObservation:
        pos, quat = self._robot.get_world_poses()
        p = pos.numpy()[0]
        w_, x_, y_, z_ = quat.numpy()[0]
        yaw = math.atan2(2 * (w_ * z_ + x_ * y_), 1 - 2 * (y_ * y_ + z_ * z_))
        up_z = 1.0 - 2.0 * (x_ * x_ + y_ * y_)
        tilt_deg = math.degrees(math.acos(max(-1.0, min(1.0, float(up_z)))))

        vel = self._robot.get_velocities()[0].numpy()[0]
        v_true = float(vel[0] * math.cos(yaw) + vel[1] * math.sin(yaw))
        w_true = float(vel[5])

        arm_q = self._robot.get_dof_positions(dof_indices=self._arm_idx).numpy()[0].astype(np.float64)
        arm_qd = self._robot.get_dof_velocities(dof_indices=self._arm_idx).numpy()[0].astype(np.float64)
        grip_q = float(self._robot.get_dof_positions(dof_indices=self._grip_idx).numpy()[0, 0])
        ee_pos, ee_rot, _ = arm_fk(arm_q)

        # The scan is always ray casting against the room boxes. The simulated RTX LiDAR is not read.
        world_angles = yaw + self.lidar_angles
        dirs = np.stack([np.cos(world_angles), np.sin(world_angles)], axis=1)
        raw = _ray_aabb_batch(p[:2], dirs, self._boxes, C.LIDAR_HEIGHT, C.LIDAR_MAX_RANGE)
        valid = np.isfinite(raw) & (raw >= C.LIDAR_MIN_RANGE) & (raw <= C.LIDAR_MAX_RANGE)
        lidar = np.where(valid, raw + self.rng.normal(0.0, C.LIDAR_NOISE_STD, size=len(raw)), -1.0).astype(np.float32)

        lm_obs = []
        for lm_id, (lx, ly) in enumerate(C.ROOM_LANDMARKS):
            r = math.hypot(lx - p[0], ly - p[1])
            if C.LIDAR_MIN_RANGE <= r <= C.LIDAR_MAX_RANGE:
                b = float(wrap_angle(math.atan2(ly - p[1], lx - p[0]) - yaw))
                lm_obs.append((lm_id, r + float(self.rng.normal(0.0, 0.04)), float(wrap_angle(b + float(self.rng.normal(0.0, 0.02))))))

        imu_acc = np.array([(v_true - self.prev_v) / max(self.dt, 1e-6), v_true * w_true, C.GRAVITY], dtype=np.float64)
        imu_gyro = np.array([0.0, 0.0, w_true + self.imu_gyro_bias + float(self.rng.normal(0.0, 0.01))], dtype=np.float64)
        return SimObservation(
            t=self.t,
            true_pose=np.array([p[0], p[1], yaw], dtype=np.float64),
            true_twist=np.array([v_true, w_true], dtype=np.float64),
            odom_pose=self.odom_pose.copy(),
            odom_twist=self.odom_twist.copy(),
            imu_acc=imu_acc,
            imu_gyro=imu_gyro,
            lidar_ranges=lidar,
            lidar_angles=self.lidar_angles.copy(),
            arm_q=arm_q,
            arm_qd=arm_qd,
            gripper_q=grip_q,
            ee_pos_base=ee_pos,
            ee_quat_base=rot_to_quat_wxyz(ee_rot),
            collided=False,
            base_tilt_deg=tilt_deg,
            landmark_obs=lm_obs,
        )

    def close(self) -> None:
        self._app_utils.stop()
        self._app.close()


def isaac_sim_available() -> bool:
    """True if the package ``isaacsim`` is installed in this Python environment."""
    import importlib.util

    return importlib.util.find_spec("isaacsim") is not None


def _known_options(cls: type, options: dict) -> dict:
    known = inspect.signature(cls).parameters
    return {k: v for k, v in options.items() if k in known}


def make_backend(backend: str = "auto", **kwargs):
    """Create a backend. ``auto`` takes Isaac Sim if ``isaacsim`` is installed, else the twin.

    Each backend ignores the keyword arguments that its constructor does not have.
    """
    if backend == "auto":
        backend = "isaac" if isaac_sim_available() else "twin"
    if backend == "isaac":
        if not isaac_sim_available():
            raise RuntimeError(
                "Requested --backend isaac, but 'isaacsim' is not installed in this Python env. "
                "Run via Singularity (isaac-sim/singularity/run_isaac.sh) or Slurm (slurms/isaac_lime_sim.sh), "
                "or pass --backend twin for CPU execution."
            )
        return IsaacLimeBackend(**_known_options(IsaacLimeBackend, kwargs))
    if backend == "twin":
        return LimeTwinBackend(**_known_options(LimeTwinBackend, kwargs))
    raise ValueError(f"Unknown backend '{backend}'; expected 'auto', 'twin', or 'isaac'.")
