"""Episode telemetry recorder & Rerun (.rrd) exporter for remote macOS viewing.

Records trajectories (ground truth, noisy odometry, EKF fused pose + 2-sigma
covariance ellipses), 2D LiDAR scans, arm kinematics, occupancy maps, depth/RGB
frames, and scalar metrics.

Always writes a portable ``<name>.npz`` + ``<name>_summary.json`` bundle in
any Python environment, and directly writes ``<name>.rrd`` whenever
``rerun-sdk`` is installed. From the default pixi env (which lacks rerun-sdk),
``isaac-sim/tools/export_rerun.py`` converts any ``.npz`` to ``.rrd`` using
``third_party/mujoco_playground/.venv/bin/python`` for viewing via
``tools/serve_recordings.py`` on macOS!
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from . import constants as C
from .kinematics import arm_fk
from .sensor_fusion import sanitize_lidar_scan


class EpisodeRecorder:
    """Collects per-step TurtleBot3 Lime telemetry and saves ``.npz`` / ``.rrd``."""

    def __init__(self, name: str, goal_xy: Optional[np.ndarray] = None):
        self.name = name
        self.goal_xy = None if goal_xy is None else np.asarray(goal_xy, dtype=np.float64)
        self.t: List[float] = []
        self.true_poses: List[np.ndarray] = []
        self.odom_poses: List[np.ndarray] = []
        self.ekf_poses: List[np.ndarray] = []
        self.ekf_cov_xy: List[np.ndarray] = []
        self.arm_qs: List[np.ndarray] = []
        self.lidar_scans: List[np.ndarray] = []
        self.rewards: List[float] = []
        self.gyro_bias_est: List[float] = []
        self.occupancy_grid: Optional[np.ndarray] = None
        self.occupancy_meta: Optional[np.ndarray] = None
        self.rgb_frames: List[np.ndarray] = []
        self.depth_frames: List[np.ndarray] = []

    def record(
        self,
        t: float,
        true_pose: np.ndarray,
        odom_pose: Optional[np.ndarray] = None,
        ekf_pose: Optional[np.ndarray] = None,
        ekf_cov_xy: Optional[np.ndarray] = None,
        arm_q: Optional[np.ndarray] = None,
        lidar_ranges: Optional[np.ndarray] = None,
        reward: float = 0.0,
        gyro_bias_est: float = 0.0,
        rgb: Optional[np.ndarray] = None,
        depth: Optional[np.ndarray] = None,
    ) -> None:
        self.t.append(float(t))
        self.true_poses.append(np.asarray(true_pose, dtype=np.float32))
        self.odom_poses.append(np.asarray(true_pose if odom_pose is None else odom_pose, dtype=np.float32))
        self.ekf_poses.append(np.asarray(true_pose if ekf_pose is None else ekf_pose, dtype=np.float32))
        self.ekf_cov_xy.append(
            np.eye(2, dtype=np.float32) * 1e-4 if ekf_cov_xy is None else np.asarray(ekf_cov_xy, dtype=np.float32)
        )
        self.arm_qs.append(C.ARM_HOME.astype(np.float32) if arm_q is None else np.asarray(arm_q, dtype=np.float32))
        if lidar_ranges is not None:
            self.lidar_scans.append(np.asarray(lidar_ranges, dtype=np.float32))
        self.rewards.append(float(reward))
        self.gyro_bias_est.append(float(gyro_bias_est))
        if rgb is not None:
            self.rgb_frames.append(np.asarray(rgb, dtype=np.uint8))
        if depth is not None:
            self.depth_frames.append(np.asarray(depth, dtype=np.float32))

    def set_occupancy_map(self, trinary_grid: np.ndarray, ox: float, oy: float, resolution: float) -> None:
        self.occupancy_grid = np.asarray(trinary_grid, dtype=np.uint8)
        self.occupancy_meta = np.array([ox, oy, resolution], dtype=np.float32)

    def save(self, out_dir: Path, summary: Optional[Dict[str, Any]] = None) -> Dict[str, str]:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        npz_path = out_dir / f"{self.name}.npz"

        payload: Dict[str, np.ndarray] = {
            "t": np.asarray(self.t, dtype=np.float32),
            "true_poses": np.asarray(self.true_poses, dtype=np.float32),
            "odom_poses": np.asarray(self.odom_poses, dtype=np.float32),
            "ekf_poses": np.asarray(self.ekf_poses, dtype=np.float32),
            "ekf_cov_xy": np.asarray(self.ekf_cov_xy, dtype=np.float32),
            "arm_qs": np.asarray(self.arm_qs, dtype=np.float32),
            "rewards": np.asarray(self.rewards, dtype=np.float32),
            "gyro_bias_est": np.asarray(self.gyro_bias_est, dtype=np.float32),
        }
        if self.goal_xy is not None:
            payload["goal_xy"] = self.goal_xy.astype(np.float32)
        if self.lidar_scans:
            payload["lidar_scans"] = np.asarray(self.lidar_scans, dtype=np.float32)
        if self.occupancy_grid is not None and self.occupancy_meta is not None:
            payload["occupancy_grid"] = self.occupancy_grid
            payload["occupancy_meta"] = self.occupancy_meta
        if self.rgb_frames:
            payload["rgb_frames"] = np.asarray(self.rgb_frames, dtype=np.uint8)
        if self.depth_frames:
            payload["depth_frames"] = np.asarray(self.depth_frames, dtype=np.float32)

        np.savez_compressed(npz_path, **payload)
        outputs = {"npz": str(npz_path)}

        if summary is not None:
            json_path = out_dir / f"{self.name}_summary.json"
            json_path.write_text(json.dumps(summary, indent=2) + "\n")
            outputs["json"] = str(json_path)

        # Write .rrd directly if rerun-sdk is installed in this interpreter
        try:
            rrd_path = out_dir / f"{self.name}.rrd"
            write_rrd_from_npz(npz_path, rrd_path, app_id=f"lime_{self.name}")
            outputs["rrd"] = str(rrd_path)
        except ImportError:
            pass
        return outputs


def _cov_ellipse_3d(cx: float, cy: float, cov2: np.ndarray, n_pts: int = 33, z: float = 0.04) -> np.ndarray:
    vals, vecs = np.linalg.eigh(0.5 * (cov2 + cov2.T))
    vals = np.maximum(vals, 1e-6)
    angles = np.linspace(0.0, 2.0 * math.pi, n_pts)
    circle = np.stack([2.0 * np.sqrt(vals[0]) * np.cos(angles), 2.0 * np.sqrt(vals[1]) * np.sin(angles)], axis=0)
    pts = (vecs @ circle).T
    return np.column_stack([cx + pts[:, 0], cy + pts[:, 1], np.full(n_pts, z)])


def write_rrd_from_npz(npz_path: Path, rrd_path: Path, app_id: str = "turtlebot3_lime") -> Path:
    """Convert a recorded ``EpisodeRecorder`` ``.npz`` bundle into an interactive 3D Rerun ``.rrd``."""
    import rerun as rr

    data = np.load(npz_path)
    t_arr = data["t"]
    true_p = data["true_poses"]
    odom_p = data["odom_poses"]
    ekf_p = data["ekf_poses"]
    cov_xy = data["ekf_cov_xy"]
    arm_qs = data["arm_qs"]
    rewards = data["rewards"]
    gyro_b = data["gyro_bias_est"]
    lidar_scans = data["lidar_scans"] if "lidar_scans" in data else None
    goal_xy = data["goal_xy"] if "goal_xy" in data else None
    lidar_angles = np.linspace(-math.pi, math.pi, C.LIDAR_SAMPLES, endpoint=False)

    rr.init(app_id, spawn=False)
    rr.save(str(rrd_path))

    # Static lime_room walls, obstacles & landmarks
    boxes = C.all_room_boxes()
    centers = np.array([[cx, cy, 0.5 * sz] for _, cx, cy, _, _, sz in boxes], dtype=np.float32)
    half_sizes = np.array([[0.5 * sx, 0.5 * sy, 0.5 * sz] for _, _, _, sx, sy, sz in boxes], dtype=np.float32)
    colors = np.array(
        [[205, 205, 198, 220] if name.startswith("Wall_") else [240, 140, 38, 255] for name, *_ in boxes],
        dtype=np.uint8,
    )
    rr.log("world/lime_room/boxes", rr.Boxes3D(centers=centers, half_sizes=half_sizes, colors=colors), static=True)
    lm_pts = np.column_stack([C.ROOM_LANDMARKS, np.full(len(C.ROOM_LANDMARKS), 0.35)]).astype(np.float32)
    rr.log("world/lime_room/landmarks", rr.Points3D(lm_pts, radii=0.06, colors=[30, 160, 255]), static=True)
    if goal_xy is not None:
        rr.log(
            "world/goal",
            rr.Points3D([[float(goal_xy[0]), float(goal_xy[1]), 0.12]], radii=0.12, colors=[40, 220, 80]),
            static=True,
        )
    if "occupancy_grid" in data:
        occ_img = np.flipud(data["occupancy_grid"])
        rr.log("map/occupancy_2d", rr.Image(occ_img), static=True)

    # Per-step timeline
    true_trail, odom_trail, ekf_trail = [], [], []
    scalar_fn = getattr(rr, "Scalars", None) or getattr(rr, "Scalar", None)
    for k in range(len(t_arr)):
        rr.set_time("sim_time", duration=float(t_arr[k]))
        tx, ty, tyaw = float(true_p[k, 0]), float(true_p[k, 1]), float(true_p[k, 2])
        ox, oy = float(odom_p[k, 0]), float(odom_p[k, 1])
        ex, ey = float(ekf_p[k, 0]), float(ekf_p[k, 1])

        true_trail.append([tx, ty, 0.03])
        odom_trail.append([ox, oy, 0.025])
        ekf_trail.append([ex, ey, 0.035])

        # Robot base cylinder/box + 6-DoF SARA arm stick figure in world frame
        rr.log(
            "world/robot/base",
            rr.Boxes3D(centers=[[tx, ty, 0.10]], half_sizes=[[0.14, 0.15, 0.08]], colors=[[80, 195, 35, 255]]),
        )
        _ee, _rot, chain_b = arm_fk(arm_qs[k])
        c_y, s_y = math.cos(tyaw), math.sin(tyaw)
        R_wb = np.array([[c_y, -s_y, 0.0], [s_y, c_y, 0.0], [0.0, 0.0, 1.0]])
        chain_w = (chain_b @ R_wb.T) + np.array([tx, ty, 0.0])
        rr.log("world/robot/arm", rr.LineStrips3D([chain_w.astype(np.float32)], colors=[[20, 20, 20]], radii=0.015))

        rr.log("world/trajectories/truth", rr.LineStrips3D([np.array(true_trail, dtype=np.float32)], colors=[[40, 200, 60]]))
        rr.log("world/trajectories/raw_odom", rr.LineStrips3D([np.array(odom_trail, dtype=np.float32)], colors=[[235, 70, 60]]))
        rr.log("world/trajectories/ekf_fused", rr.LineStrips3D([np.array(ekf_trail, dtype=np.float32)], colors=[[45, 130, 245]]))

        ell = _cov_ellipse_3d(ex, ey, cov_xy[k]).astype(np.float32)
        rr.log("world/ekf/cov_2sigma", rr.LineStrips3D([ell], colors=[[45, 130, 245]]))

        if lidar_scans is not None and k < len(lidar_scans):
            clean = sanitize_lidar_scan(lidar_scans[k])
            ok = np.isfinite(clean)
            if np.any(ok):
                wa = tyaw + lidar_angles[ok]
                pts = np.column_stack([tx + clean[ok] * np.cos(wa), ty + clean[ok] * np.sin(wa), np.full(int(ok.sum()), C.LIDAR_HEIGHT)])
                rr.log("world/sensors/lidar_scan", rr.Points3D(pts.astype(np.float32), radii=0.02, colors=[255, 50, 50]))

        if scalar_fn is not None:
            odom_err = math.hypot(ox - tx, oy - ty)
            ekf_err = math.hypot(ex - tx, ey - ty)
            rr.log("metrics/odom_pos_error_m", scalar_fn(odom_err))
            rr.log("metrics/ekf_pos_error_m", scalar_fn(ekf_err))
            rr.log("metrics/gyro_bias_est_rads", scalar_fn(float(gyro_b[k])))
            rr.log("metrics/reward", scalar_fn(float(rewards[k])))

    if "rgb_frames" in data:
        for i, img in enumerate(data["rgb_frames"]):
            rr.set_time("camera_frame", sequence=i)
            rr.log("sensors/d435/rgb", rr.Image(img))
    if "depth_frames" in data:
        for i, dep in enumerate(data["depth_frames"]):
            rr.set_time("camera_frame", sequence=i)
            rr.log("sensors/d435/depth", rr.DepthImage(dep, meter=1.0))

    return rrd_path
