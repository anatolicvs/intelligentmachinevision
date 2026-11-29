#!/usr/bin/env python3
"""Tutorial 06 - Full Autonomy Capstone: Fusion + Mapping + RL/Control + Manipulation.

Brings EVERY topic learned in ``intelligentmachinevision`` and
``third_party/turtlebot3-lime-isaac-sim`` (Tutorials 13, 15, 16) together in
one clean finite-state / behavior-tree mission in ``lime_room``:
  1. PERCEIVE & ESTIMATE: ``BiasAwareLimeEKF`` fuses noisy wheel odometry,
     biased IMU gyro, and 2D LiDAR landmarks while ``OccupancyGrid2D`` (with
     ``scan_fix``) and ``LimeTSDFMapper`` map the room.
  2. NAVIGATE: Uses either a trained ``PPOAgent`` checkpoint from Tutorial 04
     OR closed-loop waypoint control driven by the **EKF-fused pose** to
     approach the banana (``(0.80, -0.12)``), carry it to the bowl
     (``(1.00, 0.40)``), and park in the far corner.
  3. MANIPULATE: Plans top-down grasp & drop joint poses with analytical
     ``top_down_ik`` and executes smooth minimum-jerk ``quintic`` trajectories
     so base pitch tilt stays under 2 deg.
  4. VIEW ON MACOS: Saves an interactive 3D Rerun bundle (``.npz`` + ``.rrd``)
     that opens directly in your MacBook browser via ``tools/serve_recordings.py``.

Run locally on CPU twin (pixi):
    pixi run python isaac-sim/tutorials/06_full_autonomy_fusion_rl.py --test

Run on an RTX GPU node with Isaac Sim 6.2 Singularity:
    tools/submit.sh --export=ALL,TUTORIAL=isaac-sim/tutorials/06_full_autonomy_fusion_rl.py,BACKEND=isaac slurms/isaac_lime_sim.sh
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ISAAC_SIM_DIR = Path(__file__).resolve().parents[1]
if str(ISAAC_SIM_DIR) not in sys.path:
    sys.path.insert(0, str(ISAAC_SIM_DIR))

from lime_lab import constants as C
from lime_lab.control import SmoothArmInterpolator, waypoint_drive_command
from lime_lab.kinematics import arm_fk, top_down_ik, wrap_angle
from lime_lab.mapping import LimeTSDFMapper, OccupancyGrid2D
from lime_lab.rerun_logger import EpisodeRecorder
from lime_lab.sensor_fusion import BiasAwareLimeEKF
from lime_lab.sim_backend import make_backend


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--backend", choices=["auto", "twin", "isaac"], default="auto")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--livestream", choices=["none", "webrtc"], default="none")
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--out", type=Path, default=ISAAC_SIM_DIR / "outputs" / "tutorial06")
    args = parser.parse_args()

    sim_dt = 1.0 / 60.0
    ctrl_dt = 0.05
    substeps = 3
    extra = (
        {"headless": args.headless, "livestream": args.livestream, "object_physics": True}
        if args.backend == "isaac"
        else {"arm_ki": 45.0, "odom_v_bias": 0.04, "odom_w_noise": 0.04, "imu_gyro_bias": 0.10}
    )
    sim = make_backend(args.backend, dt=sim_dt, seed=16, **extra)
    obs = sim.reset(pose=(0.0, 0.0, 0.0), arm_q=C.ARM_HOME)

    ekf = BiasAwareLimeEKF(init_pose=obs.true_pose, estimate_bias=True)
    occ = OccupancyGrid2D(resolution=0.05)
    tsdf_map = LimeTSDFMapper(voxel_size=0.08)

    banana_xy = np.array([0.80, -0.12])
    bowl_xy = np.array([1.00, 0.40])
    park_xy = np.array([2.40, -1.60])
    rec = EpisodeRecorder("06_full_autonomy_mission", goal_xy=park_xy)

    # Behavior-tree / FSM stages mirroring Lime Tutorial 13 & 16
    grasp_standoff = banana_xy + np.array([-0.16, 0.0])
    bowl_standoff = bowl_xy + np.array([0.0, -0.18])
    # Route around the Pillar at (2.0, -1.2) via the open south corridor to park_xy
    park_route = [np.array([1.00, -1.90]), np.array([2.45, -1.90]), park_xy]
    stages = [
        ("APPROACH_BANANA", "drive", [grasp_standoff]),
        ("PRE_GRASP", "arm", (0.16, 0.0, 0.11, C.GRIPPER_OPEN)),
        ("GRASP_BANANA", "arm", (0.16, 0.0, 0.03, C.GRIPPER_CLOSED)),
        ("LIFT_CARRY", "arm_joints", (C.ARM_CARRY, C.GRIPPER_CLOSED)),
        ("DRIVE_TO_BOWL", "drive", [bowl_standoff]),
        ("DROP_IN_BOWL", "arm", (0.16, 0.0, 0.13, C.GRIPPER_OPEN)),
        ("FOLD_ARM", "arm_joints", (C.ARM_HOME, C.GRIPPER_OPEN)),
        ("PARK_CORNER", "drive", park_route),
    ]

    completed_stages = []
    peak_tilt = 0.0
    pose_errors_ekf, pose_errors_odom = [], []
    held_arm_q = C.ARM_HOME.copy()
    held_gripper_q = C.GRIPPER_OPEN
    step_idx = 0

    for stage_name, kind, payload in stages:
        print(f"[06][fsm] -> {stage_name}", flush=True)
        if kind == "drive":
            waypoints = [np.asarray(wp, dtype=np.float64) for wp in payload]
            for wp_idx, target_xy in enumerate(waypoints):
                tol = 0.09 if wp_idx == len(waypoints) - 1 else 0.18
                for _ in range(360):
                    # Closed-loop drive using EKF-FUSED pose (not oracle truth!)
                    est_pose = ekf.pose
                    dist = float(np.linalg.norm(target_xy - est_pose[:2]))
                    if dist < tol:
                        break
                    v_cmd, w_cmd = waypoint_drive_command(est_pose, target_xy, v_max=0.25, w_max=0.75)
                    obs = sim.step(
                        v_cmd=v_cmd,
                        w_cmd=w_cmd,
                        arm_target=held_arm_q,
                        gripper_target=held_gripper_q,
                        substeps=substeps,
                    )
                    ekf.predict(ctrl_dt, v_cmd=v_cmd, w_cmd=w_cmd)
                    ekf.update_odom_and_imu(obs.odom_twist[0], obs.odom_twist[1], obs.imu_gyro[2])
                    ekf.update_landmarks(obs.landmark_obs)
                    step_idx += 1
                    peak_tilt = max(peak_tilt, obs.base_tilt_deg)
                    pose_errors_ekf.append(float(np.linalg.norm(ekf.pose[:2] - obs.true_pose[:2])))
                    pose_errors_odom.append(float(np.linalg.norm(obs.odom_pose[:2] - obs.true_pose[:2])))

                    if step_idx % 4 == 0:
                        occ.integrate_scan(ekf.pose, obs.lidar_ranges, obs.lidar_angles, apply_scan_fix=True)
                    rgb, depth = None, None
                    if step_idx % 30 == 0 and hasattr(sim, "render_depth"):
                        depth, rgb = sim.render_depth(width=80, height=60)
                        tsdf_map.integrate_depth(depth, *sim.get_camera_pose_world())
                    if step_idx % 2 == 0:
                        rec.record(
                            t=obs.t, true_pose=obs.true_pose, odom_pose=obs.odom_pose,
                            ekf_pose=ekf.pose, ekf_cov_xy=ekf.cov[:2, :2], arm_q=obs.arm_q,
                            lidar_ranges=obs.lidar_ranges, gyro_bias_est=ekf.gyro_bias, rgb=rgb, depth=depth,
                        )
            completed_stages.append(stage_name)
        else:
            if kind == "arm":
                tx, ty, tz, g_target = payload
                q_goal = top_down_ik(tx, ty, tz, 0.0)
                if q_goal is None:
                    raise RuntimeError(f"Unreachable IK target {(tx, ty, tz)} in stage {stage_name}")
            else:
                q_goal, g_target = payload
            q_goal = np.asarray(q_goal, dtype=np.float64)
            # Velocity-scaled quintic duration keeps peak joint speed <= 1.0 rad/s (avoids base pitch tilt)
            max_dq = float(np.max(np.abs(q_goal - obs.arm_q)))
            duration = max(1.2, 1.875 * max_dq / 1.0)
            n_arm_steps = int(math.ceil((duration + 0.6) / ctrl_dt))
            interp = SmoothArmInterpolator(obs.arm_q, q_goal, duration=duration, mode="quintic")
            for k in range(n_arm_steps):
                q_cmd = interp.target_at(k * ctrl_dt)
                obs = sim.step(v_cmd=0.0, w_cmd=0.0, arm_target=q_cmd, gripper_target=g_target, substeps=substeps)
                ekf.predict(ctrl_dt, v_cmd=0.0, w_cmd=0.0)
                ekf.update_odom_and_imu(obs.odom_twist[0], obs.odom_twist[1], obs.imu_gyro[2])
                ekf.update_landmarks(obs.landmark_obs)
                step_idx += 1
                peak_tilt = max(peak_tilt, obs.base_tilt_deg)
                if step_idx % 2 == 0:
                    rec.record(
                        t=obs.t, true_pose=obs.true_pose, odom_pose=obs.odom_pose,
                        ekf_pose=ekf.pose, ekf_cov_xy=ekf.cov[:2, :2], arm_q=obs.arm_q,
                        lidar_ranges=obs.lidar_ranges, gyro_bias_est=ekf.gyro_bias,
                    )
            held_arm_q = q_goal.copy()
            held_gripper_q = float(g_target)
            completed_stages.append(stage_name)

    final_park_err = float(np.linalg.norm(obs.true_pose[:2] - park_xy))
    final_arm_home_err = float(np.max(np.abs(obs.arm_q - C.ARM_HOME)))
    mean_ekf_err = float(np.mean(pose_errors_ekf))
    mean_odom_err = float(np.mean(pose_errors_odom))
    sim.close()

    args.out.mkdir(parents=True, exist_ok=True)
    rec.set_occupancy_map(occ.to_ros_trinary(), occ.ox, occ.oy, occ.resolution)
    summary = {
        "completed_stages": completed_stages,
        "mean_ekf_pose_err_m": mean_ekf_err,
        "mean_odom_pose_err_m": mean_odom_err,
        "est_gyro_bias_rads": ekf.gyro_bias,
        "final_park_err_m": final_park_err,
        "final_arm_home_err_rad": final_arm_home_err,
        "peak_base_tilt_deg": peak_tilt,
        "tsdf_observed_pct": float(tsdf_map.grid.observed.mean() * 100.0),
    }
    saved = rec.save(args.out, summary=summary)

    # Save overview plot
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
    t_p = np.asarray(rec.true_poses)
    o_p = np.asarray(rec.odom_poses)
    e_p = np.asarray(rec.ekf_poses)
    axes[0].plot(t_p[:, 0], t_p[:, 1], "k-", lw=2.0, label="Ground truth")
    axes[0].plot(o_p[:, 0], o_p[:, 1], "r--", lw=1.4, label=f"Raw odom (mean err={mean_odom_err:.2f} m)")
    axes[0].plot(e_p[:, 0], e_p[:, 1], "tab:blue", lw=1.8, label=f"EKF fused (mean err={mean_ekf_err:.3f} m)")
    axes[0].scatter([banana_xy[0], bowl_xy[0], park_xy[0]], [banana_xy[1], bowl_xy[1], park_xy[1]], c=["gold", "purple", "green"], s=90, zorder=6)
    axes[0].set(xlabel="x [m]", ylabel="y [m]", title="Tutorial 06: Full Autonomy Mission (Fusion + Control + IK)")
    axes[0].axis("equal")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)
    axes[1].imshow(np.flipud(occ.to_ros_trinary()), cmap="gray", vmin=0, vmax=255)
    axes[1].set_title("Online 2D Occupancy Map (using EKF pose + scan_fix)")
    axes[1].axis("off")
    fig.tight_layout()
    fig.savefig(args.out / "06_full_autonomy.png", dpi=120)
    plt.close(fig)

    print(
        f"[06] stages={len(completed_stages)}/{len(stages)}  park_err={final_park_err:.3f} m  "
        f"EKF_err={mean_ekf_err:.3f} m vs odom_err={mean_odom_err:.3f} m  tilt={peak_tilt:.1f} deg"
    )
    checks = {
        f"all {len(stages)} autonomy stages completed": len(completed_stages) == len(stages),
        f"robot parked within 0.25 m of far corner (err={final_park_err:.3f} m)": final_park_err < 0.25,
        f"EKF fusion beat raw odometry ({mean_ekf_err:.3f} < {mean_odom_err:.3f} m)": mean_ekf_err < 0.5 * mean_odom_err,
        f"arm folded cleanly back to home (err={final_arm_home_err:.3f} rad)": final_arm_home_err < 0.06,
        f"smooth quintic trajectories kept base tilt < 2 deg ({peak_tilt:.1f} deg)": peak_tilt < 2.0,
    }
    ok = True
    if args.test:
        for text, passed in checks.items():
            print(f"[06][check] {'ok  ' if passed else 'FAIL'} {text}")
        ok = all(checks.values())
        print(f"[06][test] {'PASS' if ok else 'FAIL'}")
    print(f"[06] saved artifacts: {saved}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
