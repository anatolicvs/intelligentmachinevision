#!/usr/bin/env python3
"""Tutorial 03 - 2D LiDAR SLAM (``scan_fix``), EKF-SLAM & 3D D435 TSDF Mapping.

Transfers:
  - Lime Tutorials 08, 09, 11 & 14:
    Isaac Sim's RTX LiDAR ``-1.0`` no-return pitfall vs REP-117 ``scan_fix``
    (``-1.0 -> +inf``), driving the ``SLAM_TOUR_ROUTE`` in ``lime_room``, and
    grading the resulting occupancy grid against ground truth (precision/recall).
  - PoRA Ch. 14 (``pora_solutions/_notes/ch14-ekf-slam.md``):
    Joint pose + unknown-landmark 2D EKF-SLAM.
  - ``fundamentals/tsdf_mapping/`` (``tsdf.py``, ``esdf.py``):
    3D projective TSDF + ESDF clearance mapping from RealSense D435 depth views.

Run locally on CPU twin (pixi):
    pixi run python isaac-sim/tutorials/03_lidar_slam_and_tsdf_map.py --test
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
from lime_lab.control import waypoint_drive_command
from lime_lab.mapping import (
    LimeTSDFMapper,
    OccupancyGrid2D,
    build_ground_truth_grid,
    compare_maps,
    evaluate_scan_phantom_hits,
)
from lime_lab.rerun_logger import EpisodeRecorder
from lime_lab.sensor_fusion import LimeEKFSLAM
from lime_lab.sim_backend import make_backend


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--backend", choices=["auto", "twin", "isaac"], default="auto")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--livestream", choices=["none", "webrtc"], default="none")
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--out", type=Path, default=ISAAC_SIM_DIR / "outputs" / "tutorial03")
    args = parser.parse_args()

    sim_dt = 1.0 / 60.0
    ctrl_dt = 0.10
    substeps = 6
    extra = {"headless": args.headless, "livestream": args.livestream} if args.backend == "isaac" else {
        "emit_isaac_neg_one": True,
        "odom_v_noise": 0.015,
        "odom_w_noise": 0.02,
    }
    sim = make_backend(args.backend, dt=sim_dt, seed=14, **extra)
    obs = sim.reset(pose=(0.0, 0.0, 0.0))

    t_occ, t_free, t_ox, t_oy, t_res = build_ground_truth_grid(resolution=0.05)
    grid_meta = (t_ox, t_oy, t_res)

    grid_raw = OccupancyGrid2D(resolution=0.05)    # WITHOUT scan_fix (-1.0 creates phantom walls!)
    grid_fixed = OccupancyGrid2D(resolution=0.05)  # WITH scan_fix (-1.0 -> +inf)
    single_raw = OccupancyGrid2D(resolution=0.05)
    single_fixed = OccupancyGrid2D(resolution=0.05)
    first_scan_eval_raw = None
    first_scan_pose = None
    raw_true_hits = 0
    raw_total_hits = 0
    fix_true_hits = 0
    fix_total_hits = 0

    ekf_slam = LimeEKFSLAM(num_landmarks=len(C.ROOM_LANDMARKS), init_pose=obs.true_pose)
    tsdf_mapper = LimeTSDFMapper(voxel_size=0.08)

    rec = EpisodeRecorder("03_slam_and_tsdf")
    route = list(C.SLAM_TOUR_ROUTE)
    leg = 0
    depth_views = 0

    for step in range(950):
        goal = route[leg]
        if math.hypot(goal[0] - obs.true_pose[0], goal[1] - obs.true_pose[1]) < 0.22:
            leg += 1
            if leg >= len(route):
                break
            goal = route[leg]
        v_cmd, w_cmd = waypoint_drive_command(obs.true_pose, goal, v_max=0.25, w_max=0.55)
        obs = sim.step(v_cmd=v_cmd, w_cmd=w_cmd, substeps=substeps)

        ekf_slam.predict(obs.odom_twist[0], obs.odom_twist[1], ctrl_dt)
        ekf_slam.update(obs.landmark_obs)

        # Integrate 2D LiDAR at ~5 Hz (every 2 control steps)
        if step % 2 == 0:
            grid_raw.integrate_scan(obs.true_pose, obs.lidar_ranges, obs.lidar_angles, apply_scan_fix=False)
            grid_fixed.integrate_scan(obs.true_pose, obs.lidar_ranges, obs.lidar_angles, apply_scan_fix=True)

            ev_raw = evaluate_scan_phantom_hits(
                obs.true_pose, obs.lidar_ranges, obs.lidar_angles, t_occ, grid_meta, apply_scan_fix=False
            )
            ev_fix = evaluate_scan_phantom_hits(
                obs.true_pose, obs.lidar_ranges, obs.lidar_angles, t_occ, grid_meta, apply_scan_fix=True
            )
            raw_true_hits += ev_raw["true_wall_hits"]
            raw_total_hits += ev_raw["total_hits"]
            fix_true_hits += ev_fix["true_wall_hits"]
            fix_total_hits += ev_fix["total_hits"]

            if step == 0:
                single_raw.integrate_scan(obs.true_pose, obs.lidar_ranges, obs.lidar_angles, apply_scan_fix=False)
                single_fixed.integrate_scan(obs.true_pose, obs.lidar_ranges, obs.lidar_angles, apply_scan_fix=True)
                first_scan_eval_raw = ev_raw
                first_scan_pose = obs.true_pose.copy()

        # Fuse RealSense D435 depth views into 3D TSDF (every 25 steps on twin)
        rgb, depth = None, None
        if step % 25 == 0 and hasattr(sim, "render_depth"):
            depth, rgb = sim.render_depth(width=80, height=60, max_depth=4.0)
            cam_pos, cam_rot = sim.get_camera_pose_world()
            tsdf_mapper.integrate_depth(depth, cam_pos, cam_rot)
            depth_views += 1

        if step % 3 == 0:
            rec.record(
                t=obs.t,
                true_pose=obs.true_pose,
                odom_pose=obs.odom_pose,
                ekf_pose=ekf_slam.robot_pose,
                ekf_cov_xy=ekf_slam.cov[:2, :2],
                arm_q=obs.arm_q,
                lidar_ranges=obs.lidar_ranges,
                rgb=rgb,
                depth=depth,
            )

    sim.close()

    # Grade single-scan & full-tour 2D maps against lime_room ground truth (Tutorial 14 compare_maps!)
    single_prec_raw, _ = compare_maps(
        single_raw.occupied_mask, single_raw.ox, single_raw.oy, single_raw.resolution, t_occ, t_free, t_ox, t_oy, t_res
    )
    single_prec_fix, _ = compare_maps(
        single_fixed.occupied_mask, single_fixed.ox, single_fixed.oy, single_fixed.resolution, t_occ, t_free, t_ox, t_oy, t_res
    )
    prec_raw, rec_raw = compare_maps(
        grid_raw.occupied_mask, grid_raw.ox, grid_raw.oy, grid_raw.resolution, t_occ, t_free, t_ox, t_oy, t_res
    )
    prec_fix, rec_fix = compare_maps(
        grid_fixed.occupied_mask, grid_fixed.ox, grid_fixed.oy, grid_fixed.resolution, t_occ, t_free, t_ox, t_oy, t_res
    )
    scan_hit_prec_raw = float(raw_true_hits / raw_total_hits) if raw_total_hits > 0 else 0.0
    scan_hit_prec_fix = float(fix_true_hits / fix_total_hits) if fix_total_hits > 0 else 0.0

    # Grade EKF-SLAM landmark localization accuracy
    seen_mask = ekf_slam.seen
    lm_err_m = float(
        np.mean(np.linalg.norm(ekf_slam.landmark_estimates[seen_mask] - C.ROOM_LANDMARKS[seen_mask], axis=1))
    ) if np.any(seen_mask) else 99.0

    # Compute 3D ESDF from fused TSDF and query obstacle vs free-space clearance
    esdf_field = tsdf_mapper.compute_esdf()
    tsdf_obs_pct = float(tsdf_mapper.grid.observed.mean() * 100.0)
    # Query clearance at room center (free) vs near Pillar at (2.0, -1.2)
    q_pts = np.array([[0.5, 0.0, 0.25], [2.0, -1.2, 0.25]], dtype=np.float64)
    clearances = tsdf_mapper.query_clearance(esdf_field, q_pts)

    # Save figure + Rerun bundle
    args.out.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(14.8, 4.6))
    axes[0].imshow(np.flipud(single_raw.to_ros_trinary()), cmap="gray", vmin=0, vmax=255)
    if first_scan_eval_raw is not None:
        phantom_xy = first_scan_eval_raw["hit_xy"][first_scan_eval_raw["phantom_mask"]]
        if len(phantom_xy) > 0:
            p_cols = (phantom_xy[:, 0] - single_raw.ox) / single_raw.resolution
            p_rows = single_raw.height - 1.0 - (phantom_xy[:, 1] - single_raw.oy) / single_raw.resolution
            axes[0].scatter(p_cols, p_rows, s=12, c="red", label="-1.0 phantom hits")
        if first_scan_pose is not None:
            r_col = (first_scan_pose[0] - single_raw.ox) / single_raw.resolution
            r_row = single_raw.height - 1.0 - (first_scan_pose[1] - single_raw.oy) / single_raw.resolution
            axes[0].scatter([r_col], [r_row], s=45, c="tab:blue", marker="^", label="robot pose")
        axes[0].legend(loc="lower right", fontsize=8)
    axes[0].set_title(
        f"Single-scan RAW /scan (-1.0)\n"
        f"1-scan prec={single_prec_raw:.1%}, tour hit prec={scan_hit_prec_raw:.1%}\n"
        f"({grid_raw.phantom_hit_count:,} phantom hits, {grid_raw.phantom_fraction:.1%})"
    )
    axes[1].imshow(np.flipud(grid_fixed.to_ros_trinary()), cmap="gray", vmin=0, vmax=255)
    axes[1].set_title(
        f"Accumulated /scan_fixed (-1.0 -> +inf)\n"
        f"map prec={prec_fix:.1%}, rec={rec_fix:.1%}\n"
        f"(tour hit prec={scan_hit_prec_fix:.1%}, 0 phantom hits)"
    )
    z_slice = esdf_field[:, :, min(3, esdf_field.shape[2] - 1)].T
    im = axes[2].imshow(np.flipud(z_slice), cmap="viridis")
    axes[2].set_title(f"3D D435 TSDF -> ESDF slice\n({depth_views} views, {tsdf_obs_pct:.0f}% voxels)")
    fig.colorbar(im, ax=axes[2], fraction=0.045, label="clearance [m]")
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(args.out / "03_slam_and_tsdf.png", dpi=120)
    plt.close(fig)

    rec.set_occupancy_map(grid_fixed.to_ros_trinary(), grid_fixed.ox, grid_fixed.oy, grid_fixed.resolution)
    summary = {
        "raw_phantom_hits": int(grid_raw.phantom_hit_count),
        "fixed_phantom_hits": int(grid_fixed.phantom_hit_count),
        "raw_phantom_fraction": grid_raw.phantom_fraction,
        "raw_scan_hit_precision": scan_hit_prec_raw,
        "fixed_scan_hit_precision": scan_hit_prec_fix,
        "single_scan_raw_precision": single_prec_raw,
        "single_scan_fixed_precision": single_prec_fix,
        "raw_scan_precision": prec_raw,
        "raw_scan_recall": rec_raw,
        "fixed_scan_precision": prec_fix,
        "fixed_scan_recall": rec_fix,
        "ekf_slam_landmarks_seen": int(seen_mask.sum()),
        "ekf_slam_mean_landmark_err_m": lm_err_m,
        "tsdf_depth_views": depth_views,
        "tsdf_observed_pct": tsdf_obs_pct,
        "esdf_free_center_m": float(clearances[0]),
        "esdf_pillar_m": float(clearances[1]),
    }
    rec.save(args.out, summary=summary)

    print(
        f"[03] Scan-hit RAW (-1.0): phantom_hits={grid_raw.phantom_hit_count} ({grid_raw.phantom_fraction:.1%}), "
        f"hit_precision={scan_hit_prec_raw:.1%}, 1-scan_map_prec={single_prec_raw:.1%}"
    )
    print(
        f"[03] Scan-hit FIX (+inf): phantom_hits={grid_fixed.phantom_hit_count} ({grid_fixed.phantom_fraction:.1%}), "
        f"hit_precision={scan_hit_prec_fix:.1%}, 1-scan_map_prec={single_prec_fix:.1%}"
    )
    print(f"[03] 2D Map RAW (-1.0):   precision={prec_raw:.1%}, recall={rec_raw:.1%}")
    print(f"[03] 2D Map FIXED (+inf): precision={prec_fix:.1%}, recall={rec_fix:.1%}")
    print(f"[03] EKF-SLAM: {int(seen_mask.sum())}/{len(C.ROOM_LANDMARKS)} landmarks mapped, mean error={lm_err_m:.3f} m")
    print(f"[03] 3D TSDF/ESDF: {depth_views} depth views, {tsdf_obs_pct:.1f}% voxels observed, "
          f"center clearance={clearances[0]:.2f} m vs pillar={clearances[1]:.2f} m")

    checks = {
        f"raw -1.0 scans inject phantom interior hits ({grid_raw.phantom_hit_count}) and scan_fix eliminates them ({grid_fixed.phantom_hit_count})": (
            grid_raw.phantom_hit_count >= 1000 and grid_fixed.phantom_hit_count == 0
        ),
        f"scan_fix dramatically improves scan-hit precision ({scan_hit_prec_fix:.1%} > {scan_hit_prec_raw:.1%})": (
            scan_hit_prec_fix > scan_hit_prec_raw + 0.15 and scan_hit_prec_fix >= 0.95
        ),
        f"single-scan map precision degraded by -1.0 phantom wall ({single_prec_fix:.1%} > {single_prec_raw:.1%})": (
            single_prec_fix > single_prec_raw + 0.05
        ),
        f"scan_fix map precision >= 92% ({prec_fix:.1%})": prec_fix >= 0.92,
        f"scan_fix map recall >= 85% ({rec_fix:.1%})": rec_fix >= 0.85,
        f"EKF-SLAM mapped >= 5 landmarks with error < 0.25 m ({lm_err_m:.3f} m)": int(seen_mask.sum()) >= 5 and lm_err_m < 0.25,
        f"3D TSDF fused D435 depth views ({tsdf_obs_pct:.1f}% voxels)": depth_views >= 5 and tsdf_obs_pct > 10.0,
    }
    ok = True
    if args.test:
        for text, passed in checks.items():
            print(f"[03][check] {'ok  ' if passed else 'FAIL'} {text}")
        ok = all(checks.values())
        print(f"[03][test] {'PASS' if ok else 'FAIL'}")
    print(f"[03] outputs saved in {args.out}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
