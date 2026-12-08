#!/usr/bin/env python3
"""Tutorial 02 - Multi-Sensor Bias-Aware EKF Fusion on TurtleBot3 Lime.

Transfers:
  - PoRA Ch. 12 & Ch. 15 (``pora_solutions/_notes/ch15-kalman-sensor-fusion.md``):
    stacked multi-sensor Kalman/EKF update, Joseph-stabilized covariance,
    NIS chi-square outlier gating, NEES consistency check, and augmented bias
    state estimation (Block 4 vs Block 5).
  - Lime Tutorials 07 & 09: fusing ``/odom``, biased ``/imu`` gyro, and
    2D LiDAR landmark range-bearing observations in ``lime_room``.

Run locally on CPU twin (pixi):
    pixi run python isaac-sim/tutorials/02_sensor_fusion_ekf.py --test

Run inside Isaac Sim 6.2 Singularity on an RTX GPU node:
    isaac-sim/singularity/run_isaac.sh isaac-sim/tutorials/02_sensor_fusion_ekf.py --backend isaac --headless --test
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
from lime_lab.rerun_logger import EpisodeRecorder
from lime_lab.sensor_fusion import BiasAwareLimeEKF, compute_nees
from lime_lab.sim_backend import make_backend


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--backend", choices=["auto", "twin", "isaac"], default="auto")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--livestream", choices=["none", "webrtc"], default="none")
    parser.add_argument("--gyro-bias", type=float, default=0.14, help="injected constant IMU gyro bias [rad/s]")
    parser.add_argument("--odom-bias", type=float, default=0.04, help="injected wheel odom velocity bias [m/s]")
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--out", type=Path, default=ISAAC_SIM_DIR / "outputs" / "tutorial02")
    args = parser.parse_args()

    dt = 0.05  # 20 Hz fusion rate (3 x 60 Hz physics steps)
    sim_dt = 1.0 / 60.0
    substeps = 3
    extra = (
        {"headless": args.headless, "livestream": args.livestream, "imu_gyro_bias": args.gyro_bias}
        if args.backend == "isaac"
        else {
            "odom_v_bias": args.odom_bias,
            "odom_v_noise": 0.025,
            "odom_w_noise": 0.04,
            "imu_gyro_bias": args.gyro_bias,
            "imu_gyro_noise": 0.01,
        }
    )
    sim = make_backend(args.backend, dt=sim_dt, seed=12, **extra)
    obs = sim.reset(pose=(0.0, 0.0, 0.0))

    ekf_no_bias = BiasAwareLimeEKF(init_pose=obs.true_pose, estimate_bias=False)
    ekf_bias = BiasAwareLimeEKF(init_pose=obs.true_pose, estimate_bias=True)
    ekf_odom_imu_only = BiasAwareLimeEKF(init_pose=obs.true_pose, estimate_bias=True)

    route = [(1.2, -0.6), (2.4, -0.2), (1.8, 0.9), (0.2, 0.8), (-0.8, -0.5), (0.0, 0.0)]
    leg = 0
    rng_outlier = np.random.default_rng(99)
    rec = EpisodeRecorder("02_sensor_fusion_ekf")

    ts, truth_log, odom_log, nobias_log, bias_log, cov_log, bg_est_log = [], [], [], [], [], [], []
    outliers_injected = 0

    for step in range(900):
        goal = route[leg]
        if math.hypot(goal[0] - obs.true_pose[0], goal[1] - obs.true_pose[1]) < 0.20:
            leg = (leg + 1) % len(route)
            goal = route[leg]
        v_cmd, w_cmd = waypoint_drive_command(obs.true_pose, goal, v_max=0.26, w_max=0.75)
        obs = sim.step(v_cmd=v_cmd, w_cmd=w_cmd, substeps=substeps)

        # Inject a 3-m LiDAR outlier every 90 steps to verify NIS chi-square gating!
        lm_obs = list(obs.landmark_obs)
        if step > 0 and step % 90 == 0 and lm_obs:
            lid, r_m, b_m = lm_obs[0]
            lm_obs[0] = (lid, r_m + 2.5, float(b_m + rng_outlier.uniform(0.6, 1.0)))
            outliers_injected += 1

        for filt, use_lm in ((ekf_no_bias, True), (ekf_bias, True), (ekf_odom_imu_only, False)):
            filt.predict(dt, v_cmd=v_cmd, w_cmd=w_cmd)
            filt.update_odom_and_imu(obs.odom_twist[0], obs.odom_twist[1], obs.imu_gyro[2])
            if use_lm:
                filt.update_landmarks(lm_obs)

        ts.append(obs.t)
        truth_log.append(obs.true_pose.copy())
        odom_log.append(obs.odom_pose.copy())
        nobias_log.append(ekf_no_bias.pose)
        bias_log.append(ekf_bias.pose)
        cov_log.append(ekf_bias.cov.copy())
        bg_est_log.append(ekf_bias.gyro_bias)

        if step % 2 == 0:
            rec.record(
                t=obs.t,
                true_pose=obs.true_pose,
                odom_pose=obs.odom_pose,
                ekf_pose=ekf_bias.pose,
                ekf_cov_xy=ekf_bias.cov[:2, :2],
                arm_q=obs.arm_q,
                lidar_ranges=obs.lidar_ranges,
                gyro_bias_est=ekf_bias.gyro_bias,
            )

    sim.close()
    ts = np.asarray(ts)
    truth = np.asarray(truth_log)
    odom = np.asarray(odom_log)
    nobias = np.asarray(nobias_log)
    fused = np.asarray(bias_log)
    covs = np.asarray(cov_log)
    bg_est = np.asarray(bg_est_log)

    rmse_odom = float(np.sqrt(np.mean(np.sum((odom[:, :2] - truth[:, :2]) ** 2, axis=1))))
    rmse_nobias = float(np.sqrt(np.mean(np.sum((nobias[:, :2] - truth[:, :2]) ** 2, axis=1))))
    rmse_fused = float(np.sqrt(np.mean(np.sum((fused[:, :2] - truth[:, :2]) ** 2, axis=1))))
    final_bg_err = abs(float(bg_est[-1]) - args.gyro_bias)
    nees = compute_nees(truth[100:], fused[100:], covs[100:])
    mean_nees = float(np.mean(nees))
    cov_asym = float(np.max(np.abs(ekf_bias.cov - ekf_bias.cov.T)))
    cov_min_eig = float(np.min(np.linalg.eigvalsh(ekf_bias.cov)))

    # Save figure + episode
    args.out.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
    axes[0].plot(truth[:, 0], truth[:, 1], "k-", lw=2.0, label="Ground truth")
    axes[0].plot(odom[:, 0], odom[:, 1], "r--", lw=1.4, label=f"Raw wheel odom (RMSE={rmse_odom:.3f} m)")
    axes[0].plot(nobias[:, 0], nobias[:, 1], "orange", lw=1.5, label=f"EKF no bias state (RMSE={rmse_nobias:.3f} m)")
    axes[0].plot(fused[:, 0], fused[:, 1], "tab:blue", lw=1.8, label=f"Bias-aware EKF (RMSE={rmse_fused:.3f} m)")
    axes[0].scatter(C.ROOM_LANDMARKS[:, 0], C.ROOM_LANDMARKS[:, 1], marker="^", c="teal", s=55, label="LiDAR landmarks")
    axes[0].set(xlabel="x [m]", ylabel="y [m]", title="2D Trajectory Fusion in lime_room")
    axes[0].axis("equal")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)

    axes[1].plot(ts, bg_est, "tab:blue", lw=2.0, label="Estimated IMU gyro bias $b_\\omega$")
    axes[1].axhline(args.gyro_bias, color="k", ls="--", label=f"True bias ({args.gyro_bias:.3f} rad/s)")
    axes[1].set(xlabel="time [s]", ylabel="gyro bias [rad/s]", title="Online IMU Bias Estimation (PoRA Ch. 15)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(args.out / "02_sensor_fusion_ekf.png", dpi=120)
    plt.close(fig)

    summary = {
        "rmse_odom_m": rmse_odom,
        "rmse_ekf_no_bias_m": rmse_nobias,
        "rmse_ekf_bias_aware_m": rmse_fused,
        "true_gyro_bias_rads": args.gyro_bias,
        "est_gyro_bias_rads": float(bg_est[-1]),
        "outliers_injected": outliers_injected,
        "outliers_gated": ekf_bias.gated_outliers,
        "mean_pose_nees": mean_nees,
        "cov_asymmetry": cov_asym,
        "cov_min_eig": cov_min_eig,
    }
    rec.save(args.out, summary=summary)

    print(
        f"[02] RMSE: raw_odom={rmse_odom:.3f} m | ekf_no_bias={rmse_nobias:.3f} m | "
        f"bias_aware_ekf={rmse_fused:.3f} m"
    )
    print(
        f"[02] gyro_bias: true={args.gyro_bias:.3f}, est={bg_est[-1]:.3f} rad/s | "
        f"gated={ekf_bias.gated_outliers}/{outliers_injected} outliers | mean NEES={mean_nees:.2f}"
    )

    checks = {
        f"bias-aware EKF beats raw wheel odometry ({rmse_fused:.3f} < {rmse_odom:.3f} m)": rmse_fused < 0.35 * rmse_odom,
        f"bias-aware EKF beats no-bias EKF or keeps RMSE < 0.05 m": rmse_fused <= rmse_nobias + 0.01 and rmse_fused < 0.05,
        f"online gyro bias converges within 0.03 rad/s (err={final_bg_err:.4f})": final_bg_err < 0.03,
        f"NIS chi-square gate rejected injected outliers ({ekf_bias.gated_outliers}/{outliers_injected})": ekf_bias.gated_outliers >= outliers_injected,
        f"Joseph covariance stays symmetric & SPD (asym={cov_asym:.1e}, min_eig={cov_min_eig:.1e})": cov_asym < 1e-10 and cov_min_eig > 0.0,
    }
    ok = True
    if args.test:
        for text, passed in checks.items():
            print(f"[02][check] {'ok  ' if passed else 'FAIL'} {text}")
        ok = all(checks.values())
        print(f"[02][test] {'PASS' if ok else 'FAIL'}")
    print(f"[02] outputs saved in {args.out}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
