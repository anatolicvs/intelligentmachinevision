"""Tests of ``isaac-sim/`` on the simplified twin, on the CPU. No test starts Isaac Sim.

  - submodule and kinematics: the robot files exist, wheel speeds, ``arm_fk`` on the solutions of ``top_down_ik``,
    convergence of ``dls_ik``, end points of the joint profiles
  - control: stable LQR, flat tracking against open loop, PID with a smooth profile against PD with a jump, gravity
  - options: ``make_backend`` passes only the options that a backend has
  - EKF: gyro bias, rejected outliers, symmetric positive definite covariance. The NEES must only be finite.
  - maps: raw scan against corrected scan, precision and recall, EKF-SLAM landmark error, a finite ESDF
  - reinforcement learning: PPO, SAC and DQN train for a few steps. No test asks for a learned skill.
    These two tests need ``reinforcement_learning/exercises/`` and skip without it.
  - recorder and scripts: the output files and the container and Slurm scripts exist
  - viewer: the browser desktop of ``slurms/isaac_lime_view.sh`` gets a new password in each job

Run from the repository root:
    pixi run pytest -q isaac-sim/tests
"""

from __future__ import annotations

import math
import os
import re
import stat
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ISAAC_SIM_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = ISAAC_SIM_DIR.parent
if str(ISAAC_SIM_DIR) not in sys.path:
    sys.path.insert(0, str(ISAAC_SIM_DIR))

from lime_lab import constants as C
from lime_lab import sim_backend
from lime_lab.control import LimeFlatnessTracker, LimeUnicycleLQR, SmoothArmInterpolator, waypoint_drive_command
from lime_lab.kinematics import (
    arm_fk,
    cosine_blend,
    diff_drive_forward,
    diff_drive_inverse,
    dls_ik,
    quintic_blend,
    top_down_ik,
)
from lime_lab.mapping import (
    LimeTSDFMapper,
    OccupancyGrid2D,
    build_ground_truth_grid,
    compare_maps,
    evaluate_scan_phantom_hits,
)
from lime_lab.rerun_logger import EpisodeRecorder
from lime_lab.rl_envs import LimeArmReachEnv, LimeNavEnv
from lime_lab.sensor_fusion import BiasAwareLimeEKF, LimeEKFSLAM, compute_nees, sanitize_lidar_scan
from lime_lab.sim_backend import make_backend


@pytest.fixture
def rl_bridge():
    return pytest.importorskip("lime_lab.rl_bridge", reason="reinforcement_learning/exercises/ is missing")


# Submodule and kinematics

def test_upstream_submodule_assets_exist():
    assert C.UPSTREAM_LIME_DIR.is_dir()
    assert C.LIME_URDF.is_file()
    assert C.LIME_TUNED_USD.is_file()
    assert C.FASTDDS_XML.is_file()


def test_diff_drive_kinematics_and_cylinder_scrub():
    wl, wr = diff_drive_inverse(0.20, 0.50)
    v_sphere, w_sphere = diff_drive_forward(wl, wr, turn_scrub=1.0)
    v_cyl, w_cyl = diff_drive_forward(wl, wr, turn_scrub=0.88)
    assert v_sphere == pytest.approx(0.20, abs=1e-6)
    assert w_sphere == pytest.approx(0.50, abs=1e-6)
    assert w_cyl == pytest.approx(0.44, abs=1e-6)  # the factor 0.88 is set to match the 0.44 rad/s of Lime Tutorial 03


def test_arm_fk_returns_to_the_targets_of_both_ik_solvers():
    targets = [(0.16, 0.0, 0.03), (0.16, 0.04, 0.12), (0.14, -0.05, 0.10)]
    for x, y, z in targets:
        q = top_down_ik(x, y, z, object_yaw=0.35)
        assert q is not None
        ee, _rot, _chain = arm_fk(q)
        assert np.allclose(ee, [x, y, z], atol=1e-6)
        q_dls, err_dls = dls_ik(C.ARM_HOME, np.array([x, y, z]))
        assert err_dls < 2e-3
        assert np.all(q_dls >= C.ARM_JOINT_LIMITS[:, 0] - 1e-6)
        assert np.all(q_dls <= C.ARM_JOINT_LIMITS[:, 1] + 1e-6)


def test_smooth_interpolation_boundaries():
    q0, q1 = C.ARM_HOME, C.ARM_REACH_DEMO
    assert np.allclose(cosine_blend(q0, q1, 0.0), q0)
    assert np.allclose(cosine_blend(q0, q1, 1.0), q1)
    assert np.allclose(quintic_blend(q0, q1, 0.0), q0)
    assert np.allclose(quintic_blend(q0, q1, 1.0), q1)


# Control

def test_lqr_stability_and_flatness_tracking_beats_open_loop():
    dt = 1.0 / 60.0
    lqr = LimeUnicycleLQR(v_nom=0.20, dt=dt)
    assert float(np.max(np.abs(lqr.closed_loop_eigs))) < 1.0

    start = (-0.8, -0.8, 0.20, 0.0)
    goal = (1.0, 0.6, 0.20, 0.4)
    tracker = LimeFlatnessTracker(start, goal, duration=12.0)

    errs = {}
    for closed in (False, True):
        sim = make_backend("twin", dt=dt, caster_drag=0.10, seed=5)
        obs = sim.reset((start[0], start[1], start[3]))
        rng = np.random.default_rng(11)
        for k in range(int(12.0 / dt)):
            v_cmd, w_cmd = tracker.command(k * dt, obs.true_pose, obs.true_twist[0], dt, closed_loop=closed)
            obs = sim.step(v_cmd + float(rng.normal(0.0, 0.03)), w_cmd + float(rng.normal(0.0, 0.08)))
        errs[closed] = float(np.linalg.norm(obs.true_pose[:2] - np.array(goal[:2])))
        sim.close()
    assert errs[True] < 0.5 * errs[False]


def test_arm_pid_halves_the_static_error_and_the_smooth_profile_limits_the_tilt():
    target = C.ARM_REACH_DEMO
    errs, tilts = {}, {}
    for label, ki, smooth in [("pd_jump", 0.0, False), ("pid_smooth", 60.0, True)]:
        sim = make_backend("twin", arm_kp=60.0, arm_ki=ki, arm_kd=6.0, arm_gravity_torque=1.8, seed=0)
        sim.reset(arm_q=C.ARM_HOME)
        interp = SmoothArmInterpolator(C.ARM_HOME, target, duration=1.5, mode="quintic")
        peak_tilt = 0.0
        for step in range(240):
            q_cmd = interp.target_at(step / 60.0) if smooth else target
            obs = sim.step(arm_target=q_cmd)
            peak_tilt = max(peak_tilt, obs.base_tilt_deg)
        errs[label] = float(np.max(np.abs(obs.arm_q - target)))
        tilts[label] = peak_tilt
        sim.close()
    assert errs["pid_smooth"] < 0.5 * errs["pd_jump"]
    assert tilts["pid_smooth"] < 2.0


def test_gravity_pulls_the_arm_away_from_upright():
    q0 = np.array([0.0, 0.30, 0.0, 0.0, 0.0, 0.0])
    sim = make_backend("twin", arm_kp=0.0, arm_ki=0.0, arm_kd=0.0, seed=0)
    sim.reset(arm_q=q0)
    for _ in range(30):
        obs = sim.step(arm_target=q0)
    assert obs.arm_q[1] > q0[1]


def test_make_backend_passes_only_the_options_of_the_backend(monkeypatch):
    seen = {}

    class FakeIsaacBackend:
        def __init__(self, headless=True, dt=0.0, seed=0):
            seen.update(headless=headless, dt=dt, seed=seed)

    monkeypatch.setattr(sim_backend, "isaac_sim_available", lambda: True)
    monkeypatch.setattr(sim_backend, "IsaacLimeBackend", FakeIsaacBackend)
    make_backend("auto", dt=0.5, seed=3, odom_v_bias=0.1, arm_ki=25.0)
    assert seen == {"headless": True, "dt": 0.5, "seed": 3}


# Sensor fusion

def test_bias_aware_ekf_recovers_gyro_bias_gates_outliers_and_beats_raw_odom():
    true_bias = 0.15
    sim = make_backend("twin", dt=1.0 / 60.0, odom_v_bias=0.04, odom_w_noise=0.05, imu_gyro_bias=true_bias, seed=3)
    obs = sim.reset((0.0, 0.0, 0.0))
    ekf = BiasAwareLimeEKF(init_pose=obs.true_pose, estimate_bias=True)

    truths, odoms, fuseds, covs = [], [], [], []
    dt = 0.05
    route = [(1.2, -0.5), (2.2, 0.2), (1.0, 0.9), (-0.5, 0.2)]
    leg = 0
    outliers = 0
    for step in range(500):
        g = route[leg]
        if math.hypot(g[0] - obs.true_pose[0], g[1] - obs.true_pose[1]) < 0.25:
            leg = (leg + 1) % len(route)
            g = route[leg]
        v_cmd, w_cmd = waypoint_drive_command(obs.true_pose, g)
        obs = sim.step(v_cmd, w_cmd, substeps=3)
        lm = list(obs.landmark_obs)
        if step > 0 and step % 100 == 0 and lm:
            lid, r_m, b_m = lm[0]
            lm[0] = (lid, r_m + 3.0, b_m + 0.9)
            outliers += 1
        ekf.predict(dt, v_cmd=v_cmd, w_cmd=w_cmd)
        ekf.update_odom_and_imu(obs.odom_twist[0], obs.odom_twist[1], obs.imu_gyro[2])
        ekf.update_landmarks(lm)
        truths.append(obs.true_pose.copy())
        odoms.append(obs.odom_pose.copy())
        fuseds.append(ekf.pose)
        covs.append(ekf.cov.copy())
    sim.close()

    truths, odoms, fuseds, covs = map(np.asarray, (truths, odoms, fuseds, covs))
    rmse_odom = float(np.sqrt(np.mean(np.sum((odoms[:, :2] - truths[:, :2]) ** 2, axis=1))))
    rmse_ekf = float(np.sqrt(np.mean(np.sum((fuseds[:, :2] - truths[:, :2]) ** 2, axis=1))))
    assert rmse_ekf < 0.35 * rmse_odom
    assert abs(ekf.gyro_bias - true_bias) < 0.035
    assert ekf.gated_outliers >= outliers
    assert float(np.max(np.abs(ekf.cov - ekf.cov.T))) < 1e-10
    assert float(np.min(np.linalg.eigvalsh(ekf.cov))) > 0.0
    nees = compute_nees(truths[80:], fuseds[80:], covs[80:])
    assert np.all(np.isfinite(nees))


# Mapping

def test_scan_fix_mapping_ekf_slam_and_3d_tsdf():
    raw_test = np.array([-1.0, 0.05, 1.2, 3.5, 5.0])
    fixed = sanitize_lidar_scan(raw_test)
    assert np.isinf(fixed[0]) and np.isinf(fixed[1]) and fixed[2] == pytest.approx(1.2) and np.isinf(fixed[4])

    t_occ, t_free, t_ox, t_oy, t_res = build_ground_truth_grid(resolution=0.05)
    grid_meta = (t_ox, t_oy, t_res)

    sim = make_backend("twin", dt=1.0 / 60.0, emit_isaac_neg_one=True, seed=7)
    obs = sim.reset((0.0, 0.0, 0.0))
    grid_raw = OccupancyGrid2D(resolution=0.05)
    grid_fix = OccupancyGrid2D(resolution=0.05)
    single_raw = OccupancyGrid2D(resolution=0.05)
    single_fix = OccupancyGrid2D(resolution=0.05)
    slam = LimeEKFSLAM(num_landmarks=len(C.ROOM_LANDMARKS), init_pose=obs.true_pose)
    tsdf_mapper = LimeTSDFMapper(voxel_size=0.10)

    raw_true_hits = 0
    raw_total_hits = 0
    fix_true_hits = 0
    fix_total_hits = 0
    leg = 0
    for step in range(560):
        g = C.SLAM_TOUR_ROUTE[leg % len(C.SLAM_TOUR_ROUTE)]
        if math.hypot(g[0] - obs.true_pose[0], g[1] - obs.true_pose[1]) < 0.25:
            leg += 1
            g = C.SLAM_TOUR_ROUTE[leg % len(C.SLAM_TOUR_ROUTE)]
        v_cmd, w_cmd = waypoint_drive_command(obs.true_pose, g, v_max=0.28, w_max=0.65)
        obs = sim.step(v_cmd, w_cmd, substeps=6)
        slam.predict(obs.odom_twist[0], obs.odom_twist[1], 0.10)
        slam.update(obs.landmark_obs)
        if step % 3 == 0:
            grid_raw.integrate_scan(obs.true_pose, obs.lidar_ranges, obs.lidar_angles, apply_scan_fix=False)
            grid_fix.integrate_scan(obs.true_pose, obs.lidar_ranges, obs.lidar_angles, apply_scan_fix=True)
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
                single_fix.integrate_scan(obs.true_pose, obs.lidar_ranges, obs.lidar_angles, apply_scan_fix=True)
        if step % 40 == 0:
            depth, _rgb = sim.render_depth(width=64, height=48)
            tsdf_mapper.integrate_depth(depth, *sim.get_camera_pose_world())
    sim.close()

    single_prec_raw, _ = compare_maps(
        single_raw.occupied_mask, single_raw.ox, single_raw.oy, single_raw.resolution, t_occ, t_free, t_ox, t_oy, t_res
    )
    single_prec_fix, _ = compare_maps(
        single_fix.occupied_mask, single_fix.ox, single_fix.oy, single_fix.resolution, t_occ, t_free, t_ox, t_oy, t_res
    )
    prec_fix, rec_fix = compare_maps(
        grid_fix.occupied_mask, grid_fix.ox, grid_fix.oy, grid_fix.resolution, t_occ, t_free, t_ox, t_oy, t_res
    )
    scan_hit_prec_raw = raw_true_hits / raw_total_hits
    scan_hit_prec_fix = fix_true_hits / fix_total_hits

    assert grid_raw.phantom_hit_count >= 1000
    assert grid_raw.phantom_fraction > 0.10
    assert grid_fix.phantom_hit_count == 0
    assert grid_fix.phantom_fraction == 0.0
    assert scan_hit_prec_fix > scan_hit_prec_raw + 0.15
    assert scan_hit_prec_fix >= 0.95
    assert single_prec_fix > single_prec_raw + 0.05
    assert prec_fix >= 0.92
    assert rec_fix >= 0.85
    assert int(slam.seen.sum()) >= 5
    lm_err = float(np.mean(np.linalg.norm(slam.landmark_estimates[slam.seen] - C.ROOM_LANDMARKS[slam.seen], axis=1)))
    assert lm_err < 0.25

    esdf = tsdf_mapper.compute_esdf()
    assert tsdf_mapper.grid.observed.sum() > 100
    assert np.all(np.isfinite(esdf))


# Reinforcement learning

def test_ppo_sac_and_dqn_train_on_lime_nav(rl_bridge, tmp_path):
    cpu = torch.device("cpu")

    env = LimeNavEnv(backend="twin", obs_source="ekf_fused", max_steps=60, seed=0)
    eval_env = LimeNavEnv(backend="twin", obs_source="ekf_fused", max_steps=60, seed=1)
    ckpt = tmp_path / "ppo.pt"
    agent, hist = rl_bridge.train_ppo(
        env, eval_env, total_iterations=3, n_steps=128, mini_batch_size=64,
        n_epochs=2, hidden_sizes=(32, 32), device=cpu, save_path=ckpt, verbose=False,
    )
    assert ckpt.is_file()
    assert len(hist.eval_returns) == 3

    # Pose error with the EKF against raw odometry. The odometry errors of raw_env are also larger than in eval_env.
    m_ekf = rl_bridge.evaluate_policy(eval_env, agent, algo="ppo", num_episodes=3)
    raw_env = LimeNavEnv(backend="twin", obs_source="raw_odom", max_steps=60, odom_v_bias=0.12, odom_w_noise=0.14, seed=1)
    m_raw = rl_bridge.evaluate_policy(raw_env, agent, algo="ppo", num_episodes=3)
    assert m_ekf["mean_pose_est_error"] < m_raw["mean_pose_est_error"]
    env.close()
    eval_env.close()
    raw_env.close()

    sac_env = LimeNavEnv(backend="twin", obs_source="ekf_fused", max_steps=40, seed=2)
    sac_agent, sac_hist = rl_bridge.train_sac(
        sac_env, sac_env, total_steps=160, learning_start_steps=40, batch_size=32,
        train_freq=40, gradient_steps=5, hidden_sizes=(32, 32), device=cpu, verbose=False,
    )
    assert len(sac_hist.eval_returns) >= 1
    assert sac_agent.alpha.item() > 0.0
    sac_env.close()

    dqn_env = LimeNavEnv(backend="twin", obs_source="ekf_fused", discrete_actions=True, max_steps=40, seed=3)
    _dqn, dqn_hist = rl_bridge.train_dqn(
        dqn_env, dqn_env, num_episodes=4, hidden_dim=32, batch_size=16, device=cpu, verbose=False,
    )
    assert len(dqn_hist.eval_returns) >= 1
    dqn_env.close()


def test_arm_reach_env_shapes_and_ppo_training(rl_bridge):
    cpu = torch.device("cpu")
    env = LimeArmReachEnv(backend="twin", max_steps=25, seed=0)
    obs, _ = env.reset(seed=0)
    assert obs.shape == (19,)
    assert env.action_space.shape == (6,)
    agent, hist = rl_bridge.train_ppo(
        env, env, total_iterations=2, n_steps=64, mini_batch_size=32,
        n_epochs=2, hidden_sizes=(32, 32), device=cpu, verbose=False,
    )
    assert len(hist.eval_metric) == 2
    assert np.isfinite(hist.eval_metric[-1])
    env.close()


# Recorder and scripts

def test_episode_recorder_and_cluster_scripts(tmp_path):
    rec = EpisodeRecorder("unit_test_ep", goal_xy=np.array([1.0, 0.5]))
    rec.record(t=0.0, true_pose=np.zeros(3), odom_pose=np.array([0.05, 0.0, 0.0]), ekf_pose=np.array([0.01, 0.0, 0.0]))
    saved = rec.save(tmp_path, summary={"ok": True})
    assert Path(saved["npz"]).is_file()
    assert Path(saved["json"]).is_file()

    for rel in [
        "isaac-sim/singularity/isaac_sim_62.def",
        "isaac-sim/singularity/ros2_jazzy_lime.def",
        "isaac-sim/singularity/build_containers.sh",
        "isaac-sim/singularity/run_isaac.sh",
        "isaac-sim/singularity/run_ros.sh",
        "isaac-sim/tools/export_rerun.py",
        "isaac-sim/tools/macos_tunnel.sh",
        "slurms/isaac_build_sif.sh",
        "slurms/isaac_lime_sim.sh",
        "slurms/isaac_lime_rl.sh",
        "slurms/isaac_lime_view.sh",
    ]:
        assert (REPO_ROOT / rel).is_file(), f"Missing {rel}"


def test_browser_desktop_gets_a_new_password_in_each_job(tmp_path):
    """Run ``MODE=novnc`` with a stand-in for ``singularity`` that only records its arguments."""
    home = tmp_path / "home"
    stand_in = tmp_path / "bin" / "singularity"
    image = home / "containers" / "ros2_jazzy_lime.sif"
    for file in (stand_in, image):
        file.parent.mkdir(parents=True)
        file.touch()
    stand_in.write_text('#!/bin/bash\nprintf "%s\\n" "$@" > "$RECORD"\n')
    stand_in.chmod(0o755)

    passwords = []
    for job in ("first", "second"):
        log, record = tmp_path / f"{job}.out", tmp_path / f"{job}.args"
        log.touch(mode=0o644)
        env = {"PATH": f"{stand_in.parent}:{os.environ['PATH']}", "HOME": str(home), "USER": "student",
               "SLURM_SUBMIT_HOST": "login", "MODE": "novnc", "RECORD": str(record)}
        with log.open("w") as out:
            subprocess.run(["bash", "slurms/isaac_lime_view.sh"], cwd=REPO_ROOT, env=env, stdout=out, check=True)

        password = re.search(r"Password: +(\S+)", log.read_text()).group(1)
        assert re.fullmatch(r"[A-Za-z0-9]{8}", password)  # VNC ignores every character after the eighth
        assert stat.S_IMODE(log.stat().st_mode) == 0o600  # the log holds the password

        arguments = record.read_text()
        assert password not in arguments  # "ps" shows the arguments to every user of the node
        assert "-nopw" not in arguments and "-localhost" in arguments
        password_file = Path(re.search(r"-passwdfile 'rm:([^']+)'", arguments).group(1))
        assert password_file.read_text() == password + "\n"
        assert stat.S_IMODE(password_file.stat().st_mode) == 0o600
        passwords.append(password)
    assert passwords[0] != passwords[1]
