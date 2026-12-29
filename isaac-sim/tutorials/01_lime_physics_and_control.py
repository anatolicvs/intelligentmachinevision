#!/usr/bin/env python3
"""Tutorial 01: caster and tyre losses, arm motion and trajectory tracking on the TurtleBot3 Lime.

Three experiments:
  - base: distance and yaw rate with and without the caster and tyre losses of Lime Tutorial 03
  - arm: from home to a reach pose with a target jump, a cosine profile and a quintic profile
  - trajectory: a cubic curve driven open loop, with flat tracking and with LQR (PoRA chapter 3)

``--backend`` selects the simulator of the flat tracking run only. All other runs use the simplified twin.

On the CPU:
    pixi run python isaac-sim/tutorials/01_lime_physics_and_control.py --test

With Isaac Sim 6.2 in Singularity, on a node with an RTX GPU:
    isaac-sim/singularity/run_isaac.sh isaac-sim/tutorials/01_lime_physics_and_control.py --backend isaac --headless --test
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
from lime_lab.control import LimeFlatnessTracker, LimeUnicycleLQR, SmoothArmInterpolator
from lime_lab.rerun_logger import EpisodeRecorder
from lime_lab.sim_backend import make_backend


def run_tyre_and_caster_experiment() -> dict:
    """Drive and turn the twin with the loss factors of Lime Tutorial 03 and without losses."""
    results = {}
    for label, caster_drag, turn_scrub in [
        ("untuned_cylinder_drag", 0.25, 0.88),
        ("tuned_sphere_clean", 0.0, 1.00),
    ]:
        sim = make_backend("twin", caster_drag=caster_drag, turn_scrub=turn_scrub, seed=0)
        sim.reset((0.0, 0.0, 0.0))
        # 3 s straight at 0.30 m/s (0.90 m without losses), then 2 s of turning at 0.50 rad/s (1.0 rad)
        for _ in range(180):
            obs = sim.step(v_cmd=0.30, w_cmd=0.0)
        dist_3s = float(np.linalg.norm(obs.true_pose[:2]))
        yaw0 = float(obs.true_pose[2])
        for _ in range(120):
            obs = sim.step(v_cmd=0.0, w_cmd=0.50)
        dyaw = float(obs.true_pose[2] - yaw0)
        results[label] = {"distance_3s_m": dist_3s, "yaw_rate_rads": dyaw / 2.0}
        sim.close()
    return results


def run_arm_pd_vs_pid_and_smooth_experiment() -> dict:
    """Move the arm from home to the reach pose: PD with a target jump, PD with a cosine, PID with a quintic profile."""
    target = C.ARM_REACH_DEMO
    out = {}
    for label, ki, smooth in [
        ("pd_step_jump", 0.0, False),
        ("pd_smooth_cosine", 0.0, True),
        ("pid_smooth_quintic", 60.0, True),
    ]:
        sim = make_backend("twin", arm_kp=60.0, arm_ki=ki, arm_kd=6.0, arm_gravity_torque=1.8, seed=0)
        sim.reset(arm_q=C.ARM_HOME)
        interp = SmoothArmInterpolator(C.ARM_HOME, target, duration=1.5, mode="quintic" if ki > 0 else "cosine")
        max_tilt = 0.0
        for step in range(240):
            t = step / 60.0
            q_cmd = interp.target_at(t) if smooth else target
            obs = sim.step(v_cmd=0.0, w_cmd=0.0, arm_target=q_cmd)
            max_tilt = max(max_tilt, obs.base_tilt_deg)
        err = float(np.max(np.abs(obs.arm_q - target)))
        out[label] = {"final_max_joint_err_rad": err, "peak_base_tilt_deg": max_tilt}
        sim.close()
    return out


def run_trajectory_tracking_experiment(backend: str, headless: bool, livestream: str, out_dir: Path) -> dict:
    """Follow a cubic curve open loop, with flat tracking and with LQR. The controllers read the true pose."""
    start = (-1.0, -1.2, 0.20, 0.0)
    goal = (1.4, 0.9, 0.20, math.pi / 4.0)
    duration = 16.0
    dt = 1.0 / 60.0
    steps = int(duration / dt)
    tracker = LimeFlatnessTracker(start, goal, duration, kp=2.0, kd=2.5)
    lqr = LimeUnicycleLQR(v_nom=0.20, dt=dt)

    trajectories = {}
    metrics = {}
    rec = EpisodeRecorder("01_closed_loop_tracking", goal_xy=np.array(goal[:2]))

    for mode in ("open_loop", "flat_closed_loop", "lqr_closed_loop"):
        use_backend = backend if mode == "flat_closed_loop" else "twin"
        extra = {"headless": headless, "livestream": livestream} if use_backend == "isaac" else {"caster_drag": 0.08}
        sim = make_backend(use_backend, dt=dt, seed=42, **extra)
        obs = sim.reset(pose=(start[0], start[1], start[3]))
        rng = np.random.default_rng(7)
        traj = [obs.true_pose.copy()]
        for k in range(steps):
            t = k * dt
            if mode == "lqr_closed_loop":
                rx, ry, rxd, ryd, rxdd, rydd = tracker.reference(t)
                rv = max(math.hypot(rxd, ryd), 0.05)
                ryaw = math.atan2(ryd, rxd)
                rw = (rxd * rydd - ryd * rxdd) / (rv * rv)
                v_cmd, w_cmd = lqr.command(obs.true_pose, np.array([rx, ry, ryaw]), rv, rw)
            else:
                v_cmd, w_cmd = tracker.command(
                    t, obs.true_pose, obs.true_twist[0], dt, closed_loop=(mode == "flat_closed_loop")
                )
            # Disturbance: Gaussian noise on both speed commands
            v_dist = v_cmd + float(rng.normal(0.0, 0.03))
            w_dist = w_cmd + float(rng.normal(0.0, 0.08))
            obs = sim.step(v_cmd=v_dist, w_cmd=w_dist)
            traj.append(obs.true_pose.copy())
            if mode == "flat_closed_loop" and k % 6 == 0:
                rec.record(t=obs.t, true_pose=obs.true_pose, odom_pose=obs.odom_pose, arm_q=obs.arm_q, lidar_ranges=obs.lidar_ranges)
        sim.close()
        traj_arr = np.asarray(traj)
        trajectories[mode] = traj_arr
        metrics[mode] = {
            "final_pos_error_m": float(np.linalg.norm(traj_arr[-1, :2] - np.array(goal[:2]))),
        }

    ts = np.linspace(0.0, duration, 200)
    ref_xy = np.array([tracker.reference(t)[:2] for t in ts])
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.8, 5.0))
    ax.plot(ref_xy[:, 0], ref_xy[:, 1], "k--", lw=1.6, label="Cubic flat reference")
    for mode, color, lbl in [
        ("open_loop", "tab:red", "Open loop"),
        ("flat_closed_loop", "tab:green", "Flat tracking with PD"),
        ("lqr_closed_loop", "tab:blue", "Discrete LQR"),
    ]:
        xy = trajectories[mode]
        ax.plot(xy[:, 0], xy[:, 1], color=color, lw=2.0, label=f"{lbl} (final error {metrics[mode]['final_pos_error_m']:.2f} m)")
    ax.scatter([start[0], goal[0]], [start[1], goal[1]], c=["black", "gold"], s=70, zorder=5)
    ax.set(xlabel="x [m]", ylabel="y [m]", title="Tutorial 01: a cubic curve with noisy speed commands")
    ax.axis("equal")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "01_tracking.png", dpi=120)
    plt.close(fig)
    rec.save(out_dir, summary={"tracking": metrics, "lqr_max_eig": float(np.max(np.abs(lqr.closed_loop_eigs)))})
    metrics["lqr_max_eig"] = float(np.max(np.abs(lqr.closed_loop_eigs)))
    return metrics


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--backend", choices=["auto", "twin", "isaac"], default="auto")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--livestream", choices=["none", "webrtc"], default="none")
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--out", type=Path, default=ISAAC_SIM_DIR / "outputs" / "tutorial01")
    args = parser.parse_args()

    tyre = run_tyre_and_caster_experiment()
    arm = run_arm_pd_vs_pid_and_smooth_experiment()
    track = run_trajectory_tracking_experiment(args.backend, args.headless, args.livestream, args.out)

    print("[01] base with and without the losses of Lime Tutorial 03")
    for k, v in tyre.items():
        print(f"     {k:24s}: dist={v['distance_3s_m']:.3f} m, yaw_rate={v['yaw_rate_rads']:.3f} rad/s")
    print("[01] arm from home to the reach pose")
    for k, v in arm.items():
        print(f"     {k:24s}: joint_err={v['final_max_joint_err_rad']:.4f} rad, peak_tilt={v['peak_base_tilt_deg']:.1f} deg")
    print("[01] trajectory tracking, error at the goal")
    print(f"     open_loop err={track['open_loop']['final_pos_error_m']:.3f} m | "
          f"flat_closed_loop err={track['flat_closed_loop']['final_pos_error_m']:.3f} m | "
          f"lqr err={track['lqr_closed_loop']['final_pos_error_m']:.3f} m (max |eig|={track['lqr_max_eig']:.4f})")

    checks = {
        "without the losses the robot drives at least 0.15 m farther in 3 s": tyre["tuned_sphere_clean"]["distance_3s_m"] > tyre["untuned_cylinder_drag"]["distance_3s_m"] + 0.15,
        "without the losses the yaw rate is within 0.04 rad/s of the command 0.50 rad/s": abs(tyre["tuned_sphere_clean"]["yaw_rate_rads"] - 0.50) < 0.04,
        "PID has less than half of the static joint error of PD": arm["pid_smooth_quintic"]["final_max_joint_err_rad"] < 0.5 * arm["pd_smooth_cosine"]["final_max_joint_err_rad"],
        "estimated base tilt below 2 deg with the quintic profile": arm["pid_smooth_quintic"]["peak_base_tilt_deg"] < 2.0,
        "LQR closed-loop poles inside the unit circle": track["lqr_max_eig"] < 1.0,
        "flat tracking and LQR end closer to the goal than open loop": (
            track["flat_closed_loop"]["final_pos_error_m"] < track["open_loop"]["final_pos_error_m"]
            and track["lqr_closed_loop"]["final_pos_error_m"] < track["open_loop"]["final_pos_error_m"]
        ),
    }
    ok = True
    if args.test:
        for text, passed in checks.items():
            print(f"[01][check] {'ok  ' if passed else 'FAIL'} {text}")
        ok = all(checks.values())
        print(f"[01][test] {'PASS' if ok else 'FAIL'}")
    print(f"[01] outputs saved in {args.out}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
