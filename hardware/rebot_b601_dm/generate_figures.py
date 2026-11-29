#!/usr/bin/env python3
"""Generate engineering showcase figures and verified metrics for Seeed Studio reBot-Arm B601-DM."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from hardware.rebot_b601_dm.deploy_bridge import B601SafetySupervisor
from hardware.rebot_b601_dm.kinematics_and_twin import (
    B601_ACTUATOR_SPECS,
    B601_HOME_Q,
    ReBotB601Twin,
    inspect_b601_urdf,
    sample_so101_workspace,
)


def run_b601_engineering_analysis(out_dir: Path | None = None) -> dict:
    out_dir = out_dir or (Path(__file__).resolve().parent / "figures")
    out_dir.mkdir(parents=True, exist_ok=True)

    urdf_meta = inspect_b601_urdf()
    twin = ReBotB601Twin()
    ws = twin.sample_workspace(n_samples=1600, seed=7)
    so101_pts = sample_so101_workspace(n_samples=900, seed=7)

    # 1. Solve a realistic tabletop pick-and-place trajectory on B601-DM
    waypoints_xyz = [
        twin.fk_tcp(B601_HOME_Q)[0],
        np.array([0.36, -0.13, 0.18]),  # pre-grasp above red_cube
        np.array([0.36, -0.13, 0.06]),  # grasp pose
        np.array([0.42, 0.00, 0.26]),   # high clearance lift
        np.array([0.44, 0.13, 0.10]),   # place zone
    ]
    key_qs = [B601_HOME_Q.copy()]
    ik_errors_mm = []
    for target in waypoints_xyz[1:]:
        q_sol, err_m, ok = twin.solve_ik_6d(target, target_approach_dir=np.array([0.0, 0.0, -1.0]), q_init=key_qs[-1])
        assert ok, f"B601-DM IK failed for {target}: err={err_m}"
        key_qs.append(q_sol)
        ik_errors_mm.append(round(err_m * 1000.0, 3))

    # Interpolate smooth quintic segments & test safety supervisor with injected stale-frame fault at step 88
    traj_q = []
    for i in range(len(key_qs) - 1):
        s = np.linspace(0.0, 1.0, 25)[:, None]
        tau = 10 * s**3 - 15 * s**4 + 6 * s**5
        seg = key_qs[i][None, :] + tau * (key_qs[i + 1] - key_qs[i])[None, :]
        traj_q.append(seg[:-1] if i + 1 < len(key_qs) - 1 else seg)
    traj_q_arr = np.concatenate(traj_q, axis=0)
    tcp_path = np.array([twin.fk_tcp(q)[0] for q in traj_q_arr])

    # 2. Sweep horizontal extension to measure Damiao motor torque utilization (0 kg vs 1.5 kg rated payload)
    reaches_m = np.linspace(0.22, 0.62, 18)
    util_0kg = []
    util_15kg = []
    solved_reaches = []
    q_prev = B601_HOME_Q.copy()
    for r_x in reaches_m:
        q_r, err_r, _ = twin.solve_ik_6d(np.array([r_x, 0.0, 0.18]), q_init=q_prev, max_iters=140)
        if err_r < 0.015:
            q_prev = q_r
            solved_reaches.append(r_x)
            t0 = np.abs(twin.gravity_and_payload_torque(q_r, payload_kg=0.0)) / twin.peak_torques * 100.0
            t15 = np.abs(twin.gravity_and_payload_torque(q_r, payload_kg=1.5)) / twin.peak_torques * 100.0
            util_0kg.append(t0)
            util_15kg.append(t15)
    util_0kg_arr = np.stack(util_0kg, axis=0)
    util_15kg_arr = np.stack(util_15kg, axis=0)

    # 3. Safety supervisor simulation with fault injection
    sup = B601SafetySupervisor(twin)
    sup.reset(B601_HOME_Q)
    q_sim = B601_HOME_Q.copy()
    dq_sim = np.zeros(6)
    dt = 0.02
    sim_q_trace, kp_trace, tau_j2_trace = [], [], []
    for step_idx, q_des in enumerate(traj_q_arr):
        obs_age = 0.25 if step_idx >= 82 else 0.01  # inject stale camera/CAN fault at t=1.64s
        cmds, info = sup.compute_safe_mit_commands(q_des, q_sim, dq_sim, obs_age_s=obs_age, payload_kg=1.0)
        # Simulate closed-loop QDD tracking under MIT torque law
        tau_cmd = np.array([c.kp * (c.q_des - q_sim[j]) + c.kd * (c.dq_des - dq_sim[j]) + c.tau_ff for j, c in enumerate(cmds[:6])])
        tau_grav = twin.gravity_and_payload_torque(q_sim, payload_kg=1.0)
        qdd = (tau_cmd - tau_grav - 1.2 * dq_sim) / np.array([0.18, 0.35, 0.25, 0.08, 0.06, 0.04])
        dq_sim = np.clip(dq_sim + dt * qdd, -3.0, 3.0)
        q_sim = np.clip(q_sim + dt * dq_sim, twin.lower, twin.upper)
        sim_q_trace.append(q_sim.copy())
        kp_trace.append(cmds[1].kp)
        tau_j2_trace.append(tau_cmd[1])

    sim_q_trace_arr = np.stack(sim_q_trace, axis=0)

    # 4. Plot 4-panel publication-grade engineering profile
    plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 10.5, "axes.labelsize": 9.5})
    fig = plt.figure(figsize=(15.5, 9.8), dpi=180)
    fig.suptitle(
        "Seeed Studio reBot-Arm B601-DM — Verified URDF/MuJoCo Kinematics, Workspace vs. SO-101, Payload Torque & MIT Safety Bridge",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )

    # Panel A: 3D Kinematic Chain & Pick-and-Place Trajectory
    ax1 = fig.add_subplot(2, 2, 1, projection="3d")
    pose_indices = [0, 35, 50, 72, 95]
    colors_pose = ["#64748b", "#2563eb", "#059669", "#d97706", "#7c3aed"]
    labels_pose = ["Home", "Pre-Grasp", "Grasp", "Lift", "Place"]
    for idx_p, col, lbl in zip(pose_indices, colors_pose, labels_pose):
        chain = twin.link_chain_positions(traj_q_arr[min(idx_p, len(traj_q_arr) - 1)])
        ax1.plot(chain[:, 0], chain[:, 1], chain[:, 2], "-o", color=col, lw=2.4, ms=4.2, alpha=0.88, label=lbl)
    ax1.plot(tcp_path[:, 0], tcp_path[:, 1], tcp_path[:, 2], "--", color="#dc2626", lw=2.0, label="TCP Quintic Path")
    ax1.set_title("(a) 6-DoF B601-DM Kinematic Poses & Tabletop Pick-Place Path")
    ax1.set_xlabel("X [m]")
    ax1.set_ylabel("Y [m]")
    ax1.set_zlabel("Z [m]")
    ax1.set_xlim(-0.05, 0.62)
    ax1.set_ylim(-0.30, 0.30)
    ax1.set_zlim(0.0, 0.58)
    ax1.view_init(elev=24, azim=-48)
    ax1.legend(loc="upper left", fontsize=7.8, ncol=2)

    # Panel B: Workspace Envelope Comparison (B601-DM vs SO-101)
    ax2 = fig.add_subplot(2, 2, 2)
    b601_pts = ws["positions"]
    b601_r = np.hypot(b601_pts[:, 0], b601_pts[:, 1])
    so_r = np.hypot(so101_pts[:, 0], so101_pts[:, 1])
    sc = ax2.scatter(b601_r, b601_pts[:, 2], c=ws["manipulability"], cmap="viridis", s=10, alpha=0.65, label="reBot B601-DM (6-DoF, 767 mm)")
    ax2.scatter(so_r, so101_pts[:, 2], color="#ef4444", s=8, alpha=0.35, label="SO-101 (5-DoF, ~350 mm)")
    ax2.axvline(ws["recommended_70pct_reach_m"], color="#0f172a", ls="--", lw=1.3, label=f"70% Rated Zone ({ws['recommended_70pct_reach_m']:.2f} m)")
    cbar = fig.colorbar(sc, ax=ax2, pad=0.02)
    cbar.set_label("Yoshikawa Manipulability w(q)")
    ax2.set_title("(b) Radial-Vertical Reachability & Manipulability vs. SO-101")
    ax2.set_xlabel("Horizontal Radius sqrt(X² + Y²) [m]")
    ax2.set_ylabel("Height Z [m]")
    ax2.grid(True, alpha=0.28)
    ax2.legend(loc="upper right", fontsize=8.0)

    # Panel C: Damiao Actuator Torque Utilization under 1.5 kg Payload
    ax3 = fig.add_subplot(2, 2, 3)
    ax3.plot(solved_reaches, util_0kg_arr[:, 1], "--o", color="#3b82f6", lw=1.8, ms=4, label="J2 Shoulder (DM4340P 27 N·m) @ 0 kg")
    ax3.plot(solved_reaches, util_15kg_arr[:, 1], "-o", color="#1d4ed8", lw=2.3, ms=5, label="J2 Shoulder (DM4340P 27 N·m) @ 1.5 kg")
    ax3.plot(solved_reaches, util_15kg_arr[:, 2], "-s", color="#059669", lw=2.0, ms=4.5, label="J3 Elbow (DM4340P 27 N·m) @ 1.5 kg")
    ax3.plot(solved_reaches, util_15kg_arr[:, 3], "-^", color="#d97706", lw=2.0, ms=4.5, label="J4 Wrist Pitch (DM4310 7 N·m) @ 1.5 kg")
    ax3.axhline(85.0, color="#dc2626", ls=":", lw=1.5, label="85% Continuous Safety Ceiling")
    ax3.axvspan(0.22, ws["recommended_70pct_reach_m"], color="#dcfce7", alpha=0.35, label="Recommended 70% Reach Band")
    ax3.set_title("(c) Actuator Static Torque Utilization Across Horizontal Reach")
    ax3.set_xlabel("TCP Forward Reach X [m]")
    ax3.set_ylabel("Peak Torque Utilization [% of Rated]")
    ax3.set_ylim(0, 100)
    ax3.grid(True, alpha=0.28)
    ax3.legend(loc="upper left", fontsize=7.6)

    # Panel D: Closed-Loop MIT Impedance Tracking & Stale-Telemetry Safety Interlock
    ax4 = fig.add_subplot(2, 2, 4)
    t_axis = np.arange(len(traj_q_arr)) * dt
    ax4.plot(t_axis, traj_q_arr[:, 1], "--", color="#64748b", lw=1.7, label="Policy Target q2 [rad]")
    ax4.plot(t_axis, sim_q_trace_arr[:, 1], "-", color="#2563eb", lw=2.2, label="Actual B601-DM q2 [rad]")
    ax4.axvspan(82 * dt, t_axis[-1], color="#fee2e2", alpha=0.55, label="Injected Stale Frame -> Damped Gravity Hold")
    ax4_t = ax4.twinx()
    ax4_t.plot(t_axis, tau_j2_trace, "-", color="#059669", lw=1.6, alpha=0.8, label="J2 MIT Torque [N·m]")
    ax4.set_title("(d) MIT Impedance Loop + Stale-Telemetry Safety Latch (No Arm Drop)")
    ax4.set_xlabel("Time [s]")
    ax4.set_ylabel("Shoulder Angle q2 [rad]", color="#1e3a8a")
    ax4_t.set_ylabel("Commanded J2 Torque [N·m]", color="#065f46")
    ax4.grid(True, alpha=0.28)
    lines1, labels1 = ax4.get_legend_handles_labels()
    lines2, labels2 = ax4_t.get_legend_handles_labels()
    ax4.legend(lines1 + lines2, labels1 + labels2, loc="lower left", fontsize=7.6)

    fig.tight_layout(rect=[0, 0, 1, 0.955])
    fig_path = out_dir / "rebot_b601_dm_engineering_profile.png"
    fig.savefig(fig_path)
    plt.close(fig)

    summary = {
        "urdf": urdf_meta,
        "workspace": {
            "max_reach_from_base_m": round(float(ws["max_reach_from_base_m"]), 4),
            "recommended_70pct_reach_m": round(float(ws["recommended_70pct_reach_m"]), 4),
            "mean_manipulability": round(float(ws["mean_manipulability"]), 5),
            "so101_max_reach_m": round(float(np.max(np.linalg.norm(so101_pts, axis=1))), 4),
        },
        "ik_waypoint_errors_mm": ik_errors_mm,
        "payload_1_5kg_max_j2_utilization_pct": round(float(np.max(util_15kg_arr[:, 1])), 2),
        "safety_fault_latch_verified": sup.fault_latched is not None,
        "post_fault_drift_rad": round(float(np.max(np.abs(sim_q_trace_arr[-1] - sim_q_trace_arr[82]))), 5),
        "figure": str(fig_path),
    }
    (out_dir / "b601_dm_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    res = run_b601_engineering_analysis()
    print(json.dumps({k: v for k, v in res.items() if k != "urdf"}, indent=2))
