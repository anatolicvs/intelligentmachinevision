#!/usr/bin/env python3
"""Simulation checks of the reBot-Arm B601-DM: workspace, IK path, holding torque and safety supervisor.

Writes one figure and b601_dm_summary.json to hardware/rebot_b601_dm/figures/. Run from the repository root:
  third_party/mujoco_playground/.venv/bin/python hardware/rebot_b601_dm/generate_figures.py
"""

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
    B601_HOME_Q,
    ReBotB601Twin,
    inspect_b601_urdf,
    sample_so101_workspace,
)

# "Working radius: < 70% reach (450 mm)" in
# third_party/reBot-DevArm/hardware/reBot_B601_DM/performance_testing/Performance_Testing.md
VENDOR_WORKING_RADIUS_M = 0.45


def run_b601_engineering_analysis(out_dir: Path | None = None) -> dict:
    out_dir = out_dir or (Path(__file__).resolve().parent / "figures")
    out_dir.mkdir(parents=True, exist_ok=True)

    urdf_meta = inspect_b601_urdf()
    twin = ReBotB601Twin()
    ws = twin.sample_workspace(n_samples=1600, seed=7)
    so101_pts = sample_so101_workspace(n_samples=900, seed=7)

    # IK for a pick-and-place path of the `tcp` site
    waypoints_xyz = [
        twin.fk_tcp(B601_HOME_Q)[0],
        np.array([0.36, -0.13, 0.18]),  # pre-grasp above red_cube
        np.array([0.36, -0.13, 0.06]),  # grasp; the fingertips end below the table top
        np.array([0.42, 0.00, 0.26]),   # lift
        np.array([0.44, 0.13, 0.10]),   # place
    ]
    key_qs = [B601_HOME_Q.copy()]
    ik_errors_mm = []
    for target in waypoints_xyz[1:]:
        q_sol, err_m, ok = twin.solve_ik_6d(target, target_approach_dir=np.array([0.0, 0.0, -1.0]), q_init=key_qs[-1])
        assert ok, f"B601-DM IK failed for {target}: err={err_m}"
        key_qs.append(q_sol)
        ik_errors_mm.append(round(err_m * 1000.0, 3))

    # Join the poses with quintic segments (97 points).
    traj_q = []
    for i in range(len(key_qs) - 1):
        s = np.linspace(0.0, 1.0, 25)[:, None]
        tau = 10 * s**3 - 15 * s**4 + 6 * s**5
        seg = key_qs[i][None, :] + tau * (key_qs[i + 1] - key_qs[i])[None, :]
        traj_q.append(seg[:-1] if i + 1 < len(key_qs) - 1 else seg)
    traj_q_arr = np.concatenate(traj_q, axis=0)
    tcp_path = np.array([twin.fk_tcp(q)[0] for q in traj_q_arr])

    # Static torque at growing reach, without payload and with 1.5 kg (the payload in the vendor README)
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

    # Follow the path through the safety supervisor.
    sup = B601SafetySupervisor(twin)
    sup.reset(B601_HOME_Q)
    q_sim = B601_HOME_Q.copy()
    dq_sim = np.zeros(6)
    dt = 0.02
    sim_q_trace, kp_trace, tau_j2_trace = [], [], []
    for step_idx, q_des in enumerate(traj_q_arr):
        obs_age = 0.25 if step_idx >= 82 else 0.01  # stale observation from t = 1.64 s
        cmds, info = sup.compute_safe_mit_commands(q_des, q_sim, dq_sim, obs_age_s=obs_age, payload_kg=1.0)
        # Simple joint model: hand-set inertias and damping, gravity torque from MuJoCo
        tau_cmd = np.array([c.kp * (c.q_des - q_sim[j]) + c.kd * (c.dq_des - dq_sim[j]) + c.tau_ff for j, c in enumerate(cmds[:6])])
        tau_grav = twin.gravity_and_payload_torque(q_sim, payload_kg=1.0)
        qdd = (tau_cmd - tau_grav - 1.2 * dq_sim) / np.array([0.18, 0.35, 0.25, 0.08, 0.06, 0.04])
        dq_sim = np.clip(dq_sim + dt * qdd, -3.0, 3.0)
        q_sim = np.clip(q_sim + dt * dq_sim, twin.lower, twin.upper)
        sim_q_trace.append(q_sim.copy())
        kp_trace.append(cmds[1].kp)
        tau_j2_trace.append(tau_cmd[1])

    sim_q_trace_arr = np.stack(sim_q_trace, axis=0)

    plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 10.5, "axes.labelsize": 9.5})
    fig = plt.figure(figsize=(15.5, 9.8), dpi=180)
    fig.suptitle(
        "reBot-Arm B601-DM in MuJoCo: poses, workspace, holding torque and safety supervisor",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )

    # Panel a: five poses and the path of the `tcp` site
    ax1 = fig.add_subplot(2, 2, 1, projection="3d")
    colors_pose = ["#64748b", "#2563eb", "#059669", "#d97706", "#7c3aed"]
    labels_pose = ["Home", "Pre-grasp", "Grasp", "Lift", "Place"]
    for q_pose, col, lbl in zip(key_qs, colors_pose, labels_pose):
        chain = twin.link_chain_positions(q_pose)
        ax1.plot(chain[:, 0], chain[:, 1], chain[:, 2], "-o", color=col, lw=2.4, ms=4.2, alpha=0.88, label=lbl)
    ax1.plot(tcp_path[:, 0], tcp_path[:, 1], tcp_path[:, 2], "--", color="#dc2626", lw=2.0, label="Path of the tcp site")
    ax1.set_title("(a) Five poses of a pick-and-place path")
    ax1.set_xlabel("X [m]")
    ax1.set_ylabel("Y [m]")
    ax1.set_zlabel("Z [m]")
    ax1.set_xlim(-0.05, 0.62)
    ax1.set_ylim(-0.30, 0.30)
    ax1.set_zlim(0.0, 0.58)
    ax1.view_init(elev=24, azim=-48)
    ax1.legend(loc="upper left", fontsize=7.8, ncol=2)

    # Panel b: sampled workspace of the B601-DM and the SO-101
    ax2 = fig.add_subplot(2, 2, 2)
    b601_pts = ws["positions"]
    b601_r = np.hypot(b601_pts[:, 0], b601_pts[:, 1])
    so_r = np.hypot(so101_pts[:, 0], so101_pts[:, 1])
    sc = ax2.scatter(b601_r, b601_pts[:, 2], c=ws["manipulability"], cmap="viridis", s=10, alpha=0.65, label="B601-DM, tcp site (6 joints)")
    ax2.scatter(so_r, so101_pts[:, 2], color="#ef4444", s=8, alpha=0.35, label="SO-101, gripper body (5 joints)")
    ax2.axvline(VENDOR_WORKING_RADIUS_M, color="#0f172a", ls="--", lw=1.3, label=f"Vendor working radius ({VENDOR_WORKING_RADIUS_M:.2f} m)")
    cbar = fig.colorbar(sc, ax=ax2, pad=0.02)
    cbar.set_label("Yoshikawa manipulability of the B601-DM")
    ax2.set_title("(b) Reachable points for random joint angles")
    ax2.set_xlabel("Horizontal radius sqrt(X² + Y²) [m]")
    ax2.set_ylabel("Height Z [m]")
    ax2.grid(True, alpha=0.28)
    ax2.legend(loc="upper right", fontsize=8.0)

    # Panel c: static torque as a share of the peak torque
    ax3 = fig.add_subplot(2, 2, 3)
    ax3.plot(solved_reaches, util_0kg_arr[:, 1], "--o", color="#3b82f6", lw=1.8, ms=4, label="Joint 2 (27 N·m), 0 kg")
    ax3.plot(solved_reaches, util_15kg_arr[:, 1], "-o", color="#1d4ed8", lw=2.3, ms=5, label="Joint 2 (27 N·m), 1.5 kg")
    ax3.plot(solved_reaches, util_15kg_arr[:, 2], "-s", color="#059669", lw=2.0, ms=4.5, label="Joint 3 (27 N·m), 1.5 kg")
    ax3.plot(solved_reaches, util_15kg_arr[:, 3], "-^", color="#d97706", lw=2.0, ms=4.5, label="Joint 4 (7 N·m), 1.5 kg")
    ax3.axhline(85.0, color="#dc2626", ls=":", lw=1.5, label="Feed-forward limit of the supervisor (85 %)")
    ax3.axvspan(0.22, VENDOR_WORKING_RADIUS_M, color="#dcfce7", alpha=0.35, label="Vendor working radius")
    ax3.set_title("(c) Static holding torque at a height of 0.18 m")
    ax3.set_xlabel("Forward distance X of the tcp site [m]")
    ax3.set_ylabel("Holding torque [% of the peak torque]")
    ax3.set_ylim(0, 100)
    ax3.grid(True, alpha=0.28)
    ax3.legend(loc="upper left", fontsize=7.6)

    # Panel d: simulated tracking of joint 2, and the hold after the stale observation
    ax4 = fig.add_subplot(2, 2, 4)
    t_axis = np.arange(len(traj_q_arr)) * dt
    ax4.plot(t_axis, traj_q_arr[:, 1], "--", color="#64748b", lw=1.7, label="Target of joint 2 [rad]")
    ax4.plot(t_axis, sim_q_trace_arr[:, 1], "-", color="#2563eb", lw=2.2, label="Simulated joint 2 [rad]")
    ax4.axvspan(82 * dt, t_axis[-1], color="#fee2e2", alpha=0.55, label="Stale observation: damped gravity hold")
    ax4_t = ax4.twinx()
    ax4_t.plot(t_axis, tau_j2_trace, "-", color="#059669", lw=1.6, alpha=0.8, label="Motor torque of joint 2 [N·m] (right)")
    ax4.set_title("(d) Simulated tracking of joint 2, and the hold after a stale observation")
    ax4.set_xlabel("Time [s]")
    ax4.set_ylabel("Angle of joint 2 [rad]", color="#1e3a8a")
    ax4_t.set_ylabel("Motor torque of joint 2 [N·m]", color="#065f46")
    ax4.grid(True, alpha=0.28)
    lines1, labels1 = ax4.get_legend_handles_labels()
    lines2, labels2 = ax4_t.get_legend_handles_labels()
    ax4.legend(lines1 + lines2, labels1 + labels2, loc="upper center", fontsize=7.6)

    fig.tight_layout(rect=[0, 0, 1, 0.955])
    fig_path = out_dir / "rebot_b601_dm_engineering_profile.png"
    fig.savefig(fig_path)
    plt.close(fig)

    summary = {
        "urdf": urdf_meta,
        "workspace": {
            "max_reach_from_base_m": round(float(ws["max_reach_from_base_m"]), 4),
            "mean_manipulability": round(float(ws["mean_manipulability"]), 5),
            "so101_max_reach_m": round(float(np.max(np.linalg.norm(so101_pts, axis=1))), 4),
        },
        "ik_waypoint_errors_mm": ik_errors_mm,
        "payload_1_5kg_max_j2_utilization_pct": round(float(np.max(util_15kg_arr[:, 1])), 2),
        "safety_fault_latched": sup.fault_latched is not None,
        "post_fault_drift_rad": round(float(np.max(np.abs(sim_q_trace_arr[-1] - sim_q_trace_arr[82]))), 5),
        "figure": str(fig_path.relative_to(REPO_ROOT)),
    }
    (out_dir / "b601_dm_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    res = run_b601_engineering_analysis()
    print(json.dumps({k: v for k, v in res.items() if k != "urdf"}, indent=2))
