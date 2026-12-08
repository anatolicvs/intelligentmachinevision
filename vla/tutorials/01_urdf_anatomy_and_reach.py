#!/usr/bin/env python3
"""Tutorial 01 — URDF Anatomy, Host Reachability & DROID Camera Geometry (Phase 1a).

Concepts taught (from ``third_party/urdf2vla`` + ``isaac-sim/`` + ``robot_control_mdps/``):
  1. **Single source of truth from URDF:** Automatic kinematic-tree inspection across
     THREE real robots already in ``intelligentmachinevision``:
       - Franka Emika Panda (7-DoF + prismatic mimic hand, ``third_party/urdf2vla``)
       - TurtleBot3 Lime (diff-drive + 6-DoF SARA arm + RealSense D435 URDF camera, ``isaac-sim/``)
       - SO-100 / SO-101 (5-DoF + single-jaw gripper MJCF, ``robot_control_mdps/``)
  2. **"Never guess" contract:** Why ``urdf2vla`` asks structured questions for
     ambiguous wheel/other joints, revolute gripper open direction, or single-jaw arms.
  3. **Host DLS ReachChecker (``configure_task``):** Proves why attaching a longer
     SimReady gripper (e.g. Robotiq 2F-85, +14.8 cm) raises the wrist during top-down
     grasps, shrinking outer reach and triggering automatic inward table shifting!
  4. **DROID 3-camera vs URDF REP 103 camera auto-discovery (``configure_camera``):**
     How ``wrist_cam`` + ``left_cam`` + ``right_cam`` cover the workspace without
     self-occlusion, and why URDF optical frames use ROS ``+Z`` vs world ``+X``.

Run:
    third_party/mujoco_playground/.venv/bin/python vla/tutorials/01_urdf_anatomy_and_reach.py --test
    pixi run python vla/tutorials/01_urdf_anatomy_and_reach.py --test
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

VLA_DIR = Path(__file__).resolve().parents[1]
if str(VLA_DIR) not in sys.path:
    sys.path.insert(0, str(VLA_DIR))

from vla_lab.urdf_bridge import (
    DUAL_FRANKA_URDF,
    FRANKA_READY_POSE,
    FRANKA_URDF,
    LIME_URDF,
    SO100_MJCF,
    URDFKinematicChain,
    inspect_so100_mjcf,
    inspect_urdf_robot,
    plan_workspace_and_cameras,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=VLA_DIR / "outputs" / "tutorial01")
    parser.add_argument("--test", action="store_true", help="Run automated verification assertions")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    print("=== Tutorial 01: URDF Anatomy, Host Reachability & DROID Camera Geometry ===")

    # 1. Inspect Franka, Dual Franka, TurtleBot3 Lime (isaac-sim), and SO-100 (robot_control_mdps)
    reports = [
        inspect_urdf_robot(FRANKA_URDF, name="franka_panda"),
        inspect_urdf_robot(DUAL_FRANKA_URDF, name="dual_franka"),
        inspect_urdf_robot(LIME_URDF, name="turtlebot3_lime"),
        inspect_so100_mjcf(SO100_MJCF),
    ]

    for r in reports:
        print(
            f"  [{r.name:16s}] fmt={r.format:4s} links={r.n_links:2d} arm_dof={len(r.arm_joints):2d} "
            f"gripper={len(r.gripper_joints)} mimic={len(r.mimic_joints)} other={len(r.other_joints)} "
            f"ee={r.ee_link:18s} urdf_cams={len(r.urdf_cameras)} questions={len(r.questions)} "
            f"(upstream_analysis={r.used_upstream_analysis})"
        )
        for q in r.questions[:2]:
            print(f"      question -> {q}")

    # 2. Host DLS ReachChecker experiment: nominal Franka hand vs +18 cm long SimReady gripper
    chain = URDFKinematicChain(FRANKA_URDF)
    q_ready = np.array([FRANKA_READY_POSE[j] for j in chain.arm_joints], dtype=np.float64)
    tcp0, app0, _, link_pts = chain.fk(q_ready)
    print(f"\n  Franka ready pose TCP = {np.round(tcp0, 4).tolist()} m, approach = {np.round(app0, 3).tolist()}")

    plan_std = plan_workspace_and_cameras(chain, q_ready, extra_gripper_length_m=0.0)
    plan_long = plan_workspace_and_cameras(chain, q_ready, extra_gripper_length_m=0.35)
    print(
        f"  Standard hand  : table_x={plan_std.table_center[0]:.3f} m "
        f"(shifted={plan_std.shifted_inward_m*100:.0f} cm, reachable={plan_std.reachable_points}/{plan_std.total_checked_points})"
    )
    print(
        f"  +35 cm gripper : table_x={plan_long.table_center[0]:.3f} m "
        f"(shifted={plan_long.shifted_inward_m*100:.0f} cm, reachable={plan_long.reachable_points}/{plan_long.total_checked_points})"
    )

    # 3. Diagnostic visualization: top-down workspace + side arm kinematics + DROID camera frustums
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), dpi=130)

    # Left subplot: Top-down workspace & DROID cameras
    ax = axes[0]
    for plan, color, label in [
        (plan_std, "#2563eb", f"Standard hand (table x={plan_std.table_center[0]:.2f} m)"),
        (plan_long, "#ea580c", f"+35 cm gripper (shifted -{plan_long.shifted_inward_m*100:.0f} cm -> x={plan_long.table_center[0]:.2f} m)"),
    ]:
        cx, cy = plan.table_center
        sx, sy, _ = plan.table_size
        rect = plt.Rectangle((cx - sx / 2, cy - sy / 2), sx, sy, fill=False, ec=color, lw=2.0, label=label)
        ax.add_patch(rect)
        sp = plt.Rectangle(
            (plan.spawn_x[0], plan.spawn_y[0]),
            plan.spawn_x[1] - plan.spawn_x[0],
            plan.spawn_y[1] - plan.spawn_y[0],
            alpha=0.22,
            color=color,
        )
        ax.add_patch(sp)
    bx, by = plan_std.bin_pos
    bsx, bsy, _ = plan_std.bin_size
    ax.add_patch(plt.Rectangle((bx - bsx / 2, by - bsy / 2), bsx, bsy, alpha=0.35, color="#1d4ed8", label="KLT bin"))
    ax.scatter([0.0], [0.0], s=110, c="#111827", marker="s", zorder=5, label="Robot base")
    ax.plot(link_pts[:, 0], link_pts[:, 1], "-o", c="#0f766e", lw=2.5, ms=4, label="Franka ready arm")
    for cam in plan_std.cameras:
        if cam["mount"] == "world":
            p = cam["pos"]
            ax.scatter([p[0]], [p[1]], s=90, marker="^", c="#dc2626", zorder=6)
            ax.annotate(str(cam["name"]), (p[0] + 0.02, p[1] + 0.02), fontsize=8, color="#991b1b")
            ax.plot([p[0], plan_std.table_center[0]], [p[1], 0.0], "--", c="#dc2626", alpha=0.45)
    ax.set_title("Top-Down Workspace & DROID Cameras (configure_task/camera)")
    ax.set_xlabel("x [m] (robot front +x)")
    ax.set_ylabel("y [m]")
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.5, loc="lower left")

    # Right subplot: Side-view arm profile + robot comparison bar chart
    ax2 = axes[1]
    ax2.plot(link_pts[:, 0], link_pts[:, 2], "-o", lw=3.0, ms=6, c="#0f766e", label="Franka Panda 7-DoF FK")
    ax2.arrow(tcp0[0], tcp0[2], app0[0] * 0.12, app0[2] * 0.12, head_width=0.025, color="#2563eb", label="Approach axis (-Z)")
    ax2.axhline(0.0, color="#92400e", lw=3.0, label="Tabletop (z = 0)")
    ax2.add_patch(plt.Rectangle((bx - bsx / 2, 0.0), bsx, plan_std.bin_size[2], alpha=0.3, color="#1d4ed8", label="KLT bin rim (14.6 cm)"))
    ax2.set_title("Side-View Kinematics (Exact panda_arm_hand.urdf)")
    ax2.set_xlabel("x [m]")
    ax2.set_ylabel("z [m]")
    ax2.set_xlim(-0.15, 0.85)
    ax2.set_ylim(-0.08, 0.95)
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8)

    fig.tight_layout()
    fig_path = args.out / "01_urdf_anatomy_and_reach.png"
    fig.savefig(fig_path)
    plt.close(fig)

    summary = {
        "robots": [
            {
                "name": r.name,
                "format": r.format,
                "arm_dof": len(r.arm_joints),
                "gripper_joints": r.gripper_joints,
                "mimic_joints": list(r.mimic_joints.keys()),
                "other_joints": r.other_joints,
                "ee_link": r.ee_link,
                "urdf_cameras": r.urdf_cameras,
                "questions": r.questions,
            }
            for r in reports
        ],
        "franka_ready_tcp_m": [round(float(v), 4) for v in tcp0],
        "franka_ready_approach": [round(float(v), 4) for v in app0],
        "workspace_standard": {
            "table_x_m": plan_std.table_center[0],
            "shifted_inward_m": plan_std.shifted_inward_m,
            "reachable": f"{plan_std.reachable_points}/{plan_std.total_checked_points}",
        },
        "workspace_long_gripper": {
            "table_x_m": plan_long.table_center[0],
            "shifted_inward_m": plan_long.shifted_inward_m,
            "reachable": f"{plan_long.reachable_points}/{plan_long.total_checked_points}",
        },
        "figure": str(fig_path),
    }
    (args.out / "01_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"  Saved figure -> {fig_path}")

    if args.test:
        franka, dual, lime, so100 = reports
        assert len(franka.arm_joints) == 7 and len(franka.gripper_joints) == 2, f"Franka parse mismatch: {franka}"
        assert len(dual.arm_joints) == 14 and len(dual.gripper_joints) == 4, f"Dual Franka parse mismatch: {dual}"
        assert len(lime.arm_joints) == 6 and len(lime.other_joints) >= 2, f"Lime parse mismatch: {lime}"
        assert len(lime.urdf_cameras) >= 1, "Expected TurtleBot3 Lime RealSense D435 camera discovered from URDF"
        assert len(so100.arm_joints) == 5 and len(so100.gripper_joints) == 1, f"SO-100 MJCF mismatch: {so100}"
        assert app0[2] < -0.95, f"Franka ready pose should point straight down (-Z), got {app0}"
        assert plan_std.reachable_points == plan_std.total_checked_points, "Standard Franka workspace not fully reachable"
        assert plan_long.shifted_inward_m >= 0.04, (
            f"Long gripper should trigger inward table shift, got {plan_long.shifted_inward_m}"
        )
        print("[01][test] URDF anatomy (Franka/Dual/Lime/SO-100), DROID cameras & ReachChecker shift -> PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
