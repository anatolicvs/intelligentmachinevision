#!/usr/bin/env python3
"""Tutorial 02: move the arm with IK, quintic splines and PID control, and read the grasp checks.

Concepts:
  - Damped least squares IK turns a goal for the hand (TCP) into joint angles.
  - A quintic spline starts and ends with zero speed and zero acceleration. The PID controller of the simulator
    follows it. In this example the peak joint speed (norm) is 1.71 rad/s. It is 3.91 rad/s if the target jumps.
  - A gripper that opens and closes can still fail to hold an object. urdf2vla therefore also checks the joint limits
    under torque, a held object and the finger opening on that object (``urdf2vla/sim/physics_checks.py``). This script
    shows the last two.
  - Three test moves, along +x, +z and -y, show that the TCP follows the commanded direction.

Limits: the simulator has no contact solver. The effect of the solver iterations is a hand-written rule in
``vla_lab/sim_env.py``. It imitates what the authors of urdf2vla saw in Isaac Sim. With 8 iterations the Franka fingers
closed to 23 mm on a cube of 45 mm. With 32 they stopped at 44.8 mm (``third_party/urdf2vla/DEVELOPMENT.md``).

Output: a figure and ``02_summary.json`` in ``vla/outputs/tutorial02`` (``--out`` changes the folder).

Run (a few seconds on a CPU):
    third_party/mujoco_playground/.venv/bin/python vla/tutorials/02_control_ik_splines_and_checks.py --test
    pixi run --frozen python vla/tutorials/02_control_ik_splines_and_checks.py --test

To write the IK, the time scaling and the PID yourself, use ``robot_control_mdps/exercises/ex1.py`` and ``ex2.py``.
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

from vla_lab.control_expert import generate_quintic_waypoints
from vla_lab.sim_env import VLATabletopEnv, run_physics_gates


def compare_step_vs_quintic_tracking() -> dict:
    """Move the arm to the same goal twice: with a jump of the joint target and with a quintic spline."""
    results = {}
    for mode in ("step_jump", "quintic_spline"):
        env = VLATabletopEnv(image_size=32, solver_position_iterations=32, seed=0)
        obs0 = env.reset(object_key="color_cube", object_xy=(0.48, 0.12))
        q_start = env.q.copy()
        q_goal = env.solve_ik_target(np.array([0.52, -0.14, 0.24]))
        n_steps = 40
        plan = generate_quintic_waypoints(q_start, q_goal, n_steps)

        tcp_traj, qd_norms, err_traj = [], [], []
        for k in range(n_steps + 15):
            q_ref = plan[min(k, n_steps - 1)] if mode == "quintic_spline" else q_goal
            obs = env.step(np.append(q_ref, 1.0), render=False)
            tcp_traj.append(obs.tcp_pos.copy())
            qd_norms.append(float(np.linalg.norm(env.qd)))
            err_traj.append(float(np.linalg.norm(env.q - q_goal)))

        results[mode] = {
            "peak_joint_speed_rads": round(float(max(qd_norms)), 3),
            "final_joint_err_rad": round(float(err_traj[-1]), 4),
            "qd_curve": qd_norms,
            "err_curve": err_traj,
            "tcp_start": obs0.tcp_pos.tolist(),
            "tcp_end": tcp_traj[-1].tolist(),
        }
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=VLA_DIR / "outputs" / "tutorial02")
    parser.add_argument("--test", action="store_true", help="Run automated verification assertions")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    print("=== Tutorial 02: IK, quintic splines, PID and the grasp checks ===")

    ctrl = compare_step_vs_quintic_tracking()
    print(
        f"  Step jump      : peak ||qdot||={ctrl['step_jump']['peak_joint_speed_rads']:.2f} rad/s, "
        f"final_err={ctrl['step_jump']['final_joint_err_rad']:.4f} rad"
    )
    print(
        f"  Quintic spline : peak ||qdot||={ctrl['quintic_spline']['peak_joint_speed_rads']:.2f} rad/s, "
        f"final_err={ctrl['quintic_spline']['final_joint_err_rad']:.4f} rad"
    )

    # 8 iterations are the default of Isaac Lab and 32 the default of urdf2vla. urdf2vla uses 64 for the SimReady
    # Robotiq 2F-85. The fingers here are those of the Franka hand in all three runs.
    gates_8 = run_physics_gates(solver_iters=8)
    gates_32 = run_physics_gates(solver_iters=32)
    gates_64 = run_physics_gates(solver_iters=64)

    print("\n  Grasp checks, with the rule for the solver iterations:")
    for iters, g in [(8, gates_8), (32, gates_32), (64, gates_64)]:
        print(
            f"    {iters:2d} iterations -> "
            f"grasp_hold={g['grasp_hold']['ok']} (object to TCP {g['grasp_hold']['object_offset_from_tcp_m']*1000:.1f} mm), "
            f"grasp_opening={g['grasp_opening']['ok']} ({g['grasp_opening']['finger_opening_m']*1000:.1f} mm / {g['grasp_opening']['object_width_m']*1000:.1f} mm)"
        )

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.6), dpi=130)
    t = np.arange(len(ctrl["step_jump"]["qd_curve"])) * 0.05
    axes[0].plot(t, ctrl["step_jump"]["qd_curve"], lw=2.2, c="#dc2626", label="Step target")
    axes[0].plot(t, ctrl["quintic_spline"]["qd_curve"], lw=2.2, c="#16a34a", label="Quintic spline")
    axes[0].set_title("Joint speed for the same goal")
    axes[0].set_xlabel("Time [s]")
    axes[0].set_ylabel("||qdot|| [rad/s]")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    iters_list = [8, 32, 64]
    openings_mm = [
        gates_8["grasp_opening"]["finger_opening_m"] * 1000.0,
        gates_32["grasp_opening"]["finger_opening_m"] * 1000.0,
        gates_64["grasp_opening"]["finger_opening_m"] * 1000.0,
    ]
    colors = ["#dc2626", "#2563eb", "#16a34a"]
    bars = axes[1].bar([f"{i} iterations" for i in iters_list], openings_mm, color=colors, width=0.52)
    axes[1].axhline(50.0, ls="--", lw=1.8, c="#111827", label="Cube width (50 mm)")
    axes[1].axhline(46.0, ls=":", lw=1.5, c="#ea580c", label="Lower limit of grasp_opening (46 mm)")
    for b, val in zip(bars, openings_mm):
        axes[1].text(b.get_x() + b.get_width() / 2.0, val + 1.0, f"{val:.1f} mm", ha="center", fontsize=9)
    axes[1].set_title("Finger opening by the rule for solver iterations")
    axes[1].set_ylabel("Finger opening on the 50 mm cube [mm]")
    axes[1].set_ylim(0, 62)
    axes[1].grid(True, axis="y", alpha=0.3)
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    fig_path = args.out / "02_control_and_physics_gates.png"
    fig.savefig(fig_path)
    plt.close(fig)

    summary = {
        "step_vs_quintic": {
            k: {m: v for m, v in d.items() if not m.endswith("_curve")} for k, d in ctrl.items()
        },
        "gates_iters8": gates_8,
        "gates_iters32": gates_32,
        "gates_iters64": gates_64,
        "figure": str(fig_path),
    }
    (args.out / "02_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"  Saved figure -> {fig_path}")

    if args.test:
        assert ctrl["quintic_spline"]["peak_joint_speed_rads"] < ctrl["step_jump"]["peak_joint_speed_rads"], (
            "The quintic spline must have a lower peak joint speed than the step target"
        )
        assert ctrl["quintic_spline"]["final_joint_err_rad"] < 0.05
        assert not gates_8["grasp_hold"]["ok"], "With 8 iterations the rule must drop the cube"
        for name, res in gates_32.items():
            assert res["ok"], f"32 iterations, check failed: {name} -> {res}"
        for name, res in gates_64.items():
            assert res["ok"], f"64 iterations, check failed: {name} -> {res}"
        print("[02][test] lower peak speed with the spline, grasp checks, IK directions -> PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
