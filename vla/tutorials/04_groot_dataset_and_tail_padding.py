#!/usr/bin/env python3
"""Tutorial 04 — LeRobot v2.1 + GR00T N1.7 Conversion & The ``hold_tail`` Gripper-Release Proof (Phase 3a).

Concepts taught (directly calling ``third_party/urdf2vla/src/urdf2vla/gr00t/``):
  1. **HDF5 v2 -> LeRobot v2.1 + GR00T N1.7 ``meta/modality.json`` & ``urdf2vla_modality_*.py``:**
     Builds both the **native** layout (7-DoF relative arm + 1-D absolute gripper + 3 cameras)
     and the **DROID** layout (``eef_9d`` position + top 2 rows of corrected rotation matrix +
     inverted ``gripper_position`` + zero-padded 7-DoF joints + 2 cameras, horizon 40).
  2. **The ``never_released`` mystery solved mathematically (`urdf2vla.gr00t.episodes`):**
     Isaac-GR00T samples training windows ONLY from ``t in [0, T - H]`` where a full
     action chunk of length ``H`` fits (`H = 16` native, `H = 40` DROID).
     Because a successful pick-and-place episode ends shortly after opening the gripper
     (e.g. ``8`` hold steps after release), in an **unpadded** DROID dataset (`H = 40`),
     the release transition lies at chunk offset ``>= 40 - 8 = 32``, which is **beyond**
     the ``execution_horizon = 16`` steps executed at evaluation!
     Result: training loss drops smoothly to `0.006`, yet the robot carries the object to
     the bin and **never lets go**!
     Fix: ``hold_tail(T, H)`` appends ``H - 1`` copies of the final open-and-still frame,
     making every release transition learnable inside ``[0, H_exec)`` and passing ``gripper_timing``!

Run:
    third_party/mujoco_playground/.venv/bin/python vla/tutorials/04_groot_dataset_and_tail_padding.py --test
    pixi run python vla/tutorials/04_groot_dataset_and_tail_padding.py --test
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

from vla_lab.dataset_pipeline import (
    DROID_ACTION_HORIZON,
    EXECUTION_HORIZON,
    convert_to_lerobot_groot,
    last_change,
    load_demos,
    save_demos_hdf5,
)


def _ensure_demos(demos_path: Path):
    if demos_path.exists() or demos_path.with_suffix(".npz").exists():
        return load_demos(demos_path)
    # Self-contained fallback: collect 12 demos automatically if Tutorial 03 has not run yet
    sys.path.insert(0, str(VLA_DIR / "tutorials"))
    from importlib import import_module

    t03 = import_module("03_scripted_collection_and_gates")
    demos, _, _ = t03.collect_scripted_demos(num_demos=12, image_size=64, seed=0)
    saved = save_demos_hdf5(demos, demos_path, robot_name="franka", fps=20.0)
    return load_demos(saved)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--demos", type=Path, default=VLA_DIR / "outputs" / "tutorial03" / "demos.hdf5")
    parser.add_argument("--out", type=Path, default=VLA_DIR / "outputs" / "tutorial04")
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    print("=== Tutorial 04: LeRobot v2.1 / GR00T N1.7 Conversion & hold_tail Proof ===")
    episodes, meta = _ensure_demos(args.demos)
    print(f"  Loaded {len(episodes)} demos (robot={meta['robot_name']}, fps={meta['fps']})")

    # 1. Native layout (horizon 16): padded vs unpadded
    native_padded = convert_to_lerobot_groot(
        episodes, meta, args.out / "demos_native_gr00t", layout="native", action_horizon=16, pad_tail=True
    )
    # 2. DROID layout (horizon 40): unpadded (FAILS gripper_timing!) vs padded (PASSES!)
    droid_unpadded = convert_to_lerobot_groot(
        episodes, meta, args.out / "demos_droid_unpadded", layout="droid", action_horizon=DROID_ACTION_HORIZON, pad_tail=False
    )
    droid_padded = convert_to_lerobot_groot(
        episodes, meta, args.out / "demos_droid_gr00t", layout="droid", action_horizon=DROID_ACTION_HORIZON, pad_tail=True
    )

    for label, res in [
        ("Native (H=16, hold_tail=True) ", native_padded),
        ("DROID  (H=40, hold_tail=False)", droid_unpadded),
        ("DROID  (H=40, hold_tail=True) ", droid_padded),
    ]:
        gt = res["gripper_timing"]
        print(
            f"  {label} -> frames={res['total_frames']:5d}, parquet={res['wrote_parquet']}, "
            f"gripper_timing={'OK' if gt['ok'] else 'FAIL'} "
            f"(min_steps_after_release={gt['min_steps_after_last_change']}, "
            f"unlearnable_eps={len(gt['episodes_change_not_learnable'])}/{res['episodes']})"
        )

    # 3. Verify DROID eef_9d rotation orthonormality on episode 0
    from urdf2vla.gr00t.droid import eef_9d

    eef = eef_9d(episodes[0].tcp_pos, episodes[0].tcp_quat_xyzw)
    rows = eef[:, 3:].reshape(-1, 2, 3)
    ortho_err = float(np.max(np.abs(np.einsum("nij,nkj->nik", rows, rows) - np.eye(2)[None])))
    print(f"  DROID eef_9d 6D rotation max orthonormality error = {ortho_err:.2e}")

    # 4. Illustrate window-truncation geometry on episode 0
    g0 = episodes[0].actions[:, -1]
    T = len(g0)
    r_step = last_change(g0) or (T - 8)
    last_start_unpad = max(T - DROID_ACTION_HORIZON, 0)
    last_start_pad = T - 1  # because T' = T + (H - 1), so T' - H = T - 1

    fig, axes = plt.subplots(2, 1, figsize=(11.0, 6.0), dpi=130, sharex=False)
    ax0 = axes[0]
    ax0.step(np.arange(T), g0, where="post", lw=2.2, c="#111827", label="Gripper action (0=closed, 1=open)")
    ax0.axvline(r_step, c="#dc2626", ls="--", lw=1.8, label=f"Release step r={r_step}")
    ax0.axvspan(
        last_start_unpad,
        last_start_unpad + EXECUTION_HORIZON,
        alpha=0.28,
        color="#dc2626",
        label=f"Latest unpadded DROID executed prefix [{last_start_unpad}, {last_start_unpad + EXECUTION_HORIZON}) — MISSES release!",
    )
    ax0.set_title("BEFORE hold_tail (DROID H=40): Latest Training Window Executes Before Gripper Opens")
    ax0.set_ylabel("Gripper [0..1]")
    ax0.set_xlim(0, T + DROID_ACTION_HORIZON)
    ax0.grid(True, alpha=0.3)
    ax0.legend(fontsize=8, loc="lower left")

    ax1 = axes[1]
    g0_pad = np.concatenate([g0, np.full(DROID_ACTION_HORIZON - 1, g0[-1])])
    ax1.step(np.arange(len(g0_pad)), g0_pad, where="post", lw=2.2, c="#16a34a", label="Gripper action + hold_tail (H-1 frames)")
    ax1.axvline(r_step, c="#dc2626", ls="--", lw=1.8, label=f"Release step r={r_step}")
    ax1.axvline(T - 1, c="#6b7280", ls=":", lw=1.5, label=f"Original episode end T={T}")
    ax1.axvspan(
        max(r_step - 6, 0),
        max(r_step - 6, 0) + EXECUTION_HORIZON,
        alpha=0.28,
        color="#16a34a",
        label=f"Valid padded window [{max(r_step - 6, 0)}, {max(r_step - 6, 0) + EXECUTION_HORIZON}) — CAPTURES release!",
    )
    ax1.set_title("AFTER hold_tail (urdf2vla fix): Release Transition Appears Inside Executable Prefix [0, H_exec)")
    ax1.set_xlabel("Episode step")
    ax1.set_ylabel("Gripper [0..1]")
    ax1.set_xlim(0, T + DROID_ACTION_HORIZON)
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8, loc="lower left")

    fig.tight_layout()
    fig_path = args.out / "04_hold_tail_gripper_timing.png"
    fig.savefig(fig_path)
    plt.close(fig)

    summary = {
        "native_padded": native_padded,
        "droid_unpadded": droid_unpadded,
        "droid_padded": droid_padded,
        "eef_9d_max_ortho_error": ortho_err,
        "figure": str(fig_path),
    }
    (args.out / "04_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"  Saved figure -> {fig_path}")

    if args.test:
        assert native_padded["gripper_timing"]["ok"], "Native padded dataset should pass gripper_timing"
        assert not droid_unpadded["gripper_timing"]["ok"], (
            "Unpadded DROID (H=40) MUST fail gripper_timing to prove the urdf2vla never_released bug!"
        )
        assert droid_padded["gripper_timing"]["ok"], "Padded DROID dataset must pass gripper_timing"
        assert ortho_err < 1e-4, f"DROID 6D rotation not orthonormal: {ortho_err}"
        assert (args.out / "demos_native_gr00t" / "meta" / "modality.json").exists()
        assert (args.out / "demos_native_gr00t" / "urdf2vla_modality_franka.py").exists()
        print("[04][test] LeRobot v2.1 + GR00T modality.json, DROID eef_9d & hold_tail proof -> PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
