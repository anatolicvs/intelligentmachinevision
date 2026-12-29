#!/usr/bin/env python3
"""Tutorial 04: convert the demonstrations to the GR00T data layout and keep the gripper opening learnable.

Concepts:
  - Native layout: 7 joint angles and the gripper, three cameras, chunks of 16 steps.
  - DROID layout: hand position, two rows of the hand rotation, the gripper (1 = closed) and 7 joint angles.
    This gives 17 numbers for each step. The layout has two cameras and chunks of 40 steps.
  - Isaac-GR00T takes a training window only where the whole chunk fits into the episode. Our demonstrations end soon
    after the release: the gripper command opens 15 steps before the end. With chunks of 40 steps, the opening is at
    position 25 or later (counted from 0). The robot executes only the first 16 steps of a chunk.
  - The authors of urdf2vla saw the result with their first model in the DROID layout. In 3 of 3 episodes it carried
    the object to the box and did not release it. The training loss had gone down to 0.006
    (``third_party/urdf2vla/DEVELOPMENT.md``).
  - ``hold_tail`` repairs this. It repeats the last frame H - 1 times (H = chunk length). A window can then start at
    every recorded step, and the check ``gripper_timing`` passes.

Input: the episodes of tutorial 03. If they are missing, the script collects 12 episodes.
Output in ``vla/outputs/tutorial04`` (``--out`` changes the folder): three datasets, a figure and ``04_summary.json``.

Limit: the converter writes no camera videos, and it writes Parquet files only if pyarrow is installed. The output
shows the format, but it is not a complete training set for GR00T.

Run (a few seconds on a CPU):
    third_party/mujoco_playground/.venv/bin/python vla/tutorials/04_groot_dataset_and_tail_padding.py --test
    pixi run --frozen python vla/tutorials/04_groot_dataset_and_tail_padding.py --test

Use the same Python as in tutorial 03: the default pixi environment has no h5py and cannot read ``demos.hdf5``.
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
    # Tutorial 03 has not run yet: collect 12 episodes here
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

    print("=== Tutorial 04: GR00T data layout and hold_tail ===")
    episodes, meta = _ensure_demos(args.demos)
    print(f"  Loaded {len(episodes)} demos (robot={meta['robot_name']}, fps={meta['fps']})")

    native_padded = convert_to_lerobot_groot(
        episodes, meta, args.out / "demos_native_gr00t", layout="native", action_horizon=16, pad_tail=True
    )
    # The DROID layout without and with hold_tail: only the second one passes gripper_timing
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

    # The two rotation rows must have length 1 and be orthogonal
    from urdf2vla.gr00t.droid import eef_9d

    eef = eef_9d(episodes[0].tcp_pos, episodes[0].tcp_quat_xyzw)
    rows = eef[:, 3:].reshape(-1, 2, 3)
    ortho_err = float(np.max(np.abs(np.einsum("nij,nkj->nik", rows, rows) - np.eye(2)[None])))
    print(f"  DROID eef_9d 6D rotation max orthonormality error = {ortho_err:.2e}")

    # Episode 0: the last window without hold_tail, and a window that holds the release with hold_tail
    g0 = episodes[0].actions[:, -1]
    T = len(g0)
    r_step = last_change(g0) or (T - 8)
    last_start_unpad = max(T - DROID_ACTION_HORIZON, 0)

    fig, axes = plt.subplots(2, 1, figsize=(11.0, 6.0), dpi=130, sharex=False)
    ax0 = axes[0]
    ax0.step(np.arange(T), g0, where="post", lw=2.2, c="#111827", label="Gripper action (0=closed, 1=open)")
    ax0.axvline(r_step, c="#dc2626", ls="--", lw=1.8, label=f"Release step r={r_step}")
    ax0.axvspan(
        last_start_unpad,
        last_start_unpad + EXECUTION_HORIZON,
        alpha=0.28,
        color="#dc2626",
        label=f"First 16 steps of the last window: [{last_start_unpad}, {last_start_unpad + EXECUTION_HORIZON})",
    )
    ax0.set_title("Without hold_tail (chunks of 40 steps): the first 16 steps of the last window end before the release")
    ax0.set_ylabel("Gripper [0..1]")
    ax0.set_xlim(0, T + DROID_ACTION_HORIZON)
    ax0.grid(True, alpha=0.3)
    ax0.legend(fontsize=8, loc="lower left")

    ax1 = axes[1]
    g0_pad = np.concatenate([g0, np.full(DROID_ACTION_HORIZON - 1, g0[-1])])
    ax1.step(np.arange(len(g0_pad)), g0_pad, where="post", lw=2.2, c="#16a34a", label="Gripper action with hold_tail (39 more frames)")
    ax1.axvline(r_step, c="#dc2626", ls="--", lw=1.8, label=f"Release step r={r_step}")
    ax1.axvline(T - 1, c="#6b7280", ls=":", lw=1.5, label=f"End of the recorded episode ({T} steps)")
    ax1.axvspan(
        max(r_step - 6, 0),
        max(r_step - 6, 0) + EXECUTION_HORIZON,
        alpha=0.28,
        color="#16a34a",
        label=f"First 16 steps of a later window: [{max(r_step - 6, 0)}, {max(r_step - 6, 0) + EXECUTION_HORIZON})",
    )
    ax1.set_title("With hold_tail: a window can start later, so its first 16 steps hold the release")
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
        assert native_padded["gripper_timing"]["ok"], "The native dataset with hold_tail must pass gripper_timing"
        assert not droid_unpadded["gripper_timing"]["ok"], (
            "The DROID dataset without hold_tail must fail gripper_timing"
        )
        assert droid_padded["gripper_timing"]["ok"], "The DROID dataset with hold_tail must pass gripper_timing"
        assert ortho_err < 1e-4, f"DROID 6D rotation not orthonormal: {ortho_err}"
        assert (args.out / "demos_native_gr00t" / "meta" / "modality.json").exists()
        assert (args.out / "demos_native_gr00t" / "urdf2vla_modality_franka.py").exists()
        print("[04][test] modality files, rotation rows, gripper_timing with and without hold_tail -> PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
