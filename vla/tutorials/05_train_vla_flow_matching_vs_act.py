#!/usr/bin/env python3
"""Tutorial 05: train a flow-matching policy and an L1 policy, and check offline whether they open the gripper.

Concepts:
  - Flow matching, as in GR00T and pi0: the network learns a velocity that moves noise to an action chunk.
    Eight Euler steps follow this velocity.
  - L1 regression, as in ACT: the network predicts the whole chunk in one pass.
  - Both policies predict arm actions relative to the current joint angles, and an absolute gripper action. The GR00T
    modality file of urdf2vla uses the same choice.
  - The release check needs no simulator. It asks the policy 4 and 10 steps before the recorded release. It counts how
    often the gripper opens within 16 steps. These settings come from ``urdf2vla/gr00t/release_check.py``.
  - A third policy trains with L1 loss, without hold_tail (tutorial 04) and with chunks of 36 steps. Its training
    windows never hold the release in the first 16 steps, and it fails the check. It also has longer chunks and half
    the epochs of the other two. Thus this run shows the effect, but it does not isolate the cause.

Input: the episodes of tutorial 03. If they are missing, the script collects 20 episodes.
Output in ``vla/outputs/tutorial05`` (``--out`` changes the folder): ``vla_flow_matching.pt``, ``vla_act.pt``, a figure
and ``05_summary.json``.

Run on a GPU that PyTorch supports, or on a CPU (about 8 minutes):
    third_party/mujoco_playground/.venv/bin/python vla/tutorials/05_train_vla_flow_matching_vs_act.py --test
    sbatch --export=ALL,ENGINE=vla_lab,EPOCHS=60 slurms/vla_train_groot.sh
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

VLA_DIR = Path(__file__).resolve().parents[1]
if str(VLA_DIR) not in sys.path:
    sys.path.insert(0, str(VLA_DIR))

from vla_lab.dataset_pipeline import VLAChunkDataset, load_demos, save_demos_hdf5
from vla_lab.eval_diagnostics import VLAPolicyAdapter, run_offline_release_check
from vla_lab.models import ActionChunkingVLA, FlowMatchingVLA, select_device


def _ensure_demos(demos_path: Path):
    if demos_path.exists() or demos_path.with_suffix(".npz").exists():
        return load_demos(demos_path)
    sys.path.insert(0, str(VLA_DIR / "tutorials"))
    from importlib import import_module

    t03 = import_module("03_scripted_collection_and_gates")
    demos, _, _ = t03.collect_scripted_demos(num_demos=20, image_size=64, seed=0)
    saved = save_demos_hdf5(demos, demos_path, robot_name="franka", fps=20.0)
    return load_demos(saved)


def train_one_model(
    model: torch.nn.Module,
    dataset: VLAChunkDataset,
    device: torch.device,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int = 0,
) -> Tuple[List[float], float]:
    torch.manual_seed(seed)
    model = model.to(device).train()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=False)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    use_amp = device.type == "cuda"
    losses: List[float] = []
    t0 = time.perf_counter()

    for _ in range(epochs):
        ep_loss, n_batches = 0.0, 0
        for imgs, state, tid, chunk in loader:
            imgs = imgs.to(device, non_blocking=True)
            state = state.to(device, non_blocking=True)
            tid = tid.to(device, non_blocking=True)
            chunk = chunk.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            if use_amp:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    loss = model.compute_loss(imgs, state, tid, chunk)
            else:
                loss = model.compute_loss(imgs, state, tid, chunk)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            ep_loss += float(loss.item())
            n_batches += 1
        sched.step()
        losses.append(ep_loss / max(n_batches, 1))

    return losses, time.perf_counter() - t0


def save_checkpoint(
    path: Path,
    arch: str,
    model: torch.nn.Module,
    dataset: VLAChunkDataset,
    meta: Dict[str, object],
) -> None:
    payload = {
        "arch": arch,
        "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
        "stats": dataset.stats.to_dict(),
        "task_vocab": dataset.task_vocab,
        "state_dim": dataset.action_dim,
        "action_dim": dataset.action_dim,
        "chunk_size": dataset.action_horizon,
        "cam_order": list(dataset.cam_order),
        "meta": meta,
    }
    torch.save(payload, path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--demos", type=Path, default=VLA_DIR / "outputs" / "tutorial03" / "demos.hdf5")
    parser.add_argument("--out", type=Path, default=VLA_DIR / "outputs" / "tutorial05")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2.5e-3)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    device, dev_info = select_device(args.device)
    print("=== Tutorial 05: train a flow-matching policy and an L1 policy, check the release ===")
    print(f"  Device : {dev_info}")

    episodes, meta = _ensure_demos(args.demos)
    ds_padded = VLAChunkDataset(episodes, action_horizon=16, pad_tail=True, relative_arm=True)
    # Without hold_tail and with chunks of 36 steps, no window holds the release in its first 16 steps
    ds_unpadded = VLAChunkDataset(episodes, action_horizon=36, pad_tail=False, relative_arm=True)
    n_vocab = max(len(ds_padded.task_vocab), 4)
    d = ds_padded.action_dim
    print(f"  Padded dataset   : {len(ds_padded)} windows (H=16, relative arm + absolute gripper)")
    print(f"  Unpadded dataset : {len(ds_unpadded)} windows (H=36, without hold_tail)")

    fm_model = FlowMatchingVLA(state_dim=d, action_dim=d, chunk_size=16, vocab_size=n_vocab, denoise_steps=8)
    fm_losses, fm_sec = train_one_model(fm_model, ds_padded, device, args.epochs, args.batch_size, args.lr, args.seed)
    fm_adapter = VLAPolicyAdapter(fm_model, ds_padded.stats, ds_padded.task_vocab, device)
    fm_rel = run_offline_release_check(fm_adapter, episodes, execution_horizon=16)
    save_checkpoint(args.out / "vla_flow_matching.pt", "flow_matching", fm_model, ds_padded, {"epochs": args.epochs})
    print(
        f"  [FlowMatchingVLA padded  ] loss {fm_losses[0]:.4f} -> {fm_losses[-1]:.4f} ({fm_sec:.1f}s) | "
        f"release_check = {fm_rel['hits']}/{fm_rel['queries']} ({fm_rel['release_rate']:.0%})"
    )

    act_model = ActionChunkingVLA(state_dim=d, action_dim=d, chunk_size=16, vocab_size=n_vocab)
    act_losses, act_sec = train_one_model(act_model, ds_padded, device, args.epochs, args.batch_size, args.lr, args.seed + 1)
    act_adapter = VLAPolicyAdapter(act_model, ds_padded.stats, ds_padded.task_vocab, device)
    act_rel = run_offline_release_check(act_adapter, episodes, execution_horizon=16)
    save_checkpoint(args.out / "vla_act.pt", "act", act_model, ds_padded, {"epochs": args.epochs})
    print(
        f"  [ActionChunkingVLA padded] loss {act_losses[0]:.4f} -> {act_losses[-1]:.4f} ({act_sec:.1f}s) | "
        f"release_check = {act_rel['hits']}/{act_rel['queries']} ({act_rel['release_rate']:.0%})"
    )

    # Three differences to the L1 policy above: no hold_tail, chunks of 36 steps, half the epochs (at least 10)
    bad_model = ActionChunkingVLA(state_dim=d, action_dim=d, chunk_size=36, vocab_size=n_vocab)
    bad_losses, bad_sec = train_one_model(
        bad_model, ds_unpadded, device, max(args.epochs // 2, 10), args.batch_size, args.lr, args.seed + 2
    )
    bad_adapter = VLAPolicyAdapter(bad_model, ds_unpadded.stats, ds_unpadded.task_vocab, device)
    bad_rel = run_offline_release_check(bad_adapter, episodes, execution_horizon=16)
    print(
        f"  [Unpadded H=36 ablation  ] loss {bad_losses[0]:.4f} -> {bad_losses[-1]:.4f} ({bad_sec:.1f}s) | "
        f"release_check = {bad_rel['hits']}/{bad_rel['queries']} ({bad_rel['release_rate']:.0%})"
    )

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4), dpi=130)
    axes[0].plot(fm_losses, lw=2.2, c="#2563eb", label="Flow matching (squared velocity error)")
    axes[0].plot(act_losses, lw=2.2, c="#16a34a", label="Action chunking (L1)")
    axes[0].plot(bad_losses, lw=1.8, ls="--", c="#dc2626", label="L1, H=36, without hold_tail")
    axes[0].set_title("Training loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)

    # Entry 0 of the trajectory is one noise sample. The later entries are the mean of two paths, which start at
    # this sample and at its negative.
    sample_img, sample_s, sample_tid, sample_gt = ds_padded[min(35, len(ds_padded) - 1)]
    with torch.no_grad():
        _, ode_traj = fm_model.sample_actions(
            sample_img.unsqueeze(0).to(device),
            sample_s.unsqueeze(0).to(device),
            sample_tid.unsqueeze(0).to(device),
            return_trajectory=True,
        )
    for step_idx in (0, 2, 4, 8):
        ch = ode_traj[step_idx][0, :, 0].cpu().numpy()
        axes[1].plot(ch, lw=1.8, alpha=0.45 + 0.06 * step_idx, label=f"after {step_idx} of 8 Euler steps")
    axes[1].plot(sample_gt[:, 0].numpy(), "k--", lw=2.0, label="Recorded chunk")
    axes[1].set_title("Flow matching: from noise to an action chunk")
    axes[1].set_xlabel("Step of the chunk")
    axes[1].set_ylabel("Joint 1, relative and normalized")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=7.5)

    names = ["Flow matching\nH=16, hold_tail", "L1\nH=16, hold_tail", "L1\nH=36, no hold_tail"]
    rates = [fm_rel["release_rate"] * 100, act_rel["release_rate"] * 100, bad_rel["release_rate"] * 100]
    bars = axes[2].bar(names, rates, color=["#2563eb", "#16a34a", "#dc2626"], width=0.55)
    axes[2].axhline(50.0, ls="--", c="#111827", label="Pass limit of urdf2vla (50%)")
    for b, val in zip(bars, rates):
        axes[2].text(b.get_x() + b.get_width() / 2.0, val + 2.5, f"{val:.0f}%", ha="center", fontsize=9)
    axes[2].set_title("Release check on recorded episodes")
    axes[2].set_ylabel("Queries where the gripper opens [%]")
    axes[2].set_ylim(0, 115)
    axes[2].grid(True, axis="y", alpha=0.3)
    axes[2].legend(fontsize=7.5)

    fig.tight_layout()
    fig_path = args.out / "05_vla_training_and_release_check.png"
    fig.savefig(fig_path)
    plt.close(fig)

    summary = {
        "device": dev_info,
        "epochs": args.epochs,
        "flow_matching": {"loss_start": fm_losses[0], "loss_end": fm_losses[-1], "train_s": round(fm_sec, 2), "release_check": fm_rel},
        "act": {"loss_start": act_losses[0], "loss_end": act_losses[-1], "train_s": round(act_sec, 2), "release_check": act_rel},
        "unpadded_ablation": {"loss_start": bad_losses[0], "loss_end": bad_losses[-1], "release_check": bad_rel},
        "figure": str(fig_path),
    }
    (args.out / "05_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"  Saved figure -> {fig_path}")

    if args.test:
        assert fm_losses[-1] < 0.45 * fm_losses[0], f"FlowMatchingVLA did not converge: {fm_losses[0]} -> {fm_losses[-1]}"
        assert act_losses[-1] < 0.45 * act_losses[0], f"ActionChunkingVLA did not converge: {act_losses[0]} -> {act_losses[-1]}"
        assert fm_rel["ok"] and act_rel["ok"], f"The policies with hold_tail must pass the release check: fm={fm_rel}, act={act_rel}"
        assert bad_rel["release_rate"] < fm_rel["release_rate"], (
            f"The policy without hold_tail must open less often: {bad_rel['release_rate']} against {fm_rel['release_rate']}"
        )
        print("[05][test] training loss falls, release check of the three policies -> PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
