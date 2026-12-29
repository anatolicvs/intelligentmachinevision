#!/usr/bin/env python3
"""Tutorial 06: run the trained policies in closed loop behind a policy server and name each failure.

Concepts:
  - A policy server separates the policy from the simulator. urdf2vla does this with two containers, one for GR00T and
    one for Isaac Sim. Here both parts run in one process and talk over ZeroMQ, or over TCP if pyzmq is missing.
  - Before a policy runs, the recorded actions of episode 0 run in the simulator, without a policy or a server.
    This shows that the actions and the start state are correct.
  - The execution horizon is the number of steps between two policy calls. The script compares 4 steps, 8 steps, and
    4 steps with the temporal ensembling of ACT. The weights are ``exp(-0.05 * i)``, where i = 0 is the oldest chunk.
  - The L1 policy of tutorial 05 runs with 4 steps and without the server.
  - Each failed episode gets one of the four failure names of urdf2vla: never_closed, missed_grasp, never_released or
    released_off_target.

Input: the checkpoints of tutorial 05 and the episodes of tutorial 03. If ``--ckpt`` does not exist, tutorial 05 runs
first with 24 epochs.
Output in ``vla/outputs/tutorial06`` (``--out`` changes the folder): a figure, ``06_summary.json`` and episode 0 as
``.npz``. With rerun-sdk, episode 0 is also saved as ``.rrd``, and ``shared/serve_recordings.py`` shows it in a browser.

Run (about one minute on a CPU):
    third_party/mujoco_playground/.venv/bin/python vla/tutorials/06_closed_loop_vla_eval_and_bridge.py --test
    pixi run --frozen python vla/tutorials/06_closed_loop_vla_eval_and_bridge.py --test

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
import torch

VLA_DIR = Path(__file__).resolve().parents[1]
if str(VLA_DIR) not in sys.path:
    sys.path.insert(0, str(VLA_DIR))

from vla_lab.dataset_pipeline import load_demos
from vla_lab.eval_diagnostics import (
    VLAPolicyAdapter,
    ZMQPolicyClient,
    ZMQPolicyServer,
    evaluate_policy_closed_loop,
)
from vla_lab.models import ActionChunkingVLA, ActionStats, FlowMatchingVLA, select_device
from vla_lab.rerun_logger import save_vla_episode_bundle
from vla_lab.sim_env import VLATabletopEnv


def _load_or_train_checkpoint(ckpt_path: Path, demos_path: Path, device: torch.device) -> VLAPolicyAdapter:
    if not ckpt_path.exists():
        # No checkpoint yet: run tutorial 05 with 24 epochs
        sys.path.insert(0, str(VLA_DIR / "tutorials"))
        from importlib import import_module

        t05 = import_module("05_train_vla_flow_matching_vs_act")
        old_argv = sys.argv
        try:
            sys.argv = [t05.__file__, "--epochs", "24", "--demos", str(demos_path), "--out", str(ckpt_path.parent)]
            t05.main()
        finally:
            sys.argv = old_argv

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    arch = ckpt["arch"]
    d = int(ckpt["action_dim"])
    h = int(ckpt["chunk_size"])
    vocab = ckpt["task_vocab"]
    if arch == "flow_matching":
        model: torch.nn.Module = FlowMatchingVLA(state_dim=d, action_dim=d, chunk_size=h, vocab_size=max(len(vocab), 4))
    else:
        model = ActionChunkingVLA(state_dim=d, action_dim=d, chunk_size=h, vocab_size=max(len(vocab), 4))
    model.load_state_dict(ckpt["state_dict"])
    stats = ActionStats.from_dict(ckpt["stats"])
    return VLAPolicyAdapter(model, stats, vocab, device, cam_order=tuple(ckpt["cam_order"]))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ckpt", type=Path, default=VLA_DIR / "outputs" / "tutorial05" / "vla_flow_matching.pt")
    parser.add_argument("--demos", type=Path, default=VLA_DIR / "outputs" / "tutorial03" / "demos.hdf5")
    parser.add_argument("--episodes", type=int, default=8)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--out", type=Path, default=VLA_DIR / "outputs" / "tutorial06")
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    device, dev_info = select_device(args.device)
    print("=== Tutorial 06: the trained policies in closed loop ===")
    print(f"  Device : {dev_info}")

    adapter = _load_or_train_checkpoint(args.ckpt, args.demos, device)
    demos, _ = load_demos(args.demos)

    def server_predict(obs_wire: dict) -> dict:
        chunk = adapter.predict_chunk(obs_wire["images"], obs_wire["state"], obs_wire["instruction"])
        return {"action_chunk": chunk}

    server = ZMQPolicyServer(server_predict, host="127.0.0.1", port=0)
    server.start()
    client = ZMQPolicyClient(host="127.0.0.1", port=server.port)
    try:
        assert client.ping(), "The policy server does not answer"
        print(f"  Policy server on 127.0.0.1:{server.port} (transport: {server.transport})")

        # Replay the recorded actions of episode 0 in the simulator (no policy, no server)
        ep0 = demos[0]
        replay_env = VLATabletopEnv(image_size=64, solver_position_iterations=32, seed=0)
        p0 = ep0.initial_state["object_place_pose"]
        replay_env.reset(object_key=ep0.object_key, object_xy=(float(p0[0]), float(p0[1])), q_init=ep0.initial_state["joint_pos"])
        replay_success = False
        for act in ep0.actions:
            replay_env.step(act, render=False)
            if replay_env.task_success():
                replay_success = True
        print(f"  Replay of the recorded actions of episode 0: success = {replay_success}")

        def server_policy(images: dict, state: np.ndarray, instruction: str) -> np.ndarray:
            resp = client.get_action({"images": images, "state": state, "instruction": instruction})
            return np.asarray(resp["action_chunk"], dtype=np.float32)

        eval_env = VLATabletopEnv(image_size=64, solver_position_iterations=32, seed=200)
        eval_h4, trace_h4 = evaluate_policy_closed_loop(
            eval_env, server_policy, n_episodes=args.episodes, execution_horizon=4, seed=200, record_first=True
        )
        eval_h8, _ = evaluate_policy_closed_loop(
            eval_env, server_policy, n_episodes=args.episodes, execution_horizon=8, seed=200, record_first=False
        )
        eval_ens, _ = evaluate_policy_closed_loop(
            eval_env, server_policy, n_episodes=args.episodes, execution_horizon=4, temporal_ensemble_m=0.05, seed=200, record_first=False
        )
    finally:
        client.close()
        server.close()

    # The L1 policy of tutorial 05, if its checkpoint exists. It runs without the server.
    act_ckpt = args.ckpt.parent / "vla_act.pt"
    eval_act = None
    if act_ckpt.exists() and act_ckpt != args.ckpt:
        act_adapter = _load_or_train_checkpoint(act_ckpt, args.demos, device)
        eval_act, _ = evaluate_policy_closed_loop(
            eval_env, act_adapter.predict_chunk, n_episodes=args.episodes, execution_horizon=4, seed=200, record_first=False
        )

    rows = [
        ("Flow matching, 4 steps                 ", eval_h4),
        ("Flow matching, 8 steps                 ", eval_h8),
        ("Flow matching, 4 steps, ensembling     ", eval_ens),
    ]
    if eval_act is not None:
        rows.append(("L1 policy, 4 steps, without the server ", eval_act))
    for label, rep in rows:
        print(
            f"  {label} -> success={rep['successes']}/{rep['episodes']} ({rep['success_rate']:.0%}), "
            f"{rep['mean_inference_ms']:.1f} ms per policy call, failures={rep['failures']['counts']}"
        )

    bundle = {}
    if trace_h4 is not None:
        bundle = save_vla_episode_bundle(trace_h4, args.out, "06_closed_loop_vla_eval", summary=eval_h4)
        print(f"  Saved Rerun bundle -> {bundle}")

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.4), dpi=130)
    labels = ["Flow matching\n4 steps", "Flow matching\n8 steps", "Flow matching\n4 steps, ens."]
    rates = [eval_h4["success_rate"] * 100, eval_h8["success_rate"] * 100, eval_ens["success_rate"] * 100]
    colors = ["#2563eb", "#0891b2", "#0ea5e9"]
    if eval_act is not None:
        labels.append("L1 policy\n4 steps")
        rates.append(eval_act["success_rate"] * 100)
        colors.append("#16a34a")
    bars = axes[0].bar(labels, rates, color=colors, width=0.52)
    for b, val in zip(bars, rates):
        axes[0].text(b.get_x() + b.get_width() / 2.0, val + 2.5, f"{val:.0f}%", ha="center", fontsize=9)
    axes[0].set_title(f"Success rate, {args.episodes} episodes per bar")
    axes[0].set_ylabel("Success rate [%]")
    axes[0].set_ylim(0, 115)
    axes[0].grid(True, axis="y", alpha=0.3)

    if trace_h4 is not None:
        tcp = np.asarray(trace_h4["tcp_pos"])
        obj = np.asarray(trace_h4["object_pos"])
        axes[1].plot(tcp[:, 1], tcp[:, 2], lw=2.2, c="#2563eb", label="TCP")
        axes[1].plot(obj[:, 1], obj[:, 2], lw=2.2, c="#dc2626", label=f"Object ({trace_h4['object_key']})")
        axes[1].axvline(-0.18, ls="--", c="#1d4ed8", label="KLT bin center (y=-0.18 m)")
        axes[1].set_title("Episode 0: paths of TCP and object (y-z)")
        axes[1].set_xlabel("y [m] (spawn -> bin)")
        axes[1].set_ylabel("z [m]")
        axes[1].grid(True, alpha=0.3)
        axes[1].legend(fontsize=8)

        # Last images of the three cameras side by side, as in the evaluation videos of urdf2vla
        strip = np.concatenate(
            [trace_h4["images"][c][-1] for c in ("wrist_cam", "left_cam", "right_cam")],
            axis=1,
        )
        axes[2].imshow(strip)
        axes[2].set_title("Last images: wrist, left, right")
        axes[2].set_xticks([])
        axes[2].set_yticks([])

    fig.tight_layout()
    fig_path = args.out / "06_closed_loop_vla_eval.png"
    fig.savefig(fig_path)
    plt.close(fig)

    report = {
        "device": dev_info,
        "replay_demo0_success": replay_success,
        "eval_h4": eval_h4,
        "eval_h8": eval_h8,
        "eval_ensemble": eval_ens,
        "eval_act": eval_act,
        "bundle": bundle,
        "figure": str(fig_path),
    }
    (args.out / "06_summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"  Saved figure -> {fig_path}")

    if args.test:
        assert replay_success, "The replay of episode 0 must succeed"
        best_sr = max(eval_h4["success_rate"], eval_h8["success_rate"], eval_ens["success_rate"])
        assert best_sr >= 0.50, f"The best flow-matching run must reach 50%, got {best_sr:.1%}"
        print(f"[06][test] replay of episode 0, best flow-matching run at {best_sr:.0%} -> PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
