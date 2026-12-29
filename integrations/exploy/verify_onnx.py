"""Verify an exploy ONNX file against the trained PyTorch policy (ours).

Four checks, all on CPU:

1. parity    The PyTorch policy drives the simulator for N steps. Each step stores the robot
             state, the PyTorch observation and the PyTorch action. ONNX Runtime then gets the
             same states. The script reports the maximum absolute difference.
2. rollout   The PyTorch policy and the ONNX file each drive the simulator from the same seeds.
             The script compares the return (sum of rewards) of each seed.
3. latency   Wall time of one ONNX Runtime call on CPU.
4. crosscheck  The ``obs`` output of the exploy file goes into the policy-only ONNX file that
             mjlab wrote during training. Both files must give the same action.

Run after ``export_trained_policy.py``:

    $IMV_DATA/exploy/venv/bin/python \
        integrations/exploy/verify_onnx.py

Outputs in ``--out``: ``parity_dataset.npz`` and ``verify_report.json``.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import platform
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import digit_export  # noqa: E402
from onnx_policy import ExployOnnxPolicy, summarize_ms  # noqa: E402

ACTION_TOLERANCE = 1.0e-4  # absolute, float32 graph. exploy itself uses 1e-5 (evaluator.py:192).
RETURN_TOLERANCE = 0.02  # relative difference of the return, for each seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--task", default=digit_export.DEFAULT_TASK)
    parser.add_argument("--checkpoint", default=digit_export.DEFAULT_CHECKPOINT)
    parser.add_argument("--out", default=digit_export.DEFAULT_OUT)
    parser.add_argument("--name", default=digit_export.ONNX_NAME)
    parser.add_argument("--samples", type=int, default=1000, help="parity samples")
    parser.add_argument("--episodes", type=int, default=5, help="rollouts per policy")
    parser.add_argument("--steps", type=int, default=500, help="steps per rollout")
    parser.add_argument("--latency-runs", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--mjlab-onnx",
        default=None,
        help="policy-only ONNX file from the mjlab run. Default: <run dir>/<run dir name>.onnx",
    )
    return parser.parse_args()


def reset_env(bundle, seed: int):
    """Reset the simulator and all random generators with ``seed``. Return the observations.

    mjlab 1.1.1 restarts an interval timer at a reset only for class-based event terms
    (``third_party/mjlab-agility/src/mjlab/managers/event_manager.py:224-232``).
    ``push_robot`` is a function, thus its timer runs on from the rollout before.
    This function restarts the timers. Then a seed gives one fixed rollout.
    """
    bundle.env.reset(seed=seed)
    manager = bundle.env.event_manager
    for index, term_cfg in enumerate(manager._mode_term_cfgs.get("interval", [])):
        lower, upper = term_cfg.interval_range_s
        timer = manager._interval_term_time_left[index]
        timer[:] = torch.rand(timer.shape, device=timer.device) * (upper - lower) + lower
    return bundle.vec_env.get_observations()


def max_abs(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64))))


def collect_parity_dataset(bundle, policy, context_manager, onnx_policy, samples: int, seed: int):
    """Drive the simulator with the PyTorch policy. Store states, observations and actions."""
    input_names = [n for n in onnx_policy.input_names if n != "ctx.step_count"]
    target_names = [
        name for _, name in onnx_policy.memory_pairs if name.endswith("processed_actions.out")
    ] + [n for n in onnx_policy.output_names if n.startswith("output.joint_targets")]
    data: dict[str, list[np.ndarray]] = {f"in/{n}": [] for n in input_names}
    data.update({"torch/obs": [], "torch/actions": [], "done": []})
    data.update({f"env/{n}": [] for n in target_names})

    obs = reset_env(bundle, seed)
    for _ in range(samples):
        state = digit_export.read_env_values(context_manager, input_names)
        actions = policy(obs)
        for name in input_names:
            data[f"in/{name}"].append(state[name])
        data["torch/obs"].append(digit_export.policy_observation(obs).cpu().numpy().copy())
        data["torch/actions"].append(actions.cpu().numpy().copy())
        obs, _, dones, _ = bundle.vec_env.step(actions)
        after = digit_export.read_env_values(context_manager, target_names)
        for name in target_names:
            data[f"env/{name}"].append(after[name])
        data["done"].append(dones.cpu().numpy().copy())
    return {key: np.concatenate(value, axis=0) for key, value in data.items()}


def replay_parity(onnx_policy: ExployOnnxPolicy, dataset: dict[str, np.ndarray]) -> tuple[dict, np.ndarray]:
    """Run ONNX Runtime on the stored states and compare with the stored PyTorch values: (report, actions)."""
    samples = dataset["torch/obs"].shape[0]
    input_names = [key[3:] for key in dataset if key.startswith("in/")]
    env_names = [key[4:] for key in dataset if key.startswith("env/")]
    diffs = {"obs": 0.0, "actions": 0.0, "memory.actions.out": 0.0}
    diffs.update({name: 0.0 for name in env_names})
    hold_diff = 0.0
    onnx_actions = np.zeros_like(dataset["torch/actions"])
    for k in range(samples):
        inputs = {name: dataset[f"in/{name}"][k : k + 1] for name in input_names}
        onnx_policy.reset_memory(inputs)
        out = onnx_policy.run(inputs, step_count=0)
        onnx_actions[k] = out["actions"][0]
        diffs["obs"] = max(diffs["obs"], max_abs(out["obs"], dataset["torch/obs"][k]))
        diffs["actions"] = max(
            diffs["actions"], max_abs(out["actions"], dataset["torch/actions"][k])
        )
        diffs["memory.actions.out"] = max(
            diffs["memory.actions.out"],
            max_abs(out["memory.actions.out"], dataset["torch/actions"][k]),
        )
        if not bool(dataset["done"][k]):
            for name in env_names:
                diffs[name] = max(diffs[name], max_abs(out[name], dataset[f"env/{name}"][k]))
        # Other step counts run the action branch only: the joint targets must hold.
        for step in range(1, onnx_policy.decimation):
            sub = onnx_policy.run(inputs, step_count=step)
            for name in env_names:
                hold_diff = max(hold_diff, max_abs(sub[name], out[name]))
    action_range = float(np.max(np.abs(dataset["torch/actions"])))
    return {
        "samples": int(samples),
        "resets_in_dataset": int(dataset["done"].sum()),
        "max_abs_diff": diffs,
        "max_abs_diff_substep_hold": hold_diff,
        "max_abs_torch_action": action_range,
        "distinct_actions": int(np.unique(np.round(dataset["torch/actions"], 4), axis=0).shape[0]),
        "tolerance": ACTION_TOLERANCE,
        "passed": bool(diffs["actions"] <= ACTION_TOLERANCE and diffs["obs"] <= ACTION_TOLERANCE),
    }, onnx_actions


def rollout_torch(bundle, policy, seed: int, steps: int) -> dict:
    obs = reset_env(bundle, seed)
    total, resets = 0.0, 0
    for _ in range(steps):
        obs, reward, dones, _ = bundle.vec_env.step(policy(obs))
        total += float(reward.sum())
        resets += int(dones.sum())
    return {"seed": seed, "return": total, "resets": resets}


def rollout_onnx(bundle, policy, context_manager, onnx_policy, seed: int, steps: int) -> dict:
    """The ONNX file drives the simulator. Its memory stays inside the ONNX loop."""
    state_names = onnx_policy.state_input_names
    obs = reset_env(bundle, seed)
    onnx_policy.reset_memory()
    total, resets, worst_action, worst_obs = 0.0, 0, 0.0, 0.0
    times = np.empty(steps, dtype=np.float64)
    for k in range(steps):
        state = digit_export.read_env_values(context_manager, state_names)
        start = time.perf_counter_ns()
        out = onnx_policy.run(state, step_count=0)
        times[k] = (time.perf_counter_ns() - start) * 1.0e-6
        reference = policy(obs)
        worst_action = max(worst_action, max_abs(out["actions"], reference.cpu().numpy()))
        worst_obs = max(
            worst_obs, max_abs(out["obs"], digit_export.policy_observation(obs).cpu().numpy())
        )
        actions = torch.from_numpy(out["actions"]).to(reference.device)
        obs, reward, dones, _ = bundle.vec_env.step(actions)
        total += float(reward.sum())
        if bool(dones.any()):
            resets += int(dones.sum())
            onnx_policy.reset_memory()
    return {
        "seed": seed,
        "return": total,
        "resets": resets,
        "max_abs_action_diff_vs_torch": worst_action,
        "max_abs_obs_diff_vs_torch": worst_obs,
        "in_loop_latency": summarize_ms(times),
    }


def crosscheck_mjlab_onnx(
    onnx_policy, dataset, mjlab_onnx: pathlib.Path, latency_runs: int
) -> dict:
    """Feed the exploy ``obs`` output into the policy-only ONNX file of mjlab."""
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(mjlab_onnx), sess_options=options, providers=["CPUExecutionProvider"]
    )
    in_name = session.get_inputs()[0].name
    out_name = session.get_outputs()[0].name
    input_names = [key[3:] for key in dataset if key.startswith("in/")]
    worst = 0.0
    samples = min(200, dataset["torch/obs"].shape[0])
    for k in range(samples):
        inputs = {name: dataset[f"in/{name}"][k : k + 1] for name in input_names}
        onnx_policy.reset_memory(inputs)
        out = onnx_policy.run(inputs, step_count=0)
        policy_only = session.run([out_name], {in_name: out["obs"].astype(np.float32)})[0]
        worst = max(worst, max_abs(policy_only, out["actions"]))
    feed = {in_name: dataset["torch/obs"][:1].astype(np.float32)}
    for _ in range(200):
        session.run([out_name], feed)
    times = np.empty(latency_runs, dtype=np.float64)
    for i in range(latency_runs):
        start = time.perf_counter_ns()
        session.run([out_name], feed)
        times[i] = (time.perf_counter_ns() - start) * 1.0e-6
    return {
        "mjlab_onnx": str(mjlab_onnx),
        "mjlab_inputs": [f"{in_name} {session.get_inputs()[0].shape}"],
        "samples": samples,
        "max_abs_action_diff": worst,
        "passed": bool(worst <= ACTION_TOLERANCE),
        "policy_only_latency": summarize_ms(times),
    }


def main() -> int:
    args = parse_args()
    out_dir = pathlib.Path(args.out)
    onnx_path = out_dir / args.name
    if not onnx_path.is_file():
        print(f"[exploy_verify] no ONNX file at {onnx_path}. Run export_trained_policy.py first.")
        return 2
    torch.set_num_threads(1)

    onnx_policy = ExployOnnxPolicy(onnx_path, intra_op_threads=1)
    bundle = digit_export.build_policy_bundle(
        task=args.task, checkpoint=args.checkpoint, device="cpu", seed=args.seed
    )
    # The context manager gives named read access to the simulator state.
    exportable_env, _ = digit_export.make_exportable(bundle)
    exportable_env.cleanup()
    context_manager = exportable_env.context_manager()
    policy = bundle.runner.get_inference_policy(device="cpu")

    report: dict = {
        "onnx_file": str(onnx_path),
        "onnx_sha256": digit_export.sha256_of(onnx_path),
        "weight_check": bundle.weight_check,
        "signature": onnx_policy.describe(),
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "onnxruntime": __import__("onnxruntime").__version__,
            "host": platform.node(),
            "cpu": _cpu_model(),
        },
    }

    with torch.inference_mode():
        # 1. parity
        start = time.time()
        dataset = collect_parity_dataset(
            bundle, policy, context_manager, onnx_policy, args.samples, args.seed
        )
        np.savez_compressed(out_dir / "parity_dataset.npz", **dataset)
        report["parity"], _ = replay_parity(onnx_policy, dataset)
        report["parity"]["seconds"] = round(time.time() - start, 1)
        print(f"[exploy_verify] parity: {json.dumps(report['parity'])}")

        # 2. rollouts
        start = time.time()
        seeds = [args.seed + 100 + i for i in range(args.episodes)]
        torch_runs = [rollout_torch(bundle, policy, seed, args.steps) for seed in seeds]
        torch_again = rollout_torch(bundle, policy, seeds[0], args.steps)
        onnx_runs = [
            rollout_onnx(bundle, policy, context_manager, onnx_policy, seed, args.steps)
            for seed in seeds
        ]
    torch_mean = float(np.mean([run["return"] for run in torch_runs]))
    onnx_mean = float(np.mean([run["return"] for run in onnx_runs]))
    relative = abs(torch_mean - onnx_mean) / max(abs(torch_mean), 1.0e-9)
    # The simulator repeats exactly for equal actions. An action difference of 1e-5 grows in
    # contact dynamics, thus the returns of one seed differ a little. Judge each seed.
    per_seed = [
        abs(t["return"] - o["return"]) / max(abs(t["return"]), 1.0e-9)
        for t, o in zip(torch_runs, onnx_runs, strict=True)
    ]
    report["rollout"] = {
        "episodes": args.episodes,
        "steps_per_episode": args.steps,
        "step_dt_s": float(bundle.env.step_dt),
        "torch": torch_runs,
        "onnx": onnx_runs,
        "torch_mean_return": torch_mean,
        "onnx_mean_return": onnx_mean,
        "abs_diff_mean_return": abs(torch_mean - onnx_mean),
        "rel_diff_mean_return": relative,
        "max_abs_diff_return_per_seed": float(
            max(abs(t["return"] - o["return"]) for t, o in zip(torch_runs, onnx_runs, strict=True))
        ),
        "torch_repeat_same_seed_abs_diff": abs(torch_again["return"] - torch_runs[0]["return"]),
        "max_abs_action_diff_in_loop": float(
            max(run["max_abs_action_diff_vs_torch"] for run in onnx_runs)
        ),
        "max_rel_diff_return_per_seed": float(max(per_seed)),
        "tolerance_rel": RETURN_TOLERANCE,
        "passed": bool(max(per_seed) <= RETURN_TOLERANCE),
        "seconds": round(time.time() - start, 1),
    }
    print(
        "[exploy_verify] rollout: torch mean return "
        f"{torch_mean:.4f}, onnx mean return {onnx_mean:.4f}, "
        f"max rel diff of one seed {max(per_seed):.2e}, "
        f"in-loop max action diff {report['rollout']['max_abs_action_diff_in_loop']:.2e}"
    )

    # 3. latency on CPU, one thread
    input_names = [key[3:] for key in dataset if key.startswith("in/")]
    sample = {name: dataset[f"in/{name}"][:1] for name in input_names}
    onnx_policy.reset_memory(sample)
    report["latency"] = {
        "threads": 1,
        "full_step": onnx_policy.time_inference(sample, step_count=0, runs=args.latency_runs),
        "action_branch_only": onnx_policy.time_inference(
            sample, step_count=1, runs=args.latency_runs
        ),
        "control_period_ms": 1000.0 * float(bundle.env.step_dt),
    }
    print(f"[exploy_verify] latency: {json.dumps(report['latency'])}")

    # 4. cross-check with the policy-only ONNX file of mjlab
    mjlab_onnx = (
        pathlib.Path(args.mjlab_onnx)
        if args.mjlab_onnx
        else bundle.checkpoint.parent / f"{bundle.checkpoint.parent.name}.onnx"
    )
    if mjlab_onnx.is_file():
        report["crosscheck"] = crosscheck_mjlab_onnx(
            onnx_policy, dataset, mjlab_onnx, args.latency_runs
        )
        print(f"[exploy_verify] crosscheck: {json.dumps(report['crosscheck'])}")
    else:
        report["crosscheck"] = {"skipped": f"no file {mjlab_onnx}"}

    passed = (
        report["parity"]["passed"]
        and report["rollout"]["passed"]
        and report["crosscheck"].get("passed", True)
    )
    report["passed"] = bool(passed)
    report_path = out_dir / "verify_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"[exploy_verify] report: {report_path}")
    bundle.vec_env.close()
    print("[exploy_verify] PASSED" if passed else "[exploy_verify] FAILED")
    return 0 if passed else 1


def _cpu_model() -> str:
    try:
        for line in pathlib.Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


if __name__ == "__main__":
    sys.exit(main())
