"""Export the SO-101 RLlib policy to ONNX, check ONNX Runtime against torch, and time it on one CPU core (ours).

  python -m reinforcement_learning.rllib.export_onnx --checkpoint CKPT --out DIR [--rollout-episodes N] [--n-random N]
Output in DIR: policy.onnx (input "obs" [B, 26] float32, output "action" [B, 6] float32), policy.safetensors (the
DeployPolicy weights and the filter mean and std), policy_config.json (sizes, layout, clip values), export.json
(max abs error, latency).
"""

from __future__ import annotations

import argparse
import json
import pathlib
import platform
import time

import numpy as np
import torch

from .policy import filter_stats, load_deploy_policy
from .so101_env import ACT_DIM, ACTION_LIMIT, GOALS, OBS_DIM, OBS_LAYOUT


def export(policy: torch.nn.Module, path: pathlib.Path, opset: int = 17) -> None:
    dummy = torch.zeros(1, OBS_DIM)
    torch.onnx.export(policy, (dummy,), str(path), input_names=["obs"], output_names=["action"],
                      dynamic_axes={"obs": {0: "batch"}, "action": {0: "batch"}}, opset_version=opset,
                      dynamo=False)


def rollout_observations(policy: torch.nn.Module, episodes: int) -> np.ndarray:
    """Observations that the policy meets in the SO-101 task (goals alternate, fixed episode seeds)."""
    from .so101_env import GOALS, SO101WordGoalEnv
    env, rows = SO101WordGoalEnv({"seed": 0}), []
    for i in range(episodes):
        obs, _ = env.reset(options={"goal": GOALS[i % len(GOALS)], "episode_seed": 20_000 + i})
        done = False
        while not done:
            rows.append(obs)
            with torch.no_grad():
                action = policy(torch.as_tensor(obs[None]))[0].numpy()
            obs, _, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
    return np.stack(rows).astype(np.float32)


def cpu_model() -> str:
    """The CPU model name of /proc/cpuinfo (Linux); else the machine type."""
    try:
        for line in pathlib.Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.machine()


def latency_ms(fn, x, runs: int = 2000, warmup: int = 200) -> dict:
    for _ in range(warmup):
        fn(x)
    t = np.empty(runs)
    for i in range(runs):
        s = time.perf_counter()
        fn(x)
        t[i] = time.perf_counter() - s
    t *= 1e3
    return {"median_ms": float(np.median(t)), "p95_ms": float(np.percentile(t, 95)), "p99_ms": float(np.percentile(t, 99)),
            "runs": runs}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--rollout-episodes", type=int, default=2,
                   help="SO-101 episodes with the torch policy: their observations enter the error check")
    p.add_argument("--n-random", type=int, default=4096)
    args = p.parse_args()
    import onnxruntime as ort
    torch.set_num_threads(1)
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    policy = load_deploy_policy(args.checkpoint).eval()
    onnx_path = out / "policy.onnx"
    export(policy, onnx_path)
    from safetensors.torch import save_file
    save_file({k: v.contiguous() for k, v in policy.state_dict().items()}, str(out / "policy.safetensors"))
    linear = [m for m in policy.encoder.net.mlp if isinstance(m, torch.nn.Linear)]
    config = {"format": "rllib-so101-deploy/1", "obs_dim": OBS_DIM, "act_dim": ACT_DIM, "obs_layout": OBS_LAYOUT,
              "goals": list(GOALS), "hidden": [m.out_features for m in linear], "activation": "elu",
              "observation_filter": {"kind": "MeanStdFilter", "clip": policy.clip, "epsilon": 1e-8,
                                     "count": filter_stats(args.checkpoint)["count"]},
              "action": "mean of the Gaussian, clipped", "action_limit": ACTION_LIMIT,
              "onnx": {"input": "obs", "output": "action", "opset": 17}}
    (out / "policy_config.json").write_text(json.dumps(config, indent=1) + "\n")

    rng = np.random.default_rng(0)
    mean, std = policy.mean.numpy(), policy.std.numpy()
    batches = {"random_around_filter_stats": (rng.normal(0, 1, (args.n_random, OBS_DIM)) * (std + 1e-3) + mean)
               .astype(np.float32)}
    if args.rollout_episodes:
        batches["rollout_observations"] = rollout_observations(policy, args.rollout_episodes)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), opts, providers=["CPUExecutionProvider"])
    errors = {}
    for name, x in batches.items():
        with torch.no_grad():
            ref = policy(torch.as_tensor(x)).numpy()
        got = sess.run(None, {"obs": x})[0]
        assert got.shape == (len(x), ACT_DIM)
        errors[name] = {"n": int(len(x)), "max_abs_error": float(np.abs(got - ref).max()),
                        "max_abs_action": float(np.abs(ref).max())}
    x1 = batches["random_around_filter_stats"][:1]
    t1 = torch.as_tensor(x1)

    def torch_call(x):
        with torch.inference_mode():
            return policy(x)

    ckpt = pathlib.Path(args.checkpoint)        # RUN/ALGO_sS/checkpoint or RUN/ALGO_sS/checkpoints/iter_N
    result = {
        "checkpoint": "/".join(ckpt.parts[-3:] if ckpt.parent.name == "checkpoints" else ckpt.parts[-2:]),
        "onnx": onnx_path.name, "opset": 17, "exporter": "torch.onnx (TorchScript)",
        "onnx_bytes": onnx_path.stat().st_size, "parameters": int(sum(p.numel() for p in policy.parameters())),
        "errors": errors, "cpu": cpu_model(), "threads": 1,
        "latency_batch1": {"onnxruntime": latency_ms(lambda x: sess.run(None, {"obs": x}), x1),
                           "torch": latency_ms(torch_call, t1)},
        "versions": {"torch": torch.__version__, "onnxruntime": ort.__version__},
    }
    (out / "export.json").write_text(json.dumps(result, indent=1) + "\n")
    print(f"[export] {json.dumps({k: result[k] for k in ('errors', 'latency_batch1')})}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
