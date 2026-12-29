"""SO-101 evaluation client that speaks the RoboDojo policy protocol.

RoboDojo evaluates a policy as two processes: a policy server and a simulator
client. Its own client needs Isaac Sim. This client runs the MuJoCo Playground
SO-101 task in CPU MuJoCo. The WebSocket protocol, the episode loop and the
result keys (success_rate, score, eval_time in _result.json) are the same.
The score is a value from 0 to 1 here; RoboDojo writes 0 to 100.

Usage (from the repository root, after serve_policy.py started):
  third_party/mujoco_playground/.venv/bin/python integrations/robodojo/so101_client.py \
      --url ws://127.0.0.1:19000 --episodes 20 --out ~/eval_result/so101
"""

import argparse
import copy
import datetime
import json
import pathlib
import sys
import time

import numpy as np
import torch

HERE = pathlib.Path(__file__).resolve().parent
XPL = HERE.parents[1] / "third_party" / "RoboDojo" / "XPolicyLab"
sys.path[:0] = [str(XPL)]

from client_server.ws import WsModelClient  # noqa: E402
from mujoco_playground._src.rl import env_registry  # noqa: E402
from mujoco_playground._src.rl.rsl_rl import vecenv_wrapper  # noqa: E402

ARM_DIM = 5
INSTRUCTION = "pick up the cube and bring it to the target"


def to_robodojo_obs(obs) -> dict:
    """Maps the playground observation groups to the RoboDojo observation dict."""
    groups = {k: v[0].cpu().numpy().astype(np.float32) for k, v in obs.items()}
    joint_pos = groups["policy"][: ARM_DIM + 1]   # first observation term: 6 joint offsets from the home pose (rad)
    return {
        "instruction": INSTRUCTION,
        "state": {"arm_joint_state": joint_pos[:ARM_DIM], "ee_joint_state": joint_pos[ARM_DIM:]},
        "additional_info": {"frequency": 0, "data_format_version": "v1.0", "env_idx": 0,
                            "policy_obs": groups},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--url", default="ws://127.0.0.1:19000")
    parser.add_argument("--env", default="SO101PickCube")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=pathlib.Path, default=pathlib.Path("eval_result/so101"))
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    entry = env_registry.get(args.env)
    runner_cfg = copy.deepcopy(entry.runner_cfg)
    env = vecenv_wrapper.RslRlVecEnvWrapper(
        entry.env_builder(nworld=1, device="cpu", impl="cpp"), cfg=runner_cfg.vecenv_wrapper_cfg)

    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    client = WsModelClient(url=args.url, evaluation_id=f"so101_{stamp}", trial_id="trial_0",
                           action_case_id=args.env, repeat_index=0)
    obs, _ = env.reset()
    episodes, start, latencies = [], time.time(), []
    for episode in range(args.episodes):
        client.call(func_name="reset")
        done, steps, metrics = False, 0, {}
        while not done:
            client.call(func_name="update_obs", obs=to_robodojo_obs(obs))
            t0 = time.perf_counter()
            chunk = client.call(func_name="get_action")
            latencies.append(time.perf_counter() - t0)
            for i, action in enumerate(chunk):
                vec = np.concatenate([np.asarray(action["arm_joint_state"], dtype=np.float32),
                                      np.asarray(action["ee_joint_state"], dtype=np.float32)])
                obs, _, dones, extras = env.step(torch.as_tensor(vec).reshape(1, -1))
                steps += 1
                if bool(dones.any()):
                    done = True
                    metrics = {k.split("/", 1)[1]: float(v.float().mean())
                               for k, v in extras["log"].items() if k.startswith("Metrics/")}
                    break
                if i + 1 < len(chunk):
                    client.call(func_name="update_obs", obs=to_robodojo_obs(obs))
        metrics["steps"] = steps
        episodes.append(metrics)
        print(f"[so101_client] episode {episode + 1:3d} steps={steps} success={metrics.get('success', 0):.0f}",
              flush=True)
    client.close()
    env.close()

    success = [e.get("success", 0.0) for e in episodes]
    lifted = [e.get("cube_lifted", 0.0) for e in episodes]
    result = {
        "bench_name": "SO101", "task_name": args.env, "policy_server": args.url,
        "eval_time": len(episodes),
        "success_rate": float(np.mean(success)),
        # Half for a lifted cube, half for success. RoboDojo also gives partial credit, with stages per task.
        "score": float(np.mean([0.5 * l + 0.5 * s for l, s in zip(lifted, success)])),
        "mean_inference_latency_ms": float(1000 * np.mean(latencies)),
        "seconds": round(time.time() - start, 1),
        "episodes": episodes,
    }
    out = args.out / args.env / stamp
    out.mkdir(parents=True, exist_ok=True)
    (out / "_result.json").write_text(json.dumps(result, indent=2))
    print(f"[so101_client] success_rate={result['success_rate']:.3f} score={result['score']:.3f} "
          f"latency={result['mean_inference_latency_ms']:.1f} ms -> {out / '_result.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
