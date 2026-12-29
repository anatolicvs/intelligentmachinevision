"""Walk the RP1 humanoid in CPU MuJoCo with each exported policy file, and compare the task metrics.

This script runs in the RP1 environment (`integrations/rp1/install_env.sh`). It calls the
evaluation of `integrations/rp1/eval_policy.py`: 20 episodes of 10 s, one velocity command
for each episode, the same seeds for each policy file.

  $IMV_DATA/rp1/venv/bin/python integrations/modelopt_inference/rollout_rp1.py \
      --policies ARTIFACTS/rp1_flat/policy_fp32.onnx ARTIFACTS/rp1_flat/policy_int8.onnx

Output: results/rollout_rp1.json
"""

import argparse
import json
import os
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "integrations" / "rp1"))

from eval_policy import evaluate  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--policies", type=pathlib.Path, nargs="+", required=True)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--seed0", type=int, default=7000, help="other seeds than the recorded observations")
    parser.add_argument("--out", type=pathlib.Path, default=HERE / "results" / "rollout_rp1.json")
    args = parser.parse_args()

    import mujoco
    import onnxruntime

    payload = {"generated_by": "integrations/modelopt_inference/rollout_rp1.py", "model": "rp1_flat",
               "host": os.environ.get("IMV_NODE_ALIAS", "not recorded"), "device": "cpu",
               "simulation": "plain CPU MuJoCo, flat floor, deploy timing; see integrations/rp1/eval_policy.py",
               "versions": {"mujoco": mujoco.__version__, "onnxruntime": onnxruntime.__version__},
               "episodes": args.episodes, "seconds_per_episode": args.seconds, "seed0": args.seed0, "policies": {}}
    for path in args.policies:
        result = evaluate("rp1_24dof", "default", "24dof", "deploy", args.episodes, args.seconds, args.seed0, path)
        summary = result["summary"]
        payload["policies"][path.name] = {
            "bytes": result["policy_bytes"], "policy_latency_ms_one_cpu_thread": result["policy_latency_ms"],
            "falls": summary["falls"], "episodes_with_tracking": summary["episodes_with_tracking"],
            "mean_velocity_error_vx_vy_wz": summary["mean_velocity_error_vx_vy_wz"],
            "rms_velocity_error_vx_vy_wz": summary["rms_velocity_error_vx_vy_wz"],
            "torque_ratio_max": summary["torque_ratio_max"],
            "per_episode": [{"seed": e["seed"], "command": e["command"], "fell": e["fell"],
                             "distance_m": e["distance_m"],
                             "rms_velocity_error": e.get("rms_velocity_error")} for e in result["episodes"]],
        }
        print(f"[rollout_rp1] {path.name}: {summary['falls']} falls in {args.episodes} episodes, "
              f"rms velocity error {[round(v, 4) for v in summary['rms_velocity_error_vx_vy_wz']]}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=1) + "\n")
    print(f"[rollout_rp1] wrote {args.out}")


if __name__ == "__main__":
    main()
