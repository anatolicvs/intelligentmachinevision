"""Start a RoboDojo policy server for a MuJoCo Playground PPO checkpoint.

The server is XPolicyLab's own PolicyServer (WebSocket, msgpack). Only the
model is ours. Thus a RoboDojo client, or our SO-101 client, can drive it.

Usage (from the repository root):
  third_party/mujoco_playground/.venv/bin/python integrations/robodojo/serve_policy.py \
      --run /data/dust/user/oezkanay/rslrl_logs/SO101PickCube/seed0_25764966 --port 19000
"""

import argparse
import asyncio
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
XPL = HERE.parents[1] / "third_party" / "RoboDojo" / "XPolicyLab"
sys.path[:0] = [str(HERE), str(XPL)]

from client_server.ws.model_server import PolicyServer, PolicyServerConfig  # noqa: E402
from playground_ppo_model import Model  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--run", required=True, help="run directory or model_N.pt")
    parser.add_argument("--env", default="SO101PickCube")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=19000)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    model = Model({
        "policy_name": "PlaygroundPPO", "protocol": "ws", "host": args.host, "port": args.port,
        "bench_name": "SO101", "task_name": args.env, "ckpt_name": args.run,
        "env_cfg_type": "so101", "action_type": "delta_joint", "seed": 0,
        "eval_batch": False, "device": args.device,
    })
    server = PolicyServer(model, PolicyServerConfig(host=args.host, port=args.port))
    print(f"[serve_policy] ws://{args.host}:{args.port}", flush=True)
    try:
        asyncio.run(server.serve_forever())
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
