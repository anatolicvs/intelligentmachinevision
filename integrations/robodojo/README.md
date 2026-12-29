# RoboDojo policy server and SO-101 client (`integrations/robodojo/`)

## Overview

RoboDojo (paper) is a benchmark for robot manipulation policies, in simulation and on real robots. Its policy side is XPolicyLab (paper). A policy runs in a server process, and the simulator is the client. They exchange observations and actions over a WebSocket.

This folder has three parts:

- A server for a PPO checkpoint of MuJoCo Playground.
- A client that runs the SO-101 pick-and-place task in MuJoCo on a CPU. The client of RoboDojo itself needs Isaac Sim.
- An adapter that gives a Python function the methods of an XPolicyLab policy. [`benchmarks/`](../../benchmarks/README.md) uses it to time one policy call.

<p align="center">
  <img src="assets/flow_int-robodojo-bridge.png" alt="Server process: a PPO checkpoint of MuJoCo Playground goes into the class Model of playground_ppo_model.py. A Python function goes into UnifiedRoboDojoModel. Both have the methods reset, update_obs and get_action, which the PolicyServer of XPolicyLab calls. Client process: so101_client.py runs the SO-101 task in MuJoCo on a CPU, sends observations and gets action chunks over a WebSocket. time_websocket_round_trips measures the time of a call." width="740">
</p>

*Read from left to right. The arrows on the right are two-way WebSocket links: observations go to the server, and actions come back.*

## Core Architecture

| File | Role |
|---|---|
| [`playground_ppo_model.py`](playground_ppo_model.py) | The class `Model` loads a PPO checkpoint and has the methods `reset`, `update_obs` and `get_action`. |
| [`serve_policy.py`](serve_policy.py) | Starts the `PolicyServer` of XPolicyLab with this model. |
| [`so101_client.py`](so101_client.py) | Runs the episodes and writes `_result.json`. |
| [`unified_policy_adapter.py`](unified_policy_adapter.py) | `UnifiedRoboDojoModel` wraps a function. `time_websocket_round_trips` measures the time of a call on localhost. |

One control step has three parts:

1. The client sends an observation with `update_obs`.
2. The client calls `get_action`. The server returns a chunk: a list of steps.
3. The client executes the steps of the chunk.

| Message | Content |
|---|---|
| Observation | `instruction`, `state.arm_joint_state`, `state.ee_joint_state` and `additional_info.policy_obs` |
| Action | A list of steps. Each step has `arm_joint_state` and `ee_joint_state`. |
| Format | WebSocket frames in msgpack with NumPy arrays (`client_server/ws/protocol/codec.py` in XPolicyLab) |

The SO-101 task differs from a RoboDojo task:

| Point | This folder | RoboDojo |
|---|---|---|
| Robot | One SO-101 arm: 5 arm joints and 1 gripper joint | Two ARX X5 arms, each with 6 arm joints and 1 gripper |
| Observation | The extra key `policy_obs` carries the input of the actor. The state policy reads the cube position from it. | Joint states and camera images |
| Action | The raw policy output. The task converts it to joint targets. | Joint targets in rad (`joint` mode) |
| Score | 0 to 1: half for a lifted cube, half for success | 0 to 100, with stages for each task |

The RoboDojo client does not send `policy_obs`. This server therefore works only with `so101_client.py`.

## Prerequisites

| Item | Detail |
|---|---|
| Submodules | `third_party/RoboDojo` with its submodule `XPolicyLab`, and `third_party/mujoco_playground` |
| Python | `third_party/mujoco_playground/.venv` with `msgpack-numpy` and `websockets` |
| `gdm_robotics` | 1.1.0 or newer, as `mujoco_playground` requires it. With 1.0.2, the server and the client stop at the import. The adapter does not need it. |
| Checkpoint | A folder with `model_N.pt` from [`slurms/playground_rl.sh`](../../slurms/playground_rl.sh) |

## Quickstart

Run the server and the client on one machine, from the repository root. A GPU is not necessary.

```bash
PY=third_party/mujoco_playground/.venv/bin/python
RUN=PATH_TO_RUN      # the folder with model_N.pt
$PY integrations/robodojo/serve_policy.py --run "$RUN" --port 19000 &
$PY integrations/robodojo/so101_client.py --url ws://127.0.0.1:19000 --episodes 20 --out eval_result/so101
kill %1
```

Time a policy of your own. The function gets the observation and returns an array with one row for each step:

```python
import numpy as np
from integrations.robodojo.unified_policy_adapter import UnifiedRoboDojoModel, time_websocket_round_trips

def policy(obs):
    return np.zeros((6, 7), dtype=np.float32)  # 6 steps: 6 arm joints and the gripper

obs = {"state": {"arm_joint_state": np.zeros(6, np.float32), "ee_joint_state": np.zeros(1, np.float32)}}
print(time_websocket_round_trips(UnifiedRoboDojoModel(policy, arm_dim=6), obs))
```

## API/Interface

| Script | Option | Default | Meaning |
|---|---|---|---|
| `serve_policy.py` | `--run` | required | Run folder or one `model_N.pt` |
| | `--env` | `SO101PickCube` | Task name of MuJoCo Playground |
| | `--host`, `--port` | `127.0.0.1`, `19000` | Address of the server. The server has no password, so keep it on localhost. |
| | `--device` | `cpu` | PyTorch device |
| `so101_client.py` | `--url` | `ws://127.0.0.1:19000` | Address of the server |
| | `--env` | `SO101PickCube` | The same task name as the server |
| | `--episodes`, `--seed` | `20`, `0` | Number of episodes and the PyTorch seed |
| | `--out` | `eval_result/so101` | Folder for `ENV/TIME/_result.json` |

`_result.json` has the keys `success_rate`, `score`, `eval_time` (number of episodes), `mean_inference_latency_ms` and `episodes`.

## Verification

| Check | Result |
|---|---|
| Server and client with a PPO state policy, 2026-11-12 | 5 of 5 episodes of `SO101PickCube`, one seed. One `get_action` call takes 2.1 ms on average. |
| Round trip of `update_obs` and `get_action` for 7 small policies | 2.07 to 4.65 ms on localhost, policy time included ([`benchmark_results.json`](../../benchmarks/figures/benchmark_results.json), key `robodojo_websocket_roundtrip_ms`) |
| Unit test of the adapter | Passes, 2026-12-23 |

A real arm is not connected. `ReBotB601PolicyBridge` in [`hardware/rebot_b601_dm/`](../../hardware/rebot_b601_dm/README.md) packs an observation with the same joint keys, but it opens no connection.
