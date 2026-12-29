"""RoboDojo (XPolicyLab) model adapter for a policy function, and a round-trip timing helper."""

from __future__ import annotations

import asyncio
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
XPL_ROOT = REPO_ROOT / "third_party" / "RoboDojo" / "XPolicyLab"
if str(XPL_ROOT) not in sys.path:
    sys.path.insert(0, str(XPL_ROOT))


class UnifiedRoboDojoModel:
    """XPolicyLab model (XPolicyLab/model_template.py) for one environment.

    `policy_fn` maps an observation to an array (H, D) or (D,). The first `arm_dim` values are the arm, the rest
    is the gripper.
    """

    def __init__(
        self,
        policy_fn: Callable[[dict[str, Any]], np.ndarray],
        arm_dim: int = 6,
        policy_name: str = "UnifiedPolicy",
    ) -> None:
        self.policy_fn = policy_fn
        self.arm_dim = arm_dim
        self.policy_name = policy_name
        self._obs: dict[str, Any] | None = None

    def reset(self) -> None:
        self._obs = None

    def update_obs(self, obs: dict[str, Any]) -> None:
        # The codec returns read-only arrays, so copy them.
        clean: dict[str, Any] = {"instruction": obs.get("instruction", "")}
        if "state" in obs:
            clean["state"] = {k: np.array(v, dtype=np.float32, copy=True) for k, v in obs["state"].items()}
        if "images" in obs:
            clean["images"] = {k: np.array(v, copy=True) for k, v in obs["images"].items()}
        if "additional_info" in obs:
            clean["additional_info"] = obs["additional_info"]
        self._obs = clean

    def update_obs_batch(self, obs_list: list[dict[str, Any]]) -> None:
        if len(obs_list) != 1:
            raise NotImplementedError("Single-stream evaluation mode")
        self.update_obs(obs_list[0])

    def get_action(self) -> list[dict[str, np.ndarray]]:
        if self._obs is None:
            raise RuntimeError("get_action called before update_obs")
        with torch.inference_mode():
            raw_chunk = np.asarray(self.policy_fn(self._obs), dtype=np.float32)
        if raw_chunk.ndim == 1:
            raw_chunk = raw_chunk[None, :]
        return [
            {
                "arm_joint_state": step_act[: self.arm_dim],
                "ee_joint_state": step_act[self.arm_dim :],
            }
            for step_act in raw_chunk
        ]

    def get_action_batch(self, env_idx_list: list[int] | None = None) -> list[list[dict[str, np.ndarray]]]:
        return [self.get_action()]


def time_websocket_round_trips(
    model_adapter: UnifiedRoboDojoModel,
    sample_obs: dict[str, Any],
    n_calls: int = 15,
) -> dict[str, Any]:
    """Time update_obs plus get_action on localhost, with the policy server and the client of XPolicyLab."""
    from client_server.ws import WsModelClient
    from client_server.ws.model_server import PolicyServer, PolicyServerConfig

    n_warmup = 3
    server = PolicyServer(model_adapter, PolicyServerConfig(host="127.0.0.1", port=0))  # port 0: any free port
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    asyncio.run_coroutine_threadsafe(server.start(), loop).result(timeout=10.0)
    latencies_ms = []
    try:
        with WsModelClient(
            url=server.url, evaluation_id="timing", trial_id="trial_0", action_case_id="timing", repeat_index=0
        ) as client:
            client.call(func_name="reset")
            for _ in range(n_warmup + n_calls):
                t0 = time.perf_counter()
                client.call(func_name="update_obs", obs=sample_obs)
                chunk = client.call(func_name="get_action")
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    finally:
        asyncio.run_coroutine_threadsafe(server.stop(), loop).result(timeout=40.0)
        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=5.0)
        loop.close()

    latencies_ms = latencies_ms[n_warmup:]
    return {
        "chunk_len": len(chunk),
        "arm_dim": len(chunk[0]["arm_joint_state"]),
        "mean_roundtrip_ms": round(float(np.mean(latencies_ms)), 3),
        "p95_roundtrip_ms": round(float(np.percentile(latencies_ms, 95)), 3),
    }
