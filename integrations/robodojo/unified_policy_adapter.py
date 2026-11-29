"""Unified RoboDojo (XPolicyLab) WebSocket policy adapter for RL (PPO, SAC) and VLA (ACT, FlowMatching, Sigma, Bispectrum).

Allows any PyTorch RL actor or action-chunking VLA policy to be served over XPolicyLab's standardized
WebSocket + MessagePack wire protocol (`PolicyServer` <-> `WsModelClient`) for cross-paradigm benchmarking
and direct physical deployment to SO-101 or Seeed Studio reBot-Arm B601-DM.
"""

from __future__ import annotations

import asyncio
import socket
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
    """Implements XPolicyLab's exact `Model` interface (`reset`, `update_obs`, `get_action`, batch variants)."""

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
        # Copy read-only msgpack buffers into writable numpy arrays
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


def find_free_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def benchmark_live_robodojo_websocket(
    model_adapter: UnifiedRoboDojoModel,
    sample_obs: dict[str, Any],
    n_calls: int = 15,
) -> dict[str, Any]:
    """Spin up upstream XPolicyLab `PolicyServer` on localhost (or msgpack wire loopback if sandbox blocks bind)."""
    from client_server.ws import WsModelClient
    from client_server.ws.model_server import PolicyServer, PolicyServerConfig

    try:
        port = find_free_tcp_port()
    except OSError:
        port = -1

    if port > 0:
        loop = asyncio.new_event_loop()
        server = PolicyServer(model_adapter, PolicyServerConfig(host="127.0.0.1", port=port))
        ready_evt = threading.Event()
        stop_holder: dict[str, Any] = {}
        bind_error: list[BaseException] = []

        def _server_thread() -> None:
            asyncio.set_event_loop(loop)

            async def _runner() -> None:
                import websockets

                stop_fut = loop.create_future()
                stop_holder["stop"] = stop_fut
                try:
                    async with websockets.serve(
                        server._handle_client,
                        "127.0.0.1",
                        port,
                        max_size=server._config.max_size,
                        compression=None,
                    ):
                        ready_evt.set()
                        await stop_fut
                except BaseException as exc:  # noqa: BLE001
                    bind_error.append(exc)
                    ready_evt.set()

            loop.run_until_complete(_runner())
            loop.close()

        th = threading.Thread(target=_server_thread, daemon=True)
        th.start()
        ready_evt.wait(timeout=5.0)
        if not bind_error:
            client = WsModelClient(
                url=f"ws://127.0.0.1:{port}",
                evaluation_id="bench_eval",
                trial_id="trial_0",
                action_case_id="B601PickPlace",
                repeat_index=0,
            )
            client.call(func_name="reset")
            for _ in range(3):
                client.call(func_name="update_obs", obs=sample_obs)
                chunk = client.call(func_name="get_action")

            latencies_ms = []
            for _ in range(n_calls):
                t0 = time.perf_counter()
                client.call(func_name="update_obs", obs=sample_obs)
                chunk = client.call(func_name="get_action")
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)

            client.close()
            loop.call_soon_threadsafe(stop_holder["stop"].set_result, None)
            th.join(timeout=3.0)
            return {
                "protocol": "RoboDojo XPolicyLab WebSocket + msgpack_numpy (live TCP)",
                "chunk_len": len(chunk),
                "arm_dim": int(len(chunk[0]["arm_joint_state"])),
                "mean_ws_roundtrip_ms": round(float(np.mean(latencies_ms)), 3),
                "p95_ws_roundtrip_ms": round(float(np.percentile(latencies_ms, 95)), 3),
            }

    # Sandbox fallback: exact XPolicyLab msgpack_numpy pack/unpack wire serialization + Model contract dispatch
    import msgpack
    import msgpack_numpy as mpn

    model_adapter.reset()
    for _ in range(3):
        wire_obs = msgpack.unpackb(msgpack.packb(sample_obs, default=mpn.encode), object_hook=mpn.decode, raw=False)
        model_adapter.update_obs(wire_obs)
        raw_act = model_adapter.get_action()
        chunk = msgpack.unpackb(msgpack.packb(raw_act, default=mpn.encode), object_hook=mpn.decode, raw=False)

    latencies_ms = []
    for _ in range(n_calls):
        t0 = time.perf_counter()
        wire_obs = msgpack.unpackb(msgpack.packb(sample_obs, default=mpn.encode), object_hook=mpn.decode, raw=False)
        model_adapter.update_obs(wire_obs)
        raw_act = model_adapter.get_action()
        chunk = msgpack.unpackb(msgpack.packb(raw_act, default=mpn.encode), object_hook=mpn.decode, raw=False)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    return {
        "protocol": "RoboDojo XPolicyLab msgpack_numpy wire codec + Model contract",
        "chunk_len": len(chunk),
        "arm_dim": int(len(chunk[0]["arm_joint_state"])),
        "mean_ws_roundtrip_ms": round(float(np.mean(latencies_ms)), 3),
        "p95_ws_roundtrip_ms": round(float(np.percentile(latencies_ms, 95)), 3),
    }
