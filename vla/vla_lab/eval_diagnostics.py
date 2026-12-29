"""Evaluate a trained policy: offline release check, policy server, and closed-loop episodes with failure names.

The failure names and the settings of the release check come from ``third_party/urdf2vla``. The server has the endpoints
ping, reset and get_action, like the GR00T server that urdf2vla uses. Its messages are JSON and not msgpack, so the two
are not compatible.
"""

from __future__ import annotations

import base64
import io
import json
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch

from . import UPSTREAM_SRC
from .dataset_pipeline import DemoEpisode
from .models import ActionStats, TemporalEnsembleBuffer
from .sim_env import VLATabletopEnv

if str(UPSTREAM_SRC) not in sys.path:
    sys.path.insert(0, str(UPSTREAM_SRC))

from urdf2vla.failures import HINTS, LIFT_M, failure_reason, summarize
from urdf2vla.gr00t.release_check import OFFSETS as RELEASE_OFFSETS, PASS_RATE as RELEASE_PASS_RATE, release_step


class VLAPolicyAdapter:
    """A trained policy with its action statistics and its list of instructions."""

    def __init__(
        self,
        model: torch.nn.Module,
        stats: ActionStats,
        task_vocab: Dict[str, int],
        device: torch.device,
        cam_order: Tuple[str, ...] = ("wrist_cam", "left_cam", "right_cam"),
    ):
        self.model = model.to(device).eval()
        self.stats = stats
        self.task_vocab = dict(task_vocab)
        self.device = device
        self.cam_order = cam_order

    @torch.no_grad()
    def predict_chunk(self, images: Dict[str, np.ndarray], state: np.ndarray, instruction: str) -> np.ndarray:
        """Return the chunk ``(H, D)``: absolute joint targets [rad] and the gripper (0 closed, 1 open).

        An instruction that was not in the training data gets the task index 0.
        """
        imgs = np.stack([images[c] for c in self.cam_order], axis=0)  # (N_cam, H, W, 3)
        img_t = torch.from_numpy(imgs).permute(0, 3, 1, 2).float().unsqueeze(0).to(self.device) / 255.0
        s_norm = torch.from_numpy(self.stats.normalize_state(state)).unsqueeze(0).to(self.device)
        tid = torch.tensor([self.task_vocab.get(instruction, 0)], dtype=torch.long, device=self.device)
        norm_chunk = self.model.sample_actions(img_t, s_norm, tid)[0].detach().cpu().numpy()
        return self.stats.decode_action_chunk(state, norm_chunk).astype(np.float32)


def run_offline_release_check(
    adapter: VLAPolicyAdapter,
    episodes: List[DemoEpisode],
    execution_horizon: int = 16,
    max_episodes: int = 8,
    offsets: Tuple[int, ...] = RELEASE_OFFSETS,
) -> Dict[str, Any]:
    """Ask the policy shortly before each recorded release whether it opens the gripper.

    r is the last step where the recorded gripper goes from closed to open. The policy gets the observations at r - 4
    and at r - 10. A query is a hit if the predicted gripper opens within the first ``execution_horizon`` steps.

    ``urdf2vla/gr00t/release_check.py`` does this for a GR00T checkpoint. The two offsets and the pass rate (0.5) come
    from there. Up to 8 episodes are used here, and 5 there.
    """
    n_arm = adapter.stats.n_arm
    picks = sorted({int(i) for i in np.linspace(0, len(episodes) - 1, min(max_episodes, len(episodes)))})
    queries, hits = 0, 0
    per_ep = []
    for ep_idx in picks:
        ep = episodes[ep_idx]
        r = release_step(ep.actions[:, n_arm], open_is_high=True)
        if r is None:
            per_ep.append({"episode": ep_idx, "release_step": None, "queries": []})
            continue
        q_res = []
        for k in offsets:
            t = r - k
            if t < 0:
                continue
            imgs = {c: ep.images[c][t] for c in adapter.cam_order}
            chunk = adapter.predict_chunk(imgs, ep.states[t], ep.instruction)
            pred_grip = chunk[:execution_horizon, n_arm]
            opened_at = next((j for j, v in enumerate(pred_grip) if float(v) >= 0.5), None)
            queries += 1
            if opened_at is not None:
                hits += 1
            q_res.append({"steps_before_release": k, "opened_at": opened_at})
        per_ep.append({"episode": ep_idx, "release_step": r, "queries": q_res})
    rate = hits / queries if queries else 0.0
    return {
        "ok": queries > 0 and rate >= RELEASE_PASS_RATE,
        "release_rate": round(rate, 3),
        "hits": hits,
        "queries": queries,
        "execution_horizon": execution_horizon,
        "episodes": per_ep,
    }


def check_absolute_sanity(first_action: np.ndarray, state: np.ndarray, n_arm: int) -> bool:
    """Raise an error if the first action looks like a difference to the state instead of a joint target.

    The limits are the same as in ``urdf2vla/sim/evaluate.py`` (``_check_absolute``).
    """
    if float(np.max(np.abs(first_action[:n_arm]))) < 0.05 and float(np.max(np.abs(state[:n_arm]))) > 0.2:
        raise RuntimeError(
            "Policy returned near-zero arm actions while arm joints are > 0.2 rad from zero: "
            "likely raw relative deltas instead of absolute joint targets!"
        )
    return True


def _pack(obj: Any) -> bytes:
    """Encode a message as JSON. An array becomes the bytes of its ``.npy`` file in base64."""

    def enc(x: Any) -> Any:
        if isinstance(x, np.ndarray):
            buf = io.BytesIO()
            np.save(buf, x, allow_pickle=False)
            return {"__npy__": base64.b64encode(buf.getvalue()).decode("ascii")}
        raise TypeError(f"a message cannot hold a {type(x).__name__}")

    return json.dumps(obj, default=enc).encode()


def _unpack(raw: bytes) -> Any:
    """Decode a message. JSON and ``.npy`` hold only data here, so a message cannot run code."""

    def dec(x: Dict[str, Any]) -> Any:
        if "__npy__" in x:
            return np.load(io.BytesIO(base64.b64decode(x["__npy__"])), allow_pickle=False)
        return x

    return json.loads(raw, object_hook=dec)


def _recv_exact(conn, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            raise EOFError("Connection closed")
        buf.extend(chunk)
    return bytes(buf)


class ZMQPolicyServer:
    """Policy server in a background thread. Each request gets one reply.

    It uses ZeroMQ if pyzmq is installed, else TCP with a length of 4 bytes before each message. The endpoint
    ``reset`` does nothing.

    The server has no password. On 127.0.0.1, each user of the same machine can send requests to it.
    """

    def __init__(self, predict_fn: Callable[[Dict[str, Any]], Dict[str, np.ndarray]], host: str = "127.0.0.1", port: int = 0):
        self._predict_fn = predict_fn
        self.host = host
        self._stop = threading.Event()
        try:
            import zmq

            self._zmq = zmq
            self.transport = "zmq"
            self._ctx = zmq.Context()
            self._sock = self._ctx.socket(zmq.REP)
            if port == 0:
                self.port = int(self._sock.bind_to_random_port(f"tcp://{host}"))
            else:
                self._sock.bind(f"tcp://{host}:{port}")
                self.port = int(port)
        except ImportError:
            import socket

            self._zmq = None
            self.transport = "tcp"
            self._tcp = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self._tcp.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            self._tcp.bind((host, int(port)))
            self._tcp.listen(4)
            self._tcp.settimeout(0.1)
            self.port = int(self._tcp.getsockname()[1])
        self._thread = threading.Thread(target=self._serve, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def _handle(self, raw: bytes) -> bytes:
        try:
            req = _unpack(raw)
            ep = req.get("endpoint")
            if ep == "ping":
                resp: Any = {"status": "ready", "transport": self.transport}
            elif ep == "reset":
                resp = {"status": "ok"}
            elif ep == "get_action":
                obs = req["data"]["observation"]
                resp = self._predict_fn(obs)
            else:
                resp = {"error": f"unknown endpoint: {ep}"}
            return _pack(resp)
        except Exception as exc:  # noqa: BLE001
            return _pack({"error": f"{type(exc).__name__}: {exc}"})

    def _serve(self) -> None:
        if self._zmq is not None:
            self._sock.setsockopt(self._zmq.RCVTIMEO, 100)
            while not self._stop.is_set():
                try:
                    raw = self._sock.recv()
                except self._zmq.Again:
                    continue
                self._sock.send(self._handle(raw))
        else:
            import socket
            import struct

            while not self._stop.is_set():
                try:
                    conn, _ = self._tcp.accept()
                except socket.timeout:
                    continue
                except OSError:
                    break
                with conn:
                    conn.settimeout(5.0)
                    while not self._stop.is_set():
                        try:
                            (length,) = struct.unpack("!I", _recv_exact(conn, 4))
                            reply = self._handle(_recv_exact(conn, length))
                            conn.sendall(struct.pack("!I", len(reply)) + reply)
                        except (EOFError, OSError):  # the client is gone: wait for the next one
                            break

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)
        if self._zmq is not None:
            self._sock.close(linger=0)
            self._ctx.term()
        else:
            self._tcp.close()


class ZMQPolicyClient:
    """Client for ``ZMQPolicyServer``. It raises a RuntimeError if the server reports an error.

    Client and server need the same transport: both with pyzmq or both without it.
    """

    def __init__(self, host: str = "127.0.0.1", port: int = 5555, timeout_ms: int = 10000):
        try:
            import zmq

            self._zmq = zmq
            self.transport = "zmq"
            self._ctx = zmq.Context()
            self._sock = self._ctx.socket(zmq.REQ)
            self._sock.setsockopt(zmq.RCVTIMEO, timeout_ms)
            self._sock.setsockopt(zmq.SNDTIMEO, timeout_ms)
            self._sock.setsockopt(zmq.LINGER, 0)
            self._sock.connect(f"tcp://{host}:{port}")
        except ImportError:
            import socket

            self._zmq = None
            self.transport = "tcp"
            self._conn = socket.create_connection((host, int(port)), timeout=timeout_ms / 1000.0)

    def call(self, endpoint: str, data: Optional[Dict[str, Any]] = None) -> Any:
        req: Dict[str, Any] = {"endpoint": endpoint}
        if data is not None:
            req["data"] = data
        raw = _pack(req)
        if self._zmq is not None:
            self._sock.send(raw)
            reply = self._sock.recv()
        else:
            import struct

            self._conn.sendall(struct.pack("!I", len(raw)) + raw)
            (length,) = struct.unpack("!I", _recv_exact(self._conn, 4))
            reply = _recv_exact(self._conn, length)
        resp = _unpack(reply)
        if isinstance(resp, dict) and "error" in resp:
            raise RuntimeError(f"Policy server error: {resp['error']}")
        return resp

    def ping(self) -> bool:
        return self.call("ping").get("status") == "ready"

    def get_action(self, obs: Dict[str, Any]) -> Dict[str, np.ndarray]:
        return self.call("get_action", {"observation": obs})

    def close(self) -> None:
        if self._zmq is not None:
            self._sock.close(linger=0)
            self._ctx.term()
        else:
            self._conn.close()


def evaluate_policy_closed_loop(
    env: VLATabletopEnv,
    predict_chunk_fn: Callable[[Dict[str, np.ndarray], np.ndarray, str], np.ndarray],
    n_episodes: int = 12,
    execution_horizon: int = 8,
    temporal_ensemble_m: Optional[float] = None,
    max_steps: int = 150,
    seed: int = 100,
    record_first: bool = True,
) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
    """Run the policy in the simulator and give each failed episode a name of ``urdf2vla/failures.py``.

    The policy is called every ``execution_horizon`` steps. With ``temporal_ensemble_m``, each action is the weighted
    mean of all chunks that cover the step. An episode succeeds if the released object stays in the bin for 6 steps.

    Return the report and, with ``record_first``, the trace of episode 0 for Rerun.
    """
    rng = np.random.default_rng(seed)
    n_arm = env.n_arm
    ep_reports: List[Dict[str, Any]] = []
    latencies_ms: List[float] = []
    first_trace: Optional[Dict[str, Any]] = None

    for ep in range(n_episodes):
        obj_key = env.object_keys[ep % len(env.object_keys)]
        ox = float(rng.uniform(env.spawn_x[0], env.spawn_x[1]))
        oy = float(rng.uniform(env.spawn_y[0], env.spawn_y[1]))
        obs = env.reset(object_key=obj_key, object_xy=(ox, oy))
        start_z = float(obs.object_pos[2])
        max_lift = 0.0
        closed_once = False
        gripper_open = True
        held = 0
        outcome = "timeout"
        calls = 0

        queue: List[np.ndarray] = []
        ens = (
            TemporalEnsembleBuffer(chunk_size=16, action_dim=n_arm + 1, decay_m=temporal_ensemble_m)
            if temporal_ensemble_m is not None
            else None
        )

        trace = (
            {
                "t": [],
                "states": [],
                "actions": [],
                "tcp_pos": [],
                "link_positions": [],
                "object_pos": [],
                "pred_chunks": [],
                "images": {c: [] for c in obs.images},
                "object_key": obj_key,
                "instruction": obs.instruction,
            }
            if (record_first and ep == 0)
            else None
        )

        for step in range(max_steps):
            if ens is not None:
                if step % execution_horizon == 0:
                    t0 = time.perf_counter()
                    chunk = predict_chunk_fn(obs.images, obs.state, obs.instruction)
                    latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                    calls += 1
                    if calls == 1:
                        check_absolute_sanity(chunk[0], obs.state, n_arm)
                    ens.push_chunk(chunk)
                    if trace is not None:
                        trace["pred_chunks"].append(chunk.copy())
                act = ens.pop_action()
            else:
                if not queue:
                    t0 = time.perf_counter()
                    chunk = predict_chunk_fn(obs.images, obs.state, obs.instruction)
                    latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                    calls += 1
                    if calls == 1:
                        check_absolute_sanity(chunk[0], obs.state, n_arm)
                    queue = [chunk[k].copy() for k in range(min(execution_horizon, len(chunk)))]
                    if trace is not None:
                        trace["pred_chunks"].append(chunk.copy())
                act = queue.pop(0)

            gripper_open = bool(float(act[n_arm]) >= 0.5)
            if not gripper_open:
                closed_once = True

            if trace is not None:
                trace["t"].append(step * env.dt)
                trace["states"].append(obs.state.copy())
                trace["actions"].append(act.copy())
                trace["tcp_pos"].append(obs.tcp_pos.copy())
                trace["link_positions"].append(obs.link_positions.copy())
                trace["object_pos"].append(obs.object_pos.copy())
                for c, im in obs.images.items():
                    trace["images"][c].append(im.copy())

            obs = env.step(act, render=True)
            max_lift = max(max_lift, float(obs.object_pos[2] - start_z))
            held = held + 1 if env.task_success() else 0
            if held >= 6:
                outcome = "success"
                break

        reason = failure_reason(outcome, closed_once, gripper_open, max_lift)
        dist_bin = float(np.linalg.norm(obs.object_pos[:2] - env.bin_pos))
        ep_reports.append(
            {
                "episode": ep,
                "object": obj_key,
                "instruction": obs.instruction,
                "outcome": outcome,
                "steps": step + 1,
                "policy_calls": calls,
                "max_lift_m": round(max_lift, 4),
                "object_to_target_m": round(dist_bin, 4),
                "failure": reason,
            }
        )
        if trace is not None:
            first_trace = trace

    n_ok = sum(1 for e in ep_reports if e["outcome"] == "success")
    summary = {
        "episodes": len(ep_reports),
        "successes": n_ok,
        "success_rate": round(n_ok / max(len(ep_reports), 1), 3),
        "execution_horizon": execution_horizon,
        "temporal_ensemble_m": temporal_ensemble_m,
        "mean_inference_ms": round(float(np.mean(latencies_ms)), 2) if latencies_ms else 0.0,
        "failures": summarize([e["failure"] for e in ep_reports]),
        "per_episode": ep_reports,
    }
    return summary, first_trace
