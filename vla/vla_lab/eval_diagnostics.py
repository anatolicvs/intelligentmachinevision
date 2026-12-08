"""Evaluation, Offline Release Check, ZMQ Policy Server Protocol, and Failure Taxonomy.

Directly reuses ``third_party/urdf2vla/src/urdf2vla/failures.py`` (``failure_reason``,
``summarize``, ``HINTS``) and mirrors:
  - ``urdf2vla/gr00t/release_check.py`` (offline post-training gate querying ``k in (4, 10)``
    steps before demonstration gripper release before spending GPU time in simulation)
  - ``urdf2vla/gr00t/client.py`` & ``server.py`` (ZeroMQ REQ/REP + msgpack/JSON wire
    protocol decoupling policy container from simulator container, matching both
    ``urdf2vla`` and ``integrations/robodojo/``)
  - ``urdf2vla/sim/evaluate.py`` (``_check_absolute`` guard, receding-horizon execution
    ``execution_horizon``, ACT temporal ensembling, and 4-class failure diagnosis).
"""

from __future__ import annotations

import io
import pickle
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


# --------------------------------------------------------------------------- 1. Unified Policy Wrapper & Offline release_check


class VLAPolicyAdapter:
    """Wraps a trained ``ActionChunkingVLA`` or ``FlowMatchingVLA`` with stats & vocab."""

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
        """Return unnormalized absolute action chunk ``(H, D)`` ready for robot execution."""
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
    """Exact ``urdf2vla.gr00t.release_check``: test whether trained policy opens gripper on release queries.

    For each demo episode, locates the final closed->open step ``r``, queries the policy at
    ``t = r - k`` for ``k in (4, 10)``, and checks whether the predicted gripper opens within
    the executable prefix ``[:execution_horizon]``.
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
    """Exact ``urdf2vla/sim/evaluate.py::_check_absolute`` guard against un-decoded relative deltas."""
    if float(np.max(np.abs(first_action[:n_arm]))) < 0.05 and float(np.max(np.abs(state[:n_arm]))) > 0.2:
        raise RuntimeError(
            "Policy returned near-zero arm actions while arm joints are > 0.2 rad from zero: "
            "likely raw relative deltas instead of absolute joint targets!"
        )
    return True


# --------------------------------------------------------------------------- 2. ZeroMQ Policy Server & Client (urdf2vla GR00T protocol)


def _pack(obj: Any) -> bytes:
    """Encode payload using msgpack+npy when installed (exact GR00T wire format), else pickle."""
    try:
        import msgpack

        def enc(x: Any) -> Any:
            if isinstance(x, np.ndarray):
                buf = io.BytesIO()
                np.save(buf, x, allow_pickle=False)
                return {"__ndarray_class__": True, "as_npy": buf.getvalue()}
            return x

        return b"M" + msgpack.packb(obj, default=enc)
    except ImportError:
        return b"P" + pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)


def _unpack(raw: bytes) -> Any:
    tag, body = raw[:1], raw[1:]
    if tag == b"M":
        import msgpack

        def dec(x: Any) -> Any:
            if isinstance(x, dict) and "__ndarray_class__" in x:
                return np.load(io.BytesIO(x["as_npy"]), allow_pickle=False)
            return x

        return msgpack.unpackb(body, object_hook=dec)
    return pickle.loads(body)


def _recv_exact(conn, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            raise EOFError("Connection closed")
        buf.extend(chunk)
    return bytes(buf)


class ZMQPolicyServer:
    """Background REQ/REP policy server mirroring ``urdf2vla.gr00t.server``.

    Uses real ``pyzmq`` (``zmq.REP``) when installed (default pixi, Singularity
    containers) and transparently falls back to length-prefixed loopback TCP
    (``127.0.0.1``) with the exact same msgpack+npy wire payload when ``pyzmq``
    is absent (e.g. ``mujoco_playground/.venv``).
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
                            hdr = _recv_exact(conn, 4)
                        except (EOFError, OSError):
                            break
                        (length,) = struct.unpack("!I", hdr)
                        body = _recv_exact(conn, length)
                        reply = self._handle(body)
                        conn.sendall(struct.pack("!I", len(reply)) + reply)

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)
        if self._zmq is not None:
            self._sock.close(linger=0)
            self._ctx.term()
        else:
            self._tcp.close()


class ZMQPolicyClient:
    """REQ/REP policy client mirroring ``urdf2vla.gr00t.client.Gr00tClient``."""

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


# --------------------------------------------------------------------------- 3. Closed-Loop Evaluation & Failure Taxonomy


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
    """Run closed-loop VLA evaluation and diagnose every failure with ``urdf2vla.failures``."""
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
