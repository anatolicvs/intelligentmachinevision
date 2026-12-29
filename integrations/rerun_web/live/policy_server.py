"""A Nemotron-VLA policy server that also takes a text vector from outside (ours): the live test's action part.

Runs in the lesson environment of vla/nemotron_vla ($NVLA/venv), from the repository root:

  python -m integrations.rerun_web.live.policy_server --checkpoint DIR_OR_PT --port-file FILE

It is vla/nemotron_vla/serve.py with three changes for a long-running service:
- reset takes an optional array `text_vec`: the vector of any instruction (from the vLLM server, centered by the
  backend). Without it, the instruction must be one of the checkpoint's stored texts, as in VLAPolicy.reset.
- the server accepts one client after the other and keeps running; SIGTERM stops it.
- each act reply carries `compute_s`, the seconds of the policy call on the server.
The action code is VLAPolicy.act, unchanged: RADIO on each camera frame, then the DDPM head with T = 20.
The DDPM noise comes from the global CUDA generator, which reset seeds, so an episode repeats on one GPU type.
"""

from __future__ import annotations

import argparse
import pathlib
import signal
import socket
import sys
import time

import numpy as np
import torch

from vla.nemotron_vla import fetch, hub, policy, wire


class LivePolicy(policy.VLAPolicy):
    def __init__(self, checkpoint: str, device: str = "cuda"):
        super().__init__(checkpoint, device)
        center = hub.load(checkpoint).get("text_center")
        self.text_center = None if center is None else np.asarray(center, np.float32)

    def reset_vector(self, vector: np.ndarray, seed: int) -> None:
        """VLAPolicy.reset with a given vector instead of a row of the checkpoint's table."""
        v = np.asarray(vector, np.float32).reshape(-1)
        if v.shape[0] != self.text_emb.shape[1]:
            raise ValueError(f"text_vec has {v.shape[0]} numbers, the checkpoint expects {self.text_emb.shape[1]}")
        self.txt = torch.from_numpy(v).to(self.device).unsqueeze(0)
        torch.manual_seed(seed)


def serve_client(conn: socket.socket, pol: LivePolicy, stats: dict) -> None:
    while True:
        try:
            meta, arrays = wire.recv(conn)
        except (ConnectionError, OSError):
            return
        op = meta.get("op")
        try:
            if op == "hello":
                # The stored vectors (as the checkpoint holds them: centered if trained with --text-center) let
                # the backend measure where a live vector lies relative to the training instructions.
                extra = {"text_emb": pol.text_emb.float().cpu().numpy()}
                if pol.text_center is not None:
                    extra["text_center"] = pol.text_center
                wire.send(conn, dict(pol.info(), gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available()
                                     else "cpu", text_dim=int(pol.text_emb.shape[1])), extra)
            elif op == "reset":
                if "text_vec" in arrays:
                    pol.reset_vector(arrays["text_vec"], int(meta["seed"]))
                else:
                    pol.reset(meta["instruction"], int(meta["seed"]))
                stats["episodes"] += 1
                wire.send(conn, {})
            elif op == "act":
                t = time.perf_counter()
                images = {c: arrays[f"images_{c}"] for c in pol.cameras}
                action = pol.act(images, arrays["obs"]).astype(np.float32)
                dt = time.perf_counter() - t
                stats["actions"] += 1
                stats["busy"] += dt
                wire.send(conn, {"compute_s": dt}, {"action": action})
            elif op == "bye":
                return
            else:
                wire.send(conn, {"error": f"unknown op {op!r}"})
        except (KeyError, ValueError) as error:
            wire.send(conn, {"error": str(error)})


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", required=True, help="a train.py .pt file or a hub.py folder")
    parser.add_argument("--port-file", type=pathlib.Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    fetch.verify()
    pol = LivePolicy(args.checkpoint, args.device)
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    srv.listen(4)
    port = srv.getsockname()[1]
    tmp = args.port_file.with_suffix(".tmp")
    tmp.write_text(str(port))
    tmp.replace(args.port_file)
    stats = {"episodes": 0, "actions": 0, "busy": 0.0}
    print(f"[policy_server] {pol.name} on 127.0.0.1:{port}, centered {pol.text_center is not None}", flush=True)

    def stop(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, stop)
    try:
        while True:
            conn, _ = srv.accept()
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            try:
                serve_client(conn, pol, stats)
            finally:
                conn.close()
    except KeyboardInterrupt:
        pass
    finally:
        srv.close()
        args.port_file.unlink(missing_ok=True)
        n = max(1, stats["actions"])
        print(f"[policy_server] {stats['episodes']} episodes, {stats['actions']} actions, "
              f"{1000 * stats['busy'] / n:.1f} ms per action on the server", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
