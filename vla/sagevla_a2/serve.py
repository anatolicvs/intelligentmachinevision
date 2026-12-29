"""Serve a SageVLA-A2 checkpoint to one MuJoCo client over TCP on 127.0.0.1 (ours).

    python -m vla.sagevla_a2.serve --checkpoint DIR --port-file FILE [--device cuda] [--stats-path FILE]

The message format is vla/nemotron_vla/wire.py (JSON header and raw arrays, no pickle). Requests:
  {"op": "hello"}                                                   -> policy info
  {"op": "reset", "instruction": T, "seed": N, "reasoning": "none"}  -> {}
  {"op": "act"} + obs, images_side, images_wrist_cam                -> action (6,) of the task
  {"op": "episode"}                                                 -> chunk timings and decoded texts
The server exits when the client sends "bye" or closes the connection.
"""

from __future__ import annotations

import argparse
import pathlib
import resource
import socket
import sys

import numpy as np
import torch

from vla.nemotron_vla import wire

from . import pins
from .policy import GENERATE, SageVLAPolicy


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--port-file", type=pathlib.Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--execute-steps", type=int, default=pins.EXECUTE_STEPS)
    parser.add_argument("--stats-path", default=None, help="stats.json of our data set (the base checkpoint has none)")
    args = parser.parse_args()

    pol = SageVLAPolicy(args.checkpoint, device=args.device, dtype=args.dtype, execute_steps=args.execute_steps,
                        stats_path=args.stats_path)
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    tmp = args.port_file.with_suffix(".tmp")
    tmp.write_text(str(srv.getsockname()[1]))
    tmp.replace(args.port_file)
    print(f"[serve] {pol.info()} on 127.0.0.1:{srv.getsockname()[1]}", flush=True)
    conn, _ = srv.accept()
    mark = 0
    try:
        while True:
            try:
                meta, arrays = wire.recv(conn)
            except ConnectionError:
                break
            op = meta.get("op")
            try:
                if op == "hello":
                    wire.send(conn, pol.info())
                elif op == "reset":
                    reasoning = meta.get("reasoning", "none")
                    if reasoning not in GENERATE:
                        raise ValueError(f"unknown reasoning mode {reasoning!r}")
                    pol.reasoning = reasoning
                    pol.reset(str(meta["instruction"]), int(meta["seed"]))
                    mark = len(pol.timing.per_chunk)
                    wire.send(conn, {})
                elif op == "act":
                    images = {c: arrays[f"images_{c}"] for c in pins.CAMERAS}
                    action = pol.act(images, arrays["obs"]).astype(np.float32)
                    wire.send(conn, {}, {"action": action})
                elif op == "episode":
                    wire.send(conn, {"chunk_seconds": [round(s, 4) for s in pol.timing.per_chunk[mark:]],
                                     "texts": pol.texts})
                elif op == "bye":
                    break
                else:
                    wire.send(conn, {"error": f"unknown op {op!r}"})
            except (KeyError, ValueError) as error:
                wire.send(conn, {"error": str(error)})
    finally:
        conn.close()
        srv.close()
        args.port_file.unlink(missing_ok=True)
    t = pol.timing
    gpu_gb = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
    rss_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    print(f"[serve] {t.chunks} chunks, {1000 * t.seconds / max(1, t.chunks):.1f} ms per chunk, "
          f"peak memory: host {rss_gb:.1f} GB, GPU {gpu_gb:.1f} GB", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
