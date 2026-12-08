"""Serve a trained Nemotron-VLA checkpoint to one MuJoCo client over TCP on 127.0.0.1 (ours).

  python -m vla.nemotron_vla.serve --checkpoint FILE --port-file FILE

The server binds a free port, writes it to --port-file, serves one client and exits when the client sends
"bye" or closes the connection. Requests (wire.py):
  {"op": "hello"}                                  -> policy info
  {"op": "reset", "instruction": TEXT, "seed": N}  -> {}
  {"op": "act"} + obs, images_<camera>             -> action
"""

from __future__ import annotations

import argparse
import pathlib
import socket
import sys
import time

import numpy as np

from . import fetch, policy, wire


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--port-file", type=pathlib.Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    fetch.verify()
    pol = policy.VLAPolicy(args.checkpoint, args.device)
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    port = srv.getsockname()[1]
    tmp = args.port_file.with_suffix(".tmp")
    tmp.write_text(str(port))
    tmp.replace(args.port_file)
    print(f"[serve] {pol.name} on 127.0.0.1:{port}", flush=True)
    conn, _ = srv.accept()
    steps, busy = 0, 0.0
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
                    pol.reset(meta["instruction"], int(meta["seed"]))
                    wire.send(conn, {})
                elif op == "act":
                    t = time.time()
                    images = {c: arrays[f"images_{c}"] for c in pol.cameras}
                    action = pol.act(images, arrays["obs"]).astype(np.float32)
                    busy += time.time() - t
                    steps += 1
                    wire.send(conn, {}, {"action": action})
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
    print(f"[serve] {steps} actions, {1000 * busy / max(1, steps):.1f} ms per action on the server")
    return 0


if __name__ == "__main__":
    sys.exit(main())
