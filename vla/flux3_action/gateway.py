"""A small inference gateway: one policy behind a WebSocket, msgpack messages, one request per action chunk.

    python -m vla.flux3_action.gateway --variant root --port 8765            # GPU server
    python -m vla.flux3_action.gateway --adapter RUN/checkpoints/last/pretrained_model --port 8765

Request:  {"images": {camera_key: array}, "state": array, "task": str, "reset": bool}
Response: {"actions": array (32, 8) float32, "server_s": float}
An array travels as {"dtype", "shape", "data"} with raw bytes, so the three uint8 frames cost 2.07 MB.

`Client(url, delay_s)` adds `delay_s` of emulated network delay to each round trip: one half before
the request, one half after the response. The policy and the client never share a process.
"""

from __future__ import annotations

import argparse
import sys
import time

import msgpack
import numpy as np


def pack_array(a: np.ndarray) -> dict:
    a = np.ascontiguousarray(a)
    return {"dtype": a.dtype.str, "shape": list(a.shape), "data": a.tobytes()}


def unpack_array(d: dict) -> np.ndarray:
    return np.frombuffer(d["data"], dtype=np.dtype(d["dtype"])).reshape(d["shape"])


def encode(obj) -> bytes:
    return msgpack.packb(obj, default=lambda o: pack_array(o) if isinstance(o, np.ndarray) else o,
                         use_bin_type=True)


def decode_request(raw: bytes) -> dict:
    msg = msgpack.unpackb(raw, raw=False)
    return {"images": {k: unpack_array(v) for k, v in msg["images"].items()},
            "state": unpack_array(msg["state"]), "task": msg["task"], "reset": bool(msg.get("reset", False))}


def handler(policy):
    """WebSocket connection handler around ``policy.predict(obs) -> (32, 8)`` (and ``policy.reset()``)."""
    def handle(ws):
        for raw in ws:
            t = time.perf_counter()
            req = decode_request(raw)
            if req["reset"]:
                policy.reset()
            actions = np.asarray(policy.predict(req), dtype=np.float32)
            ws.send(encode({"actions": actions, "server_s": time.perf_counter() - t}))
    return handle


def serve(policy, host: str = "127.0.0.1", port: int = 8765, ready=None) -> None:
    from websockets.sync.server import serve as ws_serve

    with ws_serve(handler(policy), host, port, max_size=None, compression=None) as server:
        print(f"[gateway] serving {getattr(policy, 'name', type(policy).__name__)} on ws://{host}:{port}",
              flush=True)
        if ready is not None:
            ready.set()
        server.serve_forever()


class Client:
    """Synchronous client. ``predict`` returns the chunk; ``last`` holds the timing of the last call."""

    def __init__(self, url: str, delay_s: float = 0.0, connect_timeout: float = 600.0):
        from websockets.sync.client import connect

        self.delay_s = float(delay_s)
        deadline = time.monotonic() + connect_timeout
        while True:
            try:
                self._connection = connect(url, max_size=None, compression=None, open_timeout=30)
                self.ws = self._connection.__enter__()
                break
            except OSError:
                if time.monotonic() > deadline:
                    raise
                time.sleep(2.0)
        self.last: dict = {}
        self._reset = True

    def reset(self) -> None:
        self._reset = True

    def predict(self, obs: dict) -> np.ndarray:
        t = time.perf_counter()
        time.sleep(self.delay_s / 2)
        self.ws.send(encode({"images": obs["images"], "state": np.asarray(obs["state"], np.float32),
                             "task": obs["task"], "reset": self._reset}))
        msg = msgpack.unpackb(self.ws.recv(), raw=False)
        time.sleep(self.delay_s / 2)
        self._reset = False
        self.last = {"total_s": time.perf_counter() - t, "server_s": msg["server_s"]}
        return unpack_array(msg["actions"])

    def close(self) -> None:
        self._connection.__exit__(None, None, None)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--variant", help="released package: root, gd, sd or fp8r")
    src.add_argument("--adapter", help="LeRobot LoRA checkpoint folder (pretrained_model)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--loader", choices=["lerobot", "native"], default=None,
                    help="loader of a released package; default: the loader in pins.VARIANTS")
    ap.add_argument("--compile-dit", action="store_true",
                    help="flux-action loader only: compile the DiT and the VAE encoder (the first calls compile)")
    args = ap.parse_args(argv)
    from vla.flux3_action import runner

    policy = (runner.load(args.variant, loader=args.loader, compile_dit=args.compile_dit) if args.variant
              else runner.load_adapter(args.adapter))
    serve(policy, args.host, args.port)
    return 0


if __name__ == "__main__":
    sys.exit(main())
