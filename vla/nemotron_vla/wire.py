"""Message format between the MuJoCo client and the VLA policy server (ours).

The two programs run in two Python environments (Playground: torch 2.15; lesson: torch 2.10), so they talk
over a TCP socket on 127.0.0.1. This module needs only the standard library and NumPy.

One message:
  4 bytes   length H of the header, big-endian unsigned
  H bytes   header: UTF-8 JSON {"meta": {...}, "arrays": [{"name", "dtype", "shape"}, ...]}
  payload   the raw bytes of each array (C order), in the order of the header

The receiver accepts only the dtypes in DTYPES and checks every size. There is no pickle: a message can
carry only JSON values and plain arrays.
"""

from __future__ import annotations

import json
import socket
import struct

import numpy as np

DTYPES = {"uint8", "int32", "int64", "float32", "float64"}
MAX_HEADER = 1 << 16
MAX_PAYLOAD = 1 << 28        # 256 MiB


def encode(meta: dict, arrays: dict[str, np.ndarray] | None = None) -> bytes:
    arrays = arrays or {}
    specs, blobs = [], []
    for name, a in arrays.items():
        a = np.ascontiguousarray(a)
        if a.dtype.name not in DTYPES:
            raise TypeError(f"{name}: dtype {a.dtype} is not allowed")
        specs.append({"name": name, "dtype": a.dtype.name, "shape": list(a.shape)})
        blobs.append(a.tobytes())
    header = json.dumps({"meta": meta, "arrays": specs}, separators=(",", ":")).encode()
    if len(header) > MAX_HEADER:
        raise ValueError("header too large")
    return struct.pack(">I", len(header)) + header + b"".join(blobs)


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(min(n - len(buf), 1 << 20))
        if not chunk:
            raise ConnectionError("peer closed the connection")
        buf += chunk
    return bytes(buf)


def decode_header(raw: bytes) -> tuple[dict, list[dict], int]:
    """Parse and check a header. Returns (meta, array specs, payload size in bytes)."""
    head = json.loads(raw.decode())
    if not isinstance(head, dict) or not isinstance(head.get("meta"), dict) or not isinstance(head.get("arrays"), list):
        raise ValueError("bad header")
    total = 0
    for spec in head["arrays"]:
        if spec.get("dtype") not in DTYPES:
            raise ValueError(f"dtype {spec.get('dtype')!r} is not allowed")
        shape = spec.get("shape")
        if not isinstance(shape, list) or not all(isinstance(s, int) and 0 <= s for s in shape):
            raise ValueError("bad shape")
        total += int(np.prod(shape, dtype=np.int64)) * np.dtype(spec["dtype"]).itemsize
    if total > MAX_PAYLOAD:
        raise ValueError("payload too large")
    return head["meta"], head["arrays"], total


def decode(data: bytes) -> tuple[dict, dict[str, np.ndarray]]:
    """Decode one complete message held in memory (used by the tests)."""
    (h,) = struct.unpack(">I", data[:4])
    if h > MAX_HEADER:
        raise ValueError("header too large")
    meta, specs, total = decode_header(data[4:4 + h])
    payload = data[4 + h:]
    if len(payload) != total:
        raise ValueError(f"payload has {len(payload)} bytes, the header says {total}")
    return meta, _split(specs, payload)


def _split(specs: list[dict], payload: bytes) -> dict[str, np.ndarray]:
    out, offset = {}, 0
    for spec in specs:
        dt = np.dtype(spec["dtype"])
        n = int(np.prod(spec["shape"], dtype=np.int64)) * dt.itemsize
        out[spec["name"]] = np.frombuffer(payload, dtype=dt, count=n // dt.itemsize, offset=offset).reshape(spec["shape"]).copy()
        offset += n
    return out


def send(sock: socket.socket, meta: dict, arrays: dict[str, np.ndarray] | None = None) -> None:
    sock.sendall(encode(meta, arrays))


def recv(sock: socket.socket) -> tuple[dict, dict[str, np.ndarray]]:
    (h,) = struct.unpack(">I", _recv_exact(sock, 4))
    if h > MAX_HEADER:
        raise ValueError("header too large")
    meta, specs, total = decode_header(_recv_exact(sock, h))
    return meta, _split(specs, _recv_exact(sock, total))


class Client:
    """Request-reply client: one connection, one request at a time."""

    def __init__(self, port: int, host: str = "127.0.0.1", timeout: float = 600.0):
        self.sock = socket.create_connection((host, port), timeout=timeout)

    def call(self, meta: dict, arrays: dict[str, np.ndarray] | None = None) -> tuple[dict, dict[str, np.ndarray]]:
        send(self.sock, meta, arrays)
        reply, out = recv(self.sock)
        if reply.get("error"):
            raise RuntimeError(f"server: {reply['error']}")
        return reply, out

    def close(self) -> None:
        try:
            send(self.sock, {"op": "bye"})
        except OSError:
            pass
        self.sock.close()
