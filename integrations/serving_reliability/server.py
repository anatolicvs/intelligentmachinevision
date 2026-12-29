"""The model server: HTTP on the loopback interface, a batching worker, health and readiness.

Endpoints:
  GET  /healthz   200 as soon as the process listens. It tells "the process is alive".
  GET  /readyz    200 only after the model is loaded and warm. 503 before, and while the server drains.
  GET  /info      JSON: backend, model, device, batch settings.
  GET  /metrics   counters in the Prometheus text format.
  POST /act       body = one observation, answer = one action (bytes). Headers of the answer:
                  X-Batch (requests in the same forward pass), X-Queue-Us, X-Infer-Us, X-Replica.

Design:
  One event loop thread reads and writes sockets. One worker thread owns the model.
  The worker takes all requests that wait, up to --max-batch, and runs one forward pass.
  With --max-wait-ms 0 it adds no wait: a batch forms only from requests that came
  while the pass before it ran.
  SIGTERM starts a drain: no new requests, the open ones finish, then exit code 0.
  A model that fails to load ends the process with exit code 3.

The server listens on 127.0.0.1 only and has no password. Do not put it on a public interface.

  python -m integrations.serving_reliability.server --backend numpy --port 8100
"""

import argparse
import asyncio
import collections
import json
import os
import signal
import sys
import threading
import time

from . import backends

MAX_BODY = 8 * 1024 * 1024
REASONS = {200: "OK", 400: "Bad Request", 404: "Not Found", 413: "Payload Too Large",
           500: "Internal Server Error", 503: "Service Unavailable"}


class Server:
    def __init__(self, backend, port, host="127.0.0.1", max_batch=64, max_wait_ms=0.0, replica=0):
        self.backend, self.host, self.port, self.replica = backend, host, port, replica
        self.max_batch, self.max_wait_s = max(1, max_batch), max_wait_ms / 1e3
        self.pending = collections.deque()  # (model input, future, arrival time)
        self.wake = threading.Condition()
        self.ready = self.draining = self.stopping = False
        self.in_flight = 0
        self.t_start, self.t_ready = time.time(), None
        self.count = {"requests": 0, "errors": 0, "rejected": 0, "bad": 0, "batches": 0,
                      "infer_s": 0.0, "queue_s": 0.0, "batch_max": 0}
        self.loop = None

    # ---- worker thread: owns the model ----

    def work(self):
        try:
            self.backend.load()
            self.backend.warmup()
        except Exception as error:  # a broken model must not look alive
            print(f"[server {self.replica}] model load failed: {error!r}", file=sys.stderr, flush=True)
            os._exit(3)
        self.t_ready = time.time()
        self.ready = True
        print(f"[server {self.replica}] ready after {self.t_ready - self.t_start:.2f} s", flush=True)
        while True:
            with self.wake:
                while not self.pending and not self.stopping:
                    self.wake.wait(0.2)
                if not self.pending:
                    return
                if self.max_wait_s > 0:
                    deadline = self.pending[0][2] + self.max_wait_s
                    while len(self.pending) < self.max_batch:
                        left = deadline - time.perf_counter()
                        if left <= 0:
                            break
                        self.wake.wait(left)
                batch = [self.pending.popleft() for _ in range(min(self.max_batch, len(self.pending)))]
            t0 = time.perf_counter()
            try:
                answers, error = self.backend.infer([item for item, _, _ in batch]), None
            except Exception as failure:
                answers, error = None, failure
            self.loop.call_soon_threadsafe(self.finish, batch, answers, error, t0, time.perf_counter())

    def finish(self, batch, answers, error, t0, t1):
        """Runs on the event loop: gives each waiting request its answer."""
        self.count["batches"] += 1
        self.count["infer_s"] += t1 - t0
        self.count["batch_max"] = max(self.count["batch_max"], len(batch))
        for i, (_, future, arrived) in enumerate(batch):
            self.count["queue_s"] += t0 - arrived
            if future.done():
                continue
            if error is None:
                future.set_result((answers[i], int((t0 - arrived) * 1e6), int((t1 - t0) * 1e6), len(batch)))
            else:
                future.set_exception(error)

    # ---- event loop: sockets ----

    async def act(self, body):
        if not self.ready or self.draining:
            self.count["rejected"] += 1
            return 503, b"not ready\n", b""
        try:
            item = self.backend.decode(body)
        except ValueError as error:
            self.count["bad"] += 1
            return 400, (str(error) + "\n").encode(), b""
        future = self.loop.create_future()
        self.in_flight += 1
        with self.wake:
            self.pending.append((item, future, time.perf_counter()))
            self.wake.notify()
        try:
            answer, queue_us, infer_us, size = await future
        except Exception as error:
            self.count["errors"] += 1
            return 500, (repr(error) + "\n").encode(), b""
        finally:
            self.in_flight -= 1
        self.count["requests"] += 1
        return 200, answer, b"X-Batch: %d\r\nX-Queue-Us: %d\r\nX-Infer-Us: %d\r\n" % (size, queue_us, infer_us)

    def metrics(self):
        c = self.count
        rows = [("sr_up", 1), ("sr_ready", int(self.ready and not self.draining)),
                ("sr_in_flight", self.in_flight), ("sr_requests_total", c["requests"]),
                ("sr_errors_total", c["errors"]), ("sr_rejected_total", c["rejected"]),
                ("sr_bad_requests_total", c["bad"]), ("sr_batches_total", c["batches"]),
                ("sr_batch_size_max", c["batch_max"]), ("sr_infer_seconds_total", round(c["infer_s"], 6)),
                ("sr_queue_seconds_total", round(c["queue_s"], 6)),
                ("sr_uptime_seconds", round(time.time() - self.t_start, 3)),
                ("sr_load_seconds", round(self.t_ready - self.t_start, 3) if self.t_ready else -1)]
        return "".join(f'{name}{{replica="{self.replica}"}} {value}\n' for name, value in rows).encode()

    async def route(self, method, path, body):
        if method == "POST" and path == "/act":
            return await self.act(body)
        if method != "GET":
            return 404, b"unknown\n", b""
        if path == "/healthz":
            return 200, b"alive\n", b""
        if path == "/readyz":
            if self.ready and not self.draining:
                return 200, b"ready\n", b""
            return 503, (b"draining\n" if self.draining else b"loading\n"), b""
        if path == "/metrics":
            return 200, self.metrics(), b""
        if path == "/info":
            info = dict(self.backend.info(), replica=self.replica, max_batch=self.max_batch,
                        max_wait_ms=self.max_wait_s * 1e3, pid=os.getpid())
            return 200, json.dumps(info).encode(), b""
        return 404, b"unknown\n", b""

    async def connection(self, reader, writer):
        try:
            while True:
                line = await reader.readline()
                if not line:
                    break
                parts = line.split()
                if len(parts) < 2:
                    break
                method, path = parts[0].decode("latin1"), parts[1].decode("latin1")
                length, keep = 0, True
                while True:
                    header = await reader.readline()
                    if header in (b"\r\n", b"\n", b""):
                        break
                    name, _, value = header.partition(b":")
                    name = name.strip().lower()
                    if name == b"content-length":
                        length = int(value)
                    elif name == b"connection" and value.strip().lower() == b"close":
                        keep = False
                if length > MAX_BODY:
                    status, payload, extra, keep = 413, b"body too large\n", b"", False
                else:
                    body = await reader.readexactly(length) if length else b""
                    status, payload, extra = await self.route(method, path, body)
                writer.write(b"HTTP/1.1 %d %s\r\nContent-Length: %d\r\nX-Replica: %d\r\n%s\r\n"
                             % (status, REASONS[status].encode(), len(payload), self.replica, extra) + payload)
                await writer.drain()
                if not keep:
                    break
        except (ConnectionError, asyncio.IncompleteReadError, ValueError):
            pass
        finally:
            writer.close()

    async def drain(self, limit_s=10.0):
        self.draining = True
        end = time.time() + limit_s
        while self.in_flight > 0 and time.time() < end:
            await asyncio.sleep(0.01)
        with self.wake:
            self.stopping = True
            self.wake.notify_all()
        self.done.set()

    async def serve(self):
        self.loop = asyncio.get_running_loop()
        self.done = asyncio.Event()
        self.loop.add_signal_handler(signal.SIGTERM, lambda: asyncio.ensure_future(self.drain()))
        self.loop.add_signal_handler(signal.SIGINT, lambda: asyncio.ensure_future(self.drain()))
        listener = await asyncio.start_server(self.connection, self.host, self.port, backlog=1024)
        print(f"[server {self.replica}] pid {os.getpid()} listens on {self.host}:{self.port}", flush=True)
        worker = threading.Thread(target=self.work, name="model", daemon=True)
        worker.start()
        await self.done.wait()
        listener.close()
        print(f"[server {self.replica}] drained, {self.count['requests']} requests served", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Model server with health, readiness and batching.")
    parser.add_argument("--backend", default="numpy", choices=sorted(backends.BACKENDS))
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--replica", type=int, default=0)
    parser.add_argument("--max-batch", type=int, default=64)
    parser.add_argument("--max-wait-ms", type=float, default=0.0)
    parser.add_argument("--weights", help="actor .npz from export_weights.py (numpy and torch backends)")
    parser.add_argument("--seed", type=int, default=0, help="random weights when --weights is not given")
    parser.add_argument("--device", default="cpu", help="torch backend: cpu or cuda")
    parser.add_argument("--threads", type=int, default=0, help="torch backend: CPU threads, 0 = torch default")
    parser.add_argument("--load-delay-s", type=float, default=0.0, help="numpy backend: extra load time, for tests")
    parser.add_argument("--config", default="pi05_libero", help="openpi backend: config name")
    parser.add_argument("--checkpoint", help="openpi backend: checkpoint directory")
    args = parser.parse_args()
    backend = backends.make_backend(args.backend, weights=args.weights, seed=args.seed, device=args.device,
                                    threads=args.threads, max_batch=args.max_batch, load_delay_s=args.load_delay_s,
                                    config=args.config, checkpoint=args.checkpoint)
    server = Server(backend, args.port, max_batch=args.max_batch, max_wait_ms=args.max_wait_ms, replica=args.replica)
    asyncio.run(server.serve())


if __name__ == "__main__":
    main()
