"""The load generator: many clients that send observations and record each request.

Two modes:
  closed  each client sends its next request when the answer to the last one is there.
          This measures the capacity: throughput and latency against the number of clients.
  paced   each client sends at a fixed rate (for example 50 Hz, a robot control loop).
          This measures what a failure costs: missed answers and the time without an answer.

A client recovers by itself. When an attempt fails (no connection, no answer in time,
status 503) it closes the connection and tries again until the deadline of the request:
  one endpoint         wait `backoff_s`, then try the same server again
  several endpoints    try the next server at once (failover); go back to the home server later

The clients run in several processes, because one Python process cannot make enough load.
All processes start at the same wall-clock time. Times in the records are seconds after that start.

Record columns (one row for each request):
  t_s, latency_ms, ok, attempts, endpoint, batch, queue_us, infer_us, client
"""

import asyncio
import multiprocessing
import time

import numpy as np

COLUMNS = ("t_s", "latency_ms", "ok", "attempts", "endpoint", "batch", "queue_us", "infer_us", "client")
RETRY_ERRORS = (OSError, asyncio.IncompleteReadError, TimeoutError, EOFError)


class Connection:
    """One keep-alive HTTP connection to one endpoint."""

    def __init__(self, host, port):
        self.host, self.port = host, port
        self.reader = self.writer = None
        self.head = b"POST /act HTTP/1.1\r\nHost: %s\r\nContent-Length: " % host.encode()

    def close(self):
        if self.writer is not None:
            self.writer.close()
        self.reader = self.writer = None

    async def post(self, body):
        """Returns (status, payload, batch, queue_us, infer_us)."""
        if self.writer is None:
            self.reader, self.writer = await asyncio.open_connection(self.host, self.port)
        self.writer.write(self.head + b"%d\r\n\r\n" % len(body) + body)
        if len(body) > 65536:
            await self.writer.drain()
        line = await self.reader.readline()
        if len(line) < 12:
            raise EOFError("connection closed")
        status, length, batch, queue_us, infer_us = int(line[9:12]), 0, 0, 0, 0
        while True:
            header = await self.reader.readline()
            if header == b"\r\n":
                break
            if not header:
                raise EOFError("connection closed")
            name, _, value = header.partition(b":")
            name = name.lower()
            if name == b"content-length":
                length = int(value)
            elif name == b"x-batch":
                batch = int(value)
            elif name == b"x-queue-us":
                queue_us = int(value)
            elif name == b"x-infer-us":
                infer_us = int(value)
        payload = await self.reader.readexactly(length) if length else b""
        return status, payload, batch, queue_us, infer_us


async def client(index, cfg, bodies, rows, failures, counters):
    endpoints = cfg["endpoints"]
    links = [Connection(host, port) for host, port in endpoints]
    home = index % len(links)
    current, moved_at = home, 0.0
    t_start, t_end = cfg["t_start"], cfg["t_start"] + cfg["duration_s"]
    period = 1.0 / cfg["hz"] if cfg.get("hz") else None
    tick = sent = 0
    phase = (index / max(cfg["clients"], 1)) * period if period else 0.0  # spread the paced clients over one period
    await asyncio.sleep(max(0.0, t_start - time.time()))
    while True:
        now = time.time()
        if now >= t_end:
            break
        if period:
            due = t_start + phase + tick * period
            if now < due:
                await asyncio.sleep(due - now)
            else:
                late = int((now - due) / period)
                counters["skipped_ticks"] += late
                tick += late
            tick += 1
            if time.time() >= t_end:
                break
        if current != home and time.time() - moved_at > cfg["failback_s"]:
            current = home
        sent += 1
        body = bodies[(index + sent) % len(bodies)]
        t_wall, t0 = time.time(), time.perf_counter()
        deadline = t0 + cfg["deadline_s"]
        attempts, ok, batch, queue_us, infer_us = 0, False, 0, 0, 0
        while True:
            attempts += 1
            link = links[current]
            try:
                async with asyncio.timeout(max(min(cfg["attempt_timeout_s"], deadline - time.perf_counter()), 0.001)):
                    status, _, batch, queue_us, infer_us = await link.post(body)
                if status == 200:
                    ok = True
                    break
                kind = str(status)
                if status != 503:
                    link.close()
            except RETRY_ERRORS as error:
                kind = type(error).__name__
                link.close()
            failures.append((time.time() - t_start, current, kind))
            if time.perf_counter() >= deadline:
                break
            if cfg["failover"] and len(links) > 1:
                current, moved_at = (current + 1) % len(links), time.time()
                if attempts % len(links) == 0:
                    await asyncio.sleep(cfg["backoff_s"])
            else:
                await asyncio.sleep(cfg["backoff_s"])
        rows.append((t_wall - t_start, (time.perf_counter() - t0) * 1e3, ok, attempts, current, batch, queue_us,
                     infer_us, index))
    for link in links:
        link.close()


async def _run(cfg, indices, bodies):
    rows, failures, counters = [], [], {"skipped_ticks": 0}
    await asyncio.gather(*(client(i, cfg, bodies, rows, failures, counters) for i in indices))
    return rows, failures, counters


def _worker(pipe, cfg, indices, bodies):
    try:
        pipe.send(asyncio.run(_run(cfg, indices, bodies)))
    except BaseException as error:  # the parent must not wait for ever
        pipe.send(error)
    finally:
        pipe.close()


def start_load(endpoints, bodies, clients, duration_s, processes=1, hz=None, deadline_s=1.0,
               attempt_timeout_s=0.25, backoff_s=0.02, failover=False, failback_s=1.0, lead_s=2.0):
    """Starts the client processes. Returns (t_start, collect); collect() waits and returns the result.

    endpoints  list of (host, port). Client i has endpoint i modulo len(endpoints) as its home.
    bodies     list of request bodies (bytes); the clients cycle through them.
    """
    cfg = {"endpoints": list(endpoints), "clients": clients, "duration_s": duration_s, "hz": hz,
           "deadline_s": deadline_s, "attempt_timeout_s": attempt_timeout_s, "backoff_s": backoff_s,
           "failover": failover, "failback_s": failback_s, "t_start": time.time() + lead_s}
    processes = max(1, min(processes, clients))
    context = multiprocessing.get_context("spawn")
    workers = []
    for p in range(processes):
        ours, theirs = context.Pipe(duplex=False)
        indices = list(range(p, clients, processes))
        worker = context.Process(target=_worker, args=(theirs, cfg, indices, bodies), daemon=True)
        worker.start()
        theirs.close()
        workers.append((worker, ours))

    def collect():
        rows, failures, skipped = [], [], 0
        for worker, pipe in workers:
            result = pipe.recv()
            worker.join()
            if isinstance(result, BaseException):
                raise result
            rows += result[0]
            failures += result[1]
            skipped += result[2]["skipped_ticks"]
        rows.sort()
        failures.sort()
        table = np.array(rows, dtype=np.float64).reshape(-1, len(COLUMNS))
        return {"config": {k: v for k, v in cfg.items() if k not in ("endpoints", "t_start")},
                "t_start": cfg["t_start"], "processes": processes,
                "records": {name: table[:, i] for i, name in enumerate(COLUMNS)},
                "failed_attempts": [{"t_s": t, "endpoint": e, "kind": k} for t, e, k in failures],
                "skipped_ticks": skipped}

    return cfg["t_start"], collect


def run_load(*args, **kwargs):
    _, collect = start_load(*args, **kwargs)
    return collect()


def fetch(port, path, timeout_s=2.0, body=None, host="127.0.0.1"):
    """One blocking request with a new connection. Returns (status, payload). For probes and checks."""
    import http.client

    link = http.client.HTTPConnection(host, port, timeout=timeout_s)
    try:
        link.request("POST" if body is not None else "GET", path, body=body)
        answer = link.getresponse()
        return answer.status, answer.read()
    finally:
        link.close()
