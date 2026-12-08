"""The live VLA backend (ours): an instruction in, one SO-101 episode out, streamed into the Rerun web viewer.

Runs in the backend environment ($IMV_DATA/rerun_web/live_venv, pins_backend.txt), from the repository root:

  python -m integrations.rerun_web.live.backend --vllm-url http://127.0.0.1:8100 --slots slots.json \
      --site SITE_DIR --run-dir RUN_DIR [--port 9300] [--grpc-port 9876]

One episode (one "session"):
  1. POST /api/episodes {"instruction", "goal", "seed"} puts the session in a queue with a limit (429 when full).
  2. A free slot takes it. A slot is one policy server (GPU) and one simulator worker (CPU), both over wire.py.
     Of the free slots, a healthy slot on the GPU with the fewest running sessions goes first.
  3. The slot asks vLLM for the mean-pooled Nemotron vector of the instruction and subtracts the checkpoint's
     text_center (protocol.center). By default one instruction goes to vLLM at a time: the vector of a batched
     request depends on the other requests in the batch (README, section 13.10), --embed-batching allows it.
     vector_source "stored" uses the checkpoint's own vector instead.
  4. The slot runs the closed loop (state k -> action k -> state k + 1) and logs each state to Rerun.
     The recording goes to the gRPC server of this process (rr.GrpcServerSink on 127.0.0.1, memory limit,
     CORS origins of our page) and to an .rrd file in the run folder.
  5. GET /api/episodes/{id} returns the status, the outcome and the timings.

GET /metrics gives Prometheus text: latency histograms (request, queue wait, embedding, action, simulator step,
Rerun logging, episode), queue depth, active sessions, episode counts by result, GPU memory and use (NVML).
Every port binds 127.0.0.1. A laptop reaches the page through an SSH port forward (README, section 13).
"""

from __future__ import annotations

import argparse
import collections
import contextlib
import json
import pathlib
import secrets
import sys
import threading
import time
from dataclasses import asdict, dataclass, field

import numpy as np
from pydantic import BaseModel

from integrations.rerun_web.live import live_log, protocol

GOALS = ("left", "right")
MAX_INSTRUCTION = 300


# ---- Sessions -----------------------------------------------------------------------------------------------

@dataclass
class Session:
    id: str
    recording_id: str
    instruction: str
    goal: str | None
    seed: int
    vector_source: str
    submitted: float
    position: int
    status: str = "queued"           # queued, running, done, timeout, error
    slot: int | None = None
    gpu: str | None = None
    started: float | None = None
    finished: float | None = None
    step: int = 0
    queue_wait_s: float | None = None
    embed_s: float | None = None
    embed_wait_s: float | None = None   # time in the line for the encoder (no --embed-batching)
    episode_s: float | None = None
    request_s: float | None = None
    outcome: dict | None = None
    verdict: str | None = None
    error: str | None = None
    text: dict = field(default_factory=dict)
    rrd: str | None = None
    action_s: list = field(default_factory=list)
    compute_s: list = field(default_factory=list)
    sim_s: list = field(default_factory=list)
    log_s: list = field(default_factory=list)

    def summary(self, raw: bool = False) -> dict:
        d = asdict(self)
        for k in ("action_s", "compute_s", "sim_s", "log_s"):
            v = np.asarray(d[k], float) * 1000.0
            d[k.replace("_s", "_ms")] = stats(v)
            if not raw:
                del d[k]
        return d


def stats(ms: np.ndarray) -> dict:
    if len(ms) == 0:
        return {"n": 0}
    return {"n": len(ms), "mean": round(float(ms.mean()), 3), "p50": round(float(np.percentile(ms, 50)), 3),
            "p95": round(float(np.percentile(ms, 95)), 3), "max": round(float(ms.max()), 3)}


class QueueFull(Exception):
    pass


class BadRequest(Exception):
    pass


# ---- Metrics ------------------------------------------------------------------------------------------------

class Metrics:
    """Prometheus metrics of the service (prometheus_client, one registry)."""

    def __init__(self, gpu_source=None):
        from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

        r = self.registry = CollectorRegistry()
        fast = (0.002, 0.005, 0.01, 0.015, 0.02, 0.03, 0.05, 0.075, 0.1, 0.2, 0.5, 1.0)
        slow = (1, 2, 4, 6, 8, 10, 15, 20, 30, 45, 60, 90, 120, 180, 300)
        self.request = Histogram("vla_live_request_seconds", "Submit to end of the episode", registry=r, buckets=slow)
        self.queue_wait = Histogram("vla_live_queue_wait_seconds", "Submit to the start on a slot", registry=r,
                                    buckets=(0.01, 0.1, 0.5, 1, 2, 5, 10, 20, 30, 60, 120, 300))
        self.embed = Histogram("vla_live_embed_seconds", "One instruction to a vector (vLLM HTTP call)",
                               registry=r, buckets=fast)
        self.action = Histogram("vla_live_action_seconds", "One action: request to reply at the backend",
                                registry=r, buckets=fast)
        self.compute = Histogram("vla_live_policy_compute_seconds", "One action: compute on the policy server",
                                 registry=r, buckets=fast)
        self.sim = Histogram("vla_live_sim_step_seconds", "One simulator step with two camera images",
                             registry=r, buckets=fast)
        self.log = Histogram("vla_live_rerun_flush_seconds", "One Rerun flush (flush_every states)",
                             registry=r, buckets=fast)
        self.episode = Histogram("vla_live_episode_seconds", "Start on a slot to the end", registry=r, buckets=slow)
        self.queue_depth = Gauge("vla_live_queue_depth", "Sessions waiting for a slot", registry=r)
        self.active = Gauge("vla_live_sessions_active", "Sessions on a slot", registry=r)
        self.slots = Gauge("vla_live_slots", "Slots (policy server + simulator)", ["state"], registry=r)
        self.episodes = Counter("vla_live_episodes", "Finished sessions by result", ["result"], registry=r)
        self.rejected = Counter("vla_live_rejected", "Refused sessions", ["reason"], registry=r)
        if gpu_source is not None:
            r.register(gpu_source)

    def text(self) -> bytes:
        from prometheus_client import generate_latest
        return generate_latest(self.registry)


class NvmlCollector:
    """GPU memory and use of every GPU of the node, read at each scrape (nvidia-ml-py)."""

    def __init__(self):
        import pynvml
        pynvml.nvmlInit()
        self.nvml = pynvml
        self.handles = [pynvml.nvmlDeviceGetHandleByIndex(i) for i in range(pynvml.nvmlDeviceGetCount())]

    def collect(self):
        from prometheus_client.core import GaugeMetricFamily
        mem = GaugeMetricFamily("vla_live_gpu_memory_used_bytes", "GPU memory in use (NVML)", labels=["gpu"])
        total = GaugeMetricFamily("vla_live_gpu_memory_total_bytes", "GPU memory (NVML)", labels=["gpu"])
        util = GaugeMetricFamily("vla_live_gpu_utilization_percent", "GPU use over the last sample period (NVML)",
                                 labels=["gpu"])
        for i, h in enumerate(self.handles):
            m = self.nvml.nvmlDeviceGetMemoryInfo(h)
            mem.add_metric([str(i)], float(m.used))
            total.add_metric([str(i)], float(m.total))
            util.add_metric([str(i)], float(self.nvml.nvmlDeviceGetUtilizationRates(h).gpu))
        yield mem
        yield total
        yield util


# ---- Slots and the session manager --------------------------------------------------------------------------

class Slot:
    """One policy backend and one simulator, used by one session at a time."""

    def __init__(self, index: int, policy: protocol.PolicyBackend, sim: protocol.SimClient,
                 encoder: protocol.TextEncoder | None, gpu: str = ""):
        self.index, self.policy, self.sim, self.encoder, self.gpu = index, policy, sim, encoder, gpu
        self.healthy = True

    def reconnect(self) -> None:
        for part in (self.policy, self.sim):
            if hasattr(part, "reconnect"):
                part.reconnect()


class SessionManager:
    def __init__(self, slots: list[Slot], static: live_log.SceneStatic, metrics: Metrics, *, grpc_url: str | None,
                 run_dir: pathlib.Path | None, max_queue: int = 24, queue_timeout: float = 300.0,
                 episode_timeout: float = 120.0, flush_every: int = 5, keep: int = 2000, archive_rrd: bool = True,
                 embed_batching: bool = False):
        self.slots, self.static, self.metrics = slots, static, metrics
        self.grpc_url, self.run_dir = grpc_url, run_dir
        self.max_queue, self.queue_timeout, self.episode_timeout = max_queue, queue_timeout, episode_timeout
        self.flush_every, self.keep, self.archive_rrd = flush_every, keep, archive_rrd
        # One encoder call at a time, so vLLM gets batches of one and the vector does not depend on other sessions.
        self.embed_lock = contextlib.nullcontext() if embed_batching else threading.Lock()
        self.queue: collections.deque[Session] = collections.deque()
        self.sessions: collections.OrderedDict[str, Session] = collections.OrderedDict()
        self.cond = threading.Condition()
        self.active = 0
        self.stopping = False
        self.busy: set[int] = set()                          # slot indices that run a session
        self.gpu_active: collections.Counter[str] = collections.Counter()   # running sessions on each GPU
        info = slots[0].policy.info()
        self.policy_info = info
        self.text_center = info.get("text_center")
        self.stored = dict(zip(info.get("texts", []), [] if info.get("text_emb") is None else info["text_emb"]))
        self.side_axis = self._side_axis()
        self.log_file = None
        if run_dir is not None:
            (run_dir / "rrd").mkdir(parents=True, exist_ok=True)
            self.log_file = open(run_dir / "sessions.jsonl", "a", buffering=1)  # noqa: SIM115  (open while serving)
        metrics.slots.labels("total").set(len(slots))
        metrics.slots.labels("healthy").set(len(slots))
        self.threads = [threading.Thread(target=self._worker, args=(s,), daemon=True, name=f"slot{s.index}")
                        for s in slots]
        for t in self.threads:
            t.start()

    def _side_axis(self) -> np.ndarray | None:
        """Unit vector from the stored right-goal training vector to the left one (None if they are missing)."""
        from vla.nemotron_vla import pins
        a, b = self.stored.get(pins.SO101_INSTRUCTIONS["left"]), self.stored.get(pins.SO101_INSTRUCTIONS["right"])
        if a is None or b is None:
            return None
        d = np.asarray(a, np.float64) - np.asarray(b, np.float64)
        return d / np.linalg.norm(d)

    # -- API side --------------------------------------------------------------------------------------------
    def submit(self, instruction: str, goal: str | None, seed: int, vector_source: str = "vllm") -> Session:
        instruction = " ".join(str(instruction).split())
        if not instruction or len(instruction) > MAX_INSTRUCTION:
            raise BadRequest(f"the instruction needs 1 to {MAX_INSTRUCTION} characters")
        if goal is not None and goal not in GOALS:
            raise BadRequest(f"goal must be one of {GOALS} or null")
        if vector_source not in ("vllm", "stored"):
            raise BadRequest("vector_source must be 'vllm' or 'stored'")
        if vector_source == "stored" and instruction not in self.stored:
            raise BadRequest("vector_source 'stored' needs an instruction of the checkpoint")
        if vector_source == "vllm" and self.slots[0].encoder is None and self.slots[0].policy.text_input == "vector":
            raise BadRequest("this service has no text encoder")
        with self.cond:
            if self.stopping:
                raise QueueFull("the service stops")
            if len(self.queue) >= self.max_queue:
                self.metrics.rejected.labels("queue_full").inc()
                raise QueueFull(f"{len(self.queue)} sessions wait already (limit {self.max_queue})")
            sid = secrets.token_hex(6)
            s = Session(id=sid, recording_id=f"live_{sid}", instruction=instruction, goal=goal, seed=int(seed),
                        vector_source=vector_source, submitted=time.time(), position=len(self.queue))
            self.queue.append(s)
            self.sessions[sid] = s
            while len(self.sessions) > self.keep:
                self.sessions.popitem(last=False)
            self.metrics.queue_depth.set(len(self.queue))
            self.cond.notify_all()        # one particular slot must wake: see _next_slot
        return s

    def get(self, sid: str) -> Session | None:
        return self.sessions.get(sid)

    def stop(self) -> None:
        with self.cond:
            self.stopping = True
            self.cond.notify_all()

    # -- slot side -------------------------------------------------------------------------------------------
    def _next_slot(self) -> Slot | None:
        """The free slot for the next session: healthy first, then the GPU with the fewest running sessions.

        Without this rule the thread that wakes first takes the session, and after a few episodes most sessions
        can run on one GPU while the other GPU idles (job 26188117: 14 of 16 sessions on GPU 1)."""
        free = [x for x in self.slots if x.index not in self.busy]
        return min(free, key=lambda x: (not x.healthy, self.gpu_active[x.gpu], x.index), default=None)

    def _worker(self, slot: Slot) -> None:
        while True:
            with self.cond:
                while not self.stopping and not (self.queue and self._next_slot() is slot):
                    self.cond.wait()
                if self.stopping:
                    return
                s = self.queue.popleft()
                self.busy.add(slot.index)
                self.gpu_active[slot.gpu] += 1
                self.metrics.queue_depth.set(len(self.queue))
                self.active += 1
                self.metrics.active.set(self.active)
                self.cond.notify_all()        # the next free slot can take the next session
            final = "error"
            try:
                final = self._run(slot, s)
            finally:
                with self.cond:
                    self.active -= 1
                    self.busy.discard(slot.index)
                    self.gpu_active[slot.gpu] -= 1
                    self.metrics.active.set(self.active)
                    self.cond.notify_all()
                self._record(s, final)
                s.status = final              # last: a client that sees the end status finds every record written

    def _record(self, s: Session, final: str) -> None:
        self.metrics.episodes.labels(s.verdict if final == "done" else final).inc()
        if s.request_s is not None:
            self.metrics.request.observe(s.request_s)
        if self.log_file is not None:
            self.log_file.write(json.dumps(dict(s.summary(raw=True), status=final)) + "\n")

    def text_vector(self, slot: Slot, s: Session) -> np.ndarray | None:
        """The vector that the policy gets, and the measurements of it (s.text)."""
        if s.vector_source == "stored" or slot.policy.text_input == "text":
            return None
        t0 = time.perf_counter()
        with self.embed_lock:
            t = time.perf_counter()
            raw = slot.encoder.embed([s.instruction])[0]
            s.embed_s = time.perf_counter() - t
        s.embed_wait_s = t - t0
        self.metrics.embed.observe(s.embed_s)
        v = protocol.center(raw, self.text_center)
        s.text = {"raw_norm": round(float(np.linalg.norm(raw)), 4), "norm": round(float(np.linalg.norm(v)), 4)}
        if self.side_axis is not None:
            side = float(v.astype(np.float64) @ self.side_axis)
            s.text.update(side=round(side, 4),
                          orthogonal=round(float(np.sqrt(max(0.0, float(v @ v) - side * side))), 4))
        known = self.stored.get(s.instruction)
        if known is not None:
            s.text["max_abs_diff_to_stored"] = float(np.abs(v - np.asarray(known, np.float32)).max())
        return v

    def _run(self, slot: Slot, s: Session) -> str:
        """One episode on one slot. Returns the end status: done, timeout or error."""
        now = time.time()
        s.slot, s.gpu = slot.index, slot.gpu
        s.queue_wait_s = now - s.submitted
        self.metrics.queue_wait.observe(s.queue_wait_s)
        if s.queue_wait_s > self.queue_timeout:
            s.error, s.finished = f"waited {s.queue_wait_s:.0f} s for a slot", now
            s.request_s = s.finished - s.submitted
            return "timeout"
        s.status, s.started = "running", now
        episode, final = None, "error"
        try:
            vector = self.text_vector(slot, s)
            slot.policy.reset(s.instruction, s.seed, vector)
            state = slot.sim.reset(s.goal or "left", s.seed)
            card = {"name": s.recording_id, "instruction": s.instruction, "goal": s.goal, "seed": s.seed,
                    "vector_source": s.vector_source, "policy": slot.policy.name,
                    "policy_label": f"{slot.policy.name} (slot {slot.index})"}
            rrd = None
            if self.archive_rrd and self.run_dir is not None:
                rrd = self.run_dir / "rrd" / f"{s.recording_id}.rrd"
                s.rrd = rrd.name
            episode = live_log.LiveEpisode(self.static, s.recording_id, card, self.grpc_url, rrd, self.flush_every)
            t0 = time.perf_counter()
            while True:
                if time.perf_counter() - t0 > self.episode_timeout:
                    raise TimeoutError(f"episode longer than {self.episode_timeout} s")
                if state["done"]:
                    episode.add(state["step"], state, None)
                    break
                t = time.perf_counter()
                action, compute = slot.policy.act(state["images"], state["obs"])
                s.action_s.append(time.perf_counter() - t)
                s.compute_s.append(compute)
                episode.add(state["step"], state, action)
                state = slot.sim.step(action)
                s.sim_s.append(state["sim_s"])
                s.step = state["step"]
            outcome = slot.sim.outcome()
            s.episode_s = time.perf_counter() - t0
            s.outcome = outcome
            s.verdict = protocol.verdict(outcome, s.goal)
            timings = {"embed_ms": 1000 * (s.embed_s or 0.0), "episode_s": s.episode_s,
                       "action_p50_ms": 1000 * float(np.median(s.action_s)) if s.action_s else 0.0}
            episode.finish(outcome, s.verdict, timings)
            s.log_s = list(episode.log_seconds)
            final = "done"
            for v in s.action_s:
                self.metrics.action.observe(v)
            for v in s.compute_s:
                self.metrics.compute.observe(v)
            for v in s.sim_s:
                self.metrics.sim.observe(v)
            for v in s.log_s:
                self.metrics.log.observe(v)
            self.metrics.episode.observe(s.episode_s)
        except TimeoutError as error:
            final, s.error = "timeout", str(error)
            if episode is not None:
                episode.abort(s.error)
        # Any other failure ends this session only: the slot takes the next one.
        except Exception as error:  # noqa: BLE001
            final, s.error = "error", f"{type(error).__name__}: {error}"
            if episode is not None:
                try:
                    episode.abort(s.error)
                except Exception as late:  # noqa: BLE001
                    print(f"[backend] session {s.id}: the recording did not close: {late}", flush=True)
            if isinstance(error, (ConnectionError, OSError)):
                try:
                    slot.reconnect()
                except OSError:
                    slot.healthy = False
                    self.metrics.slots.labels("healthy").set(sum(x.healthy for x in self.slots))
        finally:
            s.finished = time.time()
            s.request_s = s.finished - s.submitted
        return final


# ---- HTTP application ---------------------------------------------------------------------------------------

class EpisodeRequest(BaseModel):
    """POST /api/episodes. seed None: the first evaluation seed of the goal (left 10000, right 10001)."""
    instruction: str
    goal: str | None = None
    seed: int | None = None
    vector_source: str = "vllm"


def csp(grpc_port: int) -> str:
    """The page policy: the viewer compiles WebAssembly, and the page reads the stream from the gRPC port."""
    grpc = " ".join(f"http://{h}:{grpc_port}" for h in ("127.0.0.1", "localhost"))
    return ("script-src 'self' 'unsafe-inline' 'wasm-unsafe-eval'; "
            f"connect-src 'self' {grpc}; img-src 'self' data: blob:; font-src 'self' data:")


def create_app(manager: SessionManager, *, site: pathlib.Path | None, episodes: pathlib.Path | None,
               grpc_port: int, config: dict):
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import JSONResponse, Response, StreamingResponse
    from fastapi.staticfiles import StaticFiles

    app = FastAPI(title="SO-101 live VLA", docs_url=None, redoc_url=None, openapi_url=None)
    policy = csp(grpc_port)

    @app.middleware("http")
    async def headers(request, call_next):
        response = await call_next(request)
        if response.headers.get("content-type", "").startswith("text/html"):
            response.headers["Content-Security-Policy"] = policy
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.get("/api/config")
    def get_config():
        return config

    @app.post("/api/episodes", status_code=202)
    def post_episode(req: EpisodeRequest):
        from vla.nemotron_vla import pins
        seed = req.seed
        if seed is None:                                     # the first evaluation episode of the goal
            seed = pins.SO101_EVAL_SEED + (1 if req.goal == "right" else 0)
        try:
            s = manager.submit(req.instruction, req.goal, seed, req.vector_source)
        except BadRequest as error:
            raise HTTPException(422, str(error)) from None
        except QueueFull as error:
            return JSONResponse({"error": str(error)}, status_code=429, headers={"Retry-After": "10"})
        return {"id": s.id, "recording_id": s.recording_id, "status": s.status, "position": s.position,
                "seed": s.seed}

    @app.get("/api/episodes/{sid}")
    def get_episode(sid: str, raw: bool = False):
        s = manager.get(sid)
        if s is None:
            raise HTTPException(404, "no such session")
        return s.summary(raw=raw)

    @app.get("/api/episodes/{sid}/rrd")
    async def stream_rrd(sid: str):
        """The session's recording while it grows: the page's per-session transport.

        backend.py writes each session to run_dir/rrd/<recording_id>.rrd (FileSink). This endpoint reads that file
        as it grows, cuts it into small self-contained .rrd pieces (live_log.RrdReframer) and sends each piece with
        a 4-byte length in front; it ends after the session ends. The page pushes each piece into a viewer channel
        (WebViewer.open_channel). Only this session's data reaches the page.
        """
        import asyncio
        import struct

        s = manager.get(sid)
        if s is None:
            raise HTTPException(404, "no such session")
        if manager.run_dir is None or not manager.archive_rrd:
            raise HTTPException(404, "this service does not write recording files")
        path = manager.run_dir / "rrd" / f"{s.recording_id}.rrd"
        ends = ("done", "error", "timeout")

        async def chunks():
            f, quiet, t0 = None, 0, time.time()
            framer = live_log.RrdReframer()
            try:
                while time.time() - t0 < manager.queue_timeout + manager.episode_timeout + 60:
                    if f is None and path.is_file():   # file calls in a thread: the run folder can be a network disk
                        f = await asyncio.to_thread(open, path, "rb")
                    data = await asyncio.to_thread(f.read, 1 << 20) if f is not None else b""
                    if data:
                        quiet = 0
                        piece = framer.feed(data)
                        if piece:                       # frame: 4-byte length (little-endian), then the piece
                            yield struct.pack("<I", len(piece)) + piece
                        continue
                    if s.status in ends:
                        quiet += 1                      # the end status comes after the recording closed:
                        if quiet >= 5 or f is None:     # stop after 1 s without new bytes
                            break
                    await asyncio.sleep(0.2)
            finally:
                if f is not None:
                    f.close()

        return StreamingResponse(chunks(), media_type="application/octet-stream")

    @app.get("/api/status")
    def status():
        with manager.cond:
            return {"queue": len(manager.queue), "active": manager.active, "slots": len(manager.slots),
                    "healthy": sum(s.healthy for s in manager.slots), "max_queue": manager.max_queue}

    @app.get("/healthz")
    def healthz():
        return {"ok": True}

    @app.get("/metrics")
    def metrics():
        return Response(manager.metrics.text(), media_type="text/plain; version=0.0.4; charset=utf-8")

    if episodes is not None and episodes.is_dir():
        app.mount("/episodes", StaticFiles(directory=episodes), name="episodes")
    if site is not None:
        app.mount("/", StaticFiles(directory=site, html=True), name="site")
    return app


# ---- Start --------------------------------------------------------------------------------------------------

def load_slots(path: pathlib.Path, vllm_url: str | None, vllm_model: str, wait: float) -> list[Slot]:
    """slots.json: [{"policy_port_file", "sim_port_file", "gpu"}, ...] -> connected slots."""
    slots = []
    for i, item in enumerate(json.loads(path.read_text())):
        pol = protocol.NemotronVLABackend(protocol.wait_for_port(pathlib.Path(item["policy_port_file"]), wait))
        sim = protocol.SimClient(protocol.wait_for_port(pathlib.Path(item["sim_port_file"]), wait))
        enc = protocol.VLLMEncoder(vllm_url, vllm_model) if vllm_url else None
        slots.append(Slot(i, pol, sim, enc, str(item.get("gpu", ""))))
        print(f"[backend] slot {i}: policy {pol.name} on GPU {item.get('gpu')}, simulator ready", flush=True)
    return slots


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--slots", type=pathlib.Path, required=True, help="slots.json (see load_slots)")
    parser.add_argument("--vllm-url", default="http://127.0.0.1:8100")
    parser.add_argument("--vllm-model", default="nemotron-nano-9b-v2-mean")
    parser.add_argument("--port", type=int, default=9300)
    parser.add_argument("--grpc-port", type=int, default=9876)
    parser.add_argument("--grpc-memory-limit", default="256MiB")
    parser.add_argument("--origin", action="append", default=[],
                        help="extra page origins for the gRPC CORS check (localhost is always allowed)")
    parser.add_argument("--site", type=pathlib.Path, default=None)
    parser.add_argument("--episodes", type=pathlib.Path, default=None, help="folder of recorded .rrd files")
    parser.add_argument("--run-dir", type=pathlib.Path, default=None)
    parser.add_argument("--max-queue", type=int, default=24)
    parser.add_argument("--queue-timeout", type=float, default=300.0)
    parser.add_argument("--episode-timeout", type=float, default=120.0)
    parser.add_argument("--flush-every", type=int, default=5)
    parser.add_argument("--embed-batching", action="store_true",
                        help="let vLLM batch the instructions of sessions that start together (faster under load; "
                             "the vector then depends on the batch)")
    parser.add_argument("--no-archive", action="store_true", help="do not save an .rrd file of each episode")
    parser.add_argument("--wait", type=float, default=1800.0, help="seconds to wait for the port files")
    args = parser.parse_args()

    import rerun as rr
    import uvicorn

    origins = [f"http://{h}:{args.port}" for h in ("127.0.0.1", "localhost")] + args.origin
    host = rr.RecordingStream(live_log.APP_ID, recording_id="server")
    # newest_first: a page that connects late gets the live messages first and the buffered history after them
    # (re_grpc_server PlaybackBehavior::NewestFirst); with the default order it must read all history first.
    host.set_sinks(rr.GrpcServerSink(bind_ip="127.0.0.1", port=args.grpc_port,
                                     server_memory_limit=args.grpc_memory_limit, newest_first=True,
                                     cors_allow_origin=origins))
    grpc_url = f"rerun+http://127.0.0.1:{args.grpc_port}/proxy"
    print(f"[backend] Rerun gRPC server {grpc_url}, memory limit {args.grpc_memory_limit}, origins {origins}",
          flush=True)

    slots = load_slots(args.slots, args.vllm_url, args.vllm_model, args.wait)
    static = live_log.SceneStatic(slots[0].sim.meta, slots[0].sim.static_arrays)
    try:
        gpu_source = NvmlCollector()
    except Exception as error:  # noqa: BLE001  (no NVML on a computer without an NVIDIA driver)
        print(f"[backend] no GPU metrics: {error}", flush=True)
        gpu_source = None
    metrics = Metrics(gpu_source)
    manager = SessionManager(slots, static, metrics, grpc_url=grpc_url, run_dir=args.run_dir,
                             max_queue=args.max_queue, queue_timeout=args.queue_timeout,
                             episode_timeout=args.episode_timeout, flush_every=args.flush_every,
                             archive_rrd=not args.no_archive, embed_batching=args.embed_batching)
    info = manager.policy_info
    config = {"grpc_port": args.grpc_port, "app_id": live_log.APP_ID, "viewer_version": rr.__version__,
              "slots": len(slots), "max_queue": args.max_queue, "policy": info.get("name"),
              "texts": info.get("texts", []), "goals": list(GOALS), "steps": slots[0].sim.meta["steps"],
              "text_encoder": args.vllm_model if args.vllm_url else None}
    if args.run_dir is not None:
        args.run_dir.mkdir(parents=True, exist_ok=True)
        (args.run_dir / "backend_config.json").write_text(json.dumps(dict(config, origins=origins,
                                                                          triangles=static.triangles), indent=1))
    app = create_app(manager, site=args.site, episodes=args.episodes, grpc_port=args.grpc_port, config=config)
    print(f"[backend] http://127.0.0.1:{args.port}/ with {len(slots)} slots, queue limit {args.max_queue}",
          flush=True)
    try:
        uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning", access_log=False)
    finally:
        manager.stop()
        host.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
