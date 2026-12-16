# SPDX-License-Identifier: Apache-2.0
"""The served policy: Ray Serve in front of vLLM, one engine replica for each GPU.

    python -m integrations.policy_api.serve deploy --app remote --replicas 4 --adapter ADAPTER_DIR
    python -m integrations.policy_api.serve status
    python -m integrations.policy_api.serve kill --app remote        # SIGKILL to one replica and its engine

A running Ray cluster (`ray start --head`) holds the applications, so they outlive the deploy command.

HTTP interface of one application (route prefix /APP):

    POST /APP/infer   {"stream": 3, "frame": 812, "machine": "wheel_loader", "capture_ts": 1765.2,
                       "images": [older JPEG in base64, newer JPEG in base64]}
    -> {"status": "ok", "answer": {...}, "target": {"object": "dump", "point": [512.0, 640.0]},
        "server_ms": 182.4, "engine_ms": 171.0, "pid": 4711}
    -> {"status": "stale", "age_ms": 820.0}        (freshness rule of the server, no inference)
    GET  /APP/healthz -> {"ok": true}

A replica takes at most `max_ongoing_requests` requests at a time; Ray Serve queues the rest in front of it.
The freshness rule runs when the replica takes a request, so it also drops frames that aged in that queue.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
import signal
import time
import uuid

from fastapi import FastAPI
from ray import serve

from integrations.policy_api import engine, freshness, pins, schema

app = FastAPI()


@serve.deployment(ray_actor_options={"num_gpus": 1, "num_cpus": 8}, health_check_period_s=2.0,
                  health_check_timeout_s=10.0, graceful_shutdown_timeout_s=5.0)
@serve.ingress(app)
class PolicyModel:
    def __init__(self, model_key: str = "student", adapter: str | None = None, lora_rank: int = 16,
                 size: tuple[int, int] = pins.STUDENT_SIZE, gpu_memory_utilization: float = 0.95,
                 max_num_seqs: int = 256, max_age_s: float | None = None, ray_metrics: bool = True):
        from vllm import AsyncEngineArgs
        from vllm.lora.request import LoRARequest
        from vllm.v1.engine.async_llm import AsyncLLM

        kw = engine.engine_kwargs(model_key, gpu_memory_utilization=gpu_memory_utilization,
                                  max_num_seqs=max_num_seqs, lora_rank=lora_rank if adapter else 0)
        loggers = None
        if ray_metrics:
            from vllm.v1.metrics.ray_wrappers import RayPrometheusStatLogger
            loggers = [RayPrometheusStatLogger]
        self.engine = AsyncLLM.from_engine_args(AsyncEngineArgs(**kw, disable_log_stats=False),
                                                stat_loggers=loggers)
        self.lora = LoRARequest("site", 1, adapter) if adapter else None
        self.model_dir = kw["model"]
        self.size = tuple(size)
        self.max_age_s = max_age_s
        self.sampling = {m: engine.sampling(m) for m in pins.PHASES}

    def check_health(self):
        if self.engine.errored:
            raise RuntimeError("vLLM engine errored")

    @app.get("/healthz")
    async def healthz(self) -> dict:
        return {"ok": True, "pid": os.getpid()}

    @app.post("/infer")
    async def infer(self, req: dict) -> dict:
        t_in = time.time()
        if not freshness.admit(req["capture_ts"], t_in, self.max_age_s):
            return {"status": "stale", "age_ms": (t_in - req["capture_ts"]) * 1e3, "pid": os.getpid()}
        machine = req["machine"]
        images = await asyncio.to_thread(
            lambda: [engine.load_image(base64.b64decode(b), self.size) for b in req["images"]])
        t_eng = time.time()
        final = None
        async for out in self.engine.generate(engine.request(self.model_dir, machine, images),
                                              self.sampling[machine], request_id=uuid.uuid4().hex,
                                              lora_request=self.lora):
            final = out
        t_out = time.time()
        text = final.outputs[0].text
        res = {"status": "ok", "text": text, "server_ms": (t_out - t_in) * 1e3, "engine_ms": (t_out - t_eng) * 1e3,
               "queue_age_ms": (t_in - req["capture_ts"]) * 1e3, "pid": os.getpid(),
               "prompt_tokens": len(final.prompt_token_ids or []), "output_tokens": len(final.outputs[0].token_ids)}
        try:
            ans = schema.parse(text, machine)
            res["answer"] = ans
            res["target"] = schema.plan(ans, machine)
        except schema.ParseError as e:
            res["status"] = "bad_answer"
            res["error"] = str(e)
        return res


def deploy(app_name: str, replicas: int, model_key: str, adapter: str | None, size, gpu_memory_utilization: float,
           max_ongoing: int, max_queued: int, max_age_s: float | None, port: int, gpus_per_replica: float = 1.0):
    import ray

    if not ray.is_initialized():
        ray.init(address="auto", namespace="policy_api", log_to_driver=False)
    serve.start(http_options={"host": "127.0.0.1", "port": port})
    # A new deployment starts from zero replicas, so ready_s is the cold start of all replicas in parallel and no
    # replica of an earlier setting answers during the next run.
    if app_name in serve.status().applications:
        serve.delete(app_name)
    dep = PolicyModel.options(name=f"{app_name}_model", num_replicas=replicas, max_ongoing_requests=max_ongoing,
                              max_queued_requests=max_queued,
                              ray_actor_options={"num_gpus": gpus_per_replica, "num_cpus": 8})
    t0 = time.time()
    serve.run(dep.bind(model_key, adapter, 16, tuple(size), gpu_memory_utilization, max(max_ongoing, 256),
                       max_age_s), name=app_name, route_prefix=f"/{app_name}", blocking=False)
    wait_running(app_name, replicas, timeout_s=1800)
    return time.time() - t0


def replica_states(app_name: str) -> dict:
    st = serve.status()
    a = st.applications.get(app_name)
    if a is None:
        return {}
    out = {}
    for d in a.deployments.values():
        for state, n in d.replica_states.items():
            out[str(state).split(".")[-1]] = out.get(str(state).split(".")[-1], 0) + n
    return out


def wait_running(app_name: str, replicas: int, timeout_s: float, poll_s: float = 0.5) -> float:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if replica_states(app_name).get("RUNNING", 0) >= replicas:
            return time.time() - t0
        time.sleep(poll_s)
    raise TimeoutError(f"{app_name}: {replicas} replicas not RUNNING after {timeout_s} s: {replica_states(app_name)}")


def replica_pids(app_name: str) -> list[int]:
    from ray.util.state import list_actors

    acts = list_actors(filters=[("state", "=", "ALIVE")], limit=1000, detail=True)
    return sorted(a.pid for a in acts if a.class_name == f"ServeReplica:{app_name}:{app_name}_model")


def kill_tree(pid: int) -> list[int]:
    """SIGKILL a replica process and all its children (the vLLM engine core) at once: a crash of the replica."""
    import psutil

    procs = [psutil.Process(pid)] + psutil.Process(pid).children(recursive=True)
    for p in procs:
        try:
            p.send_signal(signal.SIGKILL)
        except psutil.NoSuchProcess:
            pass
    return [p.pid for p in procs]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("deploy")
    d.add_argument("--app", default="remote")
    d.add_argument("--replicas", type=int, default=1)
    d.add_argument("--model", default="student")
    d.add_argument("--adapter")
    d.add_argument("--size", type=int, nargs=2, default=list(pins.STUDENT_SIZE))
    d.add_argument("--gpu-memory-utilization", type=float, default=0.95)
    d.add_argument("--max-ongoing", type=int, default=256)
    d.add_argument("--max-queued", type=int, default=-1)
    d.add_argument("--max-age-s", type=float)
    d.add_argument("--port", type=int, default=8000)
    d.add_argument("--gpus-per-replica", type=float, default=1.0)
    d.add_argument("--out", help="JSON file for the deploy time")
    s = sub.add_parser("status")
    s.add_argument("--app", default="remote")
    k = sub.add_parser("kill")
    k.add_argument("--app", default="remote")
    k.add_argument("--index", type=int, default=0)
    args = ap.parse_args()
    if args.cmd == "deploy":
        dt = deploy(args.app, args.replicas, args.model, args.adapter, args.size, args.gpu_memory_utilization,
                    args.max_ongoing, args.max_queued, args.max_age_s, args.port, args.gpus_per_replica)
        print(json.dumps({"app": args.app, "replicas": args.replicas, "ready_s": dt}))
        if args.out:
            with open(args.out, "w") as f:
                json.dump({"app": args.app, "replicas": args.replicas, "ready_s": dt}, f)
    else:
        import ray

        ray.init(address="auto", namespace="policy_api", log_to_driver=False)
        if args.cmd == "status":
            print(json.dumps({"states": replica_states(args.app), "pids": replica_pids(args.app)}))
        else:
            pid = replica_pids(args.app)[args.index]
            print(json.dumps({"killed": kill_tree(pid), "t": time.time()}))


if __name__ == "__main__":
    main()
