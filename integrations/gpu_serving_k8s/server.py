# SPDX-License-Identifier: Apache-2.0
"""Serve one version of the policy on one GPU.

    MODEL_DIR=/models/v1 MODEL_VERSION=v1 PASSES=10 ENGINE=pytorch python server.py

POST /act       two camera frames and two positions of one robot -> its next 8 target positions
GET  /ready     200 after the warm-up; Kubernetes sends requests only to a pod that answers 200 here
GET  /metrics   counters and times in the format of Prometheus

Requests that arrive while the GPU works wait in a queue. The next pass takes all of them at once.
"""
import asyncio
import contextlib
import os
import socket
import time

import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException, Request, Response
from prometheus_client import Counter, Gauge, Histogram, generate_latest

from policy import PushT

VERSION, MAX_BATCH = os.environ.get("MODEL_VERSION", "local"), int(os.environ.get("MAX_BATCH", 64))
GATHER_S = float(os.environ.get("GATHER_MS", 0)) / 1000
FRAMES, POSITIONS = (2, 96, 96, 3), (2, 2)
FRAME_BYTES = int(np.prod(FRAMES))
BODY_BYTES = FRAME_BYTES + 4 * int(np.prod(POSITIONS))

ANSWERS = Counter("policy_answers_total", "Answered requests", ["version"])
SECONDS = Histogram("policy_answer_seconds", "Time from request to answer", ["version"],
                    buckets=(.05, .1, .2, .3, .5, .75, 1, 1.5, 2, 3, 5))
BATCH = Histogram("policy_batch_size", "Robots in one pass of the GPU", buckets=(1, 2, 4, 8, 16, 32, 64))
WAITING = Gauge("policy_waiting_requests", "Requests in the queue")

queue: asyncio.Queue = asyncio.Queue()
state = {"ready": False}


async def gpu_loop() -> None:
    policy = await asyncio.to_thread(PushT, os.environ["MODEL_DIR"], int(os.environ.get("PASSES", 100)), os.environ.get("ENGINE", "pytorch"))
    for n in (1, MAX_BATCH):            # the first pass is slow: do it before the first robot asks
        await asyncio.to_thread(policy, np.zeros((n, *FRAMES), np.uint8), np.zeros((n, *POSITIONS), np.float32))
    state["ready"] = True
    while True:
        jobs = [await queue.get()]
        await asyncio.sleep(GATHER_S)   # 0 by default: experiment `gather` shows that a wait does not pay
        while len(jobs) < MAX_BATCH and not queue.empty():
            jobs.append(queue.get_nowait())
        WAITING.set(queue.qsize())
        BATCH.observe(len(jobs))
        frames, positions, answers = zip(*jobs)
        targets = await asyncio.to_thread(policy, np.stack(frames), np.stack(positions))
        for answer, target in zip(answers, targets):
            if not answer.done():       # the robot may have closed the connection
                answer.set_result(target.tolist())


def stop_on_error(task: asyncio.Task) -> None:
    if not task.cancelled() and task.exception():
        task.print_stack()
        os._exit(1)                     # a server without its GPU loop is useless: Kubernetes starts a new one


@contextlib.asynccontextmanager
async def lifespan(_: FastAPI):
    task = asyncio.create_task(gpu_loop())
    task.add_done_callback(stop_on_error)
    yield
    task.cancel()


app = FastAPI(lifespan=lifespan)


@app.post("/act")
async def act(request: Request) -> dict:
    start, body = time.perf_counter(), await request.body()
    if len(body) != BODY_BYTES:
        raise HTTPException(400, f"send {BODY_BYTES} bytes: frames {FRAMES} as uint8, then positions {POSITIONS} as float32")
    answer = asyncio.get_running_loop().create_future()
    await queue.put((np.frombuffer(body, np.uint8, FRAME_BYTES).reshape(FRAMES),
                     np.frombuffer(body, np.float32, offset=FRAME_BYTES).reshape(POSITIONS), answer))
    targets = await answer
    ANSWERS.labels(VERSION).inc()
    SECONDS.labels(VERSION).observe(time.perf_counter() - start)
    return {"targets": targets, "version": VERSION, "server": socket.gethostname()}


@app.get("/ready")
def ready() -> dict:
    if not state["ready"]:
        raise HTTPException(503, "the model is loading")
    return {"version": VERSION}


@app.get("/metrics")
def metrics() -> Response:
    return Response(generate_latest(), media_type="text/plain")


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="warning", timeout_graceful_shutdown=20)
