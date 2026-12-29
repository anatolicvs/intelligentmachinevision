"""The batched GPU policy for rollouts (ours). Runs in the policy environment ($NVLA/venv + Ray).

PolicyCore does the GPU work for a list of requests: RADIO v2.5-B on the camera images (frozen), then the chain
policy of chain.py (one denoising chain for each request, with its log-probability). The answer of each request
holds the action, the chain, the log-probability of each transition, the RADIO features, the normalized state,
the text index and the weight version.

InferenceActor puts PolicyCore behind a Ray async actor with two batching rules:
- "dynamic" (asynchronous runs): wait for the first request, then for more until max_batch requests or
  max_wait_ms; one GPU call for the batch. The batch size depends on timing.
- "lockstep" (synchronous runs): the driver names the workers of a round; the actor computes when each active
  worker has one request waiting, in the order of the worker ids. The batches are then the same in each run,
  so a synchronous run repeats bit for bit.
A worker that ends its episode calls leave(worker). GPU work and weight changes run in one thread, in order.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import time

import numpy as np
import torch

from vla.nemotron_vla import encoders

from .chain import ChainPolicy


def unit_images(images: np.ndarray, device) -> torch.Tensor:
    """uint8 frames (N, H, W, 3) -> float (N, 3, 224, 224) in [0, 1] on `device`, equal to encoders.to_unit_tensor.

    For 224 x 224 frames (the SO-101 cameras) the bicubic resize and the centre crop of to_unit_tensor give the
    input unchanged (tests/test_policy.py checks it), so this path skips them: on one CPU thread they cost more
    than the RADIO forward pass on the GPU. Other sizes go through to_unit_tensor.
    """
    if images.shape[1:3] == (encoders.IMAGE_SIZE, encoders.IMAGE_SIZE):
        x = torch.from_numpy(np.ascontiguousarray(images)).to(device)
        return x.permute(0, 3, 1, 2).float() / 255.0
    return encoders.to_unit_tensor(images).to(device)


class PolicyCore:
    def __init__(self, checkpoint, sigma_min: float, device: str = "cuda", radio=None, deterministic: bool = True,
                 radio_tf32: bool = False):
        if deterministic:
            encoders.deterministic(0, strict=False)
        self.device = device
        self.radio_tf32 = bool(radio_tf32) and str(device).startswith("cuda")
        self.policy = ChainPolicy.load(checkpoint, sigma_min, device)
        self.radio = radio if radio is not None else encoders.load_radio(device)[0]
        self.version = 0

    def load_weights(self, version: int, state_dict: dict) -> None:
        self.policy.model.load_state_dict(state_dict)
        self.version = int(version)

    @torch.no_grad()
    def features(self, reqs: list[dict]) -> np.ndarray:
        """RADIO summaries of all cameras, concatenated in the checkpoint's camera order: (B, 2304 * cameras)."""
        cams, n = self.policy.cameras, len(reqs)
        imgs = np.concatenate([np.stack([r["images"][cam] for r in reqs]) for cam in cams])
        x = unit_images(imgs, self.device)
        if self.radio_tf32:              # TF32 tensor cores for RADIO only; precision.py measures the difference
            torch.backends.cuda.matmul.allow_tf32 = True
        try:
            summary, _ = self.radio(x)                                     # one call for all cameras
        finally:
            torch.backends.cuda.matmul.allow_tf32 = False
        s = summary.float().cpu().numpy()
        return np.concatenate([s[i * n:(i + 1) * n] for i in range(len(cams))], axis=1).astype(np.float32)

    @torch.no_grad()
    def compute(self, reqs: list[dict]) -> list[dict]:
        p = self.policy
        vis = self.features(reqs)
        state = p.state(np.stack([r["obs"] for r in reqs]))
        idx = np.array([p.text_index(r["instruction"]) for r in reqs], np.int64)
        noise = np.stack([r["noise"] for r in reqs]).astype(np.float32)
        dev = self.device
        chain, logp = p.sample(torch.from_numpy(vis).to(dev), torch.from_numpy(idx).to(dev),
                               torch.from_numpy(state).to(dev), torch.from_numpy(noise).to(dev))
        chain = chain.float().cpu().numpy()
        logp = logp.float().cpu().numpy()
        action = p.action(chain[:, -1])
        return [{"action": action[i], "chain": chain[i], "logp": logp[i], "features": vis[i], "state": state[i],
                 "text_idx": int(idx[i]), "version": self.version, "worker": r.get("worker"), "key": r.get("key")}
                for i, r in enumerate(reqs)]


class InferenceActor:
    """Ray async actor around PolicyCore. Create with ray.remote(num_gpus=1)(InferenceActor)."""

    def __init__(self, checkpoint, sigma_min: float, mode: str = "dynamic", max_batch: int = 64,
                 max_wait_ms: float = 3.0, device: str = "cuda", radio_tf32: bool = False):
        self.core = PolicyCore(checkpoint, sigma_min, device, radio_tf32=radio_tf32)
        self.mode = mode
        self.max_batch = int(max_batch)
        self.max_wait = float(max_wait_ms) / 1000.0
        self.pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        self.queue: list = []                 # (arrival time, request, future)
        self.event = None
        self.loop_task = None
        self.active: set[int] = set()
        self._reset_stats()

    def _reset_stats(self):
        self.batch_sizes, self.batch_seconds, self.latency = [], [], []

    async def _ensure_loop(self):
        if self.loop_task is None:
            self.event = asyncio.Event()
            self.loop_task = asyncio.get_running_loop().create_task(self._batch_loop())

    async def act(self, req: dict) -> dict:
        await self._ensure_loop()
        fut = asyncio.get_running_loop().create_future()
        self.queue.append((time.perf_counter(), req, fut))
        self.event.set()
        return await fut

    async def begin_round(self, workers: list[int]) -> None:
        await self._ensure_loop()
        self.active = set(int(w) for w in workers)
        self.event.set()

    async def leave(self, worker: int) -> None:
        self.active.discard(int(worker))
        if self.event is not None:
            self.event.set()

    def _take(self) -> list:
        if self.mode == "lockstep":
            waiting = {r["worker"] for _, r, _ in self.queue}
            if not self.queue or not self.active or not self.active.issubset(waiting):
                return []
            batch = sorted(self.queue, key=lambda e: e[1]["worker"])
            self.queue = []
            return batch
        batch, self.queue = self.queue[:self.max_batch], self.queue[self.max_batch:]
        return batch

    async def _batch_loop(self):
        loop = asyncio.get_running_loop()
        while True:
            await self.event.wait()
            self.event.clear()
            if self.mode == "dynamic" and self.queue and len(self.queue) < self.max_batch:
                deadline = self.queue[0][0] + self.max_wait
                while len(self.queue) < self.max_batch and time.perf_counter() < deadline:
                    await asyncio.sleep(min(0.0005, max(0.0, deadline - time.perf_counter())))
            batch = self._take()
            if not batch:
                continue
            t = time.perf_counter()
            try:
                results = await loop.run_in_executor(self.pool, self.core.compute, [r for _, r, _ in batch])
            except Exception as error:          # answer every waiting worker, then keep serving
                for _, _, fut in batch:
                    fut.set_exception(error)
                continue
            done = time.perf_counter()
            self.batch_sizes.append(len(batch))
            self.batch_seconds.append(done - t)
            for (arrived, _, fut), res in zip(batch, results):
                self.latency.append(done - arrived)
                fut.set_result(res)
            if self.queue:
                self.event.set()

    async def set_weights(self, version: int, state_dict: dict) -> int:
        await asyncio.get_running_loop().run_in_executor(self.pool, self.core.load_weights, version, state_dict)
        return self.core.version

    async def set_mode(self, mode: str) -> None:
        self.mode = mode

    async def stats(self, reset: bool = True) -> dict:
        out = {"batch_sizes": list(self.batch_sizes), "batch_seconds": list(self.batch_seconds),
               "latency": list(self.latency), "version": self.core.version,
               "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}
        if reset:
            self._reset_stats()
        return out

    async def ping(self) -> int:
        return self.core.version
